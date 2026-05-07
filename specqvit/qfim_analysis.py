"""
specqvit.qfim_analysis
======================

Pullback-QFIM C2 contribution machinery.

Per the research plan §3.2.10 (advisor 2026-04-27 math correction):

    η : ℝ^B → ℝ^{G·k}   encoding-angle map (band → vector-loader RBS angles)
    F_η^(c)(x)           QFIM at fixed trained θ in η-coordinates, class-c conditioned
    J_η = ∂η/∂x          analytical Jacobian (chain rule through band-partition,
                           per-band-group projection, unit-normalisation, and
                           Cherrat §B.1 vector loader)
    G_x^(c)(x) = J_η^T F_η^(c)(x) J_η    ∈ ℝ^{B × B}    band-space metric

Eigendecomposition of `G_x^(c)` yields per-class spectral-importance directions;
projection of top eigenvector onto Sentinel-2 band-groups yields a 4-dim (or G-dim)
importance vector that should match the known signature on the synthetic
ground-truth task (§5 Exp 4a Spearman ρ > 0.7 on ≥4/6 classes).

This module implements the C2 machinery as a sequence of validated steps:
  - `vector_loader_angles_d4`: Cherrat §B.1 binary-tree angles for d=4 input
  - `encoding_angles_per_token`: full η for one 13-band post-tokenizer vector
  - `compute_J_eta_autograd`: J_η = ∂η/∂x via torch.autograd.functional.jacobian
  - `verify_J_eta_finite_diff`: numerical Jacobian for cross-check
  - `compute_F_eta_empirical`: classical empirical Fisher in η-coords (Phase 1 proxy)
  - `compute_pullback_G`: G = J^T F J band-space metric (or J^T J with F=I)
  - `top_eigenvec_band_group_importance`: top eigenvector → G-dim importance vector
  - `spearman_rho`: rank correlation vs known signature

Phase 1 (this implementation): F_η = I (identity proxy). Validates J_η pipeline
and tests whether the encoding-angle Jacobian alone captures spectral structure.

Phase 2 (P3 task before EuroSAT real run): swap F_η = I with class-conditional
empirical Fisher F^(c) computed from ∂log p(c|x)/∂η via autograd. This adds the
class-conditioning that the plan §3.2.10 specifies.

Phase 3 (P3 task): replace empirical Fisher with proper quantum QFIM via
PennyLane qml.metric_tensor evaluated at η for fixed trained θ. This is the full
pullback-QFIM as advertised in C2.

Each phase is a strict refinement of the previous; if synthetic gate passes at
phase 1, the J_η + pullback pipeline is validated. Phases 2 and 3 then refine
the F_η side without touching J_η.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# 1. Cherrat vector loader inverse (band-vector → encoding angles)
# ============================================================================


def vector_loader_angles_d4(phi: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Cherrat §B.1 binary-tree vector loader inverse, d=4.

    Given φ ∈ ℝ^4 (will be unit-normalised), returns the 3 RBS angles
    (η_0, η_1, η_2) such that the loader prepares |ψ⟩ = Σ_i (φ/||φ||)_i |e_i⟩
    in the unary basis.

    Binary-tree convention (matches `specqvit.rbs.vector_loader`):
        η_0 = arctan2(||φ_{2,3}||, ||φ_{0,1}||)   — root: split (0,1) vs (2,3)
        η_1 = arctan2(φ_1, φ_0)                   — left subtree: split 0 vs 1
        η_2 = arctan2(φ_3, φ_2)                   — right subtree: split 2 vs 3

    Args:
        phi: shape (..., 4) — band-group projection output (NOT pre-normalised; we
             normalise inside this function so the function is well-defined for any
             non-zero φ).
        eps: numerical floor to avoid div-by-zero.
    Returns:
        eta: shape (..., 3) — encoding angles. The 3D space (η_0, η_1, η_2) covers
             the 3-sphere S^3 (unit vectors in ℝ^4) up to global phase. Differentiable
             everywhere except at the poles (||φ_{0,1}||=0 or ||φ_{2,3}||=0).
    """
    # Avoid div-by-zero, but DON'T modify the input — that breaks autograd.
    phi_norm = phi.norm(dim=-1, keepdim=True).clamp(min=eps)
    phi_unit = phi / phi_norm

    norm_left = torch.sqrt(phi_unit[..., 0] ** 2 + phi_unit[..., 1] ** 2 + eps)
    norm_right = torch.sqrt(phi_unit[..., 2] ** 2 + phi_unit[..., 3] ** 2 + eps)

    eta_0 = torch.atan2(norm_right, norm_left)
    eta_1 = torch.atan2(phi_unit[..., 1], phi_unit[..., 0])
    eta_2 = torch.atan2(phi_unit[..., 3], phi_unit[..., 2])

    return torch.stack([eta_0, eta_1, eta_2], dim=-1)


# ============================================================================
# 2. Full encoding-angle map: 13-band vector → η ∈ ℝ^{12} (G=4 × 3 angles)
# ============================================================================


def encoding_angles_full(
    x_band: torch.Tensor,
    band_projections: nn.ModuleList,
    band_groups: List[List[int]],
) -> torch.Tensor:
    """Map a B-band vector to the concatenation of all band-group encoding angles.

    Pipeline per band-group g:
        x_g     = x_band[band_groups[g]]      (|grp| dim)
        φ^(g)   = band_projections[g](x_g)    (d=4 dim)
        η^(g)   = vector_loader_angles_d4(φ^(g))  (3 dim)
    Then concatenate η = (η^(1), η^(2), …, η^(G)) → shape (G·3,).

    Args:
        x_band: (B,) band intensity vector at one spatial token (post-tokenizer)
        band_projections: list of G `nn.Linear(|grp_g|, d=4)` modules from QSKA
        band_groups: list of G index-lists (e.g. [[0,1,2],[3,4,5],[6,7],[8,9,10,11,12]])

    Returns:
        eta: shape (G·3,) — concatenated encoding angles per band-group
    """
    eta_groups = []
    for g_idx, grp in enumerate(band_groups):
        x_g = x_band[grp]
        phi_g = band_projections[g_idx](x_g)
        eta_g = vector_loader_angles_d4(phi_g)
        eta_groups.append(eta_g)
    return torch.cat(eta_groups, dim=-1)


# ============================================================================
# 3. Jacobian J_η = ∂η/∂x via autograd + finite-diff verification
# ============================================================================


def compute_J_eta_autograd(
    x_band: torch.Tensor,
    band_projections: nn.ModuleList,
    band_groups: List[List[int]],
) -> torch.Tensor:
    """J_η = ∂η/∂x ∈ ℝ^{(G·3) × B} via PyTorch autograd.

    Equivalent to the analytical chain rule (band-group selection × W_proj^(g) ×
    unit-norm × vector_loader_angles_d4) — autograd computes the same thing
    exactly for differentiable ops.

    Args:
        x_band: (B,) detached or grad-tracking band vector
        band_projections, band_groups: as in encoding_angles_full

    Returns:
        J_eta: (G·3, B) Jacobian
    """
    def f(x):
        return encoding_angles_full(x, band_projections, band_groups)
    return torch.autograd.functional.jacobian(f, x_band)


def verify_J_eta_finite_diff(
    x_band: torch.Tensor,
    band_projections: nn.ModuleList,
    band_groups: List[List[int]],
    eps: float = 1e-4,
) -> Tuple[float, torch.Tensor, torch.Tensor]:
    """Cross-check J_η_autograd against centred finite-difference.

    Returns:
        max_abs_error: max element-wise absolute error
        J_anal: (G·3, B) autograd Jacobian
        J_fd: (G·3, B) finite-difference Jacobian
    """
    J_anal = compute_J_eta_autograd(x_band.detach(), band_projections, band_groups)
    B = x_band.shape[0]
    eta_dim = J_anal.shape[0]
    J_fd = torch.zeros(eta_dim, B, dtype=x_band.dtype)

    with torch.no_grad():
        for k in range(B):
            x_p = x_band.detach().clone()
            x_p[k] += eps
            x_m = x_band.detach().clone()
            x_m[k] -= eps
            eta_p = encoding_angles_full(x_p, band_projections, band_groups)
            eta_m = encoding_angles_full(x_m, band_projections, band_groups)
            J_fd[:, k] = (eta_p - eta_m) / (2 * eps)

    err = (J_anal - J_fd).abs().max().item()
    return err, J_anal, J_fd


# ============================================================================
# 4. F_η — Phase 1: identity proxy; Phase 2: empirical class Fisher
# ============================================================================


def F_eta_identity(eta_dim: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Phase 1 proxy: F_η = I (identity). Tests whether J_η alone captures
    spectral structure. The pullback G = J^T J is then the Riemannian metric
    of the encoding-angle manifold pulled back to band-space — a valid
    Fubini-Study-like quantity, but not class-conditioned.
    """
    return torch.eye(eta_dim, dtype=dtype)


def F_x_integrated_gradients_class(
    model: nn.Module,
    samples_x: torch.Tensor,
    class_label: int,
    n_steps: int = 32,
    device: str = "cpu",
) -> torch.Tensor:
    """Phase 2b: integrated-gradients-based class-conditional empirical Fisher.

    Sundararajan et al. 2017 "Axiomatic Attribution for Deep Networks". For each
    class-c sample x_n, compute integrated gradient of logit_c w.r.t. x_n along
    a straight line from x_baseline (zeros = all bands off) to x_n:

        IG_b(x_n) = (x_n - x_baseline)_b · (1/N) Σ_k ∂logit_c/∂x_b at α_k

    where α_k = k/(N-1) and x_α = x_baseline + α (x_n - x_baseline).

    Then aggregate F_x[i,j] = mean over n,t of IG_i × IG_j (treating each spatial
    position as a sample). Top eigenvector of F_x is the class-discriminative
    direction.

    Integrated gradients avoids gradient-saturation issues at high model
    confidence, which standard ∂logit/∂x suffers from. It also satisfies
    completeness axiom: Σ_b IG_b = logit_c(x) - logit_c(baseline).
    """
    model = model.to(device)
    model.eval()
    samples_x = samples_x.to(device)
    B = samples_x.shape[1]
    F_x = torch.zeros(B, B, dtype=torch.float64, device=device)

    n_used = 0
    for n in range(samples_x.shape[0]):
        x_target = samples_x[n:n + 1].clone().detach()  # (1, B, H, W)
        x_baseline = torch.zeros_like(x_target)
        H, W = x_target.shape[2], x_target.shape[3]

        # Accumulate gradients along the path
        ig_grad = torch.zeros_like(x_target[0], dtype=torch.float64, device=device)
        for k in range(n_steps):
            alpha = (k + 0.5) / n_steps  # midpoint for better integration
            x_alpha = (x_baseline + alpha * (x_target - x_baseline)).requires_grad_(True)
            logits = model(x_alpha)
            logit_c = logits[0, class_label]
            grad_x = torch.autograd.grad(logit_c, x_alpha, retain_graph=False)[0][0]
            ig_grad += grad_x.double() / n_steps

        # IG = (x - baseline) ⊙ avg_grad
        diff = (x_target[0] - x_baseline[0]).double()
        IG = diff * ig_grad  # (B, H, W)

        # Per-position outer product, mean over spatial → contributes to F_x
        g = IG.reshape(B, H * W)  # (B, S)
        F_x += (g @ g.T) / (H * W)
        n_used += 1

    if n_used > 0:
        F_x = F_x / n_used
    return F_x.cpu()


def F_x_empirical_class(
    model: nn.Module,
    samples_x: torch.Tensor,
    class_label: int,
    device: str = "cpu",
) -> torch.Tensor:
    """Phase 2 (revised): input-space classical empirical Fisher F^(c)_x.

    Instead of computing F in encoding-angle coords (which requires η-replay
    model rewiring), we compute the empirical Fisher directly in **input band
    space** at the post-tokenizer level. This is a class-conditional metric:

        F_x^(c)_{ij} = (1/N) Σ_n ∂log p(c | x_n) / ∂x_n_i · ∂log p(c | x_n) / ∂x_n_j

    Top eigenvector of F_x^(c) directly gives the most class-discriminative
    band direction. Project onto band-groups for the §5 Exp 4a gate.

    This is the **cleanest Phase 2 sanity check**: validates that QSKA learned
    class-discriminative spectral structure. The η-pullback (Phase 3 proper
    QFIM) is a refinement that adds quantum-state sensitivity, but Phase 2
    already gives a meaningful interpretability map.

    Per the C2 narrative: the recovered Fisher direction in x-space is the
    classical analogue; pulling back the quantum metric (Phase 3) is the
    quantum-distinct contribution. Phase 2 validates the "QSKA learns
    interpretable spectral structure" half of C2.

    Args:
        model: trained QSKA(-Hybrid) model
        samples_x: (N, B, H, W) class-c samples
        class_label: integer class index
        device: 'cpu' or 'cuda'

    Returns:
        F_x: (B, B) empirical Fisher in input band space
    """
    model = model.to(device)
    model.eval()
    samples_x = samples_x.to(device)
    B = samples_x.shape[1]
    F_x = torch.zeros(B, B, dtype=torch.float64, device=device)

    n_used = 0
    for n in range(samples_x.shape[0]):
        x = samples_x[n:n + 1].clone().detach().requires_grad_(True)
        logits = model(x)  # (1, num_classes)
        # Use raw LOGIT gradient (not log-softmax) — doesn't saturate at high
        # confidence. For class-discriminative direction we want ∂logit_c/∂x.
        logit_c = logits[0, class_label]
        grad_x = torch.autograd.grad(logit_c, x, retain_graph=False)[0][0]
        # Diagnostic: spatial-mean gradient cancels (positive/negative average to ~0)
        # for synthetic uniform-band data. Instead, accumulate the empirical Fisher
        # in a way that doesn't cancel: F_x[i,j] = E_t[grad[i,t] * grad[j,t]] —
        # per-spatial-position outer product, then mean over spatial.
        # This is mathematically the diagonal of F at each spatial position,
        # cross-coupled across bands.
        # grad_x: (B, H, W). Reshape to (B, H*W) and compute F = grad @ grad.T / (H*W).
        B, H, W = grad_x.shape
        g = grad_x.reshape(B, H * W).double()  # (B, S)
        F_x += (g @ g.T) / (H * W)  # (B, B)
        n_used += 1

    if n_used > 0:
        F_x = F_x / n_used
    return F_x.cpu()


# ============================================================================
# 5. Pullback G = J^T F J  + eigendecomposition + band-group projection
# ============================================================================


def compute_pullback_G(
    J_eta: torch.Tensor,
    F_eta: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Pull back η-space metric F to band-space: G = J^T F J.

    Args:
        J_eta: (eta_dim, B) Jacobian
        F_eta: (eta_dim, eta_dim) metric in η-coords; if None, use identity.

    Returns:
        G: (B, B) band-space pullback metric
    """
    if F_eta is None:
        return J_eta.T @ J_eta
    return J_eta.T @ F_eta @ J_eta


def top_eigenvec_band_group_importance(
    G: torch.Tensor,
    band_groups: List[List[int]],
    num_top: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Eigendecompose G and project top eigenvector(s) onto band-groups.

    Importance per band-group g: sum of squared top-eigenvector components
    on bands in that group. Reflects "how much of the dominant direction is
    explained by band-group g".

    Args:
        G: (B, B) pullback metric (real symmetric PSD)
        band_groups: list of G band-index lists
        num_top: how many top eigenvectors to use (default 1)

    Returns:
        importance: (G,) band-group importance vector (sums to 1 if num_top=1)
        eigvals: (B,) eigenvalues sorted ascending
        top_v: (B,) top eigenvector
    """
    G_np = G.detach().cpu().numpy().astype(np.float64)
    G_np = (G_np + G_np.T) / 2  # numerical symmetrisation
    eigvals, eigvecs = np.linalg.eigh(G_np)  # ascending
    G_count = len(band_groups)

    if num_top == 1:
        top_v = eigvecs[:, -1]
        importance = np.zeros(G_count)
        for g_idx, grp in enumerate(band_groups):
            importance[g_idx] = float(np.sum(top_v[list(grp)] ** 2))
        # Normalise to sum to 1 (top_v is unit-norm so this should already)
        s = importance.sum()
        if s > 1e-12:
            importance = importance / s
        return importance, eigvals, top_v
    else:
        # Weighted by eigenvalues for top-k
        importance = np.zeros(G_count)
        total_weight = 0.0
        for k in range(1, num_top + 1):
            v = eigvecs[:, -k]
            w = max(eigvals[-k], 0.0)
            for g_idx, grp in enumerate(band_groups):
                importance[g_idx] += w * float(np.sum(v[list(grp)] ** 2))
            total_weight += w
        if total_weight > 1e-12:
            importance = importance / total_weight
        s = importance.sum()
        if s > 1e-12:
            importance = importance / s
        return importance, eigvals, eigvecs[:, -1]


def spearman_rho(importance: np.ndarray, signature: np.ndarray) -> float:
    """Spearman rank correlation between recovered importance and known signature.

    Args:
        importance: (G,) recovered band-group importance (any monotone-rank-equiv scale)
        signature:  (G,) ground-truth binary {0,1} or real-valued reference

    Returns:
        rho: Spearman rank correlation coefficient ∈ [-1, 1]; NaN if degenerate.
    """
    from scipy.stats import spearmanr
    rho, _ = spearmanr(importance, signature)
    return float(rho)


# ============================================================================
# 6. End-to-end pipeline for one class
# ============================================================================


def per_class_band_group_importance(
    x_band: torch.Tensor,
    band_projections: nn.ModuleList,
    band_groups: List[List[int]],
    F_eta: Optional[torch.Tensor] = None,
) -> Tuple[np.ndarray, float]:
    """For one class-mean band-vector, compute band-group importance + Jacobian
    cross-check error.

    Args:
        x_band: (B,) class-mean band vector (post-tokenizer, post-spatial-aggregation)
        band_projections, band_groups: from trained QSKA model
        F_eta: (G·3, G·3) η-space metric (default identity = Phase 1 proxy)

    Returns:
        importance: (G,) recovered band-group importance vector
        jacobian_err: max-abs error between autograd & finite-diff Jacobian
    """
    err, J_anal, _ = verify_J_eta_finite_diff(x_band, band_projections, band_groups)
    G = compute_pullback_G(J_anal, F_eta)
    importance, _, _ = top_eigenvec_band_group_importance(G, band_groups)
    return importance, err


__all__ = [
    "vector_loader_angles_d4",
    "encoding_angles_full",
    "compute_J_eta_autograd",
    "verify_J_eta_finite_diff",
    "F_eta_identity",
    "F_x_empirical_class",
    "F_x_integrated_gradients_class",
    "compute_pullback_G",
    "top_eigenvec_band_group_importance",
    "spearman_rho",
    "per_class_band_group_importance",
]
