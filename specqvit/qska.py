"""
specqvit.qska
=============

Quantum Spectral Kernel Attention (QSKA) module for SpecQViT.

Implements Cherrat 2024 Quantum Orthogonal Transformer (their §3.2) applied
to a band-group attention sequence (per advisor 2026-04-27 token-reframe novelty).

Architecture (per advisor 2026-04-27 critique on band-identity preservation):
  1. Band-preserving spatial tokenizer (per-band depthwise conv) — keeps band
     identity through tokenization
  2. Per-band-group classical projection: x^(g) ∈ ℝ^|g| → φ^(g) ∈ ℝ^d (d=4)
  3. L=4 QSKA transformer layers, each with V_ℓ and W_ℓ Q.O.L. circuits:
       A_{g,g'} = |φ^(g)^T W_ℓ φ^(g')|^2  (Cherrat Fig 11)
       V_ℓ φ^(g) via Cherrat Fig 10
       per-band-group MLP + residual (preserves band identity through layers)
  4. Mean-pool over spatial tokens + classification head

Initial implementation (P1, 2026-04-28):
  - Forward pass works correctly on small inputs
  - Quantum parameters (V/W) trainable via parameter-shift rule
  - Limitation: band-group projection weights do NOT get gradient signal through
    the quantum circuit (phi is detached before vector_loader call). They train
    via per-band-group MLPs and residuals only. Proper end-to-end autograd via
    pre-computed loader angles is a v2 improvement.

Reference:
  Cherrat, El Amine, et al. "Quantum Vision Transformers." Quantum 8 (2024): 1265.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
import torch.nn.functional as F

from specqvit.rbs import (
    inverse_vector_loader,
    num_qol_params,
    qol,
    qol_matrix_torch,
    vector_loader,
)


# ============================================================================
# Default Sentinel-2 band-group definition (per §4 datasets table)
# ============================================================================
# Index → band correspondence (CORRECTED 2026-04-28 after §5 Exp 4b verification).
# EuroSAT MS .tif files use the ESA-standard band order:
#     idx:  0    1    2    3    4    5    6    7    8     9    10    11    12
#     band: B01  B02  B03  B04  B05  B06  B07  B08  B08A  B09  B10   B11   B12
#     nm:   443  490  560  665  704  740  783  842  865   945  1374  1610  2190
#
# So the 4 band-groups are physically:
#     Group 0 (idx 0-2):    coastal-aerosol + blue + green     (B01,B02,B03)
#     Group 1 (idx 3-5):    red + early red-edge (RE1,RE2)     (B04,B05,B06)
#     Group 2 (idx 6-7):    late red-edge (RE3) + NIR plateau  (B07,B08)
#     Group 3 (idx 8-12):   NIR_narrow + water-vapour + cirrus + SWIR1 + SWIR2
#                           (B08A,B09,B10,B11,B12)
#
# This grouping is sensor-physically-meaningful: G0 catches the visible-spectrum
# signature (vegetation green peak, urban brightness), G1+G2 catch the chlorophyll
# transition into NIR (the classical red-edge + NIR plateau used in NDVI-style
# vegetation indices), G3 catches the long-wavelength bands where water absorbs
# strongly and built-up materials differ from vegetation in cellulose/moisture.
SENTINEL2_BAND_GROUPS_13: List[List[int]] = [
    [0, 1, 2],            # G0: B01,B02,B03 = coastal aerosol + blue + green
    [3, 4, 5],            # G1: B04,B05,B06 = red + early red-edge
    [6, 7],               # G2: B07,B08 = late red-edge + NIR plateau
    [8, 9, 10, 11, 12],   # G3: B08A,B09,B10,B11,B12 = NIR_narrow + atmospheric + SWIR
]


# ============================================================================
# 1. Band-preserving spatial tokenizer
# ============================================================================


class BandPreservingTokenizer(nn.Module):
    """Per-band depthwise convolution. Preserves band identity end-to-end.

    Replaces the original 832→16 patch embedding (which mixed bands) with a
    depthwise conv where each band has its own spatial filter. Output features
    can be traced back to specific bands.

    Input shape:  (B, num_bands, H, W)
    Output shape: (B, num_spatial_tokens, num_bands)
                  where num_spatial_tokens = (H / patch_size) * (W / patch_size)
    """

    def __init__(self, num_bands: int, patch_size: int):
        super().__init__()
        self.num_bands = num_bands
        self.patch_size = patch_size
        # groups=num_bands → depthwise (each band processed independently)
        self.depthwise = nn.Conv2d(
            in_channels=num_bands,
            out_channels=num_bands,
            kernel_size=patch_size,
            stride=patch_size,
            groups=num_bands,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, num_bands, H, W) → (B, num_spatial_tokens, num_bands)"""
        out = self.depthwise(x)
        B, C, h, w = out.shape
        assert C == self.num_bands
        # (B, C, h, w) → (B, h*w, C)
        return out.reshape(B, C, h * w).transpose(1, 2).contiguous()


# ============================================================================
# 2. QSKA quantum attention layer
# ============================================================================


class QSKAQuantumLayer(nn.Module):
    """A single QSKA transformer layer's quantum part.

    Computes:
      - Attention coefficient A_{g,g'} = |φ^(g)^T W_ℓ φ^(g')|^2 via Cherrat Fig 11
      - Value transform V_ℓ φ^(g) via Cherrat Fig 10
      - Classical softmax + value aggregation

    Forward signature:
      Input phi: (..., G, d)  band-group features (any leading batch dims)
      Output:    (..., G, d)  attention-aggregated features (same shape)

    Quantum parameters V_params (n_params,) and W_params (n_params,) are
    trainable via PennyLane parameter-shift rule.

    Implementation note (P1 2026-04-28): forward pass uses Python loops over
    batch and (g, g') pairs. Slow but correct. Optimization with PennyLane
    `qml.broadcast` or batched JAX execution is a future improvement.
    """

    def __init__(self, d: int = 4, circuit_family: str = "butterfly"):
        super().__init__()
        self.d = d
        self.circuit_family = circuit_family
        self.n_qol_params = num_qol_params(circuit_family, d)

        # Trainable quantum parameters with identity-block init (small angles)
        self.V_params = nn.Parameter(torch.randn(self.n_qol_params) * 0.01)
        self.W_params = nn.Parameter(torch.randn(self.n_qol_params) * 0.01)

        self._dev = qml.device("default.qubit", wires=d)

    def _attn_circuit(self, phi: np.ndarray, phi_prime: np.ndarray, W_params: torch.Tensor):
        """One attention-coefficient circuit call.

        Returns probs over qubit-0 measurement: P(|0⟩) = |φ^T W φ'|^2 / (||φ||^2 * ||φ'||^2)
        (since vector_loader requires unit-norm input).
        """
        @qml.qnode(self._dev, interface="torch", diff_method="best")
        def circuit(W_params_):
            wires = list(range(self.d))
            vector_loader(phi_prime, wires)
            qol(self.circuit_family, W_params_, wires)
            inverse_vector_loader(phi, wires)
            return qml.probs(wires=[0])

        return circuit(W_params)

    def _value_circuit(self, phi: np.ndarray, V_params: torch.Tensor):
        """One value-transform circuit call.

        Returns full state vector. Caller extracts unary-basis amplitudes for V φ.
        """
        @qml.qnode(self._dev, interface="torch", diff_method="best")
        def circuit(V_params_):
            wires = list(range(self.d))
            vector_loader(phi, wires)
            qol(self.circuit_family, V_params_, wires)
            return qml.state()

        return circuit(V_params)

    def forward(self, phi: torch.Tensor) -> torch.Tensor:
        """phi: (..., G, d) → (..., G, d) attention-aggregated."""
        leading_shape = phi.shape[:-2]
        G = phi.shape[-2]
        d = phi.shape[-1]
        assert d == self.d

        # Flatten leading dims for batched processing
        phi_flat = phi.reshape(-1, G, d)
        N = phi_flat.shape[0]
        out = torch.zeros_like(phi_flat)

        for n in range(N):
            phi_n = phi_flat[n]  # (G, d)
            # Pre-compute norms and unit-normalized vectors
            norms = torch.linalg.vector_norm(phi_n, dim=-1).clamp(min=1e-12)  # (G,)
            phi_unit = phi_n / norms.unsqueeze(-1)  # (G, d)

            # Compute attention coefficients A_{g, g'}
            # P(|0⟩ on first qubit) = |φ_unit_g^T W φ_unit_g'|^2 (unit-norm inner product squared)
            # Multiply by norms² to get the actual |φ_g^T W φ_g'|^2
            A_unit = torch.zeros(G, G)
            for g in range(G):
                for gp in range(G):
                    phi_g_np = phi_unit[g].detach().cpu().numpy().astype(np.float64)
                    phi_gp_np = phi_unit[gp].detach().cpu().numpy().astype(np.float64)
                    probs = self._attn_circuit(phi_g_np, phi_gp_np, self.W_params)
                    A_unit[g, gp] = probs[0]  # P(|0⟩)
            # Scale by norms
            A = A_unit * norms.unsqueeze(0) * norms.unsqueeze(1)  # (G, G), A[g, g'] = ||φ_g||·||φ_g'||·A_unit
            # Note: A_unit[g, gp] is |<unit_g | W | unit_gp>|^2, and we want
            # |<φ_g | W | φ_gp>|^2 = ||φ_g||^2 · ||φ_gp||^2 · |<unit_g | W | unit_gp>|^2
            # so we multiply by ||φ_g|| · ||φ_gp||... wait that gives (norm² · norm²) * A_unit.
            # But the multiplication above is norms.unsqueeze(0) * norms.unsqueeze(1) which is just norms[g] * norms[g'].
            # Need to fix:
            A = A_unit * (norms.unsqueeze(0) ** 2) * (norms.unsqueeze(1) ** 2)
            # But we are using A as input to softmax; absolute scale doesn't matter.
            # Use A_unit directly is fine for softmax purposes.
            # Use unit-norm version for stability:
            A_for_softmax = A_unit

            # Compute V φ for each g
            V_phi = torch.zeros(G, d)
            for g in range(G):
                phi_g_np = phi_unit[g].detach().cpu().numpy().astype(np.float64)
                state = self._value_circuit(phi_g_np, self.V_params)
                # Extract unary-basis amplitudes (real part)
                for j in range(d):
                    basis_idx = 2 ** (d - 1 - j)
                    V_phi[g, j] = state[basis_idx].real * norms[g]

            # Classical softmax + value aggregation
            alpha = F.softmax(A_for_softmax, dim=-1)  # (G, G), softmax over last dim (g')
            # y_g = Σ_{g'} α_{g, g'} · V φ^(g')
            y = alpha @ V_phi  # (G, G) @ (G, d) → (G, d)
            out[n] = y

        return out.reshape(*leading_shape, G, d)


# ============================================================================
# 2b. QSKAFastLayer — classical-equivalent fast forward (matrix-multiplication)
# ============================================================================


class QSKAFastLayer(nn.Module):
    """Classical-equivalent fast simulation of QSKA attention layer.

    Mathematically identical to QSKAQuantumLayer (verified via unit tests against
    PennyLane simulation), but uses pure torch matrix operations instead of
    PennyLane circuit calls. ~100–1000× faster, fully end-to-end autograd
    (gradients flow through V/W params AND band-projection weights).

    Reserve QSKAQuantumLayer (PennyLane circuits) for §6 hardware experiments
    on `ibm_torino` and for verifying classical equivalence in tests.

    The mathematical equivalence comes from:
        Q.O.L. circuit on the unary basis IS the d×d orthogonal matrix M
        (product of 2D Givens rotations from each RBS gate). PennyLane simulates
        this matrix; torch constructs and applies it directly.

    Forward signature (same as QSKAQuantumLayer):
        Input phi: (..., G, d)
        Output:    (..., G, d)
    """

    def __init__(self, d: int = 4, circuit_family: str = "butterfly"):
        super().__init__()
        self.d = d
        self.circuit_family = circuit_family
        self.n_qol_params = num_qol_params(circuit_family, d)
        self.V_params = nn.Parameter(torch.randn(self.n_qol_params) * 0.01)
        self.W_params = nn.Parameter(torch.randn(self.n_qol_params) * 0.01)

    def forward(self, phi: torch.Tensor) -> torch.Tensor:
        """phi: (..., G, d) → (..., G, d) attention-aggregated.

        Math (matches QSKAQuantumLayer):
          1. M_V, M_W = orthogonal matrices from V_params, W_params
          2. V φ_g = M_V · φ_g           (value transform; matches PennyLane Fig 10)
          3. A_unit[g, g'] = (unit_g^T · M_W · unit_g')^2
                           where unit_g = φ_g / ||φ_g||  (matches Cherrat Fig 11)
          4. α = softmax_{g'}(A_unit)    (over band-groups)
          5. y_g = Σ_{g'} α[g, g'] · V φ_{g'}
        """
        d = self.d
        G = phi.shape[-2]
        assert phi.shape[-1] == d

        # Build orthogonal matrices M_V (d×d) and M_W (d×d) — autograd-aware
        M_V = qol_matrix_torch(self.circuit_family, self.V_params, d).to(phi.dtype)
        M_W = qol_matrix_torch(self.circuit_family, self.W_params, d).to(phi.dtype)

        # 1. Value transform: V φ_g (each band-group projected through M_V)
        # phi: (..., G, d), M_V: (d, d). V_phi[..., g, :] = M_V @ phi[..., g, :]
        # In row-vector convention: V_phi = phi @ M_V.T
        V_phi = phi @ M_V.T  # (..., G, d)

        # 2. Unit-norm versions for inner-product attention
        norms = torch.linalg.vector_norm(phi, dim=-1).clamp(min=1e-12)  # (..., G)
        phi_unit = phi / norms.unsqueeze(-1)                             # (..., G, d)

        # 3. Attention coefficient A_unit[g, g'] = (unit_g · M_W · unit_g'^T)^2
        # (phi_unit @ M_W) has shape (..., G, d). Then matmul with phi_unit.transpose(-2, -1)
        # gives (..., G, G) with A[g, g'] = (unit_g · M_W · unit_g')
        inner = (phi_unit @ M_W) @ phi_unit.transpose(-2, -1)  # (..., G, G)
        A_unit = inner ** 2

        # 4. Softmax over g' (last dim)
        alpha = F.softmax(A_unit, dim=-1)  # (..., G, G)

        # 5. Aggregate values: y_g = Σ_{g'} α[g, g'] · V_phi[g']
        # alpha: (..., G, G), V_phi: (..., G, d)
        # output[..., g, :] = Σ_{g'} alpha[..., g, g'] · V_phi[..., g', :]
        out = alpha @ V_phi  # (..., G, d)
        return out


# ============================================================================
# 2c. QSKALinearSpectralLayer — unconstrained-Linear ablation control
# ============================================================================


class QSKALinearSpectralLayer(nn.Module):
    """Spectral attention layer with FREE 4x4 Linear V/W (no orthogonality).

    The "unconstrained-Linear" ablation control proposed by the user 2026-04-30:
    same forward math as `QSKAFastLayer` (value transform + |inner-product|^2
    attention coefficient), but `M_V` and `M_W` are free `nn.Linear(d, d, bias=False)`
    weights — NOT constrained to be orthogonal, NOT parameterized via butterfly
    Givens rotations.

    Purpose: ablate whether the structured butterfly-orthogonal inductive bias
    (motivated by quantum hardware via RBS gates / Cherrat 2024 §2.2) provides
    any benefit over a generic learnable Linear map of the same role. If
    `qska_hybrid` ≈ `qska_hybrid_linear`, the orthogonal/butterfly structure
    is decorative; if `qska_hybrid` > `qska_hybrid_linear`, the constrained
    structure is a useful inductive bias even in classical simulation.

    Param count vs `QSKAFastLayer` (butterfly Q.O.L. with d=4):
      - QSKAFastLayer:           V (4 angles) + W (4 angles) = 8 params/layer
      - QSKALinearSpectralLayer: V (16 weights) + W (16 weights) = 32 params/layer
        → 4x more spectral params per layer; total +96 over L=4 vs butterfly.

    Forward signature (identical to QSKAFastLayer):
        Input phi: (..., G, d)
        Output:    (..., G, d)
    """

    def __init__(self, d: int = 4):
        super().__init__()
        self.d = d
        self.V_linear = nn.Linear(d, d, bias=False)
        self.W_linear = nn.Linear(d, d, bias=False)
        nn.init.normal_(self.V_linear.weight, std=0.1)
        nn.init.normal_(self.W_linear.weight, std=0.1)

    def forward(self, phi: torch.Tensor) -> torch.Tensor:
        """phi: (..., G, d) → (..., G, d).

        Math (mirrors QSKAFastLayer; only difference is M_V, M_W are free):
          1. M_V = V_linear.weight, M_W = W_linear.weight  (no orthogonality)
          2. V_phi = phi @ M_V.T
          3. unit_g = phi_g / ||phi_g||
          4. A[g, g'] = (unit_g^T M_W unit_g')^2
          5. alpha = softmax over g'
          6. y_g = Σ alpha[g, g'] V_phi[g']
        """
        d = self.d
        G = phi.shape[-2]
        assert phi.shape[-1] == d

        M_V = self.V_linear.weight  # (d, d) — free, no orthogonality
        M_W = self.W_linear.weight  # (d, d) — free, no orthogonality

        V_phi = phi @ M_V.T  # (..., G, d)

        norms = torch.linalg.vector_norm(phi, dim=-1).clamp(min=1e-12)
        phi_unit = phi / norms.unsqueeze(-1)

        inner = (phi_unit @ M_W) @ phi_unit.transpose(-2, -1)  # (..., G, G)
        A_unit = inner ** 2

        alpha = F.softmax(A_unit, dim=-1)
        out = alpha @ V_phi
        return out


# ============================================================================
# 3. Per-band-group MLP block (preserves band identity through layers)
# ============================================================================


class PerBandGroupMLP(nn.Module):
    """G separate small MLPs operating on each band-group independently.

    Standard transformer FFN would mix all features; we instead apply a separate
    MLP per band-group to preserve band identity through the L=4 transformer layers.

    Input/output: (..., G, d)
    """

    def __init__(self, G: int, d: int, hidden_factor: int = 2):
        super().__init__()
        self.G = G
        self.d = d
        self.mlps = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(d),
                nn.Linear(d, d * hidden_factor),
                nn.GELU(),
                nn.Linear(d * hidden_factor, d),
            )
            for _ in range(G)
        ])

    def forward(self, phi: torch.Tensor) -> torch.Tensor:
        # phi: (..., G, d)
        out = torch.zeros_like(phi)
        for g in range(self.G):
            out[..., g, :] = self.mlps[g](phi[..., g, :])
        return out


# ============================================================================
# 4. QSKA full model
# ============================================================================


class QSKA(nn.Module):
    """Full SpecQViT-QSKA model.

    Architecture (§3.1, advisor 2026-04-27 corrected):
      1. Band-preserving tokenizer (per-band depthwise conv)
      2. Band-group partition by Sentinel-2 physics
      3. Per-band-group projection W_proj^(g) : ℝ^|g| → ℝ^d
      4. L=4 QSKA transformer layers (V_ℓ + W_ℓ Q.O.L., per-band-group MLP, residual)
      5. Mean-pool over spatial tokens
      6. Classification head

    Args:
        num_bands: input band count (13 for m-EuroSAT, 10 for m-So2Sat S2-only, etc.)
        band_groups: list of band-index lists (default: SENTINEL2_BAND_GROUPS_13)
        d: per-band-group projection dimension (= qubit count, default 4)
        L: number of transformer layers (default 4)
        num_classes: output classes
        patch_size: spatial patch size (default 8 for 64×64 input)
        image_size: input H = W (default 64)
        circuit_family: 'pyramid', 'x', or 'butterfly' (default 'butterfly')
        fast_simulation: if True (default), use QSKAFastLayer (classical-equivalent
            via torch matrix multiplication). If False, use QSKAQuantumLayer
            (PennyLane circuits — slow, only for verifying equivalence or
            running on actual hardware via §6 Exp 7).
    """

    def __init__(
        self,
        num_bands: int = 13,
        band_groups: Optional[List[List[int]]] = None,
        d: int = 4,
        L: int = 4,
        num_classes: int = 10,
        patch_size: int = 8,
        image_size: int = 64,
        circuit_family: str = "butterfly",
        fast_simulation: bool = True,
    ):
        super().__init__()
        self.fast_simulation = fast_simulation
        self.num_bands = num_bands
        self.band_groups = band_groups if band_groups is not None else SENTINEL2_BAND_GROUPS_13
        self.G = len(self.band_groups)
        self.d = d
        self.L = L
        self.num_classes = num_classes
        self.patch_size = patch_size
        self.image_size = image_size
        self.circuit_family = circuit_family

        # Verify band-group indices are valid for num_bands
        for grp in self.band_groups:
            for idx in grp:
                assert 0 <= idx < num_bands, f"band-group index {idx} out of range for {num_bands} bands"

        self.num_spatial_tokens = (image_size // patch_size) ** 2

        # 1. Band-preserving tokenizer
        self.tokenizer = BandPreservingTokenizer(num_bands=num_bands, patch_size=patch_size)

        # 2. Per-band-group projections (each maps |grp|-d → d)
        self.band_projections = nn.ModuleList([
            nn.Linear(len(grp), d) for grp in self.band_groups
        ])

        # 3. L QSKA layers (fast classical-equivalent by default; PennyLane circuits if fast_simulation=False)
        layer_cls = QSKAFastLayer if fast_simulation else QSKAQuantumLayer
        self.qska_layers = nn.ModuleList([
            layer_cls(d=d, circuit_family=circuit_family) for _ in range(L)
        ])

        # 4. Per-band-group MLPs (one set per layer, G separate MLPs each)
        self.layer_mlps = nn.ModuleList([
            PerBandGroupMLP(G=self.G, d=d) for _ in range(L)
        ])

        # 5. Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.G * d),
            nn.Linear(self.G * d, 32),
            nn.GELU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, num_bands, H, W) → logits (B, num_classes)"""
        B = x.shape[0]
        # 1. Band-preserving tokenize → (B, num_spatial_tokens, num_bands)
        tokens = self.tokenizer(x)
        # 2. Band-group partition + projection → (B, num_spatial_tokens, G, d)
        phi_groups = []
        for g_idx, grp in enumerate(self.band_groups):
            x_g = tokens[..., grp]  # (B, num_spatial_tokens, |g|)
            phi_groups.append(self.band_projections[g_idx](x_g))  # (B, ..., d)
        phi = torch.stack(phi_groups, dim=-2)  # (B, num_spatial_tokens, G, d)

        # 3. L QSKA layers
        for layer_idx in range(self.L):
            # Quantum attention (per spatial token)
            phi_attn = self.qska_layers[layer_idx](phi)  # (B, T, G, d)
            # Per-band-group MLP + residual
            phi = phi + self.layer_mlps[layer_idx](phi_attn)

        # 4. Reshape and mean-pool
        phi_flat = phi.reshape(B, self.num_spatial_tokens, self.G * self.d)
        pooled = phi_flat.mean(dim=1)  # (B, G * d)

        # 5. Classification head
        logits = self.classifier(pooled)
        return logits


# ============================================================================
# 5. QSKAHybridLayer — dual-axis attention (spectral quantum + spatial classical)
# ============================================================================


class QSKAHybridLayer(nn.Module):
    """Dual-axis attention block: quantum spectral + classical spatial.

    Per the 2026-04-28 architectural pivot (Option C — hybrid). Pure spectral-only
    QSKA (QSKAFastLayer) cannot do spatial reasoning, so loses ~7-18% ACC vs
    classical ViT at every data scale. Cherrat 2024's OrthoTransformer matches ViT
    because it keeps spatial-patch attention (just swaps weights to orthogonal).

    Hybrid design:
      - Quantum spectral attention (QSKAFastLayer, the C1 token-reframe novelty,
        kept) over G band-groups within each spatial token.
      - Classical multi-head spatial attention over T spatial tokens. This adds
        ViT-comparable spatial modelling capacity.

    Per spatial token, do quantum spectral attention over G=4 groups → reshape
    to (T, G*d=16) features → classical multi-head attention over T spatial
    tokens → reshape back. Both attention paths have independent residuals.

    Input/output: (B, T, G, d)
    """

    def __init__(self, d: int = 4, G: int = 4, num_heads: int = 2,
                 circuit_family: str = "butterfly", spatial_dropout: float = 0.0,
                 enable_spectral_attn: bool = True,
                 spectral_attn_type: str = "quantum"):
        super().__init__()
        self.d = d
        self.G = G
        self.embed_dim = G * d  # spatial-attn embedding dim
        self.enable_spectral_attn = enable_spectral_attn
        self.spectral_attn_type = spectral_attn_type
        # Spectral path. Three variants:
        #   "quantum"  — butterfly Q.O.L. (the C1 main; structured orthogonal,
        #                quantum-hardware-implementable on ibm_torino in P5).
        #   "linear"   — unconstrained 4x4 Linear V/W (the 2026-04-30 ablation
        #                control: tests whether the structured-orthogonal
        #                inductive bias matters vs a free learnable map).
        #   None       — disabled (the qska_hybrid_no_spectral control: tests
        #                whether the spectral path itself contributes).
        if enable_spectral_attn:
            if spectral_attn_type == "quantum":
                self.spectral_attn = QSKAFastLayer(d=d, circuit_family=circuit_family)
            elif spectral_attn_type == "linear":
                self.spectral_attn = QSKALinearSpectralLayer(d=d)
            else:
                raise ValueError(
                    f"Unknown spectral_attn_type: {spectral_attn_type}; "
                    f"expected 'quantum' or 'linear'"
                )
        else:
            self.spectral_attn = None
        # Spatial path (classical multi-head)
        self.spatial_norm = nn.LayerNorm(self.embed_dim)
        self.spatial_attn = nn.MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=spatial_dropout,
        )

    def forward(self, phi: torch.Tensor) -> torch.Tensor:
        # phi: (B, T, G, d)
        B, T, G, d = phi.shape
        assert G == self.G and d == self.d, f"shape mismatch: got {phi.shape}"

        # 1. Spectral attention (quantum) per spatial token, with residual
        if self.enable_spectral_attn:
            phi_spec = self.spectral_attn(phi)  # (B, T, G, d)
            phi = phi + phi_spec

        # 2. Spatial attention (classical) over T tokens, on flattened (G*d) embedding
        flat = phi.reshape(B, T, self.embed_dim)  # (B, T, G*d)
        flat_norm = self.spatial_norm(flat)
        spatial_out, _ = self.spatial_attn(flat_norm, flat_norm, flat_norm,
                                            need_weights=False)
        flat = flat + spatial_out

        # 3. Reshape back
        return flat.reshape(B, T, G, d)


# ============================================================================
# 6. QSKAHybrid — main hybrid model (replaces pure QSKA as the headline architecture)
# ============================================================================


class QSKAHybrid(nn.Module):
    """SpecQViT-Hybrid: dual-axis attention (quantum spectral + classical spatial).

    Architecture:
      1. Band-preserving tokenizer (per-band depthwise conv) — preserves band identity
      2. Band-group partition + per-band-group projection (|grp|→d=4)
      3. Positional embedding on spatial tokens (added once after band projection)
      4. L QSKAHybridLayer × {quantum-spectral attn + classical-spatial attn} +
         per-band-group MLP residual
      5. Mean-pool over spatial tokens → classifier

    Param budget vs original spectral-only QSKA:
      + ~1k positional embedding (T=64 × G*d=16)
      + ~4.5k spatial multi-head attention (4 layers × ~1100 each)
      Total ~8.5k vs original ~3.2k vs ViT ~6.7k. Hybrid is ~25% larger than ViT.

    Note: the original `QSKA` class (spectral-only) remains for ablation purposes.
    The 2026-04-28 pivot makes Hybrid the main C1 architecture; spectral-only is
    reported as the "QSKA−spatial-attention" ablation.
    """

    def __init__(
        self,
        num_bands: int = 13,
        band_groups: Optional[List[List[int]]] = None,
        d: int = 4,
        L: int = 4,
        num_classes: int = 10,
        patch_size: int = 8,
        image_size: int = 64,
        circuit_family: str = "butterfly",
        num_heads: int = 2,
        enable_spectral_attn: bool = True,
        spectral_attn_type: str = "quantum",
    ):
        super().__init__()
        self.num_bands = num_bands
        self.band_groups = band_groups if band_groups is not None else SENTINEL2_BAND_GROUPS_13
        self.G = len(self.band_groups)
        self.d = d
        self.L = L
        self.num_classes = num_classes
        self.patch_size = patch_size
        self.image_size = image_size
        self.circuit_family = circuit_family
        self.embed_dim = self.G * d
        self.enable_spectral_attn = enable_spectral_attn

        for grp in self.band_groups:
            for idx in grp:
                assert 0 <= idx < num_bands, f"band-group index {idx} out of range for {num_bands} bands"

        self.num_spatial_tokens = (image_size // patch_size) ** 2

        self.tokenizer = BandPreservingTokenizer(num_bands=num_bands, patch_size=patch_size)

        self.band_projections = nn.ModuleList([
            nn.Linear(len(grp), d) for grp in self.band_groups
        ])

        # Positional embedding on spatial tokens (added once after band projection)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_spatial_tokens, self.embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # L hybrid layers (spectral attn + spatial attn)
        self.hybrid_layers = nn.ModuleList([
            QSKAHybridLayer(d=d, G=self.G, num_heads=num_heads,
                            circuit_family=circuit_family,
                            enable_spectral_attn=enable_spectral_attn,
                            spectral_attn_type=spectral_attn_type)
            for _ in range(L)
        ])

        self.layer_mlps = nn.ModuleList([
            PerBandGroupMLP(G=self.G, d=d) for _ in range(L)
        ])

        self.classifier = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, 32),
            nn.GELU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        # 1. Tokenize: (B, T, num_bands)
        tokens = self.tokenizer(x)
        # 2. Band-group project: (B, T, G, d)
        phi_groups = []
        for g_idx, grp in enumerate(self.band_groups):
            x_g = tokens[..., grp]
            phi_groups.append(self.band_projections[g_idx](x_g))
        phi = torch.stack(phi_groups, dim=-2)  # (B, T, G, d)

        # 3. Add pos embedding once (shape (1, T, G*d) broadcast)
        flat = phi.reshape(B, self.num_spatial_tokens, self.embed_dim) + self.pos_embed
        phi = flat.reshape(B, self.num_spatial_tokens, self.G, self.d)

        # 4. L hybrid layers
        for layer_idx in range(self.L):
            phi_attn = self.hybrid_layers[layer_idx](phi)
            phi = phi + self.layer_mlps[layer_idx](phi_attn)

        # 5. Mean-pool spatial tokens + classify
        phi_flat = phi.reshape(B, self.num_spatial_tokens, self.embed_dim)
        pooled = phi_flat.mean(dim=1)
        return self.classifier(pooled)


__all__ = [
    "SENTINEL2_BAND_GROUPS_13",
    "BandPreservingTokenizer",
    "QSKAQuantumLayer",
    "QSKAFastLayer",
    "QSKALinearSpectralLayer",
    "PerBandGroupMLP",
    "QSKA",
    "QSKAHybridLayer",
    "QSKAHybrid",
]
