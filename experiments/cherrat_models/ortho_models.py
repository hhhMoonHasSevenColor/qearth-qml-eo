"""Cherrat 2024 §3.1 / §3.2 reproductions: OrthoFNN, OrthoPatchWise, OrthoTransformer.

Architecture per Cherrat 2024 §4.1 (MedMNIST setup):
  - Image: 28×28 (or 28×28×3 for RGB MedMNIST)
  - 16 patches of 7×7 (n=16)
  - Per-patch FC: 49 → 16 features (d=16)  [49×3=147→16 if RGB]
  - 4 attention layers (each model varies what "attention" means)
  - Final classical Linear: 16 → num_classes

Difference between models is the middle 4 attention layers:
  - OrthoFNN          : NO patches, single Q.O.L. on whole-image features
  - OrthoPatchWise    : per-patch independent Q.O.L. (trivial attention)
  - OrthoTransformer  : full attention with V/W Q.O.L. + classical softmax

All use the Pyramid Q.O.L. family (most expressive) for simulation, matching
Cherrat 2024 Table 4 "Classical (JAX)" column.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from specqvit.rbs import num_qol_params, qol_matrix_torch


# ============================================================================
# Common: patch extraction + per-patch FC
# ============================================================================


class PatchEmbed(nn.Module):
    """Extract n=16 patches of 7×7 from 28×28 input, project each to d=16 features.

    For RGB input (3 channels): per-patch is 7×7×3 = 147 → 16
    For grayscale (1 channel):  per-patch is 7×7   = 49  → 16
    """

    def __init__(self, image_size: int = 28, patch_size: int = 7, in_channels: int = 3, d: int = 16):
        super().__init__()
        assert image_size % patch_size == 0, f"image_size {image_size} not divisible by patch_size {patch_size}"
        self.n = (image_size // patch_size) ** 2  # number of patches
        self.d = d
        self.patch_size = patch_size
        self.in_channels = in_channels
        # Per-patch FC layer (shared across patches, applied independently)
        # Input: flattened patch (patch_size² × in_channels)
        # Output: d-dim features
        self.fc = nn.Linear(patch_size * patch_size * in_channels, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, H, W) → (B, n, d) patches features."""
        B, C, H, W = x.shape
        # Use unfold to extract patches: (B, C * ps * ps, n)
        x = F.unfold(x, kernel_size=self.patch_size, stride=self.patch_size)
        # (B, C * ps² , n) → (B, n, C * ps²)
        x = x.transpose(1, 2)
        # Per-patch FC
        return self.fc(x)


# ============================================================================
# Cherrat OrthoFNN — baseline, no transformer
# ============================================================================


class CherratOrthoFNN(nn.Module):
    """Cherrat 2024 baseline: classical FNN + single Q.O.L. (no patches, no attention).

    Per their §4.1: "For the OrthoNN networks, used as our quantum baseline, one
    patch of size 16 was extracted from the complete input image using a fully
    connected neural network layer of size 784×16."
    """

    def __init__(
        self,
        image_size: int = 28,
        in_channels: int = 3,
        d: int = 16,
        num_classes: int = 5,
        circuit_family: str = "pyramid",
    ):
        super().__init__()
        self.d = d
        self.circuit_family = circuit_family
        # Whole-image FC: image → d-dim
        self.fc = nn.Linear(image_size * image_size * in_channels, d)
        # Q.O.L. parameters
        n_params = num_qol_params(circuit_family, d)
        self.qol_params = nn.Parameter(torch.randn(n_params) * 0.01)
        # Classifier
        self.classifier = nn.Linear(d, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        feat = self.fc(x.reshape(B, -1))  # (B, d)
        # Apply Q.O.L. (orthogonal d×d matrix multiplication)
        M = qol_matrix_torch(self.circuit_family, self.qol_params, self.d).to(feat.dtype)
        feat = feat @ M.T
        return self.classifier(feat)


# ============================================================================
# Cherrat OrthoPatchWise — trivial attention (each patch attends to itself only)
# ============================================================================


class CherratOrthoPatchWise(nn.Module):
    """Cherrat 2024 §3.1: each patch independently passes through a Q.O.L.,
    no cross-patch interaction. Equivalent to "trivial attention" where each
    patch only attends to itself.

    Architecture (per Cherrat §A standard ViT pre-processing):
        Patch extraction → 16 patches × d=16 features
        + class embedding token (learned)
        + positional embedding
        L layers, each: per-token Q.O.L. (V applied independently to all tokens)
        Final: read off class-embedding token → linear classifier
    """

    def __init__(
        self,
        image_size: int = 28,
        patch_size: int = 7,
        in_channels: int = 3,
        d: int = 16,
        L: int = 4,
        num_classes: int = 5,
        circuit_family: str = "pyramid",
    ):
        super().__init__()
        self.d = d
        self.L = L
        self.circuit_family = circuit_family
        self.patch_embed = PatchEmbed(image_size, patch_size, in_channels, d)
        n_patches = self.patch_embed.n

        # Note: class token is INCOMPATIBLE with PatchWise (no attention to aggregate
        # info into it; verified empirically in v2 reproduction — broke training).
        # Keep only positional embedding (mild regularizer).
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches, d))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # One Q.O.L. parameter set per layer
        n_params = num_qol_params(circuit_family, d)
        self.layer_params = nn.ParameterList([
            nn.Parameter(torch.randn(n_params) * 0.01) for _ in range(L)
        ])
        self.classifier = nn.Linear(d, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.patch_embed(x)  # (B, n, d)
        feat = feat + self.pos_embed
        for ell in range(self.L):
            M = qol_matrix_torch(self.circuit_family, self.layer_params[ell], self.d).to(feat.dtype)
            feat = feat @ M.T  # per-patch Q.O.L. (broadcast over n)
        # Mean pool over patches (class-token incompatible with no-attention architecture)
        pooled = feat.mean(dim=1)
        return self.classifier(pooled)


# ============================================================================
# Cherrat OrthoTransformer — full quantum attention (V + W)
# ============================================================================


class CherratOrthoTransformer(nn.Module):
    """Cherrat 2024 §3.2: full quantum attention with V and W Q.O.L. layers.

    Per layer ℓ:
      A_{i,j} = |x_i^T W_ℓ x_j|^2   (attention coefficient via Cherrat Fig 11)
      V_ℓ x_j                       (value transform via Cherrat Fig 10)
      α_{i,j} = softmax_j(A_{i,j})
      y_i = Σ_j α_{i,j} (V_ℓ x_j)

    Followed by standard Transformer-block residual + LayerNorm + MLP.

    This is the architecture QSKA extends to band-group sequences (§3.2);
    reproducing Cherrat's RetinaMNIST result on this model is the strongest
    direct validation of our QSKA implementation.
    """

    def __init__(
        self,
        image_size: int = 28,
        patch_size: int = 7,
        in_channels: int = 3,
        d: int = 16,
        L: int = 4,
        num_classes: int = 5,
        circuit_family: str = "pyramid",
        mlp_ratio: float = 2.0,
        use_class_token: bool = True,
    ):
        super().__init__()
        self.d = d
        self.L = L
        self.circuit_family = circuit_family
        self.use_class_token = use_class_token
        self.patch_embed = PatchEmbed(image_size, patch_size, in_channels, d)
        n_patches = self.patch_embed.n
        n_tokens = n_patches + (1 if use_class_token else 0)

        # Class + positional embedding (per Cherrat §A)
        if use_class_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d))
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.pos_embed = nn.Parameter(torch.zeros(1, n_tokens, d))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        n_params = num_qol_params(circuit_family, d)
        # Per-layer V and W
        self.V_params = nn.ParameterList([
            nn.Parameter(torch.randn(n_params) * 0.01) for _ in range(L)
        ])
        self.W_params = nn.ParameterList([
            nn.Parameter(torch.randn(n_params) * 0.01) for _ in range(L)
        ])

        # Per-layer LayerNorm + MLP (standard Transformer block, applied to each patch)
        self.layer_norms_attn = nn.ModuleList([nn.LayerNorm(d) for _ in range(L)])
        self.layer_norms_mlp = nn.ModuleList([nn.LayerNorm(d) for _ in range(L)])
        self.mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d, int(d * mlp_ratio)),
                nn.GELU(),
                nn.Linear(int(d * mlp_ratio), d),
            )
            for _ in range(L)
        ])

        self.classifier = nn.Linear(d, num_classes)

    def _attention(self, x: torch.Tensor, V_params: torch.Tensor, W_params: torch.Tensor) -> torch.Tensor:
        """x: (B, n, d) → (B, n, d) attention output for one layer."""
        d = self.d
        M_V = qol_matrix_torch(self.circuit_family, V_params, d).to(x.dtype)
        M_W = qol_matrix_torch(self.circuit_family, W_params, d).to(x.dtype)

        # Normalise (vector_loader requires unit norm; use softmax of squared inner products)
        norms = torch.linalg.vector_norm(x, dim=-1).clamp(min=1e-12)  # (B, n)
        x_unit = x / norms.unsqueeze(-1)                              # (B, n, d)

        # A[..., i, j] = (x_unit_i · M_W · x_unit_j)^2
        inner = (x_unit @ M_W) @ x_unit.transpose(-2, -1)             # (B, n, n)
        A = inner ** 2

        # Softmax over j
        alpha = F.softmax(A, dim=-1)                                  # (B, n, n)

        # V x_j: each patch transformed
        V_x = x @ M_V.T                                                # (B, n, d)

        # Aggregate: y_i = Σ_j α_{i,j} (V x_j)
        y = alpha @ V_x                                                # (B, n, d)
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.patch_embed(x)  # (B, n, d)
        B = feat.shape[0]
        if self.use_class_token:
            cls = self.cls_token.expand(B, -1, -1)
            feat = torch.cat([cls, feat], dim=1)
        feat = feat + self.pos_embed
        for ell in range(self.L):
            # Pre-norm attention
            attn_out = self._attention(self.layer_norms_attn[ell](feat),
                                        self.V_params[ell], self.W_params[ell])
            feat = feat + attn_out
            # Pre-norm MLP
            mlp_out = self.mlps[ell](self.layer_norms_mlp[ell](feat))
            feat = feat + mlp_out
        # Read off class embedding (per Cherrat §A)
        if self.use_class_token:
            head_input = feat[:, 0]
        else:
            head_input = feat.mean(dim=1)
        return self.classifier(head_input)


__all__ = [
    "PatchEmbed",
    "CherratOrthoFNN",
    "CherratOrthoPatchWise",
    "CherratOrthoTransformer",
]
