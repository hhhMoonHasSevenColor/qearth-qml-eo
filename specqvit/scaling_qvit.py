"""
specqvit.scaling_qvit
=====================

ScalingQViT (Givens-rotation quantum attention on spatial patches) adapted for
m-EuroSAT 13-band comparison with QSKA-Hybrid.

Faithfully ports the QViT architecture from ScalingQViT-medical-data.zip:
  - Patch embedding: standard Conv2d (NOT band-preserving — preserves their design)
  - Q/K projections: Givens rotation network parameterizing orthogonal matrices
  - No V projection (V = x)
  - No 1/√d scaling on attention scores
  - CLS token + position embedding
  - Pre-LN transformer blocks

Adapted for 13-band 64×64 EuroSAT: num_channels=13, patch_size=8, image_size=64.

The key architectural difference from QSKA-Hybrid:
  - ScalingQViT: quantum-inspired orthogonal attention on SPATIAL patches
  - QSKA-Hybrid: quantum orthogonal attention on SPECTRAL band-groups + classical spatial

Reference:
    ScalingQViT-medical-data codebase (no published paper found).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# Givens rotation pair generator (same as ScalingQViT QViT.py lines 76-87)
# ============================================================================


def _pair_layers(E: int):
    """Generate alternating even-start and odd-start Givens rotation pairs.
    
    Layered Givens network topology (matching ScalingQViT exactly):
    - Layer A: (0,1), (2,3), ...
    - Layer B: (1,2), (3,4), ...
    """
    while True:
        yield [(i, i + 1) for i in range(0, E - 1, 2)]
        pairs_B = [(i, i + 1) for i in range(1, E - 1, 2)]
        if pairs_B:
            yield pairs_B


def _apply_givens_pair(
    x: torch.Tensor, theta: torch.Tensor, i: int, j: int
) -> torch.Tensor:
    """Apply a Givens rotation on (i, j) dimensions of tensor x.
    
    x: (..., E)
    theta: scalar angle
    """
    c = torch.cos(theta)
    s = torch.sin(theta)
    xi = x[..., i]
    xj = x[..., j]
    new_i = c * xi - s * xj
    new_j = s * xi + c * xj
    x = x.clone()
    x[..., i] = new_i
    x[..., j] = new_j
    return x


def _apply_orth(
    x: torch.Tensor, params: torch.Tensor, embed_dim: int, depth: Optional[int] = None
) -> torch.Tensor:
    """Apply orthogonal transformation via Givens rotation network.
    
    y = O · x, where O is parameterized by Givens angles.
    """
    E = embed_dim
    if E < 2:
        return x
    p_len = params.numel()
    if p_len == 0:
        return x
    if depth is None:
        depth = E

    layers = _pair_layers(E)
    param_idx = 0
    y = x
    for _ in range(depth):
        pairs = next(layers)
        for (i, j) in pairs:
            theta = params[param_idx]
            param_idx = (param_idx + 1) % p_len
            y = _apply_givens_pair(y, theta, i, j)
    return y


# ============================================================================
# ScalingQViT Self-Attention (Givens rotation Q/K, no V, no scaling)
# ============================================================================


class ScalingQViTAttention(nn.Module):
    """Quantum self-attention with Givens-rotation orthogonal Q/K projections.
    
    Faithfully reproduces ScalingQViT's QuantumSelfAttention:
    - Q = O_q · x (orthogonal transform via Givens network)
    - K = O_k · x (same structure, different parameters)
    - V = x (no V projection)
    - scores = Q · K^T (NO 1/√d scaling — their design choice)
    - output = softmax(scores) · x
    """
    
    def __init__(self, embed_dim: int, dropout: float = 0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.attn_drop = nn.Dropout(dropout)
        self.out_drop = nn.Dropout(dropout)
        
        # E(E-1)/2 angles for full parameterization of SO(E)
        n_params = (embed_dim * (embed_dim - 1)) // 2
        self.params_q = nn.Parameter(torch.randn(n_params) * 0.02)
        self.params_k = nn.Parameter(torch.randn(n_params) * 0.02)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N, E) -> (B, N, E)"""
        Q = _apply_orth(x, self.params_q, self.embed_dim)  # (B, N, E)
        K = _apply_orth(x, self.params_k, self.embed_dim)  # (B, N, E)
        
        # Attention scores: NO 1/√d scaling (ScalingQViT design)
        scores = Q @ K.transpose(1, 2)  # (B, N, N)
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attn_drop(attn_weights)
        
        # V = x (no V projection)
        attn = attn_weights @ x  # (B, N, E)
        attn = self.out_drop(attn)
        return attn


# ============================================================================
# Transformer Block (Pre-LN, matches ScalingQViT)
# ============================================================================


class ScalingQViTBlock(nn.Module):
    """Pre-LN transformer block with Givens-rotation quantum attention."""
    
    def __init__(
        self, embed_dim: int, hidden_dim: int, dropout: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = ScalingQViTAttention(embed_dim=embed_dim, dropout=dropout)
        self.drop_path_attn = nn.Dropout(dropout)
        
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Self-Attention (Pre-LN)
        normed_x = self.norm1(x)
        attn_out = self.attn(normed_x)
        x = x + self.drop_path_attn(attn_out)
        
        # MLP (Pre-LN)
        normed_x = self.norm2(x)
        x = x + self.mlp(normed_x)
        
        return x


# ============================================================================
# Full ScalingQViT model, adapted for m-EuroSAT 13-band
# ============================================================================


class ScalingQViTForEO(nn.Module):
    """ScalingQViT adapted for multispectral Earth Observation.
    
    Faithful port of ScalingQViT-medical-data QViTModel, adapted for 13-band
    64×64 input. Uses the SAME quantum-inspired attention mechanism (Givens
    rotation orthogonal Q/K, no V, no scaling) but with appropriate hyperparams.
    
    Key design choices preserved from ScalingQViT:
    - Standard Conv2d patch embedding (NOT band-preserving)
    - CLS token for classification
    - Pre-LN transformer blocks
    - Givens rotation Q/K (no V projection)
    - No 1/√d attention scaling
    
    Adapted for EO:
    - num_channels=13, patch_size=8, image_size=64
    - num_classes=10 (EuroSAT)
    - embed_dim and num_layers tuned for parameter matching
    
    Args:
        embed_dim: Embedding dimension (= "qubit count" in ScalingQViT terms).
            Default 10 to match QSKA-Hybrid ~8,699 params.
        num_layers: Number of transformer layers. Default 4.
        num_channels: Input channels. Default 13 for m-EuroSAT.
        num_classes: Output classes. Default 10 for EuroSAT.
        patch_size: Spatial patch size. Default 8 for 64×64 input.
        image_size: Input H=W. Default 64 for EuroSAT.
        dropout: Dropout rate. Default 0.0 (matching QSKA-Hybrid training).
    """
    
    def __init__(
        self,
        embed_dim: int = 10,
        num_layers: int = 4,
        num_channels: int = 13,
        num_classes: int = 10,
        patch_size: int = 8,
        image_size: int = 64,
        dropout: float = 0.0,
        # Absorb unused kwargs for MODEL_FACTORIES compatibility
        num_bands: int = 13,
        **kwargs,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        # Use num_bands if num_channels wasn't explicitly overridden
        actual_channels = num_bands if num_channels == 13 else num_channels
        
        # Patch embedding: standard Conv2d (ScalingQViT design — mixes bands)
        self.patch_embeddings = nn.Conv2d(
            actual_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size,
        )
        
        num_patches = (image_size // patch_size) ** 2
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pos_embedding = nn.Parameter(
            torch.randn(1, 1 + num_patches, embed_dim) * 0.02
        )
        self.drop = nn.Dropout(dropout)
        
        hidden_dim = 4 * embed_dim
        self.layers = nn.ModuleList([
            ScalingQViTBlock(embed_dim, hidden_dim, dropout=dropout)
            for _ in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, H, W) -> logits (B, num_classes)"""
        B = x.size(0)
        
        # 1) Patchify
        x = self.patch_embeddings(x)  # (B, E, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)  # (B, N, E)
        
        # 2) Add CLS token + positional embedding
        cls = self.cls_token.expand(B, 1, -1)
        x = torch.cat([cls, x], dim=1)  # (B, 1+N, E)
        x = x + self.pos_embedding[:, :x.size(1), :]
        x = self.drop(x)
        
        # 3) Transformer blocks
        for block in self.layers:
            x = block(x)
        
        # 4) CLS head
        cls_out = self.norm(x[:, 0, :])  # (B, E)
        logits = self.head(cls_out)  # (B, num_classes)
        return logits


__all__ = [
    "ScalingQViTForEO",
    "ScalingQViTAttention",
    "ScalingQViTBlock",
]
