"""
specqvit.baselines
==================

Baseline models for the SpecQViT main 4×6 head-to-head matrix (§5 Exp 1):

    #1 ResNet-18 (scratch)         — ResNetBaseline(version='resnet18')
    #2 ViT-Tiny*                   — ViTSmall (matched-param custom variant)
    #3 ResNet-50 (scratch)         — ResNetBaseline(version='resnet50')
    #4 QNN4EO (Sebastianelli 2022) — QNN4EO (stub; full reproduction in P1 week 2)
    #5 Papa-HQViT (Papa 2024)      — PapaHQViT (1-qubit at FC head)
    #9 Dequantization-proxy        — DequantizationProxy (classical RFF kernel)
   #10 QSKA−entanglement (ablation) — SpecQViTNoEntanglement (Q.O.L. → identity)

All baselines:
  - Use the same band-preserving tokenizer as QSKA where possible (so the
    differentiator is *what attention is over*, not the tokenizer)
  - Produce (B, num_classes) logits on input (B, num_bands, H, W)
  - Are nn.Module subclasses with standard forward + parameter access

Per advisor 2026-04-27 framing rule: peer claims (C1) compete against #1–#5;
#9–#10 are ablations feeding mechanism analysis (§8); Papa-HQViT (#5) is in the
peer claim set (closest precedent, most direct token-reframe novelty evidence).
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
import torch.nn.functional as F

from specqvit.qska import QSKA, BandPreservingTokenizer


# ============================================================================
# 1. ViT-Tiny* — matched-parameter classical ViT
# ============================================================================


class ViTSmall(nn.Module):
    """Small classical Vision Transformer for matched-parameter comparison with QSKA.

    Uses the same band-preserving tokenizer as QSKA (§3.1.1), so the only
    architectural difference is the attention substrate: classical multi-head
    self-attention over spatial-patch tokens vs QSKA's quantum kernel attention
    over band-group tokens. This isolates the C1 token-reframe hypothesis cleanly.

    Args:
        num_bands: input band count
        num_classes: output classes
        patch_size: spatial patch size
        image_size: input H = W
        embed_dim: per-token embedding dimension after band-projection
        num_heads: multi-head attention heads (must divide embed_dim)
        num_layers: transformer encoder layers
        mlp_ratio: hidden / embed ratio in FFN
        return_features: if True, forward() returns features instead of logits
            (used by PapaHQViT)
    """

    def __init__(
        self,
        num_bands: int = 13,
        num_classes: int = 10,
        patch_size: int = 8,
        image_size: int = 64,
        embed_dim: int = 16,
        num_heads: int = 2,
        num_layers: int = 2,
        mlp_ratio: float = 2.0,
        return_features: bool = False,
    ):
        super().__init__()
        self.num_bands = num_bands
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.return_features = return_features

        self.tokenizer = BandPreservingTokenizer(num_bands=num_bands, patch_size=patch_size)
        self.proj = nn.Linear(num_bands, embed_dim)

        self.num_tokens = (image_size // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_tokens, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)

        if not return_features:
            self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.tokenizer(x)               # (B, num_tokens, num_bands)
        embed = self.proj(tokens)                # (B, num_tokens, embed_dim)
        embed = embed + self.pos_embed
        embed = self.transformer(embed)          # (B, num_tokens, embed_dim)
        embed = self.norm(embed)
        pooled = embed.mean(dim=1)               # (B, embed_dim)

        if self.return_features:
            return pooled
        return self.classifier(pooled)


# ============================================================================
# 2. ResNet baselines (wrappers around torchvision)
# ============================================================================


class ResNetBaseline(nn.Module):
    """ResNet-18 / ResNet-50 with first-conv adapted to multispectral input.

    No upsampling: per §5.5.1, ResNet-50 stem is retrained for the dataset's
    native chip size rather than upsampled.
    """

    def __init__(self, version: str = "resnet18", num_bands: int = 13, num_classes: int = 10):
        super().__init__()
        try:
            import torchvision.models as tvm
        except ImportError as e:
            raise ImportError(
                "ResNetBaseline requires torchvision. Install via `pip install torchvision`."
            ) from e

        if version == "resnet18":
            self.backbone = tvm.resnet18(weights=None)
        elif version == "resnet50":
            self.backbone = tvm.resnet50(weights=None)
        else:
            raise ValueError(f"Unknown ResNet version: {version}")

        # Replace first conv to accept arbitrary num_bands
        first_conv = self.backbone.conv1
        self.backbone.conv1 = nn.Conv2d(
            in_channels=num_bands,
            out_channels=first_conv.out_channels,
            kernel_size=first_conv.kernel_size,
            stride=first_conv.stride,
            padding=first_conv.padding,
            bias=first_conv.bias is not None,
        )

        # Replace final FC for num_classes
        feat_dim = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(feat_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


# ============================================================================
# 3. Papa-HQViT (Papa et al. 2024 reproduction)
# ============================================================================


class PapaHQViT(nn.Module):
    """Papa, Sebastianelli, Meoni, Amerini 2024 hybrid quantum classifier-head reproduction.

    **Naming caveat (verified 2026-04-29 against arXiv 2410.08677 HTML):** the original
    paper is titled *"On the impact of key design aspects in simulated Hybrid Quantum
    Neural Networks for Earth Observation"* and does NOT call itself "HQViT". We picked
    that name early in our project; it is a misnomer kept for backward-compatibility with
    saved JSON results and tests. **The actual paper that calls itself "HQViT" is Zhang
    et al. 2025 (arXiv 2504.02730)** — a different work using amplitude encoding for real
    quantum attention on MNIST, not EO. Do NOT confuse the two.

    Faithful Papa 2024 architecture (per their Fig 1 + Table II):
      - Classical ViT: 8×8 patches, MSA with 2 heads, 1 fully connected layer → 1 neuron
        (binary classifier)
      - 1-qubit quantum circuit appended AFTER that 1-neuron output: |0⟩ → H → R_y(θ) →
        measurement; θ is the FC's scalar output (angle encoding from the binary logit)
      - Trained on RGB-only EuroSAT (3 of 13 Sentinel-2 bands kept), binary classification
      - Reported: classical ViT 88.37% vs Papa-hybrid 88.78% (+0.4 ACC, increased variance)

    Our adaptation (multi-class + adaptable to 13-band):
      - ViTSmall backbone → features (B, embed_dim=16) [we feed full 13-band; their RGB
        is one config of our flexible num_bands argument]
      - Learned Linear(embed_dim, 1) projects features → scalar angle θ per sample
      - 1-qubit circuit: |0⟩ → H → R_y(θ) → measure → P(|0⟩), P(|1⟩)
      - Final classifier: concat(ViT features, quantum probs) → num_classes logits

    Differences from Papa exactly:
      (i) we keep features alongside the 2 quantum probs (concat), they let the quantum
          measurement BE the binary output;
      (ii) we extend to multi-class via a final Linear over (embed_dim + 2);
      (iii) we accept any num_bands (default 13), they used 3 (RGB).

    The architectural spirit is faithful: 1-qubit Hadamard + R_y(θ) angle-encoded
    classifier-head augmentation on a classical ViT. Categorically different from QSKA
    which puts the quantum circuit *inside* the attention computation across band-groups.
    """

    def __init__(
        self,
        num_bands: int = 13,
        num_classes: int = 10,
        patch_size: int = 8,
        image_size: int = 64,
        embed_dim: int = 16,
        num_heads: int = 2,
        num_layers: int = 2,
    ):
        super().__init__()
        self.vit = ViTSmall(
            num_bands=num_bands,
            num_classes=num_classes,
            patch_size=patch_size,
            image_size=image_size,
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            return_features=True,
        )
        self.theta_proj = nn.Linear(embed_dim, 1)
        self.classifier = nn.Linear(embed_dim + 2, num_classes)

        self._dev = qml.device("default.qubit", wires=1)
        self._qnode = self._make_qnode()

    def _make_qnode(self):
        @qml.qnode(self._dev, interface="torch")
        def circuit(theta):
            qml.Hadamard(wires=0)
            qml.RY(theta, wires=0)
            return qml.probs(wires=[0])
        return circuit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.vit(x)  # (B, embed_dim)
        theta = self.theta_proj(features).squeeze(-1)  # (B,)

        # Apply 1-qubit circuit per sample
        # Batched: PennyLane supports broadcasting over the angle if it's a 1D tensor
        quantum_probs_list = []
        for b in range(theta.shape[0]):
            probs = self._qnode(theta[b])
            quantum_probs_list.append(probs)
        quantum_probs = torch.stack(quantum_probs_list, dim=0).to(features.dtype)  # (B, 2)

        combined = torch.cat([features, quantum_probs], dim=-1)
        return self.classifier(combined)


# ============================================================================
# 4. QNN4EO (Sebastianelli 2022 stub — full reproduction in P1 week 2)
# ============================================================================


class QNN4EO(nn.Module):
    """Sebastianelli et al. 2022 QNN4EO stub.

    Original architecture: classical CNN feature extractor followed by a
    parametrised quantum circuit replacing the final dense layer. Full
    reproduction requires (a) the exact CNN spec from their paper §III, (b)
    matching their VQC ansatz; both are deferred to P1 week 2 with reference to
    the ESA-PhiLab/QNN4EO GitHub repository.

    For pipeline development, this stub uses ResNet-18-style features + a small
    quantum head. Mark as STUB; not yet fit for §5 Exp 1 reporting.
    """

    def __init__(self, num_bands: int = 13, num_classes: int = 10, image_size: int = 64):
        super().__init__()
        # Small CNN feature extractor (placeholder; replace with Sebastianelli spec)
        self.cnn = nn.Sequential(
            nn.Conv2d(num_bands, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        # Small quantum head (placeholder)
        self.classifier = nn.Linear(32, num_classes)
        # Mark as stub
        self._is_stub = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.cnn(x)
        return self.classifier(feats)


# ============================================================================
# 5. Dequantization-proxy (classical RFF kernel mimicking QSKA)
# ============================================================================


class DequantizationProxy(nn.Module):
    """Classical kernel mimicking QSKA's attention-coefficient structure.

    Per §4 baseline #9 + Schuld 2021 ("QML = kernel methods"):
        φ(x) = [cos(W x), sin(W x)] ⊗ band-group projectors

    With W derived from random Fourier features. Replaces QSKA's quantum kernel
    attention with a classical kernel computation; rest of architecture (band-
    preserving tokenizer, per-band-group projection, mean-pool, classifier) is
    identical to QSKA. This isolates the "classical kernel approximating quantum
    kernel" comparison.

    Per §4 framing rule: Gram-correlation > 0.8 with QSKA's quantum kernel is
    required to consider this a *fair* dequantization proxy (validation TODO).

    Implementation simplification: we use random-feature kernel within each
    band-group (4 kernels, one per group), then aggregate across band-groups.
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
        rff_dim: int = 16,
        rff_seed: int = 42,
    ):
        super().__init__()
        from specqvit.qska import SENTINEL2_BAND_GROUPS_13

        self.num_bands = num_bands
        self.band_groups = band_groups if band_groups is not None else SENTINEL2_BAND_GROUPS_13
        self.G = len(self.band_groups)
        self.d = d
        self.L = L
        self.num_classes = num_classes
        self.num_spatial_tokens = (image_size // patch_size) ** 2

        self.tokenizer = BandPreservingTokenizer(num_bands=num_bands, patch_size=patch_size)
        self.band_projections = nn.ModuleList([
            nn.Linear(len(grp), d) for grp in self.band_groups
        ])

        # Random Fourier feature matrix W ∈ ℝ^{rff_dim × d}, fixed (not trainable)
        rng = np.random.default_rng(rff_seed)
        W_rff = rng.standard_normal((L, rff_dim, d)).astype(np.float32)
        self.register_buffer("W_rff", torch.from_numpy(W_rff))

        # Per-band-group MLPs (same structure as QSKA for fair comparison)
        from specqvit.qska import PerBandGroupMLP
        self.layer_mlps = nn.ModuleList([
            PerBandGroupMLP(G=self.G, d=d) for _ in range(L)
        ])

        self.classifier = nn.Sequential(
            nn.LayerNorm(self.G * d),
            nn.Linear(self.G * d, 32),
            nn.GELU(),
            nn.Linear(32, num_classes),
        )

    def _classical_kernel_attention(
        self, phi: torch.Tensor, layer_idx: int
    ) -> torch.Tensor:
        """phi: (B, T, G, d) → attention-aggregated (B, T, G, d).

        Classical RFF kernel as a substitute for QSKA's quantum kernel.
        K(φ_g, φ_g') = mean(cos(W φ_g) cos(W φ_g') + sin(W φ_g) sin(W φ_g'))
                    = mean(cos(W (φ_g - φ_g'))) (Bochner's theorem)
        """
        W = self.W_rff[layer_idx]  # (rff_dim, d)
        # phi: (..., G, d), W: (rff_dim, d)
        # Compute φ_g · W^T: (..., G, rff_dim)
        proj = phi @ W.t()
        cos_p = torch.cos(proj)
        sin_p = torch.sin(proj)
        # Kernel matrix K[..., g, g'] = mean over rff_dim
        # K = cos(p_g) cos(p_g') + sin(p_g) sin(p_g') = cos(p_g - p_g')
        # Compute via tensor contraction
        K = (cos_p.unsqueeze(-2) * cos_p.unsqueeze(-3)).mean(dim=-1) \
          + (sin_p.unsqueeze(-2) * sin_p.unsqueeze(-3)).mean(dim=-1)
        # K shape: (..., G, G)

        # Softmax over g' dim, then aggregate values (V = identity for proxy)
        alpha = F.softmax(K, dim=-1)  # (..., G, G)
        # y = alpha @ phi  (treat phi as values, V = I)
        y = alpha @ phi  # (..., G, d)
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        tokens = self.tokenizer(x)  # (B, num_tokens, num_bands)
        # Band-group partition + projection
        phi_groups = []
        for g_idx, grp in enumerate(self.band_groups):
            x_g = tokens[..., grp]
            phi_groups.append(self.band_projections[g_idx](x_g))
        phi = torch.stack(phi_groups, dim=-2)  # (B, T, G, d)

        for layer_idx in range(self.L):
            phi_attn = self._classical_kernel_attention(phi, layer_idx)
            phi = phi + self.layer_mlps[layer_idx](phi_attn)

        phi_flat = phi.reshape(B, self.num_spatial_tokens, self.G * self.d)
        pooled = phi_flat.mean(dim=1)
        return self.classifier(pooled)


# ============================================================================
# 6. SpecQViT − entanglement (ablation #10)
# ============================================================================


class SpecQViTNoEntanglement(QSKA):
    """QSKA with quantum-orthogonal-layer parameters frozen at 0 (Q.O.L. = identity).

    With θ=0 for all RBS gates, each Q.O.L. circuit becomes the identity:
      - V_ℓ = I → V_ℓ φ^(g) = φ^(g)         (no value transform)
      - W_ℓ = I → A_{g,g'} = |φ^(g)·φ^(g')|^2 (cosine similarity, no learned mixing)

    This isolates the *role of the entangling V/W layers* — if QSKA performs
    similarly to this ablation, then the quantum entanglement is not adding
    value. Per §5 ablation #10.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Freeze all quantum parameters at 0
        for layer in self.qska_layers:
            with torch.no_grad():
                layer.V_params.data.zero_()
                layer.W_params.data.zero_()
            layer.V_params.requires_grad_(False)
            layer.W_params.requires_grad_(False)


# ============================================================================
# Cherrat-OrthoTransformer (matched-param, BandPreservingTokenizer variant)
# ============================================================================


class CherratQViTSpec(nn.Module):
    """Cherrat 2024 OrthoTransformer adapted for multispectral EO with matched params.

    Differences from `experiments.cherrat_models.CherratOrthoTransformer`:
      - Uses BandPreservingTokenizer + Linear(num_bands → d) (same as ViT-Tiny\\*),
        replacing the dense Linear(patch² × in_channels → d) patch-embed.
        This drops patch_embed params from ~13k to ~1k for 13-band 64×64 input,
        making this a true matched-param peer to ViT-Tiny / Papa-HQViT / QSKA.
      - Otherwise identical: Cherrat §3.2 V/W Q.O.L. attention over spatial tokens,
        cls-token + pos-embed (Cherrat §A), pre-norm transformer block.

    This is the "Cherrat-faithful Cherrat-style spatial-attention quantum baseline"
    in our 5×5 main matrix. Quantum substrate is on the **spatial** axis (Cherrat's
    original design); QSKA-Hybrid uses quantum on the **spectral-band-group** axis
    (ours). Direct head-to-head comparison answers: does spectral-axis quantum
    attention help or hurt on EuroSAT vs spatial-axis quantum attention?
    """

    def __init__(
        self,
        num_bands: int = 13,
        num_classes: int = 10,
        patch_size: int = 8,
        image_size: int = 64,
        d: int = 16,
        L: int = 4,
        circuit_family: str = "butterfly",
        mlp_ratio: float = 2.0,
        use_class_token: bool = True,
    ):
        super().__init__()
        # Lazy import to avoid circular dep
        from specqvit.rbs import num_qol_params, qol_matrix_torch
        self._qol_matrix_torch = qol_matrix_torch
        self.d = d
        self.L = L
        self.circuit_family = circuit_family
        self.use_class_token = use_class_token

        self.tokenizer = BandPreservingTokenizer(num_bands=num_bands, patch_size=patch_size)
        self.num_tokens = (image_size // patch_size) ** 2
        self.proj = nn.Linear(num_bands, d)

        n_tokens = self.num_tokens + (1 if use_class_token else 0)
        if use_class_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d))
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.pos_embed = nn.Parameter(torch.zeros(1, n_tokens, d))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        n_p = num_qol_params(circuit_family, d)
        self.V_params = nn.ParameterList([
            nn.Parameter(torch.randn(n_p) * 0.01) for _ in range(L)
        ])
        self.W_params = nn.ParameterList([
            nn.Parameter(torch.randn(n_p) * 0.01) for _ in range(L)
        ])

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
        d = self.d
        M_V = self._qol_matrix_torch(self.circuit_family, V_params, d).to(x.dtype)
        M_W = self._qol_matrix_torch(self.circuit_family, W_params, d).to(x.dtype)
        norms = torch.linalg.vector_norm(x, dim=-1).clamp(min=1e-12)
        x_unit = x / norms.unsqueeze(-1)
        inner = (x_unit @ M_W) @ x_unit.transpose(-2, -1)
        A = inner ** 2
        alpha = F.softmax(A, dim=-1)
        V_x = x @ M_V.T
        return alpha @ V_x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.tokenizer(x)               # (B, T, num_bands)
        feat = self.proj(tokens)                 # (B, T, d)
        B = feat.shape[0]
        if self.use_class_token:
            cls = self.cls_token.expand(B, -1, -1)
            feat = torch.cat([cls, feat], dim=1)
        feat = feat + self.pos_embed
        for ell in range(self.L):
            attn_out = self._attention(self.layer_norms_attn[ell](feat),
                                        self.V_params[ell], self.W_params[ell])
            feat = feat + attn_out
            mlp_out = self.mlps[ell](self.layer_norms_mlp[ell](feat))
            feat = feat + mlp_out
        head_input = feat[:, 0] if self.use_class_token else feat.mean(dim=1)
        return self.classifier(head_input)


# ============================================================================
# Cherrat-QViT-Hybrid (added 2026-04-29 for C1 fairness audit)
# ============================================================================


class CherratQViTSpecHybrid(nn.Module):
    """Cherrat 2024 OrthoTransformer + classical multi-head spatial attention per layer.

    **Why this baseline exists (C1 fairness audit, 2026-04-29).** Our QSKA-Hybrid
    adds a classical multi-head spatial attention block on top of its quantum
    spectral-band-group attention. The standard Cherrat-QViT-Spec has only the
    quantum spatial-axis attention, no extra classical attention. This means our
    head-to-head ``QSKA-Hybrid > Cherrat-QViT-Spec`` could be confounded: the
    win could come from (a) spectral-vs-spatial quantum axis change, or (b)
    additional classical spatial attention capacity that Cherrat doesn't have.

    Cherrat-QViT-Spec-Hybrid closes this loop: it has Cherrat's quantum
    spatial-axis V/W Q.O.L. attention AND a classical multi-head spatial
    attention block per layer (matched to QSKA-Hybrid's classical-spatial path).
    The clean comparison ``QSKA-Hybrid (spectral quantum + classical spatial)``
    vs ``Cherrat-Hybrid (spatial quantum + classical spatial)`` isolates the
    quantum-axis choice with both architectures having identical classical
    spatial attention capacity.

    Architecture per layer (with residuals):
      1. LN + quantum spatial attention (Cherrat V/W Q.O.L., d=16)
      2. LN + classical multi-head spatial attention (MSA, embed=16, heads=2)
      3. LN + FFN(16, 32, 16)
    """

    def __init__(
        self,
        num_bands: int = 13,
        num_classes: int = 10,
        patch_size: int = 8,
        image_size: int = 64,
        d: int = 16,
        L: int = 4,
        circuit_family: str = "butterfly",
        mlp_ratio: float = 2.0,
        num_heads: int = 2,
        use_class_token: bool = True,
    ):
        super().__init__()
        from specqvit.rbs import num_qol_params, qol_matrix_torch
        self._qol_matrix_torch = qol_matrix_torch
        self.d = d
        self.L = L
        self.circuit_family = circuit_family
        self.use_class_token = use_class_token

        self.tokenizer = BandPreservingTokenizer(num_bands=num_bands, patch_size=patch_size)
        self.num_tokens = (image_size // patch_size) ** 2
        self.proj = nn.Linear(num_bands, d)

        n_tokens = self.num_tokens + (1 if use_class_token else 0)
        if use_class_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d))
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.pos_embed = nn.Parameter(torch.zeros(1, n_tokens, d))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        n_p = num_qol_params(circuit_family, d)
        self.V_params = nn.ParameterList([
            nn.Parameter(torch.randn(n_p) * 0.01) for _ in range(L)
        ])
        self.W_params = nn.ParameterList([
            nn.Parameter(torch.randn(n_p) * 0.01) for _ in range(L)
        ])

        # Quantum-attention pre-norm
        self.layer_norms_qattn = nn.ModuleList([nn.LayerNorm(d) for _ in range(L)])
        # Classical-attention block (NEW vs CherratQViTSpec): pre-norm + MSA
        self.layer_norms_cattn = nn.ModuleList([nn.LayerNorm(d) for _ in range(L)])
        self.classical_attn = nn.ModuleList([
            nn.MultiheadAttention(embed_dim=d, num_heads=num_heads, batch_first=True, dropout=0.0)
            for _ in range(L)
        ])
        # MLP block (same as CherratQViTSpec)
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

    def _quantum_attention(self, x: torch.Tensor, V_params: torch.Tensor, W_params: torch.Tensor) -> torch.Tensor:
        """Same as CherratQViTSpec._attention — Cherrat Fig 11 quantum spatial attn."""
        d = self.d
        M_V = self._qol_matrix_torch(self.circuit_family, V_params, d).to(x.dtype)
        M_W = self._qol_matrix_torch(self.circuit_family, W_params, d).to(x.dtype)
        norms = torch.linalg.vector_norm(x, dim=-1).clamp(min=1e-12)
        x_unit = x / norms.unsqueeze(-1)
        inner = (x_unit @ M_W) @ x_unit.transpose(-2, -1)
        A = inner ** 2
        alpha = F.softmax(A, dim=-1)
        V_x = x @ M_V.T
        return alpha @ V_x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.tokenizer(x)
        feat = self.proj(tokens)
        B = feat.shape[0]
        if self.use_class_token:
            cls = self.cls_token.expand(B, -1, -1)
            feat = torch.cat([cls, feat], dim=1)
        feat = feat + self.pos_embed
        for ell in range(self.L):
            # Quantum attention (Cherrat-style spatial-axis quantum)
            qattn_out = self._quantum_attention(
                self.layer_norms_qattn[ell](feat),
                self.V_params[ell], self.W_params[ell],
            )
            feat = feat + qattn_out
            # Classical multi-head spatial attention (NEW vs CherratQViTSpec)
            cn = self.layer_norms_cattn[ell](feat)
            cattn_out, _ = self.classical_attn[ell](cn, cn, cn, need_weights=False)
            feat = feat + cattn_out
            # MLP
            mlp_out = self.mlps[ell](self.layer_norms_mlp[ell](feat))
            feat = feat + mlp_out
        head_input = feat[:, 0] if self.use_class_token else feat.mean(dim=1)
        return self.classifier(head_input)


# ============================================================================
# Factory
# ============================================================================


def get_baseline(name: str, **kwargs) -> nn.Module:
    """Factory for getting a baseline model by name.

    Args:
        name: one of "vit-small", "resnet18", "resnet50", "papa-hqvit",
              "qnn4eo", "dequant-proxy", "qska-no-entanglement", "cherrat-qvit"
        **kwargs: passed to the model constructor (num_bands, num_classes, etc.)
    """
    name = name.lower()
    if name in ("vit-small", "vit-tiny", "vit"):
        return ViTSmall(**kwargs)
    elif name == "resnet18":
        return ResNetBaseline(version="resnet18", **kwargs)
    elif name == "resnet50":
        return ResNetBaseline(version="resnet50", **kwargs)
    elif name in ("papa-hqvit", "papa", "hqvit"):
        return PapaHQViT(**kwargs)
    elif name in ("qnn4eo", "sebastianelli"):
        return QNN4EO(**kwargs)
    elif name in ("dequant-proxy", "dequantization-proxy", "rff"):
        return DequantizationProxy(**kwargs)
    elif name in ("qska-no-entanglement", "qska-noent", "qska-ablation"):
        return SpecQViTNoEntanglement(**kwargs)
    elif name in ("cherrat-qvit", "cherrat-qvit-spec", "ortho-qvit-spec"):
        return CherratQViTSpec(**kwargs)
    elif name in ("cherrat-qvit-hybrid", "cherrat-hybrid"):
        return CherratQViTSpecHybrid(**kwargs)
    else:
        raise ValueError(
            f"Unknown baseline: '{name}'. Known: vit-small, resnet18, resnet50, "
            f"papa-hqvit, qnn4eo, dequant-proxy, qska-no-entanglement, cherrat-qvit"
        )


__all__ = [
    "ViTSmall",
    "ResNetBaseline",
    "PapaHQViT",
    "QNN4EO",
    "DequantizationProxy",
    "SpecQViTNoEntanglement",
    "CherratQViTSpec",
    "CherratQViTSpecHybrid",
    "get_baseline",
]
