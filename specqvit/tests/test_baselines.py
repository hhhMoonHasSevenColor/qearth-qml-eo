"""Smoke tests for specqvit.baselines — verify forward pass on each baseline."""

import pytest
import torch

from specqvit.baselines import (
    ViTSmall,
    ResNetBaseline,
    PapaHQViT,
    QNN4EO,
    DequantizationProxy,
    SpecQViTNoEntanglement,
    get_baseline,
)


# ============================================================================
# Test inputs
# ============================================================================


def _make_input(B=2, num_bands=13, H=64, W=64):
    return torch.randn(B, num_bands, H, W) * 0.5


# ============================================================================
# ViTSmall
# ============================================================================


def test_vit_small_shape():
    """ViTSmall: output shape (B, num_classes)."""
    model = ViTSmall(num_bands=13, num_classes=10, embed_dim=16, num_layers=1)
    x = _make_input()
    out = model(x)
    assert out.shape == (2, 10)


def test_vit_small_features_mode():
    """ViTSmall with return_features=True: output (B, embed_dim)."""
    model = ViTSmall(num_bands=13, embed_dim=16, num_layers=1, return_features=True)
    out = model(_make_input())
    assert out.shape == (2, 16)


def test_vit_small_param_count():
    """ViTSmall with small config should have a few thousand parameters."""
    model = ViTSmall(num_bands=13, num_classes=10, embed_dim=16, num_layers=2)
    n = sum(p.numel() for p in model.parameters())
    print(f"\nViTSmall(embed=16, L=2) params: {n}")
    # Should be in the few-thousand range, comparable to QSKA
    assert 2000 < n < 50000


# ============================================================================
# ResNet baselines
# ============================================================================


def test_resnet18_baseline():
    """ResNet-18 with multispectral input."""
    model = ResNetBaseline(version="resnet18", num_bands=13, num_classes=10)
    out = model(_make_input())
    assert out.shape == (2, 10)


def test_resnet50_baseline():
    """ResNet-50 with multispectral input."""
    model = ResNetBaseline(version="resnet50", num_bands=13, num_classes=10)
    out = model(_make_input())
    assert out.shape == (2, 10)


# ============================================================================
# Papa-HQViT
# ============================================================================


def test_papa_hqvit():
    """Papa-HQViT: ViT + 1-qubit head."""
    model = PapaHQViT(num_bands=13, num_classes=10, embed_dim=16, num_layers=1)
    out = model(_make_input(B=2))
    assert out.shape == (2, 10)
    assert torch.all(torch.isfinite(out))


def test_papa_hqvit_has_quantum_param():
    """Papa-HQViT should have a 1-qubit theta parameter (via theta_proj layer)."""
    model = PapaHQViT(num_bands=13, num_classes=3)
    has_theta_proj = any("theta_proj" in n for n, _ in model.named_parameters())
    assert has_theta_proj, "PapaHQViT should have a theta_proj layer for the quantum head"


# ============================================================================
# QNN4EO (stub)
# ============================================================================


def test_qnn4eo_stub():
    """QNN4EO stub should produce correct shape (full reproduction in P1 week 2)."""
    model = QNN4EO(num_bands=13, num_classes=10)
    assert model._is_stub, "QNN4EO should be marked as stub for now"
    out = model(_make_input())
    assert out.shape == (2, 10)


# ============================================================================
# Dequantization proxy
# ============================================================================


def test_dequantization_proxy_shape():
    """DequantizationProxy: full pipeline shape check."""
    model = DequantizationProxy(num_bands=13, num_classes=10, L=2, image_size=8, patch_size=8)
    x = _make_input(B=2, num_bands=13, H=8, W=8)
    out = model(x)
    assert out.shape == (2, 10)


def test_dequantization_proxy_no_quantum_params():
    """DequantizationProxy should have NO quantum (V_params, W_params) parameters."""
    model = DequantizationProxy(num_bands=13, L=2)
    quantum_names = [n for n, _ in model.named_parameters() if "V_params" in n or "W_params" in n]
    assert len(quantum_names) == 0, f"DequantizationProxy should be classical only, found {quantum_names}"


# ============================================================================
# SpecQViT-NoEntanglement (ablation #10)
# ============================================================================


def test_spec_qvit_no_entanglement_shape():
    """SpecQViTNoEntanglement: same shape as QSKA."""
    model = SpecQViTNoEntanglement(num_bands=13, num_classes=10, L=1, image_size=8, patch_size=8)
    out = model(_make_input(B=1, H=8, W=8))
    assert out.shape == (1, 10)


def test_spec_qvit_no_entanglement_frozen_quantum_params():
    """SpecQViTNoEntanglement: V/W params should be 0 and frozen (no gradients)."""
    model = SpecQViTNoEntanglement(L=2)
    for layer in model.qska_layers:
        assert torch.all(layer.V_params == 0), "V_params should be 0"
        assert torch.all(layer.W_params == 0), "W_params should be 0"
        assert not layer.V_params.requires_grad, "V_params should be frozen"
        assert not layer.W_params.requires_grad, "W_params should be frozen"


# ============================================================================
# Factory
# ============================================================================


@pytest.mark.parametrize("name", [
    "vit-small", "resnet18", "resnet50", "papa-hqvit",
    "qnn4eo", "dequant-proxy", "qska-no-entanglement",
])
def test_get_baseline_factory(name):
    """get_baseline factory creates each baseline by name."""
    # For QSKA-derived baselines, use small config to keep test fast
    if "qska" in name or "dequant" in name:
        model = get_baseline(name, num_bands=13, num_classes=3, L=1, image_size=8, patch_size=8)
    elif "papa" in name:
        model = get_baseline(name, num_bands=13, num_classes=3, embed_dim=8, num_layers=1)
    elif "vit" in name:
        model = get_baseline(name, num_bands=13, num_classes=3, embed_dim=8, num_layers=1)
    else:
        model = get_baseline(name, num_bands=13, num_classes=3)
    assert isinstance(model, torch.nn.Module)


def test_get_baseline_unknown():
    with pytest.raises(ValueError, match="Unknown baseline"):
        get_baseline("nonexistent")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
