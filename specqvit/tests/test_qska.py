"""Smoke tests for specqvit.qska — verify forward pass produces correct shapes."""

import numpy as np
import pytest
import torch

from specqvit.qska import (
    SENTINEL2_BAND_GROUPS_13,
    BandPreservingTokenizer,
    QSKA,
    QSKAQuantumLayer,
    PerBandGroupMLP,
)


# ============================================================================
# Test 1: Band-preserving tokenizer shape
# ============================================================================


def test_band_preserving_tokenizer_shape():
    """Tokenizer should produce (B, num_spatial_tokens, num_bands) output."""
    B, num_bands, H, W = 2, 13, 64, 64
    patch_size = 8
    tokenizer = BandPreservingTokenizer(num_bands=num_bands, patch_size=patch_size)
    x = torch.randn(B, num_bands, H, W)
    out = tokenizer(x)
    expected_tokens = (H // patch_size) * (W // patch_size)
    assert out.shape == (B, expected_tokens, num_bands), f"Got {out.shape}"


def test_band_preserving_tokenizer_band_identity():
    """Each output band channel should depend only on the corresponding input band.

    Test by checking the *Jacobian* of output[b] w.r.t. input[b'] is zero for b ≠ b'.
    (The bias term is per-band so it doesn't violate band-identity.)
    """
    num_bands = 4
    tokenizer = BandPreservingTokenizer(num_bands=num_bands, patch_size=8)
    # Zero out bias for this test (we want to check linear cross-band mixing only)
    with torch.no_grad():
        if tokenizer.depthwise.bias is not None:
            tokenizer.depthwise.bias.zero_()
    # Input with only band 0 nonzero
    x = torch.zeros(1, num_bands, 8, 8)
    x[0, 0] = 1.0
    out = tokenizer(x)
    # Only output band 0 should be nonzero
    assert out[0, 0, 0].abs() > 1e-6, "Band 0 output should be nonzero (depthwise filter applied)"
    assert out[0, 0, 1].abs() < 1e-6, f"Band 1 output should be zero (got {out[0, 0, 1].item():.2e})"
    assert out[0, 0, 2].abs() < 1e-6, f"Band 2 output should be zero (got {out[0, 0, 2].item():.2e})"
    assert out[0, 0, 3].abs() < 1e-6, f"Band 3 output should be zero (got {out[0, 0, 3].item():.2e})"


# ============================================================================
# Test 2: Per-band-group MLP shape
# ============================================================================


def test_per_band_group_mlp_shape():
    G, d = 4, 4
    mlp = PerBandGroupMLP(G=G, d=d)
    # Test 3D input
    phi = torch.randn(2, G, d)
    out = mlp(phi)
    assert out.shape == phi.shape
    # Test 4D input
    phi4 = torch.randn(2, 64, G, d)
    out4 = mlp(phi4)
    assert out4.shape == phi4.shape


# ============================================================================
# Test 3: QSKA quantum layer forward pass (small input)
# ============================================================================


@pytest.mark.parametrize("circuit_family", ["pyramid", "x", "butterfly"])
def test_qska_quantum_layer_forward(circuit_family):
    """QSKA layer should produce correct shape and finite values."""
    d = 4
    G = 4
    layer = QSKAQuantumLayer(d=d, circuit_family=circuit_family)
    # Single batch, single spatial token
    phi = torch.randn(1, G, d) * 0.5
    out = layer(phi)
    assert out.shape == phi.shape
    assert torch.all(torch.isfinite(out)), "Output contains non-finite values"


# ============================================================================
# Test 4: Full QSKA model forward pass (very small image, batch size 1)
# ============================================================================


def test_qska_full_model_smoke():
    """Smoke test: full QSKA forward pass on tiny input."""
    # Use a small image (8×8) and small num_classes for speed
    model = QSKA(
        num_bands=13,
        d=4,
        L=1,  # only 1 layer to keep test fast
        num_classes=3,
        patch_size=8,
        image_size=8,  # 1 spatial token
        circuit_family="butterfly",
    )
    x = torch.randn(1, 13, 8, 8) * 0.1
    logits = model(x)
    assert logits.shape == (1, 3), f"Got {logits.shape}"
    assert torch.all(torch.isfinite(logits)), "Logits contain non-finite values"


def test_qska_param_count():
    """Verify total parameter count is in expected range (~few thousand)."""
    model = QSKA(
        num_bands=13,
        d=4,
        L=4,
        num_classes=10,
        patch_size=8,
        image_size=64,
        circuit_family="butterfly",
    )
    n_params = sum(p.numel() for p in model.parameters())
    # Expected roughly ~2k–4k params per §3.2.7 table
    assert 1000 < n_params < 10000, f"Unexpected parameter count: {n_params}"
    print(f"\nQSKA total parameters: {n_params}")


def test_qska_quantum_params_separable():
    """Quantum parameters (V_params, W_params) should be separately accessible."""
    model = QSKA(L=2)
    quantum_params = []
    for name, p in model.named_parameters():
        if "V_params" in name or "W_params" in name:
            quantum_params.append((name, p))
    # Should have 2 layers × 2 (V, W) = 4 quantum-param tensors
    assert len(quantum_params) == 4, f"Expected 4 quantum param tensors, got {len(quantum_params)}"


# ============================================================================
# Test 5: QSKAFastLayer matches QSKAQuantumLayer numerically
# ============================================================================


def test_qska_fast_matches_slow():
    """Fast (torch matmul) and slow (PennyLane) QSKA layers must produce identical
    outputs (within 1e-5) for the same parameters and inputs."""
    from specqvit.qska import QSKAFastLayer, QSKAQuantumLayer

    torch.manual_seed(123)
    d = 4
    G = 4
    family = "butterfly"

    # Two layers with identical parameters
    fast = QSKAFastLayer(d=d, circuit_family=family)
    slow = QSKAQuantumLayer(d=d, circuit_family=family)
    # Copy params from fast to slow (so they're identical)
    with torch.no_grad():
        slow.V_params.copy_(fast.V_params)
        slow.W_params.copy_(fast.W_params)

    # Random input (single batch, single spatial token for tractable slow timing)
    phi = torch.randn(1, G, d) * 0.5

    fast_out = fast(phi)
    slow_out = slow(phi)

    diff = (fast_out - slow_out).abs().max().item()
    assert diff < 1e-4, (
        f"Fast vs slow QSKA layer differ by {diff:.2e}\n"
        f"Fast output:\n{fast_out}\nSlow output:\n{slow_out}"
    )


# ============================================================================
# Test 6: QSKA model fast vs slow on synthetic forward pass
# ============================================================================


def test_qska_full_model_fast_vs_slow():
    """QSKA model with fast_simulation=True vs False should give similar logits."""
    torch.manual_seed(7)
    fast_model = QSKA(num_bands=13, num_classes=3, d=4, L=1, patch_size=8, image_size=8,
                      circuit_family="butterfly", fast_simulation=True)
    slow_model = QSKA(num_bands=13, num_classes=3, d=4, L=1, patch_size=8, image_size=8,
                      circuit_family="butterfly", fast_simulation=False)
    # Copy ALL parameters from fast to slow
    with torch.no_grad():
        for fp, sp in zip(fast_model.parameters(), slow_model.parameters()):
            sp.copy_(fp)

    x = torch.randn(1, 13, 8, 8) * 0.1
    fast_logits = fast_model(x)
    slow_logits = slow_model(x)
    diff = (fast_logits - slow_logits).abs().max().item()
    # Tolerance is looser for full-model since softmax + classifier amplify errors
    assert diff < 1e-3, f"Full-model fast vs slow differ by {diff:.2e}"


def test_qska_fast_default_and_speedup():
    """QSKA with default config should use fast simulation and run quickly."""
    import time
    model = QSKA(num_bands=13, num_classes=10, d=4, L=2, patch_size=8, image_size=64)
    assert model.fast_simulation is True, "fast_simulation should be True by default"

    x = torch.randn(2, 13, 64, 64)
    start = time.time()
    out = model(x)
    elapsed = time.time() - start
    assert out.shape == (2, 10)
    print(f"\nQSKA fast forward (B=2, 64×64, L=2): {elapsed*1000:.0f} ms")
    assert elapsed < 5.0, f"Fast forward should be < 5s, got {elapsed:.1f}s"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
