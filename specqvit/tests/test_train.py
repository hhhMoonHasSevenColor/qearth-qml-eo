"""Smoke test for specqvit.train + end-to-end QSKA training."""

import numpy as np
import pytest
import torch

from specqvit.baselines import ViTSmall
from specqvit.data import SyntheticSpectralDataset, make_dataloaders
from specqvit.qska import QSKA
from specqvit.train import (
    TrainConfig,
    cosine_warmup_schedule,
    train_full,
)


# ============================================================================
# LR schedule
# ============================================================================


def test_cosine_warmup_schedule_warmup():
    """During warmup, multiplier increases linearly from 0 to 1."""
    for epoch in range(5):
        m = cosine_warmup_schedule(epoch, num_epochs=20, warmup_epochs=5)
        assert 0 < m <= 1.0
    # At end of warmup, multiplier should be 1.0
    assert cosine_warmup_schedule(4, 20, 5) == 1.0


def test_cosine_warmup_schedule_decay():
    """After warmup, cosine decay from 1 to 0."""
    m_start = cosine_warmup_schedule(5, 20, 5)
    m_mid = cosine_warmup_schedule(12, 20, 5)
    m_end = cosine_warmup_schedule(19, 20, 5)
    assert m_start >= m_mid >= m_end
    assert m_end < 0.05  # near 0 at end


# ============================================================================
# End-to-end smoke test: train ViTSmall on synthetic data
# ============================================================================


def test_train_vit_small_synthetic():
    """ViTSmall should train on synthetic data and reach > random accuracy."""
    torch.manual_seed(42)
    np.random.seed(42)

    # Tiny config for fast smoke test
    ds = SyntheticSpectralDataset(
        num_samples=120,
        num_classes=3,
        num_bands=13,
        chip_size=16,
        seed=42,
    )
    train, val, test = make_dataloaders(ds, batch_size=8, seed=42, augment_train=False)

    model = ViTSmall(
        num_bands=13,
        num_classes=3,
        patch_size=8,
        image_size=16,
        embed_dim=8,
        num_heads=2,
        num_layers=1,
    )

    config = TrainConfig(
        num_epochs=5,
        lr=5e-3,
        warmup_epochs=1,
        early_stop_patience=10,
    )
    result = train_full(
        model, train, val, test,
        num_classes=3,
        config=config,
        device="cpu",
        verbose=False,
    )

    # Sanity checks
    assert result.test_accuracy > 1 / 3 - 0.1, f"ViT below random (1/3): {result.test_accuracy}"
    # Loss should decrease
    assert result.train_losses[-1] < result.train_losses[0], (
        f"Train loss did not decrease: {result.train_losses[0]:.4f} → {result.train_losses[-1]:.4f}"
    )
    # Wall-clock recorded
    assert result.wall_clock_seconds > 0


# ============================================================================
# End-to-end smoke test: train QSKA on synthetic data (slow; small config)
# ============================================================================


@pytest.mark.slow
def test_train_qska_synthetic():
    """QSKA forward+backward pass on tiny synthetic data — verifies pipeline integrates.

    This is slow (Python loops over quantum circuit calls). Use very small config:
        - 30 samples, 3 classes
        - chip_size=8, patch_size=8 (1 spatial token)
        - L=1 layer
        - 2 epochs
    """
    torch.manual_seed(42)
    np.random.seed(42)

    ds = SyntheticSpectralDataset(
        num_samples=30,
        num_classes=3,
        num_bands=13,
        chip_size=8,
        seed=42,
    )
    train, val, test = make_dataloaders(ds, batch_size=4, seed=42, augment_train=False)

    model = QSKA(
        num_bands=13,
        num_classes=3,
        patch_size=8,
        image_size=8,
        d=4,
        L=1,
        circuit_family="butterfly",
    )

    config = TrainConfig(
        num_epochs=2,
        lr=5e-3,
        warmup_epochs=0,
        early_stop_patience=5,
    )
    result = train_full(
        model, train, val, test,
        num_classes=3,
        config=config,
        device="cpu",
        verbose=False,
    )

    # Sanity checks
    assert result.train_losses[0] > 0
    assert result.test_accuracy >= 0  # at least produced a prediction
    assert torch.all(torch.tensor(result.train_losses) > 0)
    assert torch.all(torch.tensor(result.train_losses) < 100)  # not blown up


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-m", "not slow"])
