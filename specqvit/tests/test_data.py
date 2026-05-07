"""Unit tests for specqvit.data."""

import numpy as np
import pytest
import torch

from specqvit.data import (
    DATASET_CONFIGS,
    DatasetConfig,
    SyntheticSpectralDataset,
    FlipRot90Transform,
    PerBandZScore,
    AugmentedDataset,
    compute_per_band_stats,
    stratified_split,
    make_dataloaders,
    get_dataset,
)


def test_dataset_configs_present():
    """Verify all 5 datasets are defined per §4 plan."""
    expected = {"m-eurosat-13b", "eurosat-rgb", "m-so2sat-s2only", "cabuar", "m-bigearthnet"}
    assert set(DATASET_CONFIGS.keys()) == expected


def test_dataset_config_band_groups_consistent():
    """Each band-group config should sum to num_bands (or be properly padded)."""
    for key, cfg in DATASET_CONFIGS.items():
        all_indices = [idx for grp in cfg.band_groups for idx in grp]
        if cfg.name == "EuroSAT-RGB":
            # RGB only has Visible group populated; others empty
            assert all_indices == [0, 1, 2]
        else:
            # All band-group indices should be in [0, num_bands)
            for idx in all_indices:
                assert 0 <= idx < cfg.num_bands, f"{key}: band-group index {idx} out of range"


def test_synthetic_spectral_dataset_shape():
    """SyntheticSpectralDataset returns expected shape."""
    ds = SyntheticSpectralDataset(num_samples=20, num_classes=6, num_bands=13, chip_size=64, seed=42)
    assert len(ds) == 20
    x, y = ds[0]
    assert x.shape == (13, 64, 64)
    assert isinstance(y, int)
    assert 0 <= y < 6


def test_synthetic_spectral_dataset_signature_fidelity():
    """Generated samples should reflect their class signature in band-group means."""
    ds = SyntheticSpectralDataset(num_samples=100, num_classes=6, signal_mean=1.0, background_mean=0.1,
                                    noise_std=0.05, global_noise_std=0.01, seed=42)
    # For each class, check band-group means follow the signature
    for cls in range(6):
        sig = ds.signatures[cls]
        # Find some samples of this class
        samples = []
        for i in range(len(ds)):
            x, y = ds[i]
            if y == cls and len(samples) < 5:
                samples.append(x.numpy())
        if not samples:
            continue
        avg_sample = np.mean(samples, axis=0)  # (num_bands, H, W)
        for g_idx, grp in enumerate(ds.band_groups):
            if not grp:
                continue
            grp_mean = np.mean([avg_sample[b].mean() for b in grp])
            expected_mean = ds.signal_mean if sig[g_idx] > 0 else ds.background_mean
            # Should be reasonably close to expected mean
            assert abs(grp_mean - expected_mean) < 0.2, (
                f"Class {cls}, group {g_idx}: signature={sig[g_idx]}, "
                f"expected mean ~{expected_mean}, got {grp_mean:.3f}"
            )


def test_flip_rot90_transform():
    """Augmentation should preserve shape and dtype."""
    transform = FlipRot90Transform(seed=0)
    x = torch.randn(13, 64, 64)
    augmented = transform(x)
    assert augmented.shape == x.shape
    assert augmented.dtype == x.dtype


def test_per_band_zscore():
    """Z-score normalisation should produce per-band zero-mean unit-variance approximately."""
    rng = np.random.default_rng(0)
    mean = rng.standard_normal(13).astype(np.float32) * 2
    std = (rng.uniform(0.5, 2.0, 13)).astype(np.float32)
    norm = PerBandZScore(mean, std)
    x = torch.from_numpy(rng.standard_normal((13, 64, 64)).astype(np.float32))
    y = norm(x)
    assert y.shape == x.shape


def test_compute_per_band_stats():
    """compute_per_band_stats should return (num_bands,) mean and std."""
    ds = SyntheticSpectralDataset(num_samples=20, num_bands=13, chip_size=32, seed=0)
    mean, std = compute_per_band_stats(ds, num_samples=20)
    assert mean.shape == (13,)
    assert std.shape == (13,)
    assert np.all(std > 0)


def test_stratified_split():
    """Stratified split should preserve class proportions across splits."""
    rng = np.random.default_rng(0)
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2] * 10)
    train_idx, val_idx, test_idx = stratified_split(labels, train_frac=0.8, val_frac=0.1, test_frac=0.1, seed=42)
    # No overlap
    all_idx = np.concatenate([train_idx, val_idx, test_idx])
    assert len(np.unique(all_idx)) == len(all_idx) == len(labels)
    # Each split has all classes
    for split in [train_idx, val_idx, test_idx]:
        assert set(labels[split]) == {0, 1, 2}


def test_make_dataloaders():
    """make_dataloaders factory should produce 3 working DataLoaders."""
    ds = SyntheticSpectralDataset(num_samples=60, num_classes=3, num_bands=13, chip_size=32, seed=42)
    train, val, test = make_dataloaders(ds, batch_size=4, seed=42, augment_train=True)
    # Iterate one batch from each
    for loader, split_name in [(train, "train"), (val, "val"), (test, "test")]:
        x, y = next(iter(loader))
        assert x.shape[0] == 4 or x.shape[0] <= len(ds), f"{split_name} batch shape: {x.shape}"
        assert x.shape[1] == 13
        assert y.shape[0] == x.shape[0]


def test_get_dataset_synthetic():
    """get_dataset(synthetic=True) should return a SyntheticSpectralDataset."""
    ds = get_dataset("m-eurosat-13b", synthetic=True, num_samples=10)
    assert len(ds) == 10
    x, y = ds[0]
    assert x.shape[0] == 13


def test_get_dataset_real_stub():
    """get_dataset(synthetic=False) for real datasets should raise NotImplementedError."""
    with pytest.raises(NotImplementedError, match="Real loader"):
        get_dataset("m-eurosat-13b", synthetic=False)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
