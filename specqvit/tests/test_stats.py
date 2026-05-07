"""Unit tests for specqvit.stats."""

import numpy as np
import pytest

from specqvit.stats import (
    bootstrap_ci,
    paired_permutation_test,
    cohens_d,
    cles,
    benjamini_hochberg_correction,
    summarise_pairwise,
)


def test_bootstrap_ci_recovers_mean():
    """Bootstrap CI should contain the true mean for normal data."""
    rng = np.random.default_rng(0)
    values = rng.normal(0.85, 0.02, size=10)  # 10 seeds, mean ~0.85
    mean, low, high = bootstrap_ci(values, alpha=0.05, n_bootstrap=10_000, seed=42)
    # True mean should be in the CI
    assert low < mean < high
    # CI should be reasonably tight for n=10 samples with std=0.02
    assert (high - low) < 0.05


def test_bootstrap_ci_constant_values():
    """Bootstrap CI on constant values should give zero-width CI."""
    values = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
    mean, low, high = bootstrap_ci(values, n_bootstrap=1_000)
    assert mean == 0.5
    assert low == 0.5
    assert high == 0.5


def test_paired_permutation_test_no_difference():
    """Permutation test on identical samples should give large p-value."""
    rng = np.random.default_rng(0)
    a = rng.normal(0.85, 0.02, size=10)
    b = a.copy()  # identical
    p = paired_permutation_test(a, b, n_permutations=10_000)
    assert p > 0.5  # should be near 1.0 for identical


def test_paired_permutation_test_clear_difference():
    """Permutation test on clearly-different samples should give small p-value."""
    rng = np.random.default_rng(0)
    a = rng.normal(0.90, 0.01, size=20)
    b = rng.normal(0.80, 0.01, size=20)  # clear gap of ~0.1
    p = paired_permutation_test(a, b, n_permutations=10_000)
    assert p < 0.01  # very significant


def test_cohens_d_no_difference():
    """Cohen's d on identical samples should be 0."""
    a = np.array([0.85, 0.86, 0.84, 0.85, 0.83])
    b = a.copy()
    d = cohens_d(a, b)
    assert abs(d) < 1e-10


def test_cohens_d_large_effect():
    """Clear gap should give large Cohen's d."""
    a = np.array([0.95, 0.95, 0.95, 0.95, 0.95])
    b = np.array([0.80, 0.80, 0.80, 0.80, 0.80])
    # zero std but big mean diff — cohens_d should still be 0 due to zero std
    d = cohens_d(a, b)
    # With identical samples within group, pooled_std=0, returns 0
    assert d == 0.0  # safety check; for real noise this would be very large

    # With noise:
    rng = np.random.default_rng(0)
    a = rng.normal(0.95, 0.02, size=20)
    b = rng.normal(0.80, 0.02, size=20)
    d = cohens_d(a, b)
    assert d > 5.0  # very large


def test_cles_paired_clear_winner():
    """CLES on a > b paired should be near 1.0."""
    a = np.array([0.9, 0.9, 0.9, 0.9, 0.9])
    b = np.array([0.8, 0.8, 0.8, 0.8, 0.8])
    c = cles(a, b, paired=True)
    assert c == 1.0  # all (a, b) pairs have a > b


def test_cles_paired_ties():
    """CLES counts ties as 0.5."""
    a = np.array([0.5, 0.5, 0.6])
    b = np.array([0.5, 0.5, 0.5])
    # 1 win + 2 ties (=1.0 contribution) → (1 + 1) / 3 ≈ 0.667
    c = cles(a, b, paired=True)
    assert abs(c - 2 / 3) < 1e-6


def test_benjamini_hochberg_no_rejections():
    """BH on all-large p-values should reject none."""
    p = np.array([0.5, 0.6, 0.7, 0.8, 0.9])
    q, rejected = benjamini_hochberg_correction(p, fdr=0.05)
    assert rejected.sum() == 0


def test_benjamini_hochberg_some_rejections():
    """BH on mix should reject the small p-values."""
    p = np.array([0.001, 0.002, 0.5, 0.6, 0.7])
    q, rejected = benjamini_hochberg_correction(p, fdr=0.05)
    assert rejected[0] and rejected[1]
    assert not rejected[2] and not rejected[3] and not rejected[4]


def test_summarise_pairwise_full_workflow():
    """summarise_pairwise should give a complete report dict."""
    rng = np.random.default_rng(0)
    a = rng.normal(0.85, 0.02, size=10)
    b = rng.normal(0.80, 0.02, size=10)
    summary = summarise_pairwise(a, b, name_a="QSKA", name_b="ViT-Tiny", alpha=0.01)
    assert "QSKA_mean" in summary
    assert "permutation_p" in summary
    assert "cohens_d" in summary
    assert "cles" in summary
    assert "summary" in summary
    assert isinstance(summary["significant"], bool)
    # With clear gap, should be significant
    assert summary["significant"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
