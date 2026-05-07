"""
specqvit.stats
==============

Statistical-reporting utilities per §5.5.6 of the research plan:
  - mean ± 95% bootstrap CI (10000 resamples)
  - paired permutation test (10000 permutations) for pairwise claims
  - Cohen's d effect size
  - common-language effect size (CLES)
  - Benjamini-Hochberg FDR correction (for multiple-testing across pairs × datasets)

Per advisor 2026-04-27: paired permutation test is preferred over Wilcoxon
signed-rank because accuracy is a bounded discrete metric, not ordinal data.

Usage:
    from specqvit.stats import (
        bootstrap_ci, paired_permutation_test, cohens_d, cles,
        benjamini_hochberg_correction, summarise_pairwise,
    )

    # 10 seeds of accuracy from each method
    qska_acc = np.array([0.83, 0.85, 0.84, ...])  # 10 seeds
    vit_acc  = np.array([0.81, 0.82, 0.83, ...])  # 10 seeds

    mean_q, low_q, high_q = bootstrap_ci(qska_acc)
    p = paired_permutation_test(qska_acc, vit_acc)
    d = cohens_d(qska_acc, vit_acc)
    cles_value = cles(qska_acc, vit_acc)
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Union

import numpy as np


# ============================================================================
# 1. Bootstrap confidence interval
# ============================================================================


def bootstrap_ci(
    values: np.ndarray,
    alpha: float = 0.05,
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute mean and (1 - α) bootstrap confidence interval.

    Args:
        values: 1D array of seed-level metric values (e.g. test accuracies).
        alpha: significance level (0.05 → 95% CI).
        n_bootstrap: number of bootstrap resamples (default 10000 per §5.5.6).
        seed: RNG seed for reproducibility.

    Returns:
        (mean, lower, upper)
    """
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    rng = np.random.default_rng(seed)
    resamples = rng.choice(values, size=(n_bootstrap, n), replace=True)
    means = resamples.mean(axis=1)
    lower = np.quantile(means, alpha / 2)
    upper = np.quantile(means, 1 - alpha / 2)
    return float(values.mean()), float(lower), float(upper)


# ============================================================================
# 2. Paired permutation test
# ============================================================================


def paired_permutation_test(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_permutations: int = 10_000,
    seed: int = 42,
) -> float:
    """Two-sided paired permutation test on the difference of means.

    Suitable for paired observations across seeds (e.g. method A and method B
    evaluated on the same 10 seeds). Per §5.5.6 + advisor 2026-04-27 critique
    (replaces Wilcoxon for bounded discrete metrics).

    Algorithm:
        1. Compute observed test statistic = mean(a - b)
        2. For n_permutations iterations, randomly flip the sign of each
           paired difference (equivalent to randomly swapping which is A and
           which is B for each seed), recompute the statistic.
        3. p-value = fraction of permuted statistics with |stat| >= |observed stat|.

    Args:
        scores_a, scores_b: 1D arrays of equal length (seed-paired).
        n_permutations: 10000 per §5.5.6.

    Returns:
        Two-sided p-value.
    """
    scores_a = np.asarray(scores_a, dtype=np.float64)
    scores_b = np.asarray(scores_b, dtype=np.float64)
    assert scores_a.shape == scores_b.shape, \
        f"shapes must match: {scores_a.shape} vs {scores_b.shape}"

    diffs = scores_a - scores_b
    n = len(diffs)
    observed = diffs.mean()

    rng = np.random.default_rng(seed)
    # For each permutation, randomly negate each diff
    signs = rng.choice([-1.0, 1.0], size=(n_permutations, n))
    perm_means = (signs * diffs).mean(axis=1)
    # Two-sided: count permuted stats with |perm| ≥ |observed|
    extreme = np.sum(np.abs(perm_means) >= np.abs(observed))
    # +1 / +1 for unbiased estimator
    p = (extreme + 1) / (n_permutations + 1)
    return float(p)


# ============================================================================
# 3. Cohen's d effect size
# ============================================================================


def cohens_d(scores_a: np.ndarray, scores_b: np.ndarray) -> float:
    """Cohen's d effect size for two paired/independent samples.

    Computed using pooled standard deviation:
        d = (mean_a - mean_b) / sqrt((std_a^2 + std_b^2) / 2)

    Interpretation (per §5.5.6):
        |d| ≥ 0.8 = large
        |d| ≥ 0.5 = medium
        |d| < 0.2 = trivial
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    pooled_std = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    if pooled_std < 1e-12:
        return 0.0
    return float((a.mean() - b.mean()) / pooled_std)


# ============================================================================
# 4. Common-language effect size (CLES)
# ============================================================================


def cles(scores_a: np.ndarray, scores_b: np.ndarray, paired: bool = True) -> float:
    """Common-language effect size — fraction of paired (a, b) where a > b.

    Per §5.5.6: "the fraction of seed pairs where one method beat the other".

    Args:
        scores_a, scores_b: paired arrays (same shape).
        paired: if True, compare element-wise (a[i] vs b[i]).
                if False, compare all pairs (a[i] vs b[j]).

    Returns:
        CLES ∈ [0, 1]. CLES = 0.5 means no preference; > 0.5 favours A.
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if paired:
        assert a.shape == b.shape
        wins = np.sum(a > b)
        ties = np.sum(a == b) * 0.5
        return float((wins + ties) / len(a))
    else:
        # All pairs
        wins = 0
        ties = 0
        for x in a:
            wins += np.sum(x > b)
            ties += np.sum(x == b) * 0.5
        return float((wins + ties) / (len(a) * len(b)))


# ============================================================================
# 5. Benjamini-Hochberg FDR correction (for multiple-testing)
# ============================================================================


def benjamini_hochberg_correction(
    p_values: np.ndarray,
    fdr: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg FDR correction for multiple-testing.

    With 6 baselines × 4 datasets = 24 pairwise tests, applying a p < 0.01
    threshold uniformly without correction inflates Type-I error. BH gives
    a less conservative alternative to Bonferroni. Per advisor 2026-04-27
    M1 critique (recommended addition to §5.5.6).

    Args:
        p_values: 1D array of raw p-values.
        fdr: false-discovery rate (default 0.05).

    Returns:
        (q_values, rejected): adjusted q-values and boolean mask of rejected H0.
    """
    p = np.asarray(p_values, dtype=np.float64)
    n = len(p)
    # Sort p-values
    order = np.argsort(p)
    sorted_p = p[order]
    # BH: q_i = p_(i) * n / i
    ranks = np.arange(1, n + 1)
    q_sorted = sorted_p * n / ranks
    # Enforce monotonicity (q is non-decreasing in original order)
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    q_sorted = np.minimum(q_sorted, 1.0)
    # Restore original order
    q = np.empty_like(q_sorted)
    q[order] = q_sorted
    rejected = q < fdr
    return q, rejected


# ============================================================================
# 6. Summarise a pairwise comparison (compact reporting helper)
# ============================================================================


def summarise_pairwise(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    name_a: str = "A",
    name_b: str = "B",
    alpha: float = 0.01,
    seed: int = 42,
) -> Dict[str, Union[float, str, bool]]:
    """One-shot pairwise comparison summary per §5.5.6 reporting protocol.

    Reports: mean ± 95% CI for both methods, paired permutation p-value,
    Cohen's d, CLES, and a "significant" flag (p < α AND |d| ≥ 0.5).
    """
    mean_a, low_a, high_a = bootstrap_ci(scores_a, alpha=0.05, seed=seed)
    mean_b, low_b, high_b = bootstrap_ci(scores_b, alpha=0.05, seed=seed)
    p = paired_permutation_test(scores_a, scores_b, seed=seed)
    d = cohens_d(scores_a, scores_b)
    cles_v = cles(scores_a, scores_b, paired=True)

    significant_p_and_d = (p < alpha) and (abs(d) >= 0.5)

    return {
        f"{name_a}_mean": mean_a,
        f"{name_a}_ci_low": low_a,
        f"{name_a}_ci_high": high_a,
        f"{name_b}_mean": mean_b,
        f"{name_b}_ci_low": low_b,
        f"{name_b}_ci_high": high_b,
        "permutation_p": p,
        "cohens_d": d,
        "cles": cles_v,
        "significant": bool(significant_p_and_d),
        "summary": (
            f"{name_a} = {mean_a:.4f} [{low_a:.4f}, {high_a:.4f}], "
            f"{name_b} = {mean_b:.4f} [{low_b:.4f}, {high_b:.4f}], "
            f"p = {p:.4g}, d = {d:+.3f}, CLES = {cles_v:.3f}"
            f"{' ✓ significant' if significant_p_and_d else ''}"
        ),
    }


__all__ = [
    "bootstrap_ci",
    "paired_permutation_test",
    "cohens_d",
    "cles",
    "benjamini_hochberg_correction",
    "summarise_pairwise",
]
