"""QOS Pavia Centre reproduction with the position-paper 12-class-pair subset.

The upstream Zhao 2026 official scripts (pavia_svm.py, pavia_pca.py) sweep all
36 pairwise combinations of the 9 Pavia Centre classes. The position paper's
\\S QOS reports a curated subset of 12 class pairs --- the harder pairs whose
binary classification is non-trivial after log1p threshold sparsification.
This wrapper runs the same SVM machine-size scan as pavia_svm.py but on
those 12 pairs, and emits a JSON that matches the user-facing
"pavia_size_vs_accuracy.json" structure (raw_data_by_min_samples dictionary).

Usage:
    python qos_pavia_eo_pairs.py \\
        --task accuracy \\
        --output_json pavia_size_vs_accuracy.json

    python qos_pavia_eo_pairs.py \\
        --task variance \\
        --output_json pavia_size_vs_variance.json

Dependencies are the upstream Apache-2.0 scripts in this directory
(pavia_utils.py, pavia_svm.py, pavia_pca.py); see README_QOS.md for the
data download and PAVIA_PATH / PAVIA_GT_PATH environment variables.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeClassifier
from sklearn.model_selection import cross_val_score

import pavia_utils

# Position paper's 12 curated Pavia class pairs.
# Pair ordering is a tuple of integer class indices (1-based, matching the
# Pavia ground-truth label IDs); converted internally to 0-based for sklearn.
PAVIA_EO_PAIRS_12 = [
    (2, 7), (6, 7), (3, 9), (3, 7), (3, 6), (4, 9),
    (1, 4), (5, 8), (1, 5), (4, 6), (8, 9), (1, 8),
]

# 28-point logspaced min_samples sweep as used in
# figures/qos_pavia/pavia_size_vs_*.json.
def position_paper_min_samples_sweep() -> list[int]:
    return list(np.unique(np.logspace(0, np.log10(6000), 28).astype(int)))


def run_accuracy_scan() -> dict:
    """Reproduce pavia_size_vs_accuracy.json using the 12-pair subset."""
    print("Loading Pavia Centre dataset (all classes)...")
    X_full, y_full, label_names = pavia_utils.load_pavia_data(
        min_samples=1, normalize=True, binary=False
    )
    print(f"Dataset shape: {X_full.shape}, Classes: {label_names}")

    pairs_int = [(c1 - 1, c2 - 1) for (c1, c2) in PAVIA_EO_PAIRS_12]
    pairs_named = [(label_names[c1], label_names[c2]) for c1, c2 in pairs_int]
    print(f"Using {len(pairs_int)} curated class pairs")

    raw = {}
    for min_samp in position_paper_min_samples_sweep():
        X_filt, _ = pavia_utils.filter_features_by_frequency(X_full, min_samp)
        if X_filt.shape[1] == 0:
            continue

        accs, sp_stream, sp_sparse, sp_q = [], [], [], []
        for c1, c2 in pairs_int:
            mask = (y_full == c1) | (y_full == c2)
            X_pair = X_filt[mask]
            y_pair = (y_full[mask] == c2).astype(int)

            n, d = X_pair.shape
            row_s = int(X_pair.getnnz(axis=1).max())
            col_s = int(X_pair.getnnz(axis=0).max())
            s = max(row_s, col_s)

            sp_stream.append(d)
            sp_sparse.append(int(X_pair.getnnz()))
            sp_q.append(
                float(
                    2 * np.ceil(np.log2(n + 2 * d))
                    + np.ceil(np.log2(s + 1))
                    + 4
                )
            )

            clf = RidgeClassifier(
                random_state=42, alpha=200.0, solver="auto",
                class_weight="balanced",
            )
            scores = cross_val_score(clf, X_pair, y_pair, cv=5)
            accs.append(scores.mean())

        n_pairs = len(accs)
        acc_mean = float(np.mean(accs))
        acc_sem = float(np.std(accs) / np.sqrt(n_pairs))
        raw[str(int(min_samp))] = {
            "streaming": {
                "space": float(np.mean(sp_stream)),
                "accuracy_mean": acc_mean,
                "accuracy_sem": acc_sem,
            },
            "sparse": {
                "space": float(np.mean(sp_sparse)),
                "accuracy_mean": acc_mean,
                "accuracy_sem": acc_sem,
            },
            "quantum": {
                "space": float(np.mean(sp_q)),
                "accuracy_mean": acc_mean,
                "accuracy_sem": acc_sem,
            },
        }

    return {
        "dataset": "Pavia Centre (Binary, averaged over class pairs)",
        "pairs": [list(p) for p in pairs_named],
        "n_pairs": len(pairs_named),
        "raw_data_by_min_samples": raw,
        "method_reference": (
            "Zhao et al. 2026 arXiv:2604.07639 (Eq. machine-size formula); "
            "wrapper restricts to 12 curated class pairs reported in the "
            "position paper Section QOS."
        ),
    }


def run_variance_scan() -> dict:
    """Reproduce pavia_size_vs_variance.json (PCA dim-reduction)."""
    print("Loading Pavia Centre dataset (all classes)...")
    X_full, _, _ = pavia_utils.load_pavia_data(
        min_samples=1, normalize=True, binary=False
    )

    raw = {}
    for min_samp in position_paper_min_samples_sweep():
        X_filt, _ = pavia_utils.filter_features_by_frequency(X_full, min_samp)
        if X_filt.shape[1] < 2:
            continue

        n, d = X_filt.shape
        row_s = int(X_filt.getnnz(axis=1).max())
        col_s = int(X_filt.getnnz(axis=0).max())
        s = max(row_s, col_s)

        pca = PCA(n_components=min(n - 1, d, 100), svd_solver="randomized",
                  random_state=42)
        pca.fit(X_filt.toarray())
        var_recovery = float(pca.explained_variance_ratio_.sum())

        raw[str(int(min_samp))] = {
            "streaming": {"space": float(d), "variance_recovery": var_recovery},
            "sparse": {
                "space": float(int(X_filt.getnnz())),
                "variance_recovery": var_recovery,
            },
            "quantum": {
                "space": float(
                    2 * np.ceil(np.log2(n + 2 * d))
                    + np.ceil(np.log2(s + 1))
                    + 4
                ),
                "variance_recovery": var_recovery,
            },
        }

    return {
        "dataset": "Pavia Centre",
        "raw_data_by_min_samples": raw,
        "method_reference": (
            "Zhao et al. 2026 arXiv:2604.07639 (Eq. machine-size formula); "
            "PCA variance-recovery scan over the same min_samples sweep "
            "as the binary-accuracy scan."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task", choices=["accuracy", "variance"], required=True,
        help="accuracy = binary-classification scan; variance = PCA scan.",
    )
    parser.add_argument(
        "--output_json", required=True,
        help="Where to write the result JSON.",
    )
    args = parser.parse_args()

    if args.task == "accuracy":
        result = run_accuracy_scan()
    else:
        result = run_variance_scan()

    with open(args.output_json, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Wrote {args.output_json}")


if __name__ == "__main__":
    main()
