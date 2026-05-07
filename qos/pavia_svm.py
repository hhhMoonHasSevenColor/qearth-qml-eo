# ============================================================================
# This file is adapted from the official Quantum Oracle Sketching repository:
#   https://github.com/haimengzhao/quantum-oracle-sketching
# Original work: Zhao et al. (2026), "Exponential quantum advantage in
#   processing massive classical data", arXiv:2604.07639
# Original license: Apache License 2.0 (see LICENSE_ZHAO_QOS_APACHE2.txt).
#
# Modifications by the position-paper authors are documented per-file in
# README_QOS.md; substantive changes are limited to (i) removing personal
# absolute paths and (ii) the Pavia 12-class-pair subset wrapper
# (qos_pavia_eo_pairs.py).
# ============================================================================

import argparse
import json
from itertools import combinations

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pavia_utils
from sklearn.linear_model import RidgeClassifier
from sklearn.model_selection import cross_val_score
from tqdm import tqdm

np.random.seed(42)
N_PAIRS = 36

plt.rcParams.update(
    {
        "font.family": "sans",
        "font.serif": ["Google Sans"],
        "mathtext.fontset": "stix",
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "figure.figsize": (3.5, 2.5),
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.2,
        "lines.markersize": 4,
        "legend.frameon": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3,
        "ytick.major.size": 3,
    }
)

min_samples_list = pavia_utils.get_min_samples_sweep()

colors = {"quantum": "#CD591A", "streaming": "#2657AF", "sparse": "#606060"}
labels = {
    "streaming": "Classical streaming",
    "sparse": "Classical sparse / QRAM",
    "quantum": "Quantum oracle sketching",
}
markers = {"streaming": "P", "sparse": "X", "quantum": "D"}
figsize = (3.5, 3.5)
markersize = {"streaming": 50, "sparse": 50, "quantum": 30}
linewidth_marker = {"streaming": 0, "sparse": 0, "quantum": 0}


def get_random_pairs(n_classes, n_pairs, rng):
    all_pairs = list(combinations(range(n_classes), 2))
    if n_pairs >= len(all_pairs):
        return all_pairs
    indices = rng.choice(len(all_pairs), size=n_pairs, replace=False)
    return [all_pairs[i] for i in indices]


def get_ridge_results_full():
    tqdm.write("Loading Pavia dataset (all classes)...")
    X_full, y_full, label_names = pavia_utils.load_pavia_data(
        min_samples=1, normalize=True, binary=False
    )
    tqdm.write(f"Dataset shape: {X_full.shape}, Classes: {label_names}")

    rng = np.random.default_rng(42)
    n_classes = len(label_names)
    pairs = get_random_pairs(n_classes, N_PAIRS, rng)
    tqdm.write(f"Using {len(pairs)} class pairs for binary classification")

    results = {
        "min_samples": [],
        "space_streaming": [],
        "space_sparse": [],
        "space_quantum": [],
        "accuracies_mean": [],
        "accuracies_std": [],
        "pairs": [(label_names[c1], label_names[c2]) for c1, c2 in pairs],
    }

    tqdm.write("Sweeping min_samples for Pavia (averaged over class pairs)...")

    for min_samp in tqdm(min_samples_list, desc="min_samples Sweep"):
        X_filtered, _ = pavia_utils.filter_features_by_frequency(X_full, min_samp)

        if X_filtered.shape[1] == 0:
            continue

        pair_accuracies = []
        pair_space_streaming = []
        pair_space_sparse = []
        pair_space_quantum = []

        for c1, c2 in pairs:
            mask = (y_full == c1) | (y_full == c2)
            X_pair = X_filtered[mask]
            y_pair = (y_full[mask] == c2).astype(int)

            shape = X_pair.get_shape()
            feature_dim = shape[1]
            num_samples = shape[0]

            row_sparsity = int(X_pair.getnnz(axis=1).max())
            col_sparsity = int(X_pair.getnnz(axis=0).max())
            sparsity = max(row_sparsity, col_sparsity)

            space_stream = feature_dim
            space_sparse = X_pair.getnnz()
            space_quantum = (
                2 * np.ceil(np.log2(num_samples + 2 * feature_dim))
                + np.ceil(np.log2(sparsity + 1))
                + 4
            )

            clf = RidgeClassifier(
                random_state=42, alpha=200.0, solver="auto", class_weight="balanced"
            )
            scores = cross_val_score(clf, X_pair, y_pair, cv=5)

            pair_accuracies.append(scores.mean())
            pair_space_streaming.append(space_stream)
            pair_space_sparse.append(space_sparse)
            pair_space_quantum.append(space_quantum)

        acc_mean = float(np.mean(pair_accuracies))
        acc_sem = float(np.std(pair_accuracies) / np.sqrt(len(pair_accuracies)))
        space_streaming_mean = float(np.mean(pair_space_streaming))
        space_sparse_mean = float(np.mean(pair_space_sparse))
        space_quantum_mean = float(np.mean(pair_space_quantum))

        results["min_samples"].append(int(min_samp))
        results["space_streaming"].append(space_streaming_mean)
        results["space_sparse"].append(space_sparse_mean)
        results["space_quantum"].append(space_quantum_mean)
        results["accuracies_mean"].append(acc_mean)
        results["accuracies_std"].append(acc_sem)

    return results


def plot_parametric_hybrid(
    x_mean, x_std, y_mean, color, marker, label, linewidth, marker_size
):
    y_vals = np.array(y_mean)
    x_vals = np.array(x_mean)
    x_errs = np.array(x_std)

    plt.fill_betweenx(
        y_vals,
        x_vals - x_errs,
        x_vals + x_errs,
        color=color,
        alpha=0.2,
        edgecolor="none",
    )
    plt.plot(x_vals, y_vals, linestyle="-", color=color, linewidth=1.5, alpha=0.9)
    plt.scatter(
        x_vals,
        y_vals,
        marker=marker,
        color=color,
        label=label,
        alpha=0.9,
        s=marker_size,
        linewidth=linewidth,
    )


def get_sorted_arrays(x_mean, x_std, y_mean):
    data = sorted(zip(x_mean, x_std, y_mean), key=lambda x: x[2])
    return (
        np.array([d[0] for d in data]),
        np.array([d[1] for d in data]),
        np.array([d[2] for d in data]),
    )


def run_analysis(load_file=None):
    keys = ["streaming", "sparse", "quantum"]

    if load_file is not None:
        print(f"Loading analysis from {load_file}...")
        with open(load_file, "r") as f:
            data = json.load(f)
        raw_data = data["raw_data_by_min_samples"]
        min_samps = sorted([int(k) for k in raw_data.keys()])

        final_stats = {
            k: {"mean_space": [], "mean_acc": [], "sem_acc": []} for k in keys
        }
        for ms in min_samps:
            for k in keys:
                final_stats[k]["mean_space"].append(raw_data[str(ms)][k]["space"])
                final_stats[k]["mean_acc"].append(raw_data[str(ms)][k]["accuracy_mean"])
                final_stats[k]["sem_acc"].append(raw_data[str(ms)][k]["accuracy_sem"])

    else:
        print("Running Ridge Analysis on Pavia (Binary Classification)...")
        results = get_ridge_results_full()

        final_stats = {
            k: {"mean_space": [], "mean_acc": [], "sem_acc": []} for k in keys
        }
        data_to_save = {
            "dataset": "Pavia Centre (Binary, averaged over class pairs)",
            "pairs": results.get("pairs", []),
            "n_pairs": len(results.get("pairs", [])),
            "raw_data_by_min_samples": {},
        }
        for i, ms in enumerate(results["min_samples"]):
            ms_str = str(ms)
            data_to_save["raw_data_by_min_samples"][ms_str] = {}
            for k in keys:
                space = results[f"space_{k}"][i]
                acc_mean = results["accuracies_mean"][i]
                acc_sem = results["accuracies_std"][i]
                final_stats[k]["mean_space"].append(space)
                final_stats[k]["mean_acc"].append(acc_mean)
                final_stats[k]["sem_acc"].append(acc_sem)
                data_to_save["raw_data_by_min_samples"][ms_str][k] = {
                    "space": space,
                    "accuracy_mean": acc_mean,
                    "accuracy_sem": acc_sem,
                }

        with open("pavia_size_vs_accuracy.json", "w") as f:
            json.dump(data_to_save, f, indent=2)
        print("Saved raw data to pavia_size_vs_accuracy.json")

    plt.figure(figsize=figsize)
    for k in keys:
        xm, xs, ym = get_sorted_arrays(
            final_stats[k]["mean_acc"],
            final_stats[k]["sem_acc"],
            final_stats[k]["mean_space"],
        )
        plot_parametric_hybrid(
            xm, xs, ym, colors[k], markers[k], labels[k],
            linewidth_marker[k], markersize[k],
        )

    halo = [pe.withStroke(linewidth=3, foreground="white")]
    all_acc = np.concatenate([final_stats[k]["mean_acc"] for k in keys])
    x_lo = max(0.5, float(all_acc.min()) - 0.02)
    x_hi = min(1.005, float(all_acc.max()) + 0.02)
    label_x = x_hi - 0.005
    plt.text(label_x, 1.8e6, "Classical sparse / QRAM",
             color=colors["sparse"], fontsize=10, path_effects=halo, ha="right")
    plt.text(label_x, 1.2e4, "Classical streaming",
             color=colors["streaming"], fontsize=10, path_effects=halo, ha="right")
    plt.text(label_x, 1.5e1, "Quantum oracle sketching",
             color=colors["quantum"], fontsize=10, path_effects=halo, ha="right")

    plt.yscale("log")
    plt.xlabel("Accuracy")
    plt.xlim(x_lo, x_hi)
    plt.tick_params(direction="in", which="both", top=False, right=True)
    plt.ylabel("Machine size")
    plt.ylim(1e1, 1e8)
    plt.grid(True, which="major", ls="-", alpha=0.1)
    plt.title("Binary classification (Pavia)")
    plt.tight_layout()
    plt.savefig("pavia_size_vs_accuracy.pdf")
    print("Saved pavia_size_vs_accuracy.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pavia Machine Size vs Accuracy")
    parser.add_argument("--load", type=str, default=None,
                        help="Load analysis data from JSON file")
    args = parser.parse_args()
    run_analysis(load_file=args.load)
