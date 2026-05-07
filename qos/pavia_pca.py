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

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pavia_utils
from scipy.sparse.linalg import svds
from tqdm import tqdm

np.random.seed(42)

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
num_markers = 40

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


def get_pca_results_full():
    tqdm.write("Loading Pavia dataset (all classes)...")
    X_full, y, label_names = pavia_utils.load_pavia_data(
        min_samples=1, normalize=True, binary=False
    )
    tqdm.write(f"Dataset shape: {X_full.shape}, Classes: {label_names}")

    tqdm.write("Computing Top Singular Vector (Ground Truth)...")
    _, _, vt_full = svds(X_full.asfptype(), k=1)
    v_full = vt_full[0]
    var_max = np.linalg.norm(X_full @ v_full) ** 2
    D_full = X_full.shape[1]

    results = {
        "min_samples": [],
        "space_streaming": [],
        "space_sparse": [],
        "space_quantum": [],
        "variance_recovery": [],
    }

    tqdm.write("Sweeping min_samples for Pavia...")

    for min_samp in tqdm(min_samples_list, desc="min_samples Sweep"):
        X_trunc, feat_idx = pavia_utils.filter_features_by_frequency(X_full, min_samp)
        if X_trunc.shape[1] == 0:
            continue

        shape = X_trunc.get_shape()
        feature_dim = shape[1]
        num_samples = shape[0]

        row_sparsity = int(X_trunc.getnnz(axis=1).max())
        col_sparsity = int(X_trunc.getnnz(axis=0).max())
        sparsity = max(row_sparsity, col_sparsity)

        space_stream = feature_dim
        space_sparse = X_trunc.getnnz()
        space_quantum = (
            2 * np.ceil(np.log2(num_samples + feature_dim))
            + np.ceil(np.log2(max(sparsity, 1)))
            + 4
        )

        _, _, vt_trunc = svds(X_trunc.asfptype(), k=1)
        v_trunc = vt_trunc[0]

        v_lifted = np.zeros(D_full)
        v_lifted[feat_idx] = v_trunc
        norm = np.linalg.norm(v_lifted)
        if norm > 0:
            v_lifted = v_lifted / norm

        var_captured = np.linalg.norm(X_full @ v_lifted) ** 2
        recovery = float(var_captured / var_max)

        results["min_samples"].append(int(min_samp))
        results["space_streaming"].append(float(space_stream))
        results["space_sparse"].append(float(space_sparse))
        results["space_quantum"].append(float(space_quantum))
        results["variance_recovery"].append(recovery)

    return results


def plot_parametric_hybrid(x_mean, y_mean, color, marker, label, linewidth, marker_size):
    plt.plot(x_mean, y_mean, linestyle="-", color=color, linewidth=1.5, alpha=0.9)
    x_min, x_max = np.min(x_mean), np.max(x_mean)
    target_x = np.linspace(x_min, x_max, num=num_markers)
    marker_indices = []
    for tx in target_x:
        idx = (np.abs(x_mean - tx)).argmin()
        if idx not in marker_indices:
            marker_indices.append(idx)
    plt.scatter(
        np.array(x_mean)[marker_indices],
        np.array(y_mean)[marker_indices],
        marker=marker, color=color, label=label, alpha=0.9,
        s=marker_size, linewidth=linewidth,
    )


def get_sorted_arrays(x_mean, y_mean):
    data = sorted(zip(x_mean, y_mean), key=lambda x: x[1])
    return (np.array([d[0] for d in data]), np.array([d[1] for d in data]))


def run_analysis(load_file=None):
    keys = ["streaming", "sparse", "quantum"]

    if load_file is not None:
        print(f"Loading analysis from {load_file}...")
        with open(load_file, "r") as f:
            data = json.load(f)
        raw_data = data["raw_data_by_min_samples"]
        min_samps = sorted([int(k) for k in raw_data.keys()])
        final_stats = {k: {"mean_space": [], "mean_var": []} for k in keys}
        for ms in min_samps:
            for k in keys:
                final_stats[k]["mean_space"].append(raw_data[str(ms)][k]["space"])
                final_stats[k]["mean_var"].append(
                    raw_data[str(ms)][k]["variance_recovery"]
                )
    else:
        print("Running PCA Analysis on Pavia (full label set)...")
        results = get_pca_results_full()
        final_stats = {k: {"mean_space": [], "mean_var": []} for k in keys}
        data_to_save = {"dataset": "Pavia Centre", "raw_data_by_min_samples": {}}
        for i, ms in enumerate(results["min_samples"]):
            ms_str = str(ms)
            data_to_save["raw_data_by_min_samples"][ms_str] = {}
            for k in keys:
                space = results[f"space_{k}"][i]
                rec = results["variance_recovery"][i]
                final_stats[k]["mean_space"].append(space)
                final_stats[k]["mean_var"].append(rec)
                data_to_save["raw_data_by_min_samples"][ms_str][k] = {
                    "space": space,
                    "variance_recovery": rec,
                }
        with open("pavia_size_vs_variance.json", "w") as f:
            json.dump(data_to_save, f, indent=2)
        print("Saved raw data to pavia_size_vs_variance.json")

    plt.figure(figsize=figsize)
    for k in keys:
        xm, ym = get_sorted_arrays(
            final_stats[k]["mean_var"], final_stats[k]["mean_space"]
        )
        plot_parametric_hybrid(
            xm, ym, colors[k], markers[k], labels[k],
            linewidth_marker[k], markersize[k],
        )

    halo = [pe.withStroke(linewidth=3, foreground="white")]
    all_var = np.concatenate([final_stats[k]["mean_var"] for k in keys])
    x_lo = max(0.0, float(all_var.min()) - 0.02)
    x_hi = min(1.01, float(all_var.max()) + 0.005)
    label_x = x_hi - 0.005

    plt.text(label_x, 1e6, "Classical sparse / QRAM",
             color=colors["sparse"], fontsize=10, path_effects=halo, ha="right")
    plt.text(label_x, 1.5e4, "Classical streaming",
             color=colors["streaming"], fontsize=10, path_effects=halo, ha="right")
    plt.text(label_x, 2e1, "Quantum oracle sketching",
             color=colors["quantum"], fontsize=10, path_effects=halo, ha="right")

    plt.yscale("log")
    plt.ylim(1e1, 1e8)
    plt.xlabel("Relative explained variance")
    plt.xlim(x_lo, x_hi)
    plt.tick_params(direction="in", which="both", top=False, right=True)
    plt.gca().set_ylabel("Machine size")
    plt.grid(True, which="major", ls="-", alpha=0.1)
    plt.title("Dimension reduction (Pavia)")
    plt.tight_layout()
    plt.savefig("pavia_size_vs_variance.pdf")
    print("Saved pavia_size_vs_variance.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pavia Machine Size vs Variance")
    parser.add_argument("--load", type=str, default=None,
                        help="Load analysis data from JSON file")
    args = parser.parse_args()
    run_analysis(load_file=args.load)
