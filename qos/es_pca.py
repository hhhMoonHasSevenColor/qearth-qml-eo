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

"""EuroSAT-MS PCA-style dim-reduction sweep."""

import argparse
import json

import eurosat_utils as esu
import numpy as np
from scipy.sparse.linalg import svds
from tqdm import tqdm

np.random.seed(42)
min_samples_list = esu.get_min_samples_sweep()


def get_pca_results():
    tqdm.write("Loading EuroSAT-MS dataset (all classes)...")
    X_full, y, names = esu.load_eurosat_data(min_samples=1, normalize=True, binary=False)
    tqdm.write(f"Dataset shape: {X_full.shape}, classes: {names}")

    tqdm.write("Computing top singular vector (ground truth)...")
    _, _, vt_full = svds(X_full.asfptype(), k=1)
    v_full = vt_full[0]
    var_max = np.linalg.norm(X_full @ v_full) ** 2
    D_full = X_full.shape[1]

    res = {"min_samples": [], "space_streaming": [], "space_sparse": [],
           "space_quantum": [], "variance_recovery": []}

    for ms in tqdm(min_samples_list, desc="min_samples Sweep"):
        Xt, feat_idx = esu.filter_features_by_frequency(X_full, ms)
        if Xt.shape[1] == 0:
            continue
        d = Xt.shape[1]; n = Xt.shape[0]
        rs = int(Xt.getnnz(axis=1).max())
        cs = int(Xt.getnnz(axis=0).max())
        sparsity = max(rs, cs)

        space_quantum = (
            2 * np.ceil(np.log2(n + d))
            + np.ceil(np.log2(max(sparsity, 1)))
            + 4
        )

        _, _, vt = svds(Xt.asfptype(), k=1)
        v_lift = np.zeros(D_full)
        v_lift[feat_idx] = vt[0]
        norm = np.linalg.norm(v_lift)
        if norm > 0:
            v_lift /= norm
        rec = float(np.linalg.norm(X_full @ v_lift) ** 2 / var_max)

        res["min_samples"].append(int(ms))
        res["space_streaming"].append(float(d))
        res["space_sparse"].append(float(Xt.getnnz()))
        res["space_quantum"].append(float(space_quantum))
        res["variance_recovery"].append(rec)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="es_size_vs_variance.json")
    args = ap.parse_args()
    print("Running EuroSAT-MS PCA Analysis...")
    r = get_pca_results()
    keys = ["streaming", "sparse", "quantum"]
    out = {"dataset": "EuroSAT-MS (Sentinel-2)", "raw_data_by_min_samples": {}}
    for i, ms in enumerate(r["min_samples"]):
        ms_str = str(ms)
        out["raw_data_by_min_samples"][ms_str] = {}
        for k in keys:
            out["raw_data_by_min_samples"][ms_str][k] = {
                "space": r[f"space_{k}"][i],
                "variance_recovery": r["variance_recovery"][i],
            }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
