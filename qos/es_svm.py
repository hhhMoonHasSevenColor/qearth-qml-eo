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

"""EuroSAT-MS binary classification sweep with HARD pairs.

EuroSAT chip-level classification is famously easy with full models, but
features are highly redundant; restricting to confusable land-use pairs
exposes the QOS feature-filtering trade-off curve.
"""

import argparse
import json

import eurosat_utils as esu
import numpy as np
from sklearn.linear_model import RidgeClassifier
from sklearn.model_selection import cross_val_score
from tqdm import tqdm

np.random.seed(42)
min_samples_list = esu.get_min_samples_sweep()

HARD_PAIR_NAMES = [
    ("AnnualCrop",  "Pasture"),                # both grass-like crops
    ("AnnualCrop",  "PermanentCrop"),          # crop variants
    ("Pasture",     "HerbaceousVegetation"),   # grass-vegetation confusion
    ("River",       "SeaLake"),                # both water bodies
    ("Highway",     "Residential"),            # built-up
    ("Industrial",  "Residential"),            # built-up
]


def resolve_hard_pairs(name_pairs, label_names):
    name2idx = {n: i for i, n in enumerate(label_names)}
    resolved = []
    skipped = []
    for a, b in name_pairs:
        if a in name2idx and b in name2idx:
            resolved.append((name2idx[a], name2idx[b]))
        else:
            skipped.append((a, b))
    if skipped:
        tqdm.write(f"WARNING: skipped pairs not in dataset: {skipped}")
    return resolved


def get_results():
    tqdm.write("Loading EuroSAT-MS dataset (all classes)...")
    X_full, y_full, names = esu.load_eurosat_data(min_samples=1, normalize=True, binary=False)
    tqdm.write(f"Dataset shape: {X_full.shape}, classes: {names}")

    pairs = resolve_hard_pairs(HARD_PAIR_NAMES, names)
    tqdm.write(f"Using {len(pairs)} HARD class pairs (vegetation/water/built-up confusables)")

    res = {
        "min_samples": [], "space_streaming": [], "space_sparse": [],
        "space_quantum": [], "accuracies_mean": [], "accuracies_std": [],
        "pairs": [(names[c1], names[c2]) for c1, c2 in pairs],
    }

    for ms in tqdm(min_samples_list, desc="min_samples Sweep"):
        Xf, _ = esu.filter_features_by_frequency(X_full, ms)
        if Xf.shape[1] == 0:
            continue

        accs, ss, sp, sq = [], [], [], []
        for c1, c2 in pairs:
            mask = (y_full == c1) | (y_full == c2)
            Xp = Xf[mask]
            yp = (y_full[mask] == c2).astype(int)
            d = Xp.shape[1]; n = Xp.shape[0]
            rs = int(Xp.getnnz(axis=1).max())
            cs = int(Xp.getnnz(axis=0).max())
            sparsity = max(rs, cs)

            ss.append(d); sp.append(Xp.getnnz())
            sq.append(2 * np.ceil(np.log2(n + 2 * d))
                      + np.ceil(np.log2(sparsity + 1)) + 4)

            clf = RidgeClassifier(random_state=42, alpha=200.0,
                                  solver="auto", class_weight="balanced")
            scores = cross_val_score(clf, Xp, yp, cv=5)
            accs.append(scores.mean())

        res["min_samples"].append(int(ms))
        res["space_streaming"].append(float(np.mean(ss)))
        res["space_sparse"].append(float(np.mean(sp)))
        res["space_quantum"].append(float(np.mean(sq)))
        res["accuracies_mean"].append(float(np.mean(accs)))
        res["accuracies_std"].append(float(np.std(accs) / np.sqrt(len(accs))))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="es_size_vs_accuracy.json")
    args = ap.parse_args()
    print("Running EuroSAT-MS Hard-Pair Classification Analysis...")
    r = get_results()
    keys = ["streaming", "sparse", "quantum"]
    out = {
        "dataset": "EuroSAT-MS (Sentinel-2)",
        "pairs": r["pairs"], "n_pairs": len(r["pairs"]),
        "raw_data_by_min_samples": {},
    }
    for i, ms in enumerate(r["min_samples"]):
        ms_str = str(ms)
        out["raw_data_by_min_samples"][ms_str] = {}
        for k in keys:
            out["raw_data_by_min_samples"][ms_str][k] = {
                "space": r[f"space_{k}"][i],
                "accuracy_mean": r["accuracies_mean"][i],
                "accuracy_sem": r["accuracies_std"][i],
            }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
