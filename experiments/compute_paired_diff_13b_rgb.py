"""§5 Exp 3a paired-comparison aggregator: m-EuroSAT 13-band ↔ EuroSAT-RGB.

Reads per-seed results from `experiments/results/meurosat_13b/` (full Sentinel-2
13-band run) and `experiments/results/meurosat_rgb/` (RGB-only ablation), and
computes per-model paired differences (ACC_13b − ACC_RGB) with paired
permutation tests, Cohen's d, and CLES.

Per the plan §5 Exp 3a pre-registered prediction:
    QSKA and Compound show the largest positive 13b−RGB gap;
    classical baselines and Papa-HQViT show smaller or negative gaps.

A positive gap means the model exploits non-RGB spectral information; a near-zero
or negative gap means it does not. This is the cleanest spectral-mechanism test
(EuroSAT, identical resolution/classes/sample-size, only band count differs).

Usage:
    python experiments/compute_paired_diff_13b_rgb.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

_PROJ_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from specqvit.stats import (
    bootstrap_ci,
    cohens_d,
    cles,
    paired_permutation_test,
)


def load_per_seed(results_dir: Path) -> Dict[int, Dict]:
    """Load all seed_{seed}.json from a results directory.

    Returns a dict {seed_int: {model_name: {test_acc, test_macro_f1, test_auc, ...}}}
    """
    out: Dict[int, Dict] = {}
    for p in sorted(results_dir.glob("seed_*.json")):
        with open(p) as f:
            data = json.load(f)
        out[int(data["seed"])] = data["models"]
    return out


def main():
    res_root = _PROJ_ROOT / "experiments" / "results"
    res_13b = load_per_seed(res_root / "meurosat_13b")
    res_rgb = load_per_seed(res_root / "meurosat_rgb")

    if not res_13b or not res_rgb:
        print(f"[FAIL] missing results: 13b={list(res_13b)} rgb={list(res_rgb)}")
        return

    # Find seeds and models common to both
    common_seeds = sorted(set(res_13b) & set(res_rgb))
    if not common_seeds:
        print(f"[FAIL] no common seeds: 13b={list(res_13b)} rgb={list(res_rgb)}")
        return

    # Models present in BOTH runs across all common seeds
    models = sorted(
        set.intersection(*[set(res_13b[s]) for s in common_seeds]),
        key=lambda m: ["qska", "vit", "resnet18", "resnet50", "papa_hqvit",
                        "qnn4eo", "dequant", "no_entangle"].index(m)
        if m in ["qska", "vit", "resnet18", "resnet50", "papa_hqvit",
                  "qnn4eo", "dequant", "no_entangle"] else 99
    )

    print(f"§5 Exp 3a paired comparison: m-EuroSAT 13-band ↔ EuroSAT-RGB")
    print(f"  common seeds: {common_seeds}")
    print(f"  models: {models}")
    print()

    print("| Model | n | ACC_13b | ACC_RGB | Δ ACC (13b−RGB) | p-perm | Cohen's d | CLES |")
    print("|---|---|---|---|---|---|---|---|")
    summary = {}
    for m in models:
        acc_13b = []
        acc_rgb = []
        for s in common_seeds:
            r13 = res_13b[s].get(m, {})
            rrg = res_rgb[s].get(m, {})
            if r13.get("error") or rrg.get("error"):
                continue
            a13 = r13.get("test_acc", float("nan"))
            arg = rrg.get("test_acc", float("nan"))
            if np.isnan(a13) or np.isnan(arg):
                continue
            acc_13b.append(a13)
            acc_rgb.append(arg)
        if len(acc_13b) < 2:
            print(f"| {m} | {len(acc_13b)} | — | — | — | — | — | — |")
            summary[m] = {"n": len(acc_13b)}
            continue
        a13 = np.array(acc_13b)
        arg = np.array(acc_rgb)
        diff = a13 - arg
        m13, lo13, hi13 = bootstrap_ci(a13)
        mrg, lorg, hirg = bootstrap_ci(arg)
        mdiff, lodiff, hidiff = bootstrap_ci(diff)
        p = paired_permutation_test(a13, arg)
        d = cohens_d(a13, arg)
        cl = cles(a13, arg)
        print(
            f"| {m} | {len(a13)} | "
            f"{m13:.4f} [{lo13:.4f}, {hi13:.4f}] | "
            f"{mrg:.4f} [{lorg:.4f}, {hirg:.4f}] | "
            f"{mdiff:+.4f} [{lodiff:+.4f}, {hidiff:+.4f}] | "
            f"{p:.4f} | {d:+.3f} | {cl:.3f} |"
        )
        summary[m] = {
            "n": len(a13),
            "acc_13b_values": a13.tolist(),
            "acc_rgb_values": arg.tolist(),
            "acc_13b_mean": float(m13),
            "acc_rgb_mean": float(mrg),
            "diff_mean": float(mdiff),
            "diff_ci": [float(lodiff), float(hidiff)],
            "p_permutation": float(p),
            "cohens_d": float(d),
            "cles": float(cl),
        }

    # Save aggregated summary
    out_path = res_root / "exp3a_paired_13b_vs_rgb.json"
    with open(out_path, "w") as f:
        json.dump({"common_seeds": common_seeds, "summary": summary}, f, indent=2)
    print(f"\nSaved: {out_path}")

    # Pre-registered prediction check
    print()
    print("Pre-registered prediction (§5 Exp 3a):")
    print("  QSKA shows largest positive Δ (13b > RGB) — exploits spectral structure;")
    print("  classical baselines show smaller Δ; Papa-HQViT in between.")
    print()
    diffs = {m: summary[m]["diff_mean"] for m in summary if "diff_mean" in summary[m]}
    if diffs:
        ranked = sorted(diffs.items(), key=lambda x: -x[1])
        print(f"Observed Δ ranking (highest → lowest 13b advantage):")
        for m, d in ranked:
            print(f"    {m:15s}  Δ={d:+.4f}")


if __name__ == "__main__":
    main()
