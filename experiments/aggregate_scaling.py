"""§5 Exp 2 scaling-study aggregator.

Reads all per-seed results from `experiments/results/scaling/n{size}/` and produces
a per-model scaling curve: ACC mean ± 95% bootstrap CI vs samples-per-class.

Output:
    experiments/results/exp2_scaling.json    — raw aggregated numbers
    experiments/results/exp2_scaling.md      — Markdown table + scaling-curve text plot

Per the research plan §5 Exp 2 narrative:
    Sample-efficient claim (I5): QSKA's degradation slope when N shrinks should
    be flatter than capacity-anchor models. Param-efficiency at each N: QSKA's
    ACC at the same N as ViT/Papa, given QSKA has 2× fewer params.

Usage:
    python experiments/aggregate_scaling.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

_PROJ_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from specqvit.stats import bootstrap_ci, paired_permutation_test


# Per plan §4.X.3 role classification (post-2026-04-28 fairness fix):
PEER_MODELS = ["qska_hybrid", "vit", "papa_hqvit", "cherrat_qvit", "qnn4eo"]
ANCHOR_MODELS = ["resnet18", "resnet50"]
ABLATION_MODELS = ["qska", "qska_no_entanglement", "dequant"]
# C1 anchor for pairwise comparison: QSKA-Hybrid is the main C1 model post-pivot
C1_MODEL = "qska_hybrid"


def load_size_dir(d: Path) -> Dict[int, Dict]:
    """Return {seed_int: {model: {test_acc, test_macro_f1, test_auc, ...}}}."""
    out: Dict[int, Dict] = {}
    for p in sorted(d.glob("seed_*.json")):
        with open(p) as f:
            data = json.load(f)
        out[int(data["seed"])] = data["models"]
    return out


def summarise(scaling_root: Path):
    sizes_dirs = sorted(scaling_root.glob("n*"), key=lambda p: int(p.name[1:]))
    sizes = [int(d.name[1:]) for d in sizes_dirs]
    if not sizes:
        print(f"[FAIL] no n*/ subdirs in {scaling_root}")
        return None

    # results[model][size] = list of test_acc across seeds
    all_models = set()
    raw: Dict[str, Dict[int, List[float]]] = {}
    raw_auc: Dict[str, Dict[int, List[float]]] = {}
    for size, d in zip(sizes, sizes_dirs):
        per_seed = load_size_dir(d)
        for seed, models in per_seed.items():
            for m, r in models.items():
                if r.get("error") is not None:
                    continue
                acc = r.get("test_acc", float("nan"))
                auc = r.get("test_auc", float("nan"))
                if np.isnan(acc):
                    continue
                all_models.add(m)
                raw.setdefault(m, {}).setdefault(size, []).append(acc)
                raw_auc.setdefault(m, {}).setdefault(size, []).append(auc)

    # Stable model order: peers (C1 first) → ablations → anchors
    models = (
        [m for m in PEER_MODELS if m in all_models]
        + [m for m in ABLATION_MODELS if m in all_models]
        + [m for m in ANCHOR_MODELS if m in all_models]
        + [m for m in sorted(all_models)
           if m not in PEER_MODELS + ABLATION_MODELS + ANCHOR_MODELS]
    )

    summary = {"sizes": sizes, "models": models, "data": {}}
    for m in models:
        per_size = {}
        for size in sizes:
            vals = np.array(raw.get(m, {}).get(size, []))
            aucs = np.array(raw_auc.get(m, {}).get(size, []))
            if len(vals) == 0:
                per_size[size] = {"n": 0}
                continue
            mean_a, lo_a, hi_a = bootstrap_ci(vals)
            mean_u, lo_u, hi_u = bootstrap_ci(aucs)
            per_size[size] = {
                "n": len(vals),
                "acc_mean": float(mean_a),
                "acc_ci": [float(lo_a), float(hi_a)],
                "acc_values": vals.tolist(),
                "auc_mean": float(mean_u),
                "auc_ci": [float(lo_u), float(hi_u)],
                "auc_values": aucs.tolist(),
            }
        summary["data"][m] = per_size

    return summary


def render_md(summary: Dict) -> str:
    sizes = summary["sizes"]
    models = summary["models"]
    out = []
    out.append("# §5 Experiment 2 — Scaling Study (m-EuroSAT 13-band)\n")
    out.append("**Sample-efficiency curves: test ACC vs samples/class.** "
               f"Sizes evaluated: {sizes}. Per-cell value: mean ± 95% bootstrap CI across seeds.\n")
    out.append("## ACC scaling table\n")
    header = "| Model | role | " + " | ".join(f"n={s}/class" for s in sizes) + " |"
    sep = "|" + "---|" * (2 + len(sizes))
    out.append(header)
    out.append(sep)
    for m in models:
        if m in PEER_MODELS:
            role = "peer"
        elif m in ANCHOR_MODELS:
            role = "anchor"
        elif m in ABLATION_MODELS:
            role = "ablation"
        else:
            role = "?"
        row = f"| {m} | {role} |"
        for s in sizes:
            cell = summary["data"][m].get(s, {})
            if cell.get("n", 0) == 0:
                row += " — |"
            else:
                row += (
                    f" {cell['acc_mean']:.3f} "
                    f"[{cell['acc_ci'][0]:.3f}, {cell['acc_ci'][1]:.3f}] |"
                )
        out.append(row)
    out.append("")

    out.append("## AUC scaling table\n")
    out.append(header)
    out.append(sep)
    for m in models:
        if m in PEER_MODELS:
            role = "peer"
        elif m in ANCHOR_MODELS:
            role = "anchor"
        elif m in ABLATION_MODELS:
            role = "ablation"
        else:
            role = "?"
        row = f"| {m} | {role} |"
        for s in sizes:
            cell = summary["data"][m].get(s, {})
            if cell.get("n", 0) == 0:
                row += " — |"
            else:
                row += (
                    f" {cell['auc_mean']:.3f} "
                    f"[{cell['auc_ci'][0]:.3f}, {cell['auc_ci'][1]:.3f}] |"
                )
        out.append(row)
    out.append("")

    # Sample-efficiency degradation: ACC@500 − ACC@50 per model
    if 50 in sizes and 500 in sizes:
        out.append("## Degradation @50/class vs @500/class (ACC drop when data shrinks 10×)\n")
        out.append("| Model | role | ACC@500 | ACC@50 | drop | drop / ACC@500 (relative) |")
        out.append("|---|---|---|---|---|---|")
        for m in models:
            d = summary["data"][m]
            if d.get(50, {}).get("n", 0) == 0 or d.get(500, {}).get("n", 0) == 0:
                continue
            a500 = d[500]["acc_mean"]
            a50 = d[50]["acc_mean"]
            drop = a500 - a50
            rel = drop / max(a500, 1e-6)
            if m in PEER_MODELS:
                role = "peer"
            elif m in ANCHOR_MODELS:
                role = "anchor"
            elif m in ABLATION_MODELS:
                role = "ablation"
            else:
                role = "?"
            out.append(
                f"| {m} | {role} | {a500:.3f} | {a50:.3f} | {drop:+.3f} | {rel:+.3f} |"
            )
        out.append("")
        out.append("Lower drop = more sample-efficient (parameter-efficient narrative I5). "
                    "Smaller relative drop = the model retains a larger fraction of its full-data "
                    "performance when data is scarce.")
    out.append("")

    # Pairwise C1 (qska_hybrid) vs each peer/ablation/anchor (paired permutation on ACC)
    if C1_MODEL in summary["data"]:
        out.append(f"## Pairwise {C1_MODEL} (C1 main) vs each model (paired permutation, ACC)\n")
        out.append(
            "Cherrat 2024 lineage compares: spatial-axis quantum (cherrat_qvit) vs "
            "spectral-axis quantum (qska_hybrid). The qska_hybrid_vs_cherrat_qvit row is "
            "the most direct C1 token-reframe head-to-head.\n"
        )
        out.append("| Comparison | role | " + " | ".join(f"n={s}" for s in sizes) + " |")
        out.append("|" + "---|" * (2 + len(sizes)))
        for m in models:
            if m == C1_MODEL:
                continue
            if m in PEER_MODELS:
                role = "peer"
            elif m in ANCHOR_MODELS:
                role = "anchor"
            elif m in ABLATION_MODELS:
                role = "ablation"
            else:
                role = "?"
            row = f"| {C1_MODEL}_vs_{m} | {role} |"
            for s in sizes:
                cd = summary["data"][C1_MODEL].get(s, {})
                md = summary["data"][m].get(s, {})
                if cd.get("n", 0) < 2 or md.get("n", 0) < 2:
                    row += " — |"
                    continue
                cv = np.array(cd["acc_values"])
                mv = np.array(md["acc_values"])
                if len(cv) != len(mv):
                    row += " — |"
                    continue
                p = paired_permutation_test(cv, mv)
                diff = float(cv.mean() - mv.mean())
                row += f" Δ={diff:+.3f}, p={p:.3f} |"
            out.append(row)
        out.append("")

    return "\n".join(out)


def main():
    scaling_root = _PROJ_ROOT / "experiments" / "results" / "scaling"
    if not scaling_root.is_dir():
        print(f"[FAIL] {scaling_root} does not exist; run run_scaling_study.py first")
        return

    summary = summarise(scaling_root)
    if summary is None:
        return

    json_path = _PROJ_ROOT / "experiments" / "results" / "exp2_scaling.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved: {json_path}")

    md_path = _PROJ_ROOT / "experiments" / "results" / "exp2_scaling.md"
    md = render_md(summary)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"Saved: {md_path}")
    print()
    print(md)


if __name__ == "__main__":
    main()
