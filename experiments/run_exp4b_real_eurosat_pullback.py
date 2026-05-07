"""§5 Experiment 4b — Real m-EuroSAT class-conditioned pullback analysis.

Per the research plan §5 Exp 4 sub-experiment 4b:
    Compute G_x^(c) per EuroSAT class on 50 test samples per class, average,
    extract effective rank and top-3 eigenvectors, project onto band-groups.
    → Fig 4a synthetic validation scatter, Fig 4b EuroSAT class-conditioned
    effective-rank bar chart, Fig 5 per-class top-eigenvector heatmap.

This is gated by §5 Exp 4a synthetic gate (passed 2026-04-28 with Phase 2b
integrated gradients, 6/6 classes Spearman ρ > 0.7). Phase 3 (proper QFIM via
PennyLane qml.metric_tensor) is a P3 refinement; here we use the validated
Phase 2b IG-based F_x^(c) classical empirical Fisher.

Per the cross-check protocol: real EuroSAT has no ground-truth signature, so
we instead validate using **Sentinel-2 spectral physics**:
    - Vegetation classes (AnnualCrop, Forest, HerbaceousVegetation, PermanentCrop,
      Pasture) should weight Red-edge (B5,B6,B7) + NIR (B8,B8A) heavily
    - Water bodies (River, SeaLake) should weight NIR + SWIR (water absorbs)
    - Built-up classes (Highway, Industrial, Residential) should weight SWIR
      (B11,B12 distinguishes asphalt/concrete from vegetation)

If the recovered importance maps roughly match these physics-based predictions,
C2 interpretability is corroborated on real data.

Usage:
    python experiments/run_exp4b_real_eurosat_pullback.py [--epochs 50]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

_PROJ_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from specqvit.data import (
    AugmentedDataset,
    EuroSATMSDataset,
    FlipRot90Transform,
    PerBandZScore,
    compute_per_band_stats,
    stratified_split,
)
from specqvit.qfim_analysis import (
    F_x_integrated_gradients_class,
    top_eigenvec_band_group_importance,
)
from specqvit.qska import QSKAHybrid, SENTINEL2_BAND_GROUPS_13
from specqvit.train import TrainConfig, train_full


# EuroSAT class names (matches EuroSATMSDataset.LABEL_MAP order)
EUROSAT_CLASSES = [
    "AnnualCrop",          # 0 — vegetation
    "Forest",              # 1 — vegetation
    "HerbaceousVegetation",# 2 — vegetation
    "Highway",             # 3 — built-up (asphalt)
    "Industrial",          # 4 — built-up
    "Pasture",             # 5 — vegetation
    "PermanentCrop",       # 6 — vegetation
    "Residential",         # 7 — built-up
    "River",               # 8 — water
    "SeaLake",             # 9 — water
]

# CORRECTED Sentinel-2 band-group physics (post-2026-04-28 .tif band-order verification).
# Actual ESA-standard band order in EuroSAT MS .tif files:
#   idx: 0    1    2    3    4    5    6    7    8     9    10    11    12
#   band: B01  B02  B03  B04  B05  B06  B07  B08  B08A  B09  B10   B11   B12
#   nm:   443  490  560  665  704  740  783  842  865   945  1374  1610  2190
#
# So `SENTINEL2_BAND_GROUPS_13 = [[0,1,2], [3,4,5], [6,7], [8,9,10,11,12]]` actually maps to:
#   Group 0: B01,B02,B03 = coastal aerosol + blue + green  (NOT "B2,B3,B4" as labelled in qska.py comment)
#   Group 1: B04,B05,B06 = red + early red-edge (RE1, RE2)
#   Group 2: B07,B08    = late red-edge (RE3) + NIR plateau
#   Group 3: B08A,B09,B10,B11,B12 = NIR_narrow + water-vapour + cirrus + SWIR1 + SWIR2
#
# This matters for physics priors. Vegetation has its GREEN PEAK at B03 (560 nm) inside
# Group 0, not the textbook "Red-edge + NIR" only. Water absorbs NIR strongly (B07 onward
# in Group 2) AND SWIR (Group 3). Built-up has high visible reflectance (Group 0) and
# variable SWIR (Group 3) by material.
PHYSICS_PRIOR = {
    "AnnualCrop":          [1, 1, 1, 0],   # green peak (G0) + red-edge (G1+G2) — vegetation
    "Forest":              [1, 1, 1, 0],   # same
    "HerbaceousVegetation":[1, 1, 1, 0],   # same; SWIR also possible (leaf moisture)
    "Highway":             [1, 0, 0, 1],   # asphalt darker visible + SWIR signature
    "Industrial":          [1, 0, 0, 1],   # bright urban + SWIR material differences
    "Pasture":             [1, 1, 1, 0],   # vegetation green peak
    "PermanentCrop":       [1, 1, 1, 0],   # vegetation
    "Residential":         [1, 0, 0, 1],   # urban brightness + SWIR
    "River":               [0, 0, 1, 1],   # water absorbs NIR (G2) + SWIR (G3)
    "SeaLake":             [0, 0, 1, 1],   # water (deep)
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--subsample", type=int, default=500,
                        help="Samples per class (use full=0 for all 27000)")
    parser.add_argument("--n_test_samples_per_class", type=int, default=20,
                        help="Test samples per class for IG computation")
    parser.add_argument("--ig_steps", type=int, default=32)
    parser.add_argument("--data_root", type=str, default="data/raw/EuroSATallBands")
    parser.add_argument("--output", type=str,
                        default="experiments/results/exp4b_real_eurosat_pullback.json")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"§5 Exp 4b: real m-EuroSAT pullback analysis (Phase 2b IG-based F_x)")
    print(f"  device={device} epochs={args.epochs} samples/class={args.subsample}")
    print(f"  ig_steps={args.ig_steps} test_samples/class={args.n_test_samples_per_class}")
    print()

    # Load EuroSAT
    print("Loading EuroSAT MS dataset...")
    base_dataset = EuroSATMSDataset(root=args.data_root)
    labels = base_dataset.get_labels()
    num_classes = 10
    num_bands = 13
    image_size = 64
    print(f"  {len(base_dataset)} samples, {num_classes} classes")

    # Subsample
    if args.subsample > 0:
        rng = np.random.default_rng(0)
        keep_idx = []
        for c in range(num_classes):
            cls_idx = np.where(labels == c)[0]
            rng.shuffle(cls_idx)
            keep_idx.extend(cls_idx[:args.subsample].tolist())
        keep_idx = np.array(sorted(keep_idx))
        base_dataset.samples = [base_dataset.samples[i] for i in keep_idx]
        labels = labels[keep_idx]
        print(f"  [subsample] kept {len(base_dataset)} ({args.subsample}/class)")

    # Split + normalise
    train_idx, val_idx, test_idx = stratified_split(
        labels, train_frac=0.8, val_frac=0.1, test_frac=0.1, seed=args.seed
    )
    stats_subset = Subset(base_dataset, train_idx[:200].tolist())
    mean, std = compute_per_band_stats(stats_subset, num_samples=200)
    normaliser = PerBandZScore(mean, std)

    train_ds = AugmentedDataset(Subset(base_dataset, train_idx.tolist()),
                                  [normaliser, FlipRot90Transform(seed=args.seed + 1)])
    val_ds = AugmentedDataset(Subset(base_dataset, val_idx.tolist()), [normaliser])
    test_ds = AugmentedDataset(Subset(base_dataset, test_idx.tolist()), [normaliser])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    # Train QSKA-Hybrid
    model = QSKAHybrid(num_bands=num_bands, num_classes=num_classes,
                       image_size=image_size, d=4)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nTraining QSKAHybrid (params={n_params}) for {args.epochs} epochs...")
    cfg = TrainConfig(num_epochs=args.epochs, lr=args.lr, weight_decay=1e-4,
                      batch_size=args.batch_size, warmup_epochs=5,
                      early_stop_patience=10, seed=args.seed)
    t0 = time.time()
    result = train_full(model, train_loader, val_loader, test_loader,
                        num_classes=num_classes, config=cfg,
                        device=str(device), verbose=False)
    print(f"  Train done in {time.time()-t0:.1f}s — test ACC={result.test_accuracy:.4f}")
    print()

    # Move to CPU for IG (avoids device transfer per step inside autograd)
    model = model.cpu()
    model.eval()

    band_groups = SENTINEL2_BAND_GROUPS_13

    # Per-class IG-based pullback
    print(f"Computing per-class integrated-gradients F_x^(c) on test split...")
    per_class_results = []
    for c in range(num_classes):
        # test_idx is the array of indices into base_dataset that are in the test split
        c_test_indices = [int(ci) for ci in test_idx if labels[ci] == c][:args.n_test_samples_per_class]
        c_samples_list = []
        for ci in c_test_indices:
            x_raw, _ = base_dataset[ci]
            x_norm = normaliser(x_raw)
            c_samples_list.append(x_norm)
        c_samples = torch.stack(c_samples_list, dim=0)

        t1 = time.time()
        F_x = F_x_integrated_gradients_class(model, c_samples, c,
                                              n_steps=args.ig_steps, device="cpu")
        importance, eigvals, top_v = top_eigenvec_band_group_importance(
            F_x.float(), band_groups, num_top=1
        )
        elapsed = time.time() - t1

        # Effective rank: count of eigenvalues > 1% of max
        max_ev = max(eigvals.max(), 1e-12)
        eff_rank = int(np.sum(eigvals > 0.01 * max_ev))

        class_name = EUROSAT_CLASSES[c]
        physics = PHYSICS_PRIOR.get(class_name, [None] * 4)
        # Spearman ρ vs physics prior (if all 0/1)
        from scipy.stats import spearmanr
        if all(p in (0, 1) for p in physics):
            rho, _ = spearmanr(importance, np.array(physics, dtype=float))
            rho = float(rho)
        else:
            rho = float("nan")

        print(f"  class {c} {class_name:22s}: importance={np.round(importance, 3).tolist()}  "
              f"physics={physics}  ρ={rho:+.3f}  eff_rank={eff_rank}  ({elapsed:.1f}s)")

        per_class_results.append({
            "class": c,
            "class_name": class_name,
            "importance": importance.tolist(),
            "physics_prior": physics,
            "spearman_rho_vs_physics": rho,
            "top_eigenvector": top_v.tolist(),
            "eigenvalues_top10": eigvals[-10:].tolist(),
            "effective_rank": eff_rank,
            "elapsed_s": elapsed,
        })

    # Aggregate physics agreement
    rhos = [r["spearman_rho_vs_physics"] for r in per_class_results
             if not np.isnan(r["spearman_rho_vs_physics"])]
    n_pos = sum(1 for r in rhos if r > 0)
    n_strong = sum(1 for r in rhos if r > 0.7)

    print()
    print("=" * 72)
    print("§5 Exp 4b real m-EuroSAT pullback verdict (Phase 2b IG)")
    print("=" * 72)
    print(f"  Mean Spearman ρ (importance vs physics prior): "
          f"{np.mean(rhos):+.3f} (median {np.median(rhos):+.3f})")
    print(f"  Classes with ρ > 0:    {n_pos} / {len(rhos)}")
    print(f"  Classes with ρ > 0.7:  {n_strong} / {len(rhos)}")
    if n_pos >= 7:  # 7/10 majority physics agreement
        print(f"  [PHYSICS-AGREEMENT] majority of classes agree with Sentinel-2 spectral physics. "
              f"C2 interpretability narrative is corroborated on real EuroSAT.")
        physics_pass = True
    else:
        print(f"  [PHYSICS-PARTIAL] only {n_pos}/{len(rhos)} classes agree with priors. "
              f"Either (a) priors are over-simplified, (b) IG is missing structure, "
              f"or (c) QSKA learned non-physical shortcuts. Investigate before claim.")
        physics_pass = False

    output = {
        "experiment": "§5 Exp 4b real m-EuroSAT pullback (Phase 2b IG-based F_x)",
        "model": "QSKAHybrid",
        "model_params": n_params,
        "test_acc_eurosat": result.test_accuracy,
        "epochs": args.epochs,
        "seed": args.seed,
        "subsample_per_class": args.subsample,
        "ig_steps": args.ig_steps,
        "n_test_samples_per_class": args.n_test_samples_per_class,
        "per_class": per_class_results,
        "mean_rho_vs_physics": float(np.mean(rhos)) if rhos else None,
        "median_rho_vs_physics": float(np.median(rhos)) if rhos else None,
        "n_classes_rho_positive": n_pos,
        "n_classes_rho_above_0p7": n_strong,
        "physics_agreement_pass": physics_pass,
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Saved: {args.output}")


if __name__ == "__main__":
    main()
