"""§5 Exp 8 — Indian Pines hyperspectral scaling pilot (B=200 bands).

Goal: test whether the spectral-band-group token-reframe (QSKA-Hybrid C1)
gains over classical ViT as the spectral axis lengthens 13 → 200 bands.

Per Position Paper Option B: m-EuroSAT 13-band P2 pilot showed classical
ViT-Tiny* winning across all data scales. Hypothesis: at 200-band hyperspectral
data, the spectral axis is long enough that the spectral-attention substrate
matters more, and QSKA-Hybrid catches up or wins.

Pre-registered prediction: at Indian Pines 200-band 9×9-pixel patches:
  (a) If QSKA-Hybrid > ViT-Tiny (matched-param) by ≥ 3 ACC points consistently
      → Position Paper v0.2 B narrative: "spectral substrate scales with band count"
  (b) If QSKA-Hybrid ≈ ViT-Tiny → indeterminate; need more datasets
  (c) If QSKA-Hybrid < ViT-Tiny → spectral substrate doesn't help even at 200 bands
      → Position Paper Option A or C (concession-led / interpretability-only)

Standard HSI protocol: extract 9×9 spatial windows centred on each labeled
pixel; train on a small fraction (e.g. 5-20% per class) and test on the rest.
This is a much smaller training-set regime than EuroSAT — favours small models.

Models (matched at ~30-40k params for fair Indian Pines peer):
  qska_hybrid_ip      — QSKA-Hybrid G=10, d=4, L=4         ≈ 35k params
  qska_spectral_ip    — QSKA spectral-only G=10, d=4, L=4  ≈ 8k (ablation)
  vit_tiny_ip         — ViT-Tiny embed_dim=40, L=2          ≈ 37k (matched peer)
  cherrat_hybrid_ip   — Cherrat-QViT-Hybrid d=24, L=4       ≈ 30k (matched peer)
  papa_hqvit_ip       — Papa style 1-qubit head on ViT       ≈ 37k

Usage:
    python experiments/run_indianpines.py [--samples_per_class 50] [--seeds 42 1337 2024]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

_PROJ_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from specqvit.baselines import (
    CherratQViTSpec,
    CherratQViTSpecHybrid,
    PapaHQViT,
    ViTSmall,
)
from specqvit.data import (
    DATASET_CONFIGS,
    AugmentedDataset,
    FlipRot90Transform,
    IndianPinesDataset,
    stratified_split,
)
from specqvit.qska import QSKA, QSKAHybrid
from specqvit.stats import bootstrap_ci, cohens_d, paired_permutation_test
from specqvit.train import TrainConfig, train_full


# Indian Pines model factories — all configured for 200 bands, 9×9 windows, 16 classes
IP_CFG = DATASET_CONFIGS["indian-pines"]
IP_BAND_GROUPS = IP_CFG.band_groups  # G=10, sizes [20]*10

MODEL_FACTORIES_IP: Dict[str, Callable] = {
    # Main C1 model — QSKA-Hybrid with G=10 band-groups (one per ~20 bands)
    "qska_hybrid_ip": lambda: QSKAHybrid(
        num_bands=200, band_groups=IP_BAND_GROUPS, num_classes=16,
        image_size=9, patch_size=3, d=4, L=4,
    ),
    # Spectral-only ablation
    "qska_spectral_ip": lambda: QSKA(
        num_bands=200, band_groups=IP_BAND_GROUPS, num_classes=16,
        image_size=9, patch_size=3, d=4, L=4, fast_simulation=True,
    ),
    # Matched-param classical ViT (embed=40 to match QSKA-Hybrid embed=G*d=40)
    "vit_tiny_ip": lambda: ViTSmall(
        num_bands=200, num_classes=16, image_size=9, patch_size=3,
        embed_dim=40, num_heads=4, num_layers=2,
    ),
    # Cherrat-QViT spatial-axis quantum (d=16 default, smaller than QSKA-Hybrid embed)
    "cherrat_qvit_ip": lambda: CherratQViTSpec(
        num_bands=200, num_classes=16, image_size=9, patch_size=3,
        d=16, L=4, circuit_family="butterfly", use_class_token=True,
    ),
    # Cherrat-Hybrid (spatial quantum + classical spatial MSA)
    "cherrat_qvit_hybrid_ip": lambda: CherratQViTSpecHybrid(
        num_bands=200, num_classes=16, image_size=9, patch_size=3,
        d=16, L=4, circuit_family="butterfly", use_class_token=True,
        num_heads=2, mlp_ratio=2.0,
    ),
    # Papa-style 1-qubit head on classical ViT (embed=40 matched)
    "papa_hqvit_ip": lambda: PapaHQViT(
        num_bands=200, num_classes=16, image_size=9, patch_size=3,
        embed_dim=40, num_heads=4, num_layers=2,
    ),
    # ===== Architectural-confound controls (added 2026-04-27) =====
    # User concern: ViT-Tiny (L=2 h=4) vs QSKA-Hybrid (L=4 h=2 + per-band-group
    # proj/MLP + spectral attn) differ on too many axes for clean attribution.
    # These two controls allow a 3-way decomposition:
    #   QSKA-Hybrid                vs vit_l4_h2_ip       → joint vs per-band-group proj/MLP
    #   QSKA-Hybrid                vs qska_no_spectral   → spectral attention contribution
    #   qska_no_spectral           vs vit_l4_h2_ip       → per-band-group proj+MLP only
    "vit_l4_h2_ip": lambda: ViTSmall(
        num_bands=200, num_classes=16, image_size=9, patch_size=3,
        embed_dim=40, num_heads=2, num_layers=4,
    ),  # Matches QSKA-Hybrid IP L=4 / h=2 / embed=40
    "qska_hybrid_no_spectral_ip": lambda: QSKAHybrid(
        num_bands=200, band_groups=IP_BAND_GROUPS, num_classes=16,
        image_size=9, patch_size=3, d=4, L=4, num_heads=2,
        enable_spectral_attn=False,
    ),  # Same arch as qska_hybrid_ip but spectral attn disabled
    # User-proposed 2026-04-30 control: free 4x4 Linear V/W in the spectral
    # path (replaces butterfly Q.O.L.). Tests whether the structured-orthogonal
    # inductive bias matters vs an unconstrained learnable map.
    "qska_hybrid_linear_ip": lambda: QSKAHybrid(
        num_bands=200, band_groups=IP_BAND_GROUPS, num_classes=16,
        image_size=9, patch_size=3, d=4, L=4, num_heads=2,
        spectral_attn_type="linear",
    ),
    # User-proposed 2026-04-30 strict-fairness redesign: all peer models within
    # ~3% of qska_hybrid_ip's 35,072 params. Original cherrat_qvit_hybrid_ip is
    # at 14,944 params (0.43x) — too small, gives it a low-data advantage that
    # confounds the C1 head-to-head. cherrat_qvit_hybrid_fat_ip grows to ~35k
    # via d=16 -> d=32, L=4 -> L=2, mlp_ratio=2.0 -> 4.0.
    "cherrat_qvit_hybrid_fat_ip": lambda: CherratQViTSpecHybrid(
        num_bands=200, num_classes=16, image_size=9, patch_size=3,
        d=32, L=2, circuit_family="butterfly", use_class_token=True,
        num_heads=2, mlp_ratio=4.0,
    ),  # 35,168 params (1.003x qska_hybrid_ip)
}

# Override vit_l4_h2_ip with strictly param-matched design (was 64,096 params,
# 1.83x — too big, confounds depth/heads ablation with capacity advantage).
# New: embed=28, L=4, h=2 -> 34,720 params (0.99x qska_hybrid_ip).
MODEL_FACTORIES_IP["vit_l4_h2_ip"] = lambda: ViTSmall(
    num_bands=200, num_classes=16, image_size=9, patch_size=3,
    embed_dim=28, num_heads=2, num_layers=4,
)

DEFAULT_MODELS_IP = ["qska_hybrid_ip", "vit_tiny_ip", "cherrat_qvit_hybrid_ip", "papa_hqvit_ip", "qska_spectral_ip"]
DEFAULT_SEEDS = [42, 1337, 2024]


@torch.no_grad()
def compute_oa_macro_f1(model, loader, device, num_classes):
    """Overall accuracy + macro-F1 (HSI standard reporting)."""
    model.eval()
    preds, labels = [], []
    for x, y in loader:
        x = x.to(device); y = y.to(device)
        logits = model(x)
        p = logits.argmax(dim=-1)
        preds.append(p.cpu().numpy())
        labels.append(y.cpu().numpy())
    preds = np.concatenate(preds)
    labels = np.concatenate(labels)
    oa = float((preds == labels).mean())
    f1s = []
    for c in range(num_classes):
        tp = ((preds == c) & (labels == c)).sum()
        fp = ((preds == c) & (labels != c)).sum()
        fn = ((preds != c) & (labels == c)).sum()
        prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12) if (prec + rec) > 0 else 0
        f1s.append(f1)
    macro_f1 = float(np.mean(f1s))
    return oa, macro_f1


def stratified_subsample_balanced(labels: np.ndarray, samples_per_class: int, seed: int) -> np.ndarray:
    """Take up to `samples_per_class` indices per class. For classes with fewer
    examples, take all (HSI Indian Pines has class 9 'Oats' with only 20 pixels)."""
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(labels):
        idxs = np.where(labels == c)[0]
        rng.shuffle(idxs)
        keep.extend(idxs[:samples_per_class].tolist())
    return np.array(sorted(keep))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--models", type=str, nargs="+", default=DEFAULT_MODELS_IP,
                        choices=list(MODEL_FACTORIES_IP.keys()))
    parser.add_argument("--samples_per_class", type=int, nargs="+", default=[10, 30, 50, 100],
                        help="Training pixels per class. HSI standard small-data regime.")
    parser.add_argument("--data_root", type=str, default="data/raw")
    parser.add_argument("--output_dir", type=str, default="experiments/results/indianpines")
    parser.add_argument("--quick", action="store_true",
                        help="Smoke: 1 seed, 10 epochs, 1 size, 2 models")
    args = parser.parse_args()

    if args.quick:
        args.epochs = 10
        args.seeds = [42]
        args.models = ["qska_hybrid_ip", "vit_tiny_ip"]
        args.samples_per_class = [30]

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"§5 Exp 8 — Indian Pines hyperspectral scaling pilot")
    print(f"  device={device} epochs={args.epochs} batch={args.batch_size}")
    print(f"  models={args.models}")
    print(f"  samples/class={args.samples_per_class} seeds={args.seeds}")
    print()

    # Load full Indian Pines once (~10249 labeled pixels)
    print("Loading Indian Pines...")
    base_ds = IndianPinesDataset(root=args.data_root, window_size=9, normalise="global_per_band")
    labels = base_ds.get_labels()
    print(f"  {len(base_ds)} labeled pixels, {base_ds.num_classes} classes")
    print(f"  per-class counts: {np.bincount(labels).tolist()}")
    print()

    all_results = []
    for size in args.samples_per_class:
        print(f"=== samples/class = {size} ===")
        for seed in args.seeds:
            torch.manual_seed(seed); np.random.seed(seed)
            # Stratified subsample for training; remainder for test (val from train)
            train_idx_all = stratified_subsample_balanced(labels, size, seed=seed)
            # 80/20 train/val from the subsampled set; test is everything else (held-out)
            n_keep = len(train_idx_all)
            shuffle = np.random.default_rng(seed + 1).permutation(n_keep)
            train_idx = train_idx_all[shuffle[: int(0.8 * n_keep)]]
            val_idx = train_idx_all[shuffle[int(0.8 * n_keep) :]]
            test_idx = np.array([i for i in range(len(labels)) if i not in set(train_idx_all.tolist())])

            # Augmentation: flip+rot90 only (preserve spectral content)
            train_ds = AugmentedDataset(Subset(base_ds, train_idx.tolist()),
                                          [FlipRot90Transform(seed=seed + 2)])
            val_ds = AugmentedDataset(Subset(base_ds, val_idx.tolist()), [])
            test_ds = AugmentedDataset(Subset(base_ds, test_idx.tolist()), [])

            train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
            val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
            test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

            cfg = TrainConfig(num_epochs=args.epochs, lr=args.lr, weight_decay=1e-4,
                              batch_size=args.batch_size, warmup_epochs=5,
                              early_stop_patience=15, seed=seed)

            for model_name in args.models:
                print(f"  seed={seed} | {model_name} ", end="", flush=True)
                torch.manual_seed(seed); np.random.seed(seed)
                model = MODEL_FACTORIES_IP[model_name]()
                n_params = sum(p.numel() for p in model.parameters())

                t0 = time.time()
                try:
                    res = train_full(model, train_loader, val_loader, test_loader,
                                      num_classes=16, config=cfg, device=str(device), verbose=False)
                    oa, mf1 = compute_oa_macro_f1(model, test_loader, device, 16)
                    print(f"params={n_params} OA={oa:.4f} mF1={mf1:.4f} wall={time.time()-t0:.0f}s")
                    all_results.append({
                        "size": size, "seed": seed, "model": model_name,
                        "n_params": n_params, "test_oa": oa, "test_macro_f1": mf1,
                        "test_acc_train_full": res.test_accuracy,
                        "best_epoch": res.best_epoch, "wall_clock_s": time.time() - t0,
                    })
                except Exception as e:
                    print(f"FAIL: {type(e).__name__}: {str(e)[:80]}")
                    all_results.append({"size": size, "seed": seed, "model": model_name,
                                          "error": str(e)})

    # Save raw + simple summary
    out_path = os.path.join(args.output_dir, f"raw_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved: {out_path}")

    # Print scaling table per (size, model)
    print()
    print("=" * 70)
    print("Aggregate (mean OA across seeds)")
    print("=" * 70)
    print(f"{'size':>6} | " + " | ".join(f"{m:>22s}" for m in args.models))
    print("-" * (8 + len(args.models) * 25))
    for size in args.samples_per_class:
        row = [f"{size:>6}"]
        for m in args.models:
            ms = [r for r in all_results if r.get("size") == size and r.get("model") == m and "error" not in r]
            if ms:
                oa = np.mean([r["test_oa"] for r in ms])
                cell = f"{oa:.3f} (n={len(ms)})"
                row.append(f"{cell:>22s}")
            else:
                row.append(f"{'—':>22s}")
        print(" | ".join(row))


if __name__ == "__main__":
    main()
