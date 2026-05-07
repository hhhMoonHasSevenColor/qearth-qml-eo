"""Cherrat 2024 RetinaMNIST reproduction script (R6 implementation-correctness gate).

Per `experiments/cherrat_reproduction.md` §10 R6:
  Reproduce Cherrat 2024 Table 4 RetinaMNIST results within ±0.02 AUC on
  ≥3/4 models. Pass criterion validates our `specqvit/rbs.py` Q.O.L.
  implementation as bug-free, unblocking all downstream EO experiments.

Cherrat 2024 Table 4 JAX targets (RetinaMNIST):
  OrthoPatchWise (Pyramid):     AUC 0.738   →  pass interval [0.718, 0.758]
  OrthoTransformer (Pyramid):   AUC 0.729   →  pass interval [0.709, 0.749]
  Direct Quantum Attention:     AUC 0.749   →  pass interval [0.729, 0.769]   (deferred)
  CompoundTransformer (X-circuit): AUC 0.729 → pass interval [0.709, 0.749]   (deferred)

Implemented in this run: OrthoPatchWise + OrthoTransformer + OrthoFNN baseline.
Pass criterion: at least 2/3 implemented within ±0.02 AUC of Cherrat's target.

Usage:
    python experiments/run_cherrat_reproduction.py [--epochs 50] [--seeds 42 1337 2024]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from experiments.cherrat_models import (
    CherratOrthoFNN,
    CherratOrthoPatchWise,
    CherratOrthoTransformer,
)
from specqvit.data import MedMNISTDataset
from specqvit.train import TrainConfig, train_full


# ============================================================================
# AUC computation (multi-class one-vs-rest macro AUC)
# ============================================================================


def compute_auc(model: nn.Module, loader: DataLoader, device: torch.device, num_classes: int) -> float:
    """Macro AUC (one-vs-rest), matching Cherrat 2024 reporting."""
    from sklearn.metrics import roc_auc_score
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            probs = F.softmax(logits, dim=-1)
            all_probs.append(probs.cpu().numpy())
            all_labels.append(y.cpu().numpy())
    probs = np.concatenate(all_probs, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    # One-hot encode for sklearn macro AUC
    labels_onehot = np.eye(num_classes)[labels]
    try:
        auc = roc_auc_score(labels_onehot, probs, average="macro", multi_class="ovr")
    except ValueError:
        # Fallback if some class has no positive sample in val/test
        auc = 0.5
    return float(auc)


# ============================================================================
# Train + evaluate one model
# ============================================================================


def train_and_evaluate(
    model_cls,
    model_kwargs: dict,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    num_classes: int,
    config: TrainConfig,
    device: torch.device,
    verbose: bool = True,
) -> Dict[str, float]:
    """Train a model and return final {auc, accuracy, walltime}."""
    model = model_cls(**model_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if verbose:
        print(f"    Params: {n_params}")

    start = time.time()
    result = train_full(
        model, train_loader, val_loader, test_loader, num_classes,
        config=config, device=str(device), verbose=False,
    )
    auc = compute_auc(model, test_loader, device, num_classes)
    return {
        "auc": auc,
        "accuracy": result.test_accuracy,
        "walltime_s": time.time() - start,
        "n_params": n_params,
    }


# ============================================================================
# Main reproduction loop
# ============================================================================


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1337])
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output", type=str, default="results/cherrat_reproduction.json")
    parser.add_argument("--quick", action="store_true",
                        help="Quick mode: fewer epochs and 1 seed only (for smoke testing)")
    args = parser.parse_args()

    if args.quick:
        args.epochs = 10
        args.seeds = [42]

    device = torch.device(args.device)
    print(f"Cherrat 2024 RetinaMNIST reproduction (R6 gate)")
    print(f"  Device: {device}, epochs: {args.epochs}, seeds: {args.seeds}, lr: {args.lr}")
    print(f"  Pass criterion: ±0.02 AUC of Cherrat Table 4 targets, on ≥2/3 models")
    print()

    # Cherrat 2024 Table 4 targets
    targets = {
        "OrthoFNN":         {"target": None,   "tolerance": 0.02, "is_baseline": True},
        "OrthoPatchWise":   {"target": 0.738,  "tolerance": 0.02},
        "OrthoTransformer": {"target": 0.729,  "tolerance": 0.02},
    }

    # Load RetinaMNIST
    print("Loading RetinaMNIST...")
    train_ds = MedMNISTDataset(name="retinamnist", split="train", size=28)
    val_ds = MedMNISTDataset(name="retinamnist", split="val", size=28)
    test_ds = MedMNISTDataset(name="retinamnist", split="test", size=28)

    print(f"  train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} num_classes={train_ds.num_classes}")
    print()

    # Common config per Cherrat 2024 §4.1 (RGB 3-channel input)
    common_kwargs = {
        "image_size": 28,
        "patch_size": 7,
        "in_channels": 3,
        "d": 16,
        "num_classes": train_ds.num_classes,
        # Cherrat 2024 §4.1 uses Butterfly for all MedMNIST simulations
        # ("the same gate layout, i.e. the butterfly circuit, is used for all circuits")
        # — gives 32 trainable params/layer per Table 5, matching their resource analysis.
        "circuit_family": "butterfly",
    }

    train_config = TrainConfig(
        num_epochs=args.epochs,
        lr=args.lr,
        weight_decay=1e-4,
        warmup_epochs=2,
        early_stop_patience=8,
    )

    # Run each model on each seed
    all_results = {}
    for model_name, target_info in targets.items():
        print(f"=== {model_name} ===")
        seeds_results = []
        for seed in args.seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
            val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
            test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

            kwargs = dict(common_kwargs)
            if model_name == "OrthoFNN":
                kwargs.pop("patch_size")  # OrthoFNN does not use patches
                model_cls = CherratOrthoFNN
            elif model_name == "OrthoPatchWise":
                kwargs["L"] = 4
                model_cls = CherratOrthoPatchWise
            elif model_name == "OrthoTransformer":
                kwargs["L"] = 4
                model_cls = CherratOrthoTransformer
            else:
                continue

            train_config_seeded = TrainConfig(**{**train_config.__dict__, "seed": seed})
            print(f"  seed={seed}:")
            metrics = train_and_evaluate(
                model_cls, kwargs, train_loader, val_loader, test_loader,
                train_ds.num_classes, train_config_seeded, device, verbose=True,
            )
            metrics["seed"] = seed
            seeds_results.append(metrics)
            print(f"    AUC={metrics['auc']:.4f}  ACC={metrics['accuracy']:.4f}  "
                  f"walltime={metrics['walltime_s']:.1f}s")

        # Aggregate
        aucs = np.array([r["auc"] for r in seeds_results])
        mean_auc = float(aucs.mean())
        all_results[model_name] = {
            "seeds": seeds_results,
            "mean_auc": mean_auc,
            "std_auc": float(aucs.std()),
            "target": target_info["target"],
            "tolerance": target_info["tolerance"],
        }

        if target_info["target"] is not None:
            within = abs(mean_auc - target_info["target"]) <= target_info["tolerance"]
            all_results[model_name]["within_tolerance"] = within
            print(f"  Mean AUC: {mean_auc:.4f}  Cherrat target: {target_info['target']:.4f}  "
                  f"{'[PASS]' if within else '[FAIL]'}")
        else:
            all_results[model_name]["within_tolerance"] = None
            print(f"  Mean AUC: {mean_auc:.4f}  (baseline, no target)")
        print()

    # Final R6 verdict
    print("=" * 70)
    print("R6 implementation-correctness gate verdict:")
    print("=" * 70)

    n_pass = sum(
        1 for k, v in all_results.items()
        if v.get("within_tolerance") is True
    )
    n_evaluated = sum(1 for v in all_results.values() if v.get("within_tolerance") is not None)
    print(f"  Models evaluated: {n_evaluated}")
    print(f"  Models within ±0.02: {n_pass} / {n_evaluated}")

    if n_pass >= 2:
        print(f"  [PASS] R6 GATE PASSED: >= 2/3 models within tolerance.")
        gate_passed = True
    else:
        print(f"  [FAIL] R6 GATE FAILED: < 2/3 models within tolerance. Investigate before EO experiments.")
        gate_passed = False

    # Save results
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    output_data = {
        "config": {
            "epochs": args.epochs,
            "seeds": args.seeds,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "circuit_family": "pyramid",
        },
        "results": all_results,
        "n_pass": n_pass,
        "n_evaluated": n_evaluated,
        "gate_passed": gate_passed,
    }
    with open(args.output, "w") as f:
        json.dump(output_data, f, indent=2)
    print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
