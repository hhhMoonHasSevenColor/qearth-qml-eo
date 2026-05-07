"""m-EuroSAT 13-band main 4×6 head-to-head benchmark (§5 Experiment 1).

Trains the 6 peer networks (or a subset) on m-EuroSAT 13-band Sentinel-2 with
identical input spec, augmentation, optimizer, and stratified split per the
§5.5 fairness protocol. Reports mean ± 95% bootstrap CI + paired permutation
tests + Cohen's d via specqvit.stats.

Models (default = all 6 peers + 2 ablations):
    qska         — SpecQViT-QSKA (ours)
    vit          — ViTSmall (matched-param classical ViT)
    resnet18     — ResNet-18 (scratch)
    resnet50     — ResNet-50 (scratch)
    papa_hqvit   — Papa et al. 2024 HQViT (closest precedent)
    qnn4eo       — Sebastianelli 2022 (STUB — flagged in output)
    dequant      — Dequantization-proxy (ablation #9)
    no_entangle  — QSKA without entanglement (ablation #10)

Per §5.5: same split-generator seed across all models for a given experimental
seed (paired permutation test requires seed-aligned scores). Per-seed JSON is
saved to experiments/results/meurosat_13b/seed_{seed}.json so partial progress
survives interruptions.

Usage:
    # Quick smoke: 1 seed, 5 epochs, fast subset of 2 models
    python experiments/run_meurosat_13b.py --quick

    # Full 10-seed benchmark (default models, default 100 epochs)
    python experiments/run_meurosat_13b.py

    # Subset of models on 3 seeds with 30 epochs
    python experiments/run_meurosat_13b.py --models qska vit resnet18 \\
        --seeds 42 1337 2024 --epochs 30
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Callable, Dict, List, Optional

# Ensure project root is on sys.path so `specqvit.*` imports work when run as
# `python experiments/run_meurosat_13b.py` from the project root.
_PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from specqvit.baselines import (
    CherratQViTSpec,
    CherratQViTSpecHybrid,
    DequantizationProxy,
    PapaHQViT,
    QNN4EO,
    ResNetBaseline,
    SpecQViTNoEntanglement,
    ViTSmall,
)
from specqvit.data import (
    AugmentedDataset,
    EuroSATMSDataset,
    FlipRot90Transform,
    PerBandZScore,
    compute_per_band_stats,
    stratified_split,
)
from torch.utils.data import Dataset


# RGB band indices (matches existing SENTINEL2_BAND_GROUPS_13 "Visible" group [0, 1, 2]).
# Per §5.5.1 EuroSAT-RGB row: 3 bands (B2, B3, B4 → indices 0, 1, 2 in the tensor's
# native order assumed by qska.SENTINEL2_BAND_GROUPS_13).
# TODO: verify .tif band order is actually B2-B3-B4-B5-... rather than B1-B2-B3-...
RGB_INDICES = [0, 1, 2]


class RGBOnlyDataset(Dataset):
    """Wrap a 13-band EuroSAT dataset and zero out non-RGB bands.

    Architecture-identical comparison per §5.5.1: input remains 13-band tensor
    so that all 5 models keep their identical configuration (num_bands=13,
    band_groups=[[0,1,2],[3,4,5],[6,7],[8,9,10,11,12]]). For RGB only, bands
    outside `keep_indices` are zeroed before z-score. The z-score normalisation
    (computed on this same wrapped dataset's train split) gives those zero
    bands mean=0 std≈0 which clamps to 1e-8 — they pass through as zero.
    """

    def __init__(self, base: Dataset, keep_indices: list = RGB_INDICES, num_bands: int = 13):
        self.base = base
        self.num_bands = num_bands
        mask = torch.zeros(num_bands, dtype=torch.float32)
        for idx in keep_indices:
            mask[idx] = 1.0
        self.mask = mask  # (num_bands,)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y = self.base[idx]
        return x * self.mask[:, None, None], y

    def get_labels(self):
        if hasattr(self.base, "get_labels"):
            return self.base.get_labels()
        return None

    @property
    def samples(self):
        return self.base.samples

    @samples.setter
    def samples(self, v):
        self.base.samples = v
from specqvit.qska import QSKA, QSKAHybrid
from specqvit.scaling_qvit import ScalingQViTForEO
from experiments.cherrat_models import CherratOrthoTransformer
from specqvit.stats import (
    bootstrap_ci,
    cohens_d,
    cles,
    paired_permutation_test,
)
from specqvit.train import TrainConfig, train_full


# ============================================================================
# Model registry — name → factory(num_classes, num_bands, image_size) → model
# ============================================================================

MODEL_FACTORIES: Dict[str, Callable] = {
    # ===== Parameter-Fair configs (all ~6,700-7,200 params, +/-7% of ViT-Tiny) =====
    # These are the primary comparison models for the paper's main table.
    #   ViT-Tiny*:        6,743 params (1.00x) -- classical baseline
    #   QSKA-Hybrid:      7,235 params (1.07x) -- ours (quantum spectral + classical spatial)
    #   ScalingQViT:      6,884 params (1.02x) -- Boucher 2025 (quantum spatial, Givens)
    #   Cherrat-QViT:     7,095 params (1.05x) -- Cherrat 2024 (quantum spatial, Born)
    "qska_hybrid": lambda nc, nb, ims: QSKAHybrid(
        num_bands=nb, num_classes=nc, image_size=ims,
        d=4, L=3, num_heads=2,  # L=3 -> 7,235 params (fair-matched)
    ),
    "scaling_qvit": lambda nc, nb, ims: ScalingQViTForEO(
        embed_dim=7, num_layers=1, num_bands=nb, num_classes=nc, image_size=ims,
    ),  # E=7, L=1 -> 6,884 params (fair-matched)
    "cherrat_qvit": lambda nc, nb, ims: CherratQViTSpec(
        num_bands=nb, num_classes=nc, patch_size=8, image_size=ims,
        d=16, L=4, circuit_family="butterfly", use_class_token=True,
    ),  # d=16, L=4 -> 7,095 params (fair-matched)
    "vit": lambda nc, nb, ims: ViTSmall(
        num_bands=nb, num_classes=nc, image_size=ims
    ),  # 6,743 params (reference)

    # ===== Original / larger configs (for ablation / backward compat) =====
    "qska_hybrid_L4": lambda nc, nb, ims: QSKAHybrid(
        num_bands=nb, num_classes=nc, image_size=ims,
        d=4, L=4, num_heads=2,  # Original L=4 -> 8,699 params
    ),
    "qska": lambda nc, nb, ims: QSKA(
        num_bands=nb, num_classes=nc, image_size=ims, fast_simulation=True
    ),
    "scaling_qvit_E8L2": lambda nc, nb, ims: ScalingQViTForEO(
        embed_dim=8, num_layers=2, num_bands=nb, num_classes=nc, image_size=ims,
    ),  # E=8, L=2 -> 8,578 params (old config)
    "scaling_qvit_large": lambda nc, nb, ims: ScalingQViTForEO(
        embed_dim=10, num_layers=4, num_bands=nb, num_classes=nc, image_size=ims,
    ),  # E=10, L=4 -> 13,040 params
    "cherrat_qvit_hybrid": lambda nc, nb, ims: CherratQViTSpecHybrid(
        num_bands=nb, num_classes=nc, patch_size=8, image_size=ims,
        d=16, L=4, circuit_family="butterfly", use_class_token=True,
        num_heads=2, mlp_ratio=2.0,
    ),
    "cherrat_qvit_hybrid_slim": lambda nc, nb, ims: CherratQViTSpecHybrid(
        num_bands=nb, num_classes=nc, patch_size=8, image_size=ims,
        d=16, L=4, circuit_family="butterfly", use_class_token=True,
        num_heads=2, mlp_ratio=0.5,
    ),
    "resnet18": lambda nc, nb, ims: ResNetBaseline(
        version="resnet18", num_bands=nb, num_classes=nc
    ),
    "resnet50": lambda nc, nb, ims: ResNetBaseline(
        version="resnet50", num_bands=nb, num_classes=nc
    ),
    "papa_hqvit": lambda nc, nb, ims: PapaHQViT(
        num_bands=nb, num_classes=nc, image_size=ims
    ),
    "qnn4eo": lambda nc, nb, ims: QNN4EO(
        num_bands=nb, num_classes=nc, image_size=ims
    ),
    "dequant": lambda nc, nb, ims: DequantizationProxy(
        num_bands=nb, num_classes=nc, image_size=ims
    ),
    "no_entangle": lambda nc, nb, ims: SpecQViTNoEntanglement(
        num_bands=nb, num_classes=nc, image_size=ims
    ),

    # ===== Architectural-confound control variants (added 2026-04-27) =====
    # User concern: "ViT vs QSKA differ on more axes than just spectral attention".
    # Audit revealed 5 confounds: L (2 vs 4), heads (4 vs 2), proj (joint vs
    # per-band-group), MLP (joint vs per-band-group), attention paths. These two
    # controls allow a 3-way decomposition of QSKA's gains:
    #   QSKA-Hybrid                vs vit_l4_h2          → L/heads/proj/MLP
    #   QSKA-Hybrid                vs qska_hybrid_no_spectral → spectral attention
    #   qska_hybrid_no_spectral    vs vit_l4_h2          → proj + MLP isolation
    "vit_l4_h2": lambda nc, nb, ims: ViTSmall(
        num_bands=nb, num_classes=nc, image_size=ims,
        num_layers=4, num_heads=2,
    ),  # Matches QSKA-Hybrid_L4 depth/heads exactly
    "qska_hybrid_no_spectral": lambda nc, nb, ims: QSKAHybrid(
        num_bands=nb, num_classes=nc, image_size=ims,
        d=4, L=3, num_heads=2, enable_spectral_attn=False,
    ),  # L=3 matches qska_hybrid fair-match; spectral attn disabled
    "qska_hybrid_no_spectral_L4": lambda nc, nb, ims: QSKAHybrid(
        num_bands=nb, num_classes=nc, image_size=ims,
        d=4, L=4, num_heads=2, enable_spectral_attn=False,
    ),  # L=4 matches qska_hybrid_L4

    # ===== Structured-vs-Linear spectral-attention ablation (added 2026-04-30) =====
    # User-proposed control: replace the structured butterfly Q.O.L. (4-param
    # SO(d) Givens parameterization, motivated by Cherrat 2024 quantum hardware)
    # with a free 4x4 nn.Linear (16 params per V/W matrix, no orthogonality
    # constraint, no butterfly topology). Tests whether the structured-orthogonal
    # inductive bias is a useful constraint or just decorative.
    #
    # Spectral params per layer: 32 (linear) vs 8 (butterfly Q.O.L.)
    # Total params: ~96 more than qska_hybrid (~7,331 vs 7,235); still in peer band.
    "qska_hybrid_linear": lambda nc, nb, ims: QSKAHybrid(
        num_bands=nb, num_classes=nc, image_size=ims,
        d=4, L=3, num_heads=2,
        spectral_attn_type="linear",
    ),  # L=3 fair-match version
    "qska_hybrid_linear_L4": lambda nc, nb, ims: QSKAHybrid(
        num_bands=nb, num_classes=nc, image_size=ims,
        d=4, L=4, num_heads=2,
        spectral_attn_type="linear",
    ),  # L=4 matches qska_hybrid_L4
}

# Default: the 4 parameter-fair peers for the main comparison
DEFAULT_MODELS = ["qska_hybrid", "scaling_qvit", "cherrat_qvit", "vit"]
DEFAULT_SEEDS = [42, 1337, 2024, 7, 13, 2718, 31415, 6, 99, 2001]


# ============================================================================
# Macro AUC (one-vs-rest) — matches Cherrat reproduction reporting
# ============================================================================


@torch.no_grad()
def compute_auc(model, loader, device, num_classes: int) -> float:
    from sklearn.metrics import roc_auc_score
    model.eval()
    all_probs, all_labels = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        probs = F.softmax(logits, dim=-1)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(y.cpu().numpy())
    probs = np.concatenate(all_probs, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    labels_onehot = np.eye(num_classes)[labels]
    try:
        return float(
            roc_auc_score(labels_onehot, probs, average="macro", multi_class="ovr")
        )
    except ValueError:
        return 0.5


# ============================================================================
# Per-seed run — train all models with same stratified split
# ============================================================================


def run_one_seed(
    seed: int,
    models: List[str],
    train_config: TrainConfig,
    base_dataset: EuroSATMSDataset,
    labels: np.ndarray,
    num_classes: int,
    num_bands: int,
    image_size: int,
    device: torch.device,
    batch_size: int,
    output_dir: str,
    verbose: bool,
    cached_seed_results: Optional[Dict] = None,
) -> Dict:
    """Run all requested models on a single seed, sharing the same split.

    If cached_seed_results is provided, models already in cached_seed_results['models']
    are skipped and their cached metrics are kept.
    """
    # Per §5.5: same stratified split across all models for paired comparisons
    train_idx, val_idx, test_idx = stratified_split(
        labels, train_frac=0.8, val_frac=0.1, test_frac=0.1, seed=seed
    )

    # Per-band z-score stats from train split only (§5.5.1)
    train_subset_for_stats = Subset(base_dataset, train_idx[:200].tolist())
    mean, std = compute_per_band_stats(train_subset_for_stats, num_samples=200)
    normaliser = PerBandZScore(mean, std)

    train_transforms = [normaliser, FlipRot90Transform(seed=seed + 1)]
    eval_transforms = [normaliser]

    train_ds = AugmentedDataset(Subset(base_dataset, train_idx.tolist()), train_transforms)
    val_ds = AugmentedDataset(Subset(base_dataset, val_idx.tolist()), eval_transforms)
    test_ds = AugmentedDataset(Subset(base_dataset, test_idx.tolist()), eval_transforms)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    if cached_seed_results is not None:
        seed_results = cached_seed_results
        if "models" not in seed_results:
            seed_results["models"] = {}
    else:
        seed_results = {
            "seed": seed,
            "split": {"n_train": len(train_idx), "n_val": len(val_idx), "n_test": len(test_idx)},
            "models": {},
        }

    for model_name in models:
        if model_name in seed_results["models"]:
            cached = seed_results["models"][model_name]
            if cached.get("error") is None and not np.isnan(cached.get("test_acc", float("nan"))):
                if verbose:
                    print(f"  -- {model_name} [SKIP — cached]")
                continue
        torch.manual_seed(seed)
        np.random.seed(seed)

        factory = MODEL_FACTORIES[model_name]
        model = factory(num_classes, num_bands, image_size)
        n_params = sum(p.numel() for p in model.parameters())

        is_stub = getattr(model, "_is_stub", False)
        if verbose:
            stub_tag = " [STUB]" if is_stub else ""
            print(f"  -- {model_name}{stub_tag} (params={n_params})")

        cfg = TrainConfig(**{**train_config.__dict__, "seed": seed})
        t0 = time.time()
        try:
            result = train_full(
                model, train_loader, val_loader, test_loader,
                num_classes, config=cfg, device=str(device), verbose=False,
            )
            auc = compute_auc(model, test_loader, device, num_classes)
            err = None
        except Exception as e:
            result = None
            auc = float("nan")
            err = f"{type(e).__name__}: {str(e)[:200]}"
            if verbose:
                print(f"     FAILED: {err}")
        wall = time.time() - t0

        seed_results["models"][model_name] = {
            "n_params": n_params,
            "is_stub": is_stub,
            "test_acc": result.test_accuracy if result else float("nan"),
            "test_macro_f1": result.test_macro_f1 if result else float("nan"),
            "test_auc": auc,
            "best_epoch": result.best_epoch if result else -1,
            "final_epoch": result.final_epoch if result else -1,
            "converged": result.converged if result else False,
            "wall_clock_s": wall,
            "error": err,
        }

        if verbose and result is not None:
            print(
                f"     ACC={result.test_accuracy:.4f}  "
                f"F1={result.test_macro_f1:.4f}  "
                f"AUC={auc:.4f}  wall={wall:.1f}s  "
                f"epoch={result.final_epoch + 1}"
            )

        # Save partial progress after each model (resume-friendly)
        per_seed_path = os.path.join(output_dir, f"seed_{seed}.json")
        with open(per_seed_path, "w") as f:
            json.dump(seed_results, f, indent=2)

    return seed_results


# ============================================================================
# Aggregate across seeds — table + permutation tests
# ============================================================================


def aggregate_results(all_seed_results: List[Dict], models: List[str]) -> Dict:
    """Compute mean ± 95% CI per model + pairwise tests against QSKA baseline."""
    # Collect per-seed scores per model
    scores: Dict[str, Dict[str, np.ndarray]] = {}
    for m in models:
        accs, f1s, aucs, walls = [], [], [], []
        for sr in all_seed_results:
            if m not in sr["models"]:
                continue
            r = sr["models"][m]
            if r.get("error") is None and not np.isnan(r.get("test_acc", float("nan"))):
                accs.append(r["test_acc"])
                f1s.append(r["test_macro_f1"])
                aucs.append(r["test_auc"])
                walls.append(r["wall_clock_s"])
        scores[m] = {
            "acc": np.array(accs),
            "f1": np.array(f1s),
            "auc": np.array(aucs),
            "wall": np.array(walls),
        }

    # Bootstrap CI for each model
    summary: Dict = {}
    for m in models:
        s = scores[m]
        if len(s["acc"]) == 0:
            summary[m] = {"n_runs": 0}
            continue
        m_acc, lo_acc, hi_acc = bootstrap_ci(s["acc"])
        m_f1, lo_f1, hi_f1 = bootstrap_ci(s["f1"])
        m_auc, lo_auc, hi_auc = bootstrap_ci(s["auc"])
        summary[m] = {
            "n_runs": len(s["acc"]),
            "acc": {"mean": m_acc, "ci_low": lo_acc, "ci_high": hi_acc, "values": s["acc"].tolist()},
            "f1": {"mean": m_f1, "ci_low": lo_f1, "ci_high": hi_f1, "values": s["f1"].tolist()},
            "auc": {"mean": m_auc, "ci_low": lo_auc, "ci_high": hi_auc, "values": s["auc"].tolist()},
            "wall_mean_s": float(s["wall"].mean()),
        }

    # Pairwise: QSKA vs each peer (paired permutation on accuracy)
    if "qska" in models and len(scores["qska"]["acc"]) >= 2:
        baseline = scores["qska"]["acc"]
        pairwise: Dict[str, Dict] = {}
        for m in models:
            if m == "qska" or len(scores[m]["acc"]) != len(baseline):
                continue
            other = scores[m]["acc"]
            p = paired_permutation_test(baseline, other)
            d = cohens_d(baseline, other)
            cl = cles(baseline, other)
            pairwise[f"qska_vs_{m}"] = {
                "p_permutation": p,
                "cohens_d": d,
                "cles": cl,
                "mean_diff": float(baseline.mean() - other.mean()),
            }
        summary["_pairwise_vs_qska"] = pairwise

    return summary


def format_markdown_table(summary: Dict, models: List[str]) -> str:
    """Format results as a Markdown table for paste into the paper."""
    lines = []
    lines.append("| Model | n | ACC mean [95% CI] | macro-F1 mean [95% CI] | AUC mean [95% CI] | wall(s) |")
    lines.append("|---|---|---|---|---|---|")
    for m in models:
        s = summary.get(m, {"n_runs": 0})
        if s["n_runs"] == 0:
            lines.append(f"| {m} | 0 | — | — | — | — |")
            continue
        lines.append(
            f"| {m} | {s['n_runs']} | "
            f"{s['acc']['mean']:.4f} [{s['acc']['ci_low']:.4f}, {s['acc']['ci_high']:.4f}] | "
            f"{s['f1']['mean']:.4f} [{s['f1']['ci_low']:.4f}, {s['f1']['ci_high']:.4f}] | "
            f"{s['auc']['mean']:.4f} [{s['auc']['ci_low']:.4f}, {s['auc']['ci_high']:.4f}] | "
            f"{s['wall_mean_s']:.1f} |"
        )

    if "_pairwise_vs_qska" in summary:
        lines.append("")
        lines.append("**Pairwise vs QSKA (paired permutation, ACC):**")
        lines.append("")
        lines.append("| Comparison | mean diff | p-value | Cohen's d | CLES |")
        lines.append("|---|---|---|---|---|")
        for k, v in summary["_pairwise_vs_qska"].items():
            lines.append(
                f"| {k} | {v['mean_diff']:+.4f} | {v['p_permutation']:.4f} | "
                f"{v['cohens_d']:+.3f} | {v['cles']:.3f} |"
            )
    return "\n".join(lines)


# ============================================================================
# Main
# ============================================================================


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=DEFAULT_SEEDS,
        help=f"Seeds (default: {DEFAULT_SEEDS})",
    )
    parser.add_argument(
        "--models", type=str, nargs="+", default=DEFAULT_MODELS,
        choices=list(MODEL_FACTORIES.keys()),
        help=f"Models to run (default: {DEFAULT_MODELS})",
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--data_root", type=str, default="data/raw/EuroSATallBands",
        help="Path to extracted EuroSATallBands directory",
    )
    parser.add_argument(
        "--output_dir", type=str, default="experiments/results/meurosat_13b",
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="Quick smoke: 1 seed, 5 epochs, [qska, vit] only",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip seeds with existing seed_{seed}.json",
    )
    parser.add_argument(
        "--subsample", type=int, default=0,
        help="If >0, take this many samples per class (for smoke testing). Default: full dataset.",
    )
    parser.add_argument(
        "--rgb_only", action="store_true",
        help="EuroSAT-RGB ablation: zero out non-RGB bands (keeps architecture identical, §5.5.1).",
    )
    args = parser.parse_args()

    if args.quick:
        args.epochs = 5
        args.seeds = [42]
        args.models = ["qska", "vit"]
        args.batch_size = 32
        args.subsample = 100

    # Auto-route RGB outputs to a parallel directory if user didn't override
    if args.rgb_only and args.output_dir == "experiments/results/meurosat_13b":
        args.output_dir = "experiments/results/meurosat_rgb"

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)

    print(f"m-EuroSAT 13-band benchmark (§5 Experiment 1)")
    print(f"  Device: {device}, epochs: {args.epochs}, batch: {args.batch_size}")
    print(f"  Seeds: {args.seeds}")
    print(f"  Models: {args.models}")
    print(f"  Data: {args.data_root}")
    print(f"  Output: {args.output_dir}")
    print()

    print("Loading EuroSAT MS dataset...")
    base_dataset = EuroSATMSDataset(root=args.data_root)
    labels = base_dataset.get_labels()
    num_classes = 10
    num_bands = 13
    image_size = 64
    print(f"  Loaded {len(base_dataset)} samples across {num_classes} classes")
    print(f"  Class counts: {np.bincount(labels).tolist()}")

    if args.subsample > 0:
        # Take exactly subsample/class for smoke testing
        rng = np.random.default_rng(0)
        keep_idx = []
        for c in range(num_classes):
            cls_idx = np.where(labels == c)[0]
            rng.shuffle(cls_idx)
            keep_idx.extend(cls_idx[:args.subsample].tolist())
        keep_idx = np.array(sorted(keep_idx))
        # Subset the dataset's .samples list and labels accordingly
        base_dataset.samples = [base_dataset.samples[i] for i in keep_idx]
        labels = labels[keep_idx]
        print(f"  [SUBSAMPLE] kept {len(base_dataset)} samples ({args.subsample}/class)")

    if args.rgb_only:
        base_dataset = RGBOnlyDataset(base_dataset, keep_indices=RGB_INDICES, num_bands=num_bands)
        print(f"  [RGB-ONLY] zeroed {num_bands - len(RGB_INDICES)} non-RGB bands "
              f"(kept indices {RGB_INDICES}); architecture stays {num_bands}-band per §5.5.1")
    print()

    train_config = TrainConfig(
        num_epochs=args.epochs,
        lr=args.lr,
        weight_decay=1e-4,
        batch_size=args.batch_size,
        warmup_epochs=min(5, max(1, args.epochs // 10)),
        early_stop_patience=max(5, args.epochs // 10),
    )

    all_seed_results: List[Dict] = []
    for seed in args.seeds:
        per_seed_path = os.path.join(args.output_dir, f"seed_{seed}.json")
        cached_seed_results: Optional[Dict] = None
        if args.resume and os.path.exists(per_seed_path):
            with open(per_seed_path) as f:
                cached_seed_results = json.load(f)
            cached_models = list(cached_seed_results.get("models", {}).keys())
            missing = [m for m in args.models if m not in cached_models]
            if not missing:
                print(f"=== seed={seed} [SKIP — all {len(args.models)} models cached at {per_seed_path}]")
                all_seed_results.append(cached_seed_results)
                continue
            print(f"=== seed={seed} [PARTIAL — caching {cached_models}, will run {missing}]")
        else:
            print(f"=== seed={seed}")

        sr = run_one_seed(
            seed, args.models, train_config, base_dataset, labels,
            num_classes, num_bands, image_size, device, args.batch_size,
            args.output_dir, verbose=True,
            cached_seed_results=cached_seed_results,
        )
        all_seed_results.append(sr)
        print()

    # Aggregate
    print("=" * 70)
    print("Aggregate (mean ± 95% bootstrap CI, paired permutation vs QSKA):")
    print("=" * 70)
    summary = aggregate_results(all_seed_results, args.models)
    md_table = format_markdown_table(summary, args.models)
    print(md_table)

    # Save aggregate
    summary_path = os.path.join(args.output_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    md_path = os.path.join(args.output_dir, "table1_meurosat_13b.md")
    with open(md_path, "w") as f:
        f.write(f"# m-EuroSAT 13-band — Table 1 row\n\n")
        f.write(f"Seeds: {args.seeds}\n")
        f.write(f"Epochs: {args.epochs}\n")
        f.write(f"Batch: {args.batch_size}\n\n")
        f.write(md_table)
        f.write("\n")

    print(f"\nSaved: {summary_path}")
    print(f"Saved: {md_path}")


if __name__ == "__main__":
    main()
