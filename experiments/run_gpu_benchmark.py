"""
SpecQViT GPU Benchmark — Google Colab / Kaggle Runner
=====================================================

Self-contained script for running the full m-EuroSAT 13-band benchmark
with GPU acceleration on Google Colab (T4) or Kaggle (P100/T4×2).

Priority experiments (run in order):
  1. Full-dataset 10-seed benchmark (all 7 peers, 100 epochs)  — ~3h on T4
  2. RGB ablation (same models, zero non-RGB bands)              — ~3h on T4
  3. ScalingQViT-large capacity control                          — ~1h on T4

Usage in Colab/Kaggle:
  1. Upload project as zip, or clone from repo
  2. Run this script with appropriate --experiment flag

Setup (run these cells first in Colab):
  !pip install pennylane tifffile scikit-learn torchvision einops -q
  !wget https://madm.dfki.de/files/sentinel/EuroSATallBands.zip -q
  !unzip -q EuroSATallBands.zip -d data/raw/
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

# Ensure project root is on path
_PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)

import numpy as np
import torch


def check_gpu():
    """Check and report GPU availability."""
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_mem / 1e9
        print(f"✅ GPU: {gpu} ({mem:.1f} GB)")
        return "cuda"
    else:
        print("⚠️  No GPU detected — running on CPU (will be slow)")
        return "cpu"


def experiment_1_full_benchmark(args):
    """Experiment 1: Full-dataset 10-seed benchmark (§5 Exp 1 main table).
    
    This is the MOST IMPORTANT experiment — produces the paper's main results table.
    All 7 peer models on full m-EuroSAT 27k samples, 10 seeds, 100 epochs.
    
    Expected runtime: ~3h on T4 GPU.
    """
    from experiments.run_meurosat_13b import main as run_main
    
    models = [
        "qska_hybrid",        # Our main model (spectral quantum + classical spatial)
        "scaling_qvit",       # Boucher 2025 (spatial quantum, Givens Q/K, param-matched)
        "cherrat_qvit",       # Cherrat 2024 (spatial quantum, Born probability)
        "vit",                # Classical ViT baseline
        "resnet18",           # CNN baseline
        "papa_hqvit",         # Papa 2024 (quantum classifier head)
        "qska",               # Spectral-only ablation (no classical spatial)
    ]
    
    seeds = [42, 1337, 2024, 7, 13, 2718, 31415, 6, 99, 2001]
    
    sys.argv = [
        "run_meurosat_13b.py",
        "--models", *models,
        "--seeds", *[str(s) for s in seeds[:args.num_seeds]],
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--device", args.device,
        "--output_dir", "experiments/results/gpu_full_benchmark",
        "--resume",
    ]
    if args.subsample > 0:
        sys.argv += ["--subsample", str(args.subsample)]
    
    run_main()


def experiment_2_rgb_ablation(args):
    """Experiment 2: RGB ablation (§5.5.1 EuroSAT-RGB row).
    
    Same models, same protocol, but zero out non-RGB bands.
    If QSKA-Hybrid's advantage disappears on RGB, it proves the spectral
    information (not just the architecture) is the source of improvement.
    
    Expected runtime: ~3h on T4 GPU (same as Exp 1).
    """
    from experiments.run_meurosat_13b import main as run_main
    
    models = ["qska_hybrid", "scaling_qvit", "cherrat_qvit", "vit"]
    seeds = [42, 1337, 2024, 7, 13]
    
    sys.argv = [
        "run_meurosat_13b.py",
        "--models", *models,
        "--seeds", *[str(s) for s in seeds[:args.num_seeds]],
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--device", args.device,
        "--output_dir", "experiments/results/gpu_rgb_ablation",
        "--rgb_only",
        "--resume",
    ]
    if args.subsample > 0:
        sys.argv += ["--subsample", str(args.subsample)]
    
    run_main()


def experiment_3_scaling_qvit_large(args):
    """Experiment 3: ScalingQViT-large capacity control.
    
    Runs the larger ScalingQViT (E=10, L=4, 13k params) to check if giving
    ScalingQViT more parameters changes the ranking. If QSKA-Hybrid still
    wins with fewer params, the spectral-axis argument is strengthened.
    
    Expected runtime: ~1h on T4 GPU.
    """
    from experiments.run_meurosat_13b import main as run_main
    
    models = ["qska_hybrid", "scaling_qvit", "scaling_qvit_large", "vit"]
    seeds = [42, 1337, 2024]
    
    sys.argv = [
        "run_meurosat_13b.py",
        "--models", *models,
        "--seeds", *[str(s) for s in seeds[:args.num_seeds]],
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--device", args.device,
        "--output_dir", "experiments/results/gpu_scaling_capacity",
        "--resume",
    ]
    if args.subsample > 0:
        sys.argv += ["--subsample", str(args.subsample)]
    
    run_main()


def experiment_4_full_data_no_subsample(args):
    """Experiment 4: Full 27k dataset run (no subsampling).
    
    Runs the key models on the COMPLETE EuroSAT dataset (27,000 images).
    This is the definitive result for the paper — no subsample bias.
    
    Expected runtime: ~6h on T4 GPU for 3 seeds × 4 models.
    """
    from experiments.run_meurosat_13b import main as run_main
    
    models = ["qska_hybrid", "scaling_qvit", "cherrat_qvit", "vit"]
    seeds = [42, 1337, 2024]
    
    sys.argv = [
        "run_meurosat_13b.py",
        "--models", *models,
        "--seeds", *[str(s) for s in seeds[:args.num_seeds]],
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--device", args.device,
        "--output_dir", "experiments/results/gpu_full_data",
        "--resume",
        # NO --subsample flag: use full 27k dataset
    ]
    
    run_main()


EXPERIMENTS = {
    "1": ("Full benchmark (7 models × 10 seeds × 100 epochs)", experiment_1_full_benchmark),
    "2": ("RGB ablation (4 models × 5 seeds)", experiment_2_rgb_ablation),
    "3": ("ScalingQViT-large capacity (4 models × 3 seeds)", experiment_3_scaling_qvit_large),
    "4": ("Full 27k dataset (4 models × 3 seeds, no subsample)", experiment_4_full_data_no_subsample),
}


def main():
    parser = argparse.ArgumentParser(
        description="SpecQViT GPU Benchmark Runner (Colab / Kaggle)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Priority order:
  Experiment 4 > 1 > 2 > 3

  4: Full 27k data, 3 seeds — definitive results (highest priority)
  1: Subsampled, 10 seeds — statistical power
  2: RGB ablation — spectral vs spatial evidence
  3: Capacity control — parameter fairness check

Example (Colab):
  !python experiments/run_gpu_benchmark.py --experiment 4 --device cuda
  !python experiments/run_gpu_benchmark.py --experiment 1 --device cuda --subsample 500
""",
    )
    parser.add_argument(
        "--experiment", type=str, required=True, choices=list(EXPERIMENTS.keys()),
        help="Which experiment to run (1-4)",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_seeds", type=int, default=10,
                        help="Number of seeds to use (capped per experiment)")
    parser.add_argument("--subsample", type=int, default=500,
                        help="Samples per class (0 = full dataset). Ignored for experiment 4.")
    args = parser.parse_args()
    
    if args.device == "auto":
        args.device = check_gpu()
    else:
        print(f"Device: {args.device}")
    
    exp_name, exp_fn = EXPERIMENTS[args.experiment]
    print(f"\n{'='*70}")
    print(f"Experiment {args.experiment}: {exp_name}")
    print(f"{'='*70}")
    print(f"  Device: {args.device}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Seeds: {args.num_seeds}")
    if args.experiment != "4":
        print(f"  Subsample: {args.subsample}/class" if args.subsample > 0 else "  Subsample: FULL")
    else:
        print(f"  Data: FULL 27k (no subsample)")
    print()
    
    t0 = time.time()
    exp_fn(args)
    elapsed = time.time() - t0
    print(f"\n✅ Experiment {args.experiment} completed in {elapsed/3600:.1f} hours")


if __name__ == "__main__":
    main()
