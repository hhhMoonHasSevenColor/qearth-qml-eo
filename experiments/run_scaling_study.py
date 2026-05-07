"""§5 Experiment 2 — Scaling study driver.

Runs the m-EuroSAT 13-band benchmark at multiple subsample sizes per class to
characterize each model's sample efficiency (ACC vs N curve).

Per the research plan §5 Exp 2:
    {50, 100, 200, 300, 1000, full}/class × all peer + ablation methods × 10 seeds

P2 pilot scope (this script): {50, 100, 200, 500}/class × 5 models × 3 seeds.
500/class is reused from the P2 pilot run (`experiments/results/meurosat_13b/`).

Usage:
    python experiments/run_scaling_study.py \\
        --sizes 50 100 200 \\
        --device cuda --seeds 42 1337 2024 --epochs 50

After all runs finish:
    python experiments/aggregate_scaling.py
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

_PROJ_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

DEFAULT_SIZES = [50, 100, 200]
DEFAULT_SEEDS = [42, 1337, 2024]
DEFAULT_MODELS = ["qska", "vit", "resnet18", "resnet50", "papa_hqvit"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--models", type=str, nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--reuse_500", action="store_true",
        help="Symlink/copy existing meurosat_13b/ results into scaling/n500/",
    )
    args = parser.parse_args()

    out_root = _PROJ_ROOT / "experiments" / "results" / "scaling"
    out_root.mkdir(parents=True, exist_ok=True)

    if args.reuse_500:
        n500_dir = out_root / "n500"
        n500_dir.mkdir(exist_ok=True)
        src = _PROJ_ROOT / "experiments" / "results" / "meurosat_13b"
        for f in sorted(src.glob("seed_*.json")):
            dst = n500_dir / f.name
            if not dst.exists():
                shutil.copy2(f, dst)
        print(f"[reuse_500] copied {len(list(n500_dir.glob('seed_*.json')))} seeds into {n500_dir}")

    bench_script = _PROJ_ROOT / "experiments" / "run_meurosat_13b.py"

    for size in args.sizes:
        out_dir = out_root / f"n{size}"
        out_dir.mkdir(exist_ok=True)
        cmd = [
            sys.executable, str(bench_script),
            "--device", args.device,
            "--epochs", str(args.epochs),
            "--seeds", *[str(s) for s in args.seeds],
            "--models", *args.models,
            "--batch_size", str(args.batch_size),
            "--lr", str(args.lr),
            "--subsample", str(size),
            "--output_dir", str(out_dir),
            "--resume",
        ]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(_PROJ_ROOT)
        env["PYTHONIOENCODING"] = "utf-8"
        print(f"\n=== Scaling: n={size}/class ===")
        print(f"  cmd: {' '.join(cmd[1:])}")
        result = subprocess.run(cmd, env=env, cwd=str(_PROJ_ROOT))
        if result.returncode != 0:
            print(f"  [FAIL] exit code {result.returncode} — stopping")
            sys.exit(result.returncode)

    print("\n[scaling] all sizes complete. Run experiments/aggregate_scaling.py to summarise.")


if __name__ == "__main__":
    main()
