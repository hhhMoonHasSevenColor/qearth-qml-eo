# SpecQViT Benchmark — Google Colab Setup & Run Guide
# ====================================================
#
# Copy-paste each cell into a Colab notebook.
# Runtime → Change runtime type → T4 GPU
#
# Total time: ~3-6h per experiment on T4 GPU

# =====================================================================
# CELL 1: Setup — Upload project & install dependencies
# =====================================================================

# Option A: Upload zip from local machine
# (In Colab: Files panel → Upload → quantum_earth.zip)
# Then uncomment and run:
#
# !unzip -q /content/quantum_earth.zip -d /content/

# Option B: If project is on Google Drive
# from google.colab import drive
# drive.mount('/content/drive')
# !cp /content/drive/MyDrive/quantum_earth.zip /content/
# !unzip -q /content/quantum_earth.zip -d /content/

# Install dependencies
# !pip install pennylane pennylane-lightning tifffile scikit-learn einops torch torchvision -q

# =====================================================================
# CELL 2: Download EuroSAT data (if not already in zip)
# =====================================================================

import os
os.chdir('/content/quantum_earth')

# Check if data already exists
if not os.path.isdir('data/raw/EuroSATallBands'):
    print("⬇️ Downloading EuroSAT 13-band data...")
    os.system('wget https://madm.dfki.de/files/sentinel/EuroSATallBands.zip -q -P /tmp/')
    os.system('unzip -q /tmp/EuroSATallBands.zip -d data/raw/')
    print("✅ Done")
else:
    print("✅ EuroSAT data already present")

# =====================================================================
# CELL 3: Quick sanity check
# =====================================================================

import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_mem/1e9:.1f} GB")

# Test model loading
from specqvit.qska import QSKAHybrid
from specqvit.scaling_qvit import ScalingQViTForEO
m1 = QSKAHybrid(num_bands=13, num_classes=10, image_size=64)
m2 = ScalingQViTForEO(embed_dim=8, num_layers=2, num_bands=13)
x = torch.randn(2, 13, 64, 64)
print(f"QSKA-Hybrid: {sum(p.numel() for p in m1.parameters())} params, output={m1(x).shape}")
print(f"ScalingQViT: {sum(p.numel() for p in m2.parameters())} params, output={m2(x).shape}")
print("✅ All models loaded successfully")

# =====================================================================
# CELL 4a: Run Experiment 4 — FULL DATASET, DEFINITIVE (Priority #1)
# =====================================================================
# This is the MOST IMPORTANT experiment for the paper.
# Full 27k EuroSAT, 3 seeds, 100 epochs.
# ~6h on T4 GPU.
# 4 key models: QSKA-Hybrid vs ScalingQViT vs Cherrat-QViT vs ViT

# !python experiments/run_gpu_benchmark.py --experiment 4 --device cuda --epochs 100 --batch_size 128 --num_seeds 3

# =====================================================================
# CELL 4b: Run Experiment 1 — Subsampled 10-seed benchmark (Priority #2)
# =====================================================================
# All 7 peers, subsampled 500/class, 10 seeds for statistical power.
# ~3h on T4 GPU.

# !python experiments/run_gpu_benchmark.py --experiment 1 --device cuda --epochs 100 --batch_size 128 --num_seeds 10 --subsample 500

# =====================================================================
# CELL 4c: Run Experiment 3 — Capacity control (Priority #3)
# =====================================================================
# Does giving ScalingQViT MORE params (1.5× QSKA) change the ranking?
# ~1h on T4 GPU.

# !python experiments/run_gpu_benchmark.py --experiment 3 --device cuda --epochs 100 --batch_size 128 --num_seeds 3

# =====================================================================
# CELL 5: Download results (run after experiments complete)
# =====================================================================

# Pack results for download
# !cd experiments/results && zip -r /content/specqvit_results.zip .
# Then: Files panel → download specqvit_results.zip

# Or copy to Google Drive:
# !cp -r experiments/results /content/drive/MyDrive/specqvit_results/

# =====================================================================
# CELL 6: Quick results summary
# =====================================================================

import json, glob, os
results_dirs = glob.glob('experiments/results/gpu_*')
for rdir in results_dirs:
    print(f"\n{'='*60}")
    print(f"Results: {os.path.basename(rdir)}")
    print(f"{'='*60}")
    seed_files = sorted(glob.glob(os.path.join(rdir, 'seed_*.json')))
    if not seed_files:
        print("  (no results yet)")
        continue
    
    # Aggregate across seeds
    model_accs = {}
    for sf in seed_files:
        with open(sf) as f:
            data = json.load(f)
        for mname, mdata in data.get('models', {}).items():
            if mdata.get('error'):
                continue
            if mname not in model_accs:
                model_accs[mname] = []
            model_accs[mname].append(mdata['test_acc'])
    
    print(f"  Seeds completed: {len(seed_files)}")
    print(f"  {'Model':<25s} {'Mean ACC':>10s} {'Std':>8s} {'N':>4s} {'Params':>8s}")
    print(f"  {'-'*55}")
    
    # Get param counts from first seed
    with open(seed_files[0]) as f:
        first_data = json.load(f)
    
    # Sort by mean accuracy
    for mname in sorted(model_accs, key=lambda m: -sum(model_accs[m])/len(model_accs[m])):
        accs = model_accs[mname]
        params = first_data['models'].get(mname, {}).get('n_params', '?')
        print(f"  {mname:<25s} {sum(accs)/len(accs):>10.4f} {(sum((a-sum(accs)/len(accs))**2 for a in accs)/max(len(accs)-1,1))**0.5:>8.4f} {len(accs):>4d} {params:>8s}")
