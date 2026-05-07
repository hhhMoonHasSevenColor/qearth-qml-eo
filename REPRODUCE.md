# Reproducing the Position Paper Results

This document gives concrete command-line invocations for every experiment in
the paper. For the mapping from experiment → paper section/table/figure, see
`PAPER_MAP.md`. For QOS-specific instructions (Pavia + EuroSAT-MS) see
`qos/README_QOS.md`.

---

## 0. Quick start

```bash
# 1. Create a Python 3.10+ environment (conda example)
conda create -n qearth python=3.10
conda activate qearth

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Smoke test that the library imports
python -c "import specqvit; from specqvit.qska import QSKAHybrid; print('OK')"
```

The repository assumes you run all commands from the `submission_package/`
root directory (the directory containing this file). All experiment scripts
expect `specqvit/` and `experiments/` to be on the import path; the simplest
way is `export PYTHONPATH=$PWD` (POSIX) or `$env:PYTHONPATH = (Get-Location).Path`
(PowerShell) before running any command below.

---

## 1. Local experiments (CPU + optional GPU)

The experiments listed in this section run end-to-end on a workstation with a
single CUDA GPU (8+ GB) for QSKA / QViT cells, or pure CPU for kernel methods.
Wall-clock estimates are measured on a single NVIDIA RTX 4080 + Ryzen 9.

### 1.1 m-EuroSAT-13b paired Δ (paper §sec:eurosat-13b-rgb)

Reproduces the strong-form spectral mechanism table.

```bash
# Step 1 - run the m-EuroSAT-13b model on all 13 bands (3 seeds)
python experiments/run_meurosat_13b.py \
    --models qska_spectral_only papa_hqvit vit_tiny resnet18 resnet50 \
    --seeds 42 1337 2024 \
    --output_dir experiments/results/meurosat_13b

# Step 2 - run the same models on RGB-only (B2/B3/B4) input
python experiments/run_meurosat_13b.py --rgb_only \
    --models qska_spectral_only papa_hqvit vit_tiny resnet18 resnet50 \
    --seeds 42 1337 2024 \
    --output_dir experiments/results/meurosat_rgb

# Step 3 - compute paired difference
python experiments/compute_paired_diff_13b_rgb.py \
    --r13_dir experiments/results/meurosat_13b \
    --rgb_dir experiments/results/meurosat_rgb \
    --output experiments/results/exp3a_paired_13b_vs_rgb.json
```
Estimated wall-clock: 30–60 min for matched-parameter peers; ResNet-18 / -50 anchors add another 30 min on GPU.

### 1.2 m-EuroSAT-13b 10-seed scaling (paper §sec:eurosat-scaling-null)

Reproduces the absolute-accuracy NULL result.

```bash
python experiments/run_scaling_study.py \
    --reuse_500 \
    --sizes 50 100 200 500 \
    --seeds 42 1337 2024 7 13 2718 31415 6 99 2001 \
    --models qska_hybrid qska_hybrid_no_spectral qska_hybrid_linear vit_l4_h2 \
    --output_dir experiments/results/scaling

# Aggregate paired-permutation statistics
python experiments/aggregate_scaling.py --root experiments/results/scaling
```
Estimated wall-clock: 8–12 hours on a single RTX 4080 (40 paired observations × 4 models).

### 1.3 Indian Pines plateau (paper §sec:ip-plateau, §app:ip-full)

Reproduces the 5-model matched cluster (main) and the 9-model audit (appendix).

```bash
# Main 5-model matched cluster
python experiments/run_indianpines.py \
    --models qska_hybrid_ip qska_hybrid_no_spectral_ip qska_hybrid_linear_ip vit_l4_h2_ip cherrat_qvit_hybrid_fat_ip \
    --seeds 42 1337 2024 \
    --samples_per_class 10 30 50 100 \
    --output experiments/results/indianpines/raw_results.json

# Additional 4 models for the appendix table
python experiments/run_indianpines.py \
    --models vit_tiny_ip papa_hqvit_ip cherrat_qvit_hybrid_slim_ip qska_spectral_ip \
    --seeds 42 1337 2024 \
    --samples_per_class 10 30 50 100 \
    --output experiments/results/indianpines_controls/raw_results.json
```
Estimated wall-clock: 1–2 hours total (IP is small).

### 1.4 QFIM Phase 2 (paper §sec:qfim)

Reproduces both the synthetic gate (6/6) and the real m-EuroSAT 10/10 dominant band-group analysis.

```bash
python experiments/run_exp4a_synthetic_pullback_qfim.py \
    --output experiments/results/exp4a_synthetic_qfim.json

python experiments/run_exp4b_real_eurosat_pullback.py \
    --output experiments/results/exp4b_real_eurosat_pullback.json
```
Estimated wall-clock: 10–30 min total (the real EuroSAT step needs a trained QSKA-Hybrid checkpoint; the script trains one on the fly if absent).

### 1.5 QOS Pavia + EuroSAT-MS reproduction (paper §sec:qos)

See `qos/README_QOS.md` for the full instructions. Headline:

```bash
# Set local data paths
export PAVIA_PATH=/path/to/Pavia.mat
export PAVIA_GT_PATH=/path/to/Pavia_gt.mat
export EUROSAT_PATH=/path/to/EuroSATallBands

# Pavia (12 curated class pairs reported in the paper)
python qos/qos_pavia_eo_pairs.py --task accuracy --output_json qos/pavia_size_vs_accuracy.json
python qos/qos_pavia_eo_pairs.py --task variance --output_json qos/pavia_size_vs_variance.json

# EuroSAT-MS (Zhao 2026 upstream scripts, unchanged)
python qos/es_svm.py
python qos/es_pca.py
```
Estimated wall-clock: 30–60 min total (CPU only).

---

## 2. Kaggle-hosted experiments (T4 GPU free tier)

The following cells of the paper were trained on Kaggle's free-tier T4 GPU
infrastructure rather than locally. The notebooks are included in
`kaggle_notebooks/` for transparency; the JSON outputs they produced are in
`results/`. To re-run end-to-end, upload the `.ipynb` to Kaggle and attach the
indicated dataset.

| Paper section | Notebook | Kaggle dataset attachment | Acc | Result file |
|---------------|----------|----------------------------|-----|-------------|
| §QSKA-Hybrid SEN12-FLOOD pilot | `kaggle_notebooks/kaggle_qska_sen12flood.ipynb` (uses `inject_v8.py` patches) | `rhythmroy/sen12flood-flood-detection-dataset` | T4 GPU | `results/sen12flood/sen12flood_v8_results.json` |
| §nearterm-family QGNN row | `kaggle_notebooks/kaggle_qgnn_eurosat_13b.ipynb` | `apollo2506/eurosat-dataset` | T4 GPU | `results/qgnn/qgnn_13b_v3_results.json` |
| §nearterm-family QGNN superpixel | `kaggle_notebooks/kaggle_qgnn_eurosat_superpixel.ipynb` | `apollo2506/eurosat-dataset` | T4 GPU | `results/qgnn/qgnn_rgb_v6_results.json` |
| §nearterm-family QKM row | `kaggle_notebooks/kaggle_qkm_eurosat_13b.ipynb` | `apollo2506/eurosat-dataset` | CPU | `results/qkm/qkm_eurosat_13b_v3_results.json` |
| §nearterm-family QKM (IP/Pavia, app) | `kaggle_notebooks/kaggle_qkm_pqk.ipynb` | `howtoxyz/indian-pines` + `syamkakarla/pavia-university-hsi` | CPU | `results/qkm/qkm_ippavia_v6_results.json` |

Anonymity note: the kernel-metadata IDs were anonymized to `anonymous/...`
before this submission (see Stage 1 anonymization log).

The QCBM and QRC notebooks (`kaggle_notebooks/kaggle_qcbm_eurosat_pasture.ipynb`,
`kaggle_notebooks/kaggle_qrc_nino34.ipynb`) are included to support
Appendix `app:honest-exclusions`. They were excluded from the cross-family
benchmark after the fairness audits documented there; their inclusion in this
submission is for audit transparency, not Tier-1 evidence.

---

## 3. Figures

All position-paper figures are regenerated by scripts in `figures/`:

```bash
python figures/generate_figs_3_to_7.py     # cross-family d, SEN12 F1, paired Δ, QFIM, QOS
python figures/generate_fig09.py           # SEN12-FLOOD 5-axis decomposition
python figures/generate_master_fig1_concept.py    # alignment principle + token reframe
python figures/generate_master_fig3_empirical.py  # 4-panel near-term dashboard
python figures/generate_fig08.py           # alignment registry (literature scoring)
```

Each script reads from `results/` and writes both `.pdf` and `.png` outputs to
the script's working directory.

---

## 4. Hardware reproducibility note

Local QSKA-Hybrid scaling runs (§sec:eurosat-scaling-null) used PyTorch 2.x
with CUDA 12.1; on Windows, the original 10-seed scaling required
`batch_size = 32` to work around a `STATUS_STACK_BUFFER_OVERRUN` from the
default PyTorch CUDA allocator at `batch_size = 64`. The retry pattern is
documented in `experiments/results/exp2_scaling.md` (now copied to
`results/eurosat/exp2_scaling.md`). On Linux this workaround is not needed.
