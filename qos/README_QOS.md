# Quantum Oracle Sketching (QOS) — Earth Observation Reproduction

This directory packages the code that produced the QOS machine-size advantage
numbers reported in Section "Long-Term Claim: QOS for Large Heterogeneous Earth
Data" of the position paper (Pavia Centre and EuroSAT-MS, $4.4$–$5.8$ orders of
magnitude memory advantage across four cells).

## Provenance and license

All `pavia_*.py`, `es_*.py`, and `*_utils.py` files in this directory are
**adapted from the official Quantum Oracle Sketching reference implementation**:

> Zhao, Zlokapa, Neven, Babbush, Preskill, McClean, Huang (2026).
> *Exponential quantum advantage in processing massive classical data.*
> arXiv:2604.07639. Repository: <https://github.com/haimengzhao/quantum-oracle-sketching>.
> License: Apache License 2.0 (verbatim copy in `LICENSE_ZHAO_QOS_APACHE2.txt`).

The Apache 2.0 license permits redistribution with attribution; the per-file
attribution headers and this README satisfy that requirement.

## What is this directory's content

| File | Provenance | Modifications |
|------|------------|----------------|
| `pavia_utils.py` | Zhao 2026 `real_datasets/pavia_utils.py` | (i) personal absolute path replaced by `PAVIA_PATH` / `PAVIA_GT_PATH` environment variables with relative-path defaults |
| `pavia_pca.py`   | Zhao 2026 `real_datasets/pavia_pca.py`   | unchanged (only header added) |
| `pavia_svm.py`   | Zhao 2026 `real_datasets/pavia_svm.py`   | unchanged (only header added) |
| `eurosat_utils.py` | Zhao 2026 `real_datasets/eurosat_utils.py` | (i) personal absolute path replaced by `EUROSAT_PATH` environment variable with relative-path default |
| `es_pca.py`      | Zhao 2026 `real_datasets/es_pca.py`      | unchanged (only header added) |
| `es_svm.py`      | Zhao 2026 `real_datasets/es_svm.py`      | unchanged (only header added) |
| `qos_pavia_eo_pairs.py` | **New** (this paper) | Wrapper that runs the SVM and PCA scans on a curated subset of $12$ Pavia class pairs (the harder pairs after log1p-threshold sparsification) instead of the full $36$ combinations used by upstream `pavia_svm.py`. The $12$-pair list is reported in the position paper Section QOS. |
| `LICENSE_ZHAO_QOS_APACHE2.txt` | Zhao 2026 LICENSE | verbatim copy |
| `README_QOS.md` | **New** | this file |

## Data prerequisites

This code does not redistribute the raw EO datasets (license restrictions).
You must download them yourself and point the corresponding environment
variable at the local path:

| Dataset | Variable | Where to obtain |
|---------|----------|------------------|
| Pavia Centre image  | `PAVIA_PATH`    | <https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes> (`Pavia.mat`) |
| Pavia Centre GT     | `PAVIA_GT_PATH` | same source (`Pavia_gt.mat`) |
| EuroSAT-MS chips    | `EUROSAT_PATH`  | <https://github.com/phelber/EuroSAT> (the `EuroSATallBands.zip` extraction directory) |

Example (POSIX shell):
```bash
export PAVIA_PATH=/path/to/Pavia.mat
export PAVIA_GT_PATH=/path/to/Pavia_gt.mat
export EUROSAT_PATH=/path/to/EuroSATallBands
```

## Reproducing the position paper Section QOS numbers

The four headline cells (Pavia binary @ 88% acc, Pavia PCA @ 100% var, EuroSAT
binary @ 78% acc, EuroSAT PCA @ 100% var) are produced by four independent
scans:

```bash
# Pavia Centre, binary classification scan (12 curated class pairs)
python qos_pavia_eo_pairs.py --task accuracy --output_json pavia_size_vs_accuracy.json

# Pavia Centre, PCA dimension-reduction scan
python qos_pavia_eo_pairs.py --task variance --output_json pavia_size_vs_variance.json

# EuroSAT-MS, binary classification scan (uses upstream Zhao script unchanged)
python es_svm.py        # writes es_size_vs_accuracy.json by default

# EuroSAT-MS, PCA dimension-reduction scan
python es_pca.py        # writes es_size_vs_variance.json by default
```

The four reference JSONs live in `../results/qos/` of this submission package
(copied from the position paper's working directory `figures/qos_pavia/`); the
reproduction above should match them up to RNG and library-version drift.

## Mapping to the position paper

| Section QOS claim | Source JSON field |
|-------------------|-------------------|
| Pavia binary @ $88\%$ acc → $4.4$ OoM advantage | `pavia_size_vs_accuracy.json` (`raw_data_by_min_samples` at the threshold reaching the $0.88$ accuracy point) |
| Pavia PCA @ $100\%$ var → $5.1$ OoM advantage | `pavia_size_vs_variance.json` |
| EuroSAT-MS binary @ $78\%$ acc → $5.1$ OoM advantage | `es_size_vs_accuracy.json` |
| EuroSAT-MS PCA @ $100\%$ var → $5.8$ OoM advantage | `es_size_vs_variance.json` |
| Quantum machine size formula $2 \lceil \log_2(N+d) \rceil + \lceil \log_2(s) \rceil + 4$ | implemented in the per-pair body of `pavia_svm.py`, `es_svm.py`, and `qos_pavia_eo_pairs.py`. |

## Software environment

```
python >= 3.10
numpy
scipy
scikit-learn
tifffile        # EuroSAT chip loading
tqdm            # upstream scripts
matplotlib      # only for upstream figure scripts (not required for JSONs)
jax, jaxlib     # only required if running the original quickstart oracle code,
                # not required for this directory's machine-size scans
```

See `submission_package/requirements.txt` for the pinned environment used by
the position paper.

## Honest caveats

- The QOS scans here are **machine-size formula evaluations**, not end-to-end
  fault-tolerant QOS oracle executions. The position paper's Section QOS and
  Limitations paragraph state this explicitly: no fault-tolerant machine at
  the QOS scale exists today, so the resource-advantage claim is asymptotic
  rather than empirically benchmarked end to end.
- The Pavia $12$-pair selection is a curated subset of the $36$ combinations
  Zhao's upstream `pavia_svm.py` evaluates. The selection is documented in
  `qos_pavia_eo_pairs.py` (`PAVIA_EO_PAIRS_12`); reproducing the upstream
  $36$-pair version is straightforward by running `python pavia_svm.py`
  directly.
- The featurization is log1p magnitude-thresholding (Pavia threshold $7.8$,
  EuroSAT-MS threshold $7.0$); other principled featurizations (codebook-based,
  wavelet) would change the sparsity $s$ and therefore the absolute machine-size
  numbers but not the qualitative $4$–$6$ OoM range.
