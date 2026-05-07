# Submission Code Package — QML for Earth Observation (Position Paper)

> **Anonymity notice:** This repository is anonymized for double-blind review.
> Author identity has been scrubbed from all source files, Kaggle notebook
> metadata, and revision history. Upon acceptance the repository will be
> re-uploaded under author identity with a citation pointer here.

This package accompanies the NeurIPS 2026 Position Papers track submission on
quantum machine learning for Earth observation. It contains every piece of
code, every raw experiment-output JSON, and every figure-generation script that
the paper draws on.

The paper itself is a separate PDF; this directory is its reproducibility
substrate.

## Project overview

The paper makes a three-part position claim, supported by four near-term
empirical cells (one positive, three null/negative) on Earth-observation data,
plus one long-term machine-size reproduction. The unifying axis is the
**structural-prior alignment principle**. Code in this directory enables a
reviewer to reproduce, inspect, or audit any quantitative number in the paper.

## Directory layout

```
submission_package/
├── README.md             ← this file
├── REPRODUCE.md          ← per-experiment command-line reproduction guide
├── PAPER_MAP.md          ← paper section / table / figure → code / data file
├── requirements.txt      ← pinned Python dependencies
│
├── specqvit/             ← core library (QSKA-Hybrid, RBS gates, baselines,
│                            data loaders, QFIM analysis, training utils,
│                            statistical helpers, unit tests)
├── experiments/          ← runner scripts per experiment family (m-EuroSAT,
│                            SEN12-FLOOD inputs, Indian Pines, paired Δ scan,
│                            10-seed scaling, QFIM Phase 2, gpu benchmark)
├── kaggle_notebooks/     ← Jupyter notebooks for cells trained on Kaggle T4
│                            (QSKA SEN12-FLOOD, QKM PQK, QGNN EQGC, QCBM/QRC
│                            audit-failure exemplars), with anonymized
│                            kernel-metadata.json
├── qos/                  ← QOS Pavia + EuroSAT-MS reproduction. Adapted from
│                            Zhao 2026 Apache-2.0 reference repo (see
│                            qos/README_QOS.md and LICENSE_ZHAO_QOS_APACHE2.txt)
├── results/              ← raw JSON outputs cited by the paper, organised by
│                            experiment family (eurosat / sen12flood / qkm /
│                            qgnn / qfim / qos / indianpines)
└── figures/              ← matplotlib figure-generation scripts that consume
                             results/*.json and produce the PDF/PNG figures in
                             the paper
```

A more complete tree (including subdirectories under `results/` and per-script
roles) is in **PAPER_MAP.md**.

## Quick start

```bash
pip install -r requirements.txt
export PYTHONPATH=$PWD                    # POSIX shell
python -c "import specqvit; print('OK')"  # smoke test the library imports
```

For per-experiment commands, runtime estimates, and dataset prerequisites, see
**REPRODUCE.md**. For QOS-specific instructions (Pavia + EuroSAT-MS data,
license attribution), see **qos/README_QOS.md**.

## Licensing

This submission combines code under two licenses:

- **`qos/` directory** — adapted from the Quantum Oracle Sketching reference
  implementation (Zhao et al. 2026, github.com/haimengzhao/quantum-oracle-sketching),
  which is **Apache License 2.0**. The verbatim license text is in
  `qos/LICENSE_ZHAO_QOS_APACHE2.txt`. Per-file attribution headers and the
  modification log in `qos/README_QOS.md` satisfy the redistribution
  requirements.
- **All other code** (`specqvit/`, `experiments/`, `kaggle_notebooks/`,
  `figures/`, plus the wrapper script `qos/qos_pavia_eo_pairs.py`) is original
  to this submission and will be released under MIT License upon
  de-anonymization. During the double-blind review window the code is provided
  for reviewer use only.

## Citation

```
@inproceedings{anonymous2026qmleo,
  title  = {[Title of submission, anonymized]},
  author = {{Anonymous}},
  booktitle = {Proceedings of the 40th Conference on Neural Information Processing Systems
               (NeurIPS) Position Papers Track},
  year   = {2026},
  note   = {Under review.}
}
```

## Reviewer-facing notes

- **No raw datasets are redistributed in this package.** Pavia Centre,
  EuroSAT-MS, SEN12-FLOOD, Indian Pines, and m-EuroSAT-13b are all standard
  public datasets; download instructions are in the per-experiment README
  sections of REPRODUCE.md and qos/README_QOS.md.
- **Some cells were trained on Kaggle's free-tier T4 GPU** rather than locally;
  the corresponding `.ipynb` notebooks are included in `kaggle_notebooks/`
  with the JSON outputs they produced curated under `results/`. These can be
  re-run on Kaggle by uploading the notebook with the indicated dataset
  attachment (see REPRODUCE.md §2).
- **The QFIM analysis in §sec:qfim is the Phase 2 input-space pullback
  formulation.** The Phase 3 PennyLane proper QFIM analysis (treating the
  encoding-angle map as the differentiation variable) is deferred to the
  forthcoming companion methods paper.
- **The QOS scans are machine-size formula evaluations**, not end-to-end
  fault-tolerant QOS oracle executions, as discussed in `qos/README_QOS.md`
  and the paper's Limitations paragraph.
