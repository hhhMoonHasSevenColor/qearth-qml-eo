# §5 Experiment 2 — Scaling Study (m-EuroSAT 13-band)

**Sample-efficiency curves: test ACC vs samples/class.** Sizes evaluated: [50, 100, 200, 500]. Per-cell value: mean ± 95% bootstrap CI across seeds.

## ACC scaling table

| Model | role | n=50/class | n=100/class | n=200/class | n=500/class |
|---|---|---|---|---|---|
| qska_hybrid | peer | 0.747 [0.660, 0.800] | 0.827 [0.820, 0.840] | 0.850 [0.840, 0.860] | 0.894 [0.892, 0.898] |
| vit | peer | 0.800 [0.760, 0.840] | 0.833 [0.800, 0.870] | 0.860 [0.850, 0.865] | 0.913 [0.898, 0.928] |
| papa_hqvit | peer | 0.780 [0.740, 0.840] | 0.823 [0.810, 0.830] | 0.862 [0.840, 0.875] | 0.905 [0.890, 0.914] |
| cherrat_qvit | peer | 0.693 [0.660, 0.720] | 0.753 [0.740, 0.760] | 0.780 [0.765, 0.790] | 0.819 [0.766, 0.848] |
| qska | ablation | 0.620 [0.560, 0.720] | 0.723 [0.720, 0.730] | 0.773 [0.745, 0.790] | 0.836 [0.830, 0.840] |
| resnet18 | anchor | 0.660 [0.580, 0.740] | 0.687 [0.610, 0.840] | 0.818 [0.675, 0.930] | 0.893 [0.844, 0.930] |
| resnet50 | anchor | 0.280 [0.220, 0.380] | 0.567 [0.530, 0.600] | 0.802 [0.580, 0.955] | 0.951 [0.944, 0.954] |

## AUC scaling table

| Model | role | n=50/class | n=100/class | n=200/class | n=500/class |
|---|---|---|---|---|---|
| qska_hybrid | peer | 0.955 [0.948, 0.966] | 0.972 [0.970, 0.975] | 0.980 [0.974, 0.985] | 0.991 [0.990, 0.993] |
| vit | peer | 0.969 [0.963, 0.977] | 0.973 [0.957, 0.983] | 0.987 [0.986, 0.988] | 0.994 [0.992, 0.995] |
| papa_hqvit | peer | 0.966 [0.965, 0.968] | 0.976 [0.967, 0.983] | 0.985 [0.978, 0.990] | 0.991 [0.990, 0.992] |
| cherrat_qvit | peer | 0.941 [0.922, 0.950] | 0.962 [0.954, 0.965] | 0.971 [0.969, 0.975] | 0.980 [0.972, 0.984] |
| qska | ablation | 0.921 [0.912, 0.928] | 0.949 [0.943, 0.955] | 0.964 [0.962, 0.965] | 0.981 [0.979, 0.982] |
| resnet18 | anchor | 0.946 [0.940, 0.950] | 0.913 [0.857, 0.987] | 0.976 [0.946, 0.997] | 0.993 [0.988, 0.997] |
| resnet50 | anchor | 0.631 [0.584, 0.715] | 0.866 [0.858, 0.878] | 0.956 [0.881, 0.998] | 0.998 [0.997, 0.998] |

## Degradation @50/class vs @500/class (ACC drop when data shrinks 10×)

| Model | role | ACC@500 | ACC@50 | drop | drop / ACC@500 (relative) |
|---|---|---|---|---|---|
| qska_hybrid | peer | 0.894 | 0.747 | +0.147 | +0.165 |
| vit | peer | 0.913 | 0.800 | +0.113 | +0.124 |
| papa_hqvit | peer | 0.905 | 0.780 | +0.125 | +0.138 |
| cherrat_qvit | peer | 0.819 | 0.693 | +0.126 | +0.154 |
| qska | ablation | 0.836 | 0.620 | +0.216 | +0.258 |
| resnet18 | anchor | 0.893 | 0.660 | +0.233 | +0.261 |
| resnet50 | anchor | 0.951 | 0.280 | +0.671 | +0.705 |

Lower drop = more sample-efficient (parameter-efficient narrative I5). Smaller relative drop = the model retains a larger fraction of its full-data performance when data is scarce.

## Pairwise qska_hybrid (C1 main) vs each model (paired permutation, ACC)

Cherrat 2024 lineage compares: spatial-axis quantum (cherrat_qvit) vs spectral-axis quantum (qska_hybrid). The qska_hybrid_vs_cherrat_qvit row is the most direct C1 token-reframe head-to-head.

| Comparison | role | n=50 | n=100 | n=200 | n=500 |
|---|---|---|---|---|---|
| qska_hybrid_vs_vit | peer | Δ=-0.053, p=0.754 | Δ=-0.007, p=0.743 | Δ=-0.010, p=0.253 | Δ=-0.019, p=0.253 |
| qska_hybrid_vs_papa_hqvit | peer | Δ=-0.033, p=0.510 | Δ=+0.003, p=1.000 | Δ=-0.012, p=0.510 | Δ=-0.011, p=0.510 |
| qska_hybrid_vs_cherrat_qvit | peer | Δ=+0.053, p=0.497 | Δ=+0.073, p=0.253 | Δ=+0.070, p=0.253 | Δ=+0.075, p=0.253 |
| qska_hybrid_vs_qska | ablation | Δ=+0.127, p=0.253 | Δ=+0.103, p=0.253 | Δ=+0.077, p=0.253 | Δ=+0.058, p=0.253 |
| qska_hybrid_vs_resnet18 | anchor | Δ=+0.087, p=0.497 | Δ=+0.140, p=0.497 | Δ=+0.032, p=1.000 | Δ=+0.001, p=1.000 |
| qska_hybrid_vs_resnet50 | anchor | Δ=+0.467, p=0.253 | Δ=+0.260, p=0.253 | Δ=+0.048, p=1.000 | Δ=-0.057, p=0.253 |
