# ============================================================================
# This file is adapted from the official Quantum Oracle Sketching repository:
#   https://github.com/haimengzhao/quantum-oracle-sketching
# Original work: Zhao et al. (2026), "Exponential quantum advantage in
#   processing massive classical data", arXiv:2604.07639
# Original license: Apache License 2.0 (see LICENSE_ZHAO_QOS_APACHE2.txt).
#
# Modifications by the position-paper authors are documented per-file in
# README_QOS.md; substantive changes are limited to (i) removing personal
# absolute paths and (ii) the Pavia 12-class-pair subset wrapper
# (qos_pavia_eo_pairs.py).
# ============================================================================

"""EuroSAT-MS chip-level loader for QOS reproduction.

Each Sentinel-2 chip is a 64x64x13 multispectral image; we flatten the whole
chip into a 53,248-dim feature vector, log1p-normalize, and threshold-sparsify.
Closer to PBMC68k regime in feature dimensionality than Pavia or Indian Pines.
"""

import os

import numpy as np
import scipy.sparse as sp
import tifffile
from sklearn.preprocessing import LabelEncoder

# Set the EUROSAT_PATH environment variable to the EuroSAT-MS extraction
# root (the directory that contains the per-class subdirectories of .tif
# Sentinel-2 chips). Default assumes data/raw/EuroSATallBands under project root.
DEFAULT_ES_ROOT = os.environ.get(
    "EUROSAT_PATH",
    os.path.join("data", "raw", "EuroSATallBands"),
)


def _list_chips(root, max_per_class, rng):
    classes = sorted([d for d in os.listdir(root)
                      if os.path.isdir(os.path.join(root, d))])
    paths, labels = [], []
    for c in classes:
        cdir = os.path.join(root, c)
        files = sorted(os.listdir(cdir))
        if max_per_class and len(files) > max_per_class:
            idx = rng.choice(len(files), size=max_per_class, replace=False)
            files = [files[i] for i in idx]
        for f in files:
            paths.append(os.path.join(cdir, f))
            labels.append(c)
    return paths, np.array(labels), classes


def load_eurosat_data(
    min_samples=1,
    normalize=True,
    binary=True,
    sparsify_log_thresh=7.0,
    max_per_class=120,
    seed=42,
    root=DEFAULT_ES_ROOT,
):
    rng = np.random.default_rng(seed)
    paths, labels_str, all_classes = _list_chips(root, max_per_class, rng)

    if binary:
        u, counts = np.unique(labels_str, return_counts=True)
        top2 = u[np.argsort(counts)[-2:]]
        mask = np.isin(labels_str, top2)
        paths = [p for p, m in zip(paths, mask) if m]
        labels_str = labels_str[mask]

    le = LabelEncoder()
    y = le.fit_transform(labels_str)
    label_names = list(le.classes_)

    N = len(paths)
    chip0 = tifffile.imread(paths[0])
    H, W, B = chip0.shape
    D = H * W * B
    X = np.empty((N, D), dtype=np.float32)
    X[0] = chip0.astype(np.float32).reshape(-1)
    for i in range(1, N):
        X[i] = tifffile.imread(paths[i]).astype(np.float32).reshape(-1)

    if normalize:
        X = np.log1p(X)
    X[X < sparsify_log_thresh] = 0.0
    X = sp.csr_matrix(X)

    if min_samples > 1:
        X, _ = filter_features_by_frequency(X, min_samples)

    return X, y, label_names


def filter_features_by_frequency(X, min_samples):
    if sp.issparse(X):
        col_counts = np.asarray((X != 0).sum(axis=0)).ravel()
    else:
        col_counts = np.sum(X != 0, axis=0).ravel()
    feat_idx = np.where(col_counts >= min_samples)[0]
    return X[:, feat_idx], feat_idx


def get_min_samples_sweep():
    """Log-spaced thresholds. With max_per_class=120 and 10 classes,
    N <= 1200, so we sweep 1 to 1100 in 60 log-spaced points."""
    return list(np.unique(np.logspace(0, np.log10(1100), 60).astype(int)))
