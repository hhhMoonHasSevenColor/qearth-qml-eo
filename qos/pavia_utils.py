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

import os

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
from sklearn.preprocessing import LabelEncoder

# Set the PAVIA_PATH and PAVIA_GT_PATH environment variables to your local
# Pavia Centre .mat files. Defaults assume the standard relative layout
# data/raw/Pavia.mat and data/raw/Pavia_gt.mat under the project root.
DEFAULT_PAVIA_PATH = os.environ.get(
    "PAVIA_PATH",
    os.path.join("data", "raw", "Pavia.mat"),
)
DEFAULT_PAVIA_GT_PATH = os.environ.get(
    "PAVIA_GT_PATH",
    os.path.join("data", "raw", "Pavia_gt.mat"),
)


def load_pavia_data(
    min_samples=1,
    normalize=True,
    binary=True,
    patch_size=15,
    sparsify_log_thresh=7.8,
    max_per_class=300,
    seed=42,
    pavia_path=DEFAULT_PAVIA_PATH,
    pavia_gt_path=DEFAULT_PAVIA_GT_PATH,
):
    """Load Pavia Centre and build (N, K^2 * B) sparse pixel-patch matrix.

    Each labeled pixel becomes a sample whose feature vector is its K x K spatial
    neighborhood across all 102 spectral bands, log1p-normalized and thresholded
    so that entries with log1p(value) < sparsify_log_thresh are zero. This mimics
    the sparse, high-dimensional regime of PBMC68k single-cell expression data,
    where many (gene, cell) entries are zero.
    """
    img = sio.loadmat(pavia_path)["pavia"].astype(np.float32)
    gt = sio.loadmat(pavia_gt_path)["pavia_gt"]

    H, W, B = img.shape
    pad = patch_size // 2
    img_p = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")

    rng = np.random.default_rng(seed)
    coords, labels = [], []
    for c in range(1, int(gt.max()) + 1):
        ys, xs = np.where(gt == c)
        if len(ys) == 0:
            continue
        if max_per_class is not None and len(ys) > max_per_class:
            idx = rng.choice(len(ys), size=max_per_class, replace=False)
            ys, xs = ys[idx], xs[idx]
        coords.extend(zip(ys.tolist(), xs.tolist()))
        labels.extend([int(c)] * len(ys))

    coords = np.array(coords, dtype=np.int32)
    labels = np.array(labels, dtype=np.int32)

    if binary:
        unique, counts = np.unique(labels, return_counts=True)
        top2 = unique[np.argsort(counts)[-2:]]
        mask = np.isin(labels, top2)
        coords = coords[mask]
        labels = labels[mask]

    le = LabelEncoder()
    y = le.fit_transform(labels)
    label_names = [f"class{int(c)}" for c in le.classes_]

    N = len(coords)
    D = patch_size * patch_size * B
    X = np.empty((N, D), dtype=np.float32)
    for i in range(N):
        yy, xx = coords[i]
        X[i] = img_p[yy : yy + patch_size, xx : xx + patch_size, :].reshape(-1)

    if normalize:
        X = np.log1p(X)

    X[X < sparsify_log_thresh] = 0.0
    X = sp.csr_matrix(X)

    if min_samples > 1:
        X, _ = filter_features_by_frequency(X, min_samples)

    return X, y, label_names


def filter_features_by_frequency(X, min_samples):
    """Keep features (columns) that are non-zero in at least min_samples rows."""
    if sp.issparse(X):
        col_counts = np.asarray((X != 0).sum(axis=0)).ravel()
    else:
        col_counts = np.sum(X != 0, axis=0).ravel()
    feat_idx = np.where(col_counts >= min_samples)[0]
    return X[:, feat_idx], feat_idx


def get_min_samples_sweep():
    """Log-spaced thresholds. With K=15, 300/class, thresh=7.8 the maximum
    per-feature column count is ~970, so we sweep 1 to 900 over 80 log-spaced
    points to give dense, paper-like curves."""
    return list(np.unique(np.logspace(0, np.log10(900), 80).astype(int)))
