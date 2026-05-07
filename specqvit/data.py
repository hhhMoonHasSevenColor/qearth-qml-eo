"""
specqvit.data
=============

Multispectral EO data loading, augmentation, and synthetic spectral-signature
task generation for SpecQViT experiments.

Per advisor 2026-04-27 critique on input-spec consistency (§5.5.1 update),
each dataset has its own per-dataset configuration:

    Dataset                 Bands           Chip size    Band-group sizes
    m-EuroSAT (13-band)     13 (S2)         64×64        (3, 3, 2, 5)
    EuroSAT-RGB             3  (B2,B3,B4)   64×64        (3, 0, 0, 0)
    m-So2Sat (S2-only)      10 (S2 subset)  32×32        (3, 3, 2, 2)
    CABUAR                  13 (S2)         64×64        (3, 3, 2, 5)
    m-BigEarthNet           12 (S2 -B10)    120×120 → 64 (3, 3, 2, 4)

Implementation status (P1, 2026-04-28):
  - SyntheticSpectralDataset: fully implemented (used for §5 Experiment 4a
    pullback-QFIM gate)
  - Real-dataset loaders: stub interfaces with informative error messages
    (real data via GEO-Bench / official repos in P1-week-2)
  - Augmentation: §5.5.2 compliant (flip + rot90 only, no MixUp/CutMix)
  - Per-band z-score normalisation
  - Seeded train/val/test split utilities (10 seeds per §5.5.6)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset


# ============================================================================
# Per-dataset configuration
# ============================================================================


@dataclass
class DatasetConfig:
    """Per-dataset input specification (§5.5.1)."""
    name: str
    num_bands: int
    chip_size: int
    band_groups: List[List[int]]
    num_classes: int
    task_type: str  # "single-label" or "binary" or "multi-label"


# Standard configs per §4 datasets table
DATASET_CONFIGS: Dict[str, DatasetConfig] = {
    "m-eurosat-13b": DatasetConfig(
        name="m-EuroSAT (13-band)",
        num_bands=13,
        chip_size=64,
        band_groups=[
            [0, 1, 2],            # Visible: B2, B3, B4
            [3, 4, 5],            # Red-edge: B5, B6, B7
            [6, 7],               # NIR: B8, B8A
            [8, 9, 10, 11, 12],   # SWIR + residual
        ],
        num_classes=10,
        task_type="single-label",
    ),
    "eurosat-rgb": DatasetConfig(
        name="EuroSAT-RGB",
        num_bands=3,
        chip_size=64,
        # Only Visible group populated; other groups empty (zero-padded for QSKA architectural identity)
        band_groups=[[0, 1, 2], [], [], []],
        num_classes=10,
        task_type="single-label",
    ),
    "m-so2sat-s2only": DatasetConfig(
        name="m-So2Sat (S2 channels only)",
        num_bands=10,
        chip_size=32,
        band_groups=[
            [0, 1, 2],   # Visible
            [3, 4, 5],   # Red-edge
            [6, 7],      # NIR
            [8, 9],      # SWIR (no residual since B1, B9, B10 absent)
        ],
        num_classes=17,
        task_type="single-label",
    ),
    "cabuar": DatasetConfig(
        name="CABUAR",
        num_bands=13,
        chip_size=64,
        band_groups=[
            [0, 1, 2],
            [3, 4, 5],
            [6, 7],
            [8, 9, 10, 11, 12],
        ],
        num_classes=2,  # binary: burned / unburned
        task_type="binary",
    ),
    "m-bigearthnet": DatasetConfig(
        name="m-BigEarthNet",
        num_bands=12,
        chip_size=64,  # resized from native 120×120
        band_groups=[
            [0, 1, 2],
            [3, 4, 5],
            [6, 7],
            [8, 9, 10, 11],  # SWIR + residual minus B10 (12 bands instead of 13)
        ],
        num_classes=43,
        task_type="multi-label",
    ),
    "indian-pines": DatasetConfig(
        name="Indian Pines (AVIRIS hyperspectral, 200-band corrected)",
        num_bands=200,
        chip_size=9,
        band_groups=[list(range(20 * g, 20 * (g + 1))) for g in range(10)],  # G=10, ~20 bands each
        num_classes=16,
        task_type="single-label",
    ),
    "pavia-c": DatasetConfig(
        name="Pavia Centre (ROSIS hyperspectral, 102 bands, 9 classes, 148k labeled pixels)",
        num_bands=102,
        chip_size=9,
        # 9 band-groups × ~11 bands each (visible-NIR only, ROSIS 430-860nm)
        band_groups=[list(range(11 * g, min(11 * (g + 1), 102))) for g in range(9)],
        num_classes=9,
        task_type="single-label",
    ),
    "salinas-a": DatasetConfig(
        name="Salinas-A (AVIRIS, 204-band corrected, 6 classes, small ~5k pixels)",
        num_bands=204,
        chip_size=9,
        band_groups=[list(range(20 * g, 20 * (g + 1))) for g in range(9)] + [list(range(180, 204))],
        num_classes=6,
        task_type="single-label",
    ),
    "pavia-u": DatasetConfig(
        name="Pavia University (ROSIS hyperspectral, 103 bands)",
        num_bands=103,
        chip_size=9,
        # Pavia: 9 band-groups × ~11-12 bands each (visible-NIR only, no SWIR — ROSIS sensor limited)
        band_groups=[
            list(range(0, 11)),    # G0  430-510 nm   blue
            list(range(11, 22)),   # G1  510-590 nm   green
            list(range(22, 34)),   # G2  590-670 nm   red
            list(range(34, 46)),   # G3  670-750 nm   red-edge transition
            list(range(46, 58)),   # G4  750-830 nm   NIR1
            list(range(58, 70)),   # G5  830-900 nm   NIR2
            list(range(70, 82)),   # G6  900-960 nm   NIR3
            list(range(82, 92)),   # G7  960-1010 nm  NIR water-edge
            list(range(92, 103)),  # G8  1010-860 nm? residual high-band
        ],
        num_classes=9,
        task_type="single-label",
    ),
    "salinas": DatasetConfig(
        name="Salinas (AVIRIS hyperspectral, 204-band corrected)",
        num_bands=204,
        chip_size=9,
        # Salinas: 10 groups, first 9 of 20 bands + last group of 24 bands = 204
        band_groups=[list(range(20 * g, 20 * (g + 1))) for g in range(9)] + [list(range(180, 204))],
        num_classes=16,
        task_type="single-label",
    ),
    "sen12flood": DatasetConfig(
        name="SEN12-FLOOD (S1 SAR + S2 multispectral)",
        num_bands=14,  # 12 S2 (no B10 — L2A drops cirrus) + 2 S1 (VV, VH)
        chip_size=64,
        band_groups=[
            [0, 1, 2],         # Visible: B2, B3, B4 (S2)
            [3, 4, 5],         # Red-edge: B5, B6, B7 (S2)
            [6, 7],            # NIR: B8, B8A (S2)
            [8, 9, 10, 11],    # SWIR + residual: B11, B12, B1, B9 (S2, no B10)
            [12, 13],          # SAR: VV, VH (S1) — G=5 architectural extension
        ],
        num_classes=2,  # binary: flooded / non-flooded
        task_type="binary",
    ),
}


# ============================================================================
# Synthetic spectral-signature task (used in Experiment 4a)
# ============================================================================


class SyntheticSpectralDataset(Dataset):
    """Pseudo-Sentinel-2 patches with known per-class band-group signatures.

    Used to validate the C2 pullback-QFIM interpretation direction (§5 Exp 4a)
    BEFORE applying the analysis to real EuroSAT.

    Construction:
      - num_classes classes, each with a known binary signature over 4 band-groups
        (signature_c[g] = 1 iff band-group g is "active" for class c)
      - Sample generation: for active groups, all bands have high mean (1.0 ± 0.1);
        for inactive groups, bands have low mean (0.1 ± 0.1). Plus overall noise.
      - Ground-truth signature is exposed via `signatures` attribute for the C2 gate.

    The §5 Exp 4a gate: per-class pullback-QFIM top-eigenvector should have
    Spearman ρ > 0.7 against `signatures[c]` on at least 4/6 classes.
    """

    # Default signatures per the plan example (Class A = high SWIR + low NIR, etc.)
    DEFAULT_SIGNATURES = np.array([
        [0, 0, 0, 1],  # Class 0: only SWIR
        [0, 1, 0, 0],  # Class 1: only Red-edge
        [1, 1, 0, 0],  # Class 2: Visible + Red-edge
        [0, 0, 1, 1],  # Class 3: NIR + SWIR
        [1, 0, 0, 1],  # Class 4: Visible + SWIR
        [0, 1, 1, 0],  # Class 5: Red-edge + NIR
    ], dtype=np.float32)

    def __init__(
        self,
        num_samples: int = 600,
        num_classes: int = 6,
        num_bands: int = 13,
        chip_size: int = 64,
        signatures: Optional[np.ndarray] = None,
        signal_mean: float = 1.0,
        background_mean: float = 0.1,
        noise_std: float = 0.1,
        global_noise_std: float = 0.05,
        seed: int = 42,
        config_key: str = "m-eurosat-13b",
    ):
        super().__init__()
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.num_bands = num_bands
        self.chip_size = chip_size
        self.signatures = signatures if signatures is not None else self.DEFAULT_SIGNATURES[:num_classes]
        assert self.signatures.shape == (num_classes, 4), \
            f"signatures must be shape ({num_classes}, 4), got {self.signatures.shape}"
        self.config = DATASET_CONFIGS[config_key]
        self.band_groups = self.config.band_groups
        self.signal_mean = signal_mean
        self.background_mean = background_mean
        self.noise_std = noise_std
        self.global_noise_std = global_noise_std

        rng = np.random.default_rng(seed)
        # Stratified labels: roughly equal samples per class
        labels = np.tile(np.arange(num_classes), num_samples // num_classes + 1)[:num_samples]
        rng.shuffle(labels)
        self.labels = labels

        # Pre-generate seeds for each sample (reproducibility)
        self.sample_seeds = rng.integers(0, 2**31 - 1, size=num_samples)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        cls = int(self.labels[idx])
        sig = self.signatures[cls]
        rng = np.random.default_rng(int(self.sample_seeds[idx]))

        patch = np.zeros((self.num_bands, self.chip_size, self.chip_size), dtype=np.float32)
        for g_idx, grp in enumerate(self.band_groups):
            mean = self.signal_mean if sig[g_idx] > 0 else self.background_mean
            for b in grp:
                if b < self.num_bands:
                    patch[b] = rng.normal(mean, self.noise_std, (self.chip_size, self.chip_size)).astype(np.float32)
        # Overall noise on top
        patch = patch + rng.normal(0, self.global_noise_std, patch.shape).astype(np.float32)

        return torch.from_numpy(patch), cls


# ============================================================================
# Real-dataset loader stubs (P1 placeholders)
# ============================================================================


# ============================================================================
# Real-dataset loaders (P1 week 2 implementation)
# ============================================================================


class EuroSATMSDataset(Dataset):
    """EuroSAT multispectral (13-band) dataset loader.

    Loads from local .tif files. Each .tif is 64×64 with 13 Sentinel-2 bands.
    Expects directory structure:

        root/
          AnnualCrop/      (one .tif per sample, 13-band)
          Forest/
          HerbaceousVegetation/
          ...

    Download from official Helber et al. 2017 release:
        https://madm.dfki.de/files/sentinel/EuroSATallBands.zip
    Extract to `data/raw/EuroSATallBands/` (or override with `root` kwarg).

    Total: 27,000 images across 10 classes. Used for §5 Experiment 1 m-EuroSAT
    13-band column (after stratified split per §5.5).
    """

    LABEL_MAP = {
        "AnnualCrop": 0, "Forest": 1, "HerbaceousVegetation": 2, "Highway": 3,
        "Industrial": 4, "Pasture": 5, "PermanentCrop": 6, "Residential": 7,
        "River": 8, "SeaLake": 9,
    }

    def __init__(self, root: str = "data/raw/EuroSATallBands"):
        super().__init__()
        try:
            import tifffile
            self._tifffile = tifffile
        except ImportError as e:
            raise ImportError(
                "EuroSAT MS loading requires `tifffile`. "
                "Install via `pip install tifffile`."
            ) from e

        import os
        # Search candidate paths
        candidates = [root, "data/raw/EuroSAT_MS", "data/raw/eurosat-13b"]
        self.data_root = None
        for cand in candidates:
            if os.path.isdir(cand):
                # Verify it has at least one expected class
                if any(os.path.isdir(os.path.join(cand, c)) for c in self.LABEL_MAP):
                    self.data_root = cand
                    break

        if self.data_root is None:
            raise FileNotFoundError(
                f"EuroSAT MS data not found in {candidates}. Download:\n"
                f"  wget https://madm.dfki.de/files/sentinel/EuroSATallBands.zip\n"
                f"  unzip EuroSATallBands.zip -d data/raw/\n"
                f"Then ensure {root}/AnnualCrop/, /Forest/, etc. exist."
            )

        self.samples: List[Tuple[str, int]] = []
        for class_name, class_id in self.LABEL_MAP.items():
            class_dir = os.path.join(self.data_root, class_name)
            if not os.path.isdir(class_dir):
                continue
            for fname in sorted(os.listdir(class_dir)):
                if fname.endswith(".tif"):
                    self.samples.append((os.path.join(class_dir, fname), class_id))

        if not self.samples:
            raise FileNotFoundError(f"No .tif files found in {self.data_root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        img = self._tifffile.imread(path).astype(np.float32)  # (H, W, 13) typically
        if img.ndim == 3 and img.shape[-1] == 13:
            img = img.transpose(2, 0, 1)  # (13, H, W)
        elif img.ndim == 3 and img.shape[0] == 13:
            pass  # already (13, H, W)
        else:
            raise ValueError(f"Unexpected EuroSAT shape {img.shape}")
        return torch.from_numpy(img), label

    def get_labels(self) -> np.ndarray:
        return np.array([s[1] for s in self.samples])


class HSIDataset(Dataset):
    """Generic hyperspectral image dataset loader (Indian Pines / Pavia / Salinas style).

    Standard HSI classification protocol: extract a small spatial window (typically
    9×9) centred on each labeled pixel and predict that pixel's class.

    Args:
        img_path: full path to image .mat file (cube shape (H, W, B) under some key)
        gt_path:  full path to ground-truth .mat file (label map shape (H, W) under some key)
        window_size: spatial window size (default 9; HSI standard)
        skip_unlabeled: only return pixels with ground-truth label > 0 (background skipped)
        normalise: "none" or "global_per_band" (per-band z-score across all pixels)

    Returns per __getitem__: (x, y) where
        x : torch.Tensor (B, ws, ws) float32 — z-score-normalised band cube window
        y : int 0..(num_classes-1) — class label (re-mapped from gt 1..K)
    """

    def __init__(
        self,
        img_path: str,
        gt_path: str,
        window_size: int = 9,
        skip_unlabeled: bool = True,
        normalise: str = "global_per_band",
    ):
        super().__init__()
        try:
            import scipy.io as sio
        except ImportError as e:
            raise ImportError("HSIDataset requires scipy.") from e
        import os
        if not os.path.isfile(img_path):
            raise FileNotFoundError(f"HSI cube not found at {img_path}")
        if not os.path.isfile(gt_path):
            raise FileNotFoundError(f"HSI ground truth not found at {gt_path}")

        img_mat = sio.loadmat(img_path)
        img_key = next(k for k in img_mat.keys() if not k.startswith("__"))
        cube = img_mat[img_key].astype(np.float32)
        gt_mat = sio.loadmat(gt_path)
        gt_key = next(k for k in gt_mat.keys() if not k.startswith("__"))
        gt = gt_mat[gt_key].astype(np.int64)
        assert cube.ndim == 3 and cube.shape[:2] == gt.shape

        H, W, B = cube.shape
        self.H, self.W, self.num_bands = H, W, B
        self.window_size = window_size
        self.window_pad = window_size // 2

        if normalise == "global_per_band":
            mean = cube.reshape(-1, B).mean(axis=0)
            std = cube.reshape(-1, B).std(axis=0).clip(min=1e-8)
            cube = (cube - mean) / std

        self.cube = np.ascontiguousarray(cube.transpose(2, 0, 1))  # (B, H, W)
        self.gt = gt
        self.cube_padded = np.pad(
            self.cube,
            ((0, 0), (self.window_pad, self.window_pad), (self.window_pad, self.window_pad)),
            mode="reflect",
        )

        ys, xs = np.where(gt > 0) if skip_unlabeled else np.where(np.ones_like(gt, dtype=bool))
        self.coords = list(zip(ys.tolist(), xs.tolist()))
        # Map ground-truth labels to 0..K-1 contiguous (handles non-contiguous classes
        # like Salinas-A which has gt={1, 10, 11, 12, 13, 14}, must become {0..5})
        raw_labels = np.array([gt[y, x] for (y, x) in self.coords], dtype=np.int64)
        unique_classes = sorted(np.unique(raw_labels).tolist())
        self.class_remap = {c: i for i, c in enumerate(unique_classes)}
        self.labels = np.array([self.class_remap[c] for c in raw_labels], dtype=np.int64)
        self.num_classes = len(unique_classes)

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, idx):
        y, x = self.coords[idx]
        y_p = y + self.window_pad
        x_p = x + self.window_pad
        ws = self.window_size
        patch = self.cube_padded[
            :, y_p - self.window_pad : y_p + self.window_pad + 1,
            x_p - self.window_pad : x_p + self.window_pad + 1,
        ]
        return torch.from_numpy(np.ascontiguousarray(patch)), int(self.labels[idx])

    def get_labels(self) -> np.ndarray:
        return self.labels


class PaviaCentreDataset(HSIDataset):
    """Pavia Centre ROSIS hyperspectral (102 bands, 9 classes, 148k labeled pixels).

    Larger than Pavia University, similar bands. Files: `Pavia.mat`, `Pavia_gt.mat`.
    """
    CLASS_NAMES = [
        "Water", "Trees", "Asphalt", "Self-Blocking Bricks", "Bitumen",
        "Tiles", "Shadows", "Meadows", "Bare Soil",
    ]
    def __init__(self, root: str = "data/raw", **kwargs):
        import os
        super().__init__(
            img_path=os.path.join(root, "Pavia.mat"),
            gt_path=os.path.join(root, "Pavia_gt.mat"),
            **kwargs,
        )


class SalinasADataset(HSIDataset):
    """Salinas-A AVIRIS hyperspectral (204-band, 6 classes, small ~5k pixel subset).

    Subset of full Salinas image. Files: `SalinasA_corrected.mat`, `SalinasA_gt.mat`.
    GT classes are non-contiguous {1, 10-14}; HSIDataset auto-remaps to {0..5}.
    """
    CLASS_NAMES = [
        "Brocoli_green_weeds_1",        # gt=1
        "Corn_senesced_green_weeds",    # gt=10
        "Lettuce_romaine_4wk",          # gt=11
        "Lettuce_romaine_5wk",          # gt=12
        "Lettuce_romaine_6wk",          # gt=13
        "Lettuce_romaine_7wk",          # gt=14
    ]
    def __init__(self, root: str = "data/raw", **kwargs):
        import os
        super().__init__(
            img_path=os.path.join(root, "SalinasA_corrected.mat"),
            gt_path=os.path.join(root, "SalinasA_gt.mat"),
            **kwargs,
        )


class PaviaUniversityDataset(HSIDataset):
    """Pavia University ROSIS hyperspectral (103 bands, 9 classes, ~42k labeled pixels).

    Expected files in `root` (default `data/raw/`):
        PaviaU.mat       — image cube, key 'paviaU', shape (610, 340, 103) uint16
        PaviaU_gt.mat    — ground truth, key 'paviaU_gt', shape (610, 340) uint8
    Source: http://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes
    """
    CLASS_NAMES = [
        "Asphalt", "Meadows", "Gravel", "Trees", "Painted metal sheets",
        "Bare Soil", "Bitumen", "Self-Blocking Bricks", "Shadows",
    ]
    def __init__(self, root: str = "data/raw", **kwargs):
        import os
        super().__init__(
            img_path=os.path.join(root, "PaviaU.mat"),
            gt_path=os.path.join(root, "PaviaU_gt.mat"),
            **kwargs,
        )


class SalinasDataset(HSIDataset):
    """Salinas AVIRIS hyperspectral (204-band corrected, 16 classes, ~54k labeled pixels).

    Expected files in `root`:
        Salinas_corrected.mat — cube key 'salinas_corrected', shape (512, 217, 204)
        Salinas_gt.mat        — gt key 'salinas_gt', shape (512, 217)
    """
    CLASS_NAMES = [
        "Brocoli_green_weeds_1", "Brocoli_green_weeds_2", "Fallow", "Fallow_rough_plow",
        "Fallow_smooth", "Stubble", "Celery", "Grapes_untrained",
        "Soil_vinyard_develop", "Corn_senesced_green_weeds",
        "Lettuce_romaine_4wk", "Lettuce_romaine_5wk", "Lettuce_romaine_6wk", "Lettuce_romaine_7wk",
        "Vinyard_untrained", "Vinyard_vertical_trellis",
    ]
    def __init__(self, root: str = "data/raw", **kwargs):
        import os
        super().__init__(
            img_path=os.path.join(root, "Salinas_corrected.mat"),
            gt_path=os.path.join(root, "Salinas_gt.mat"),
            **kwargs,
        )


class IndianPinesDataset(HSIDataset):
    """Indian Pines AVIRIS hyperspectral dataset (200-band corrected).

    Standard HSI benchmark: 145×145 pixels × 200 spectral bands (after removing
    24 water-absorption bands from original 224), 16 land cover classes plus
    background (class 0, unlabeled).

    Standard HSI classification protocol: extract a small spatial window (here
    9×9) centred on each labeled pixel and predict that pixel's class.

    Expected files in `root` (default `data/raw/`):
        Indian_pines_corrected.mat — image cube, key 'indian_pines_corrected', shape (145, 145, 200) uint16
        Indian_pines_gt.mat        — ground truth, key 'indian_pines_gt', shape (145, 145) uint8

    Download from http://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes
    or any of the standard HSI repository mirrors. (Manual download recommended;
    the EHU server has TLS issues with some clients.)

    Returns per __getitem__: (x, y) where
        x : torch.Tensor (200, 9, 9) float32 — z-score-normalised band cube
        y : int 0..15 — class label (re-mapped from gt 1..16 by subtracting 1)
    """

    CLASS_NAMES = [
        "Alfalfa", "Corn-notill", "Corn-mintill", "Corn",
        "Grass-pasture", "Grass-trees", "Grass-pasture-mowed", "Hay-windrowed",
        "Oats", "Soybean-notill", "Soybean-mintill", "Soybean-clean",
        "Wheat", "Woods", "Buildings-Grass-Trees-Drives", "Stone-Steel-Towers",
    ]
    def __init__(self, root: str = "data/raw", **kwargs):
        import os
        super().__init__(
            img_path=os.path.join(root, "Indian_pines_corrected.mat"),
            gt_path=os.path.join(root, "Indian_pines_gt.mat"),
            **kwargs,
        )


class MedMNISTDataset(Dataset):
    """Generic MedMNIST loader (RetinaMNIST, PathMNIST, etc.) for Cherrat reproduction.

    Used for the R6 implementation-correctness gate (§10 R6, P1 week 2):
    reproduce Cherrat 2024 Table 4 RetinaMNIST results within ±0.02 AUC.
    """

    def __init__(self, name: str = "retinamnist", split: str = "train",
                 root: Optional[str] = None, size: int = 28):
        super().__init__()
        try:
            import medmnist
            from medmnist import INFO
        except ImportError as e:
            raise ImportError(
                "MedMNIST loading requires `medmnist`. "
                "Install via `pip install medmnist`."
            ) from e

        # Default root: data/medmnist/ inside working directory
        if root is None:
            import os
            root = os.path.abspath("data/medmnist")
            os.makedirs(root, exist_ok=True)

        info = INFO[name]
        DataClass = getattr(medmnist, info["python_class"])
        self.dataset = DataClass(split=split, download=True, size=size, root=root)
        self.num_classes = len(info["label"])
        self.task_type = info["task"]
        self.name = name

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img, label = self.dataset[idx]
        # medmnist returns PIL image, convert to tensor
        img_arr = np.asarray(img, dtype=np.float32) / 255.0
        # Add channel dim if grayscale: (H, W) -> (1, H, W)
        if img_arr.ndim == 2:
            img_arr = img_arr[None, :, :]
        elif img_arr.ndim == 3:
            img_arr = img_arr.transpose(2, 0, 1)
        # MedMNIST labels are 1D arrays of shape (1,); convert to int
        label_int = int(np.asarray(label).flatten()[0])
        return torch.from_numpy(img_arr), label_int

    def get_labels(self) -> np.ndarray:
        labels = []
        for i in range(len(self.dataset)):
            _, label = self.dataset[i]
            labels.append(int(np.asarray(label).flatten()[0]))
        return np.array(labels)


class _RealDatasetStub(Dataset):
    """Placeholder for real EO datasets pending data download or implementation."""

    def __init__(self, config_key: str, **kwargs):
        config = DATASET_CONFIGS[config_key]
        raise NotImplementedError(
            f"Real loader for '{config.name}' not yet implemented. "
            f"For m-EuroSAT-13b, use EuroSATMSDataset directly. "
            f"For other datasets, P1 week 2 task. Expected sources: "
            f"GEO-Bench for m-So2Sat / m-BigEarthNet; CABUAR official release; "
            f"original EuroSAT repo (https://github.com/phelber/EuroSAT) for RGB."
        )


# ============================================================================
# Data augmentation (§5.5.2: flip + rot90 only; no MixUp/CutMix)
# ============================================================================


class FlipRot90Transform:
    """Augmentation pipeline per §5.5.2: H-flip + V-flip + Rot90 only."""

    def __init__(self, p_hflip: float = 0.5, p_vflip: float = 0.5, p_rot90: float = 0.75, seed: Optional[int] = None):
        self.p_hflip = p_hflip
        self.p_vflip = p_vflip
        self.p_rot90 = p_rot90
        self.rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """x: (C, H, W) → augmented (C, H, W)."""
        # Horizontal flip
        if self.rng.random() < self.p_hflip:
            x = torch.flip(x, dims=[-1])
        # Vertical flip
        if self.rng.random() < self.p_vflip:
            x = torch.flip(x, dims=[-2])
        # Random 0/90/180/270 rotation
        if self.rng.random() < self.p_rot90:
            k = int(self.rng.integers(1, 4))  # 1, 2, or 3 rotations
            x = torch.rot90(x, k=k, dims=[-2, -1])
        return x


class PerBandZScore:
    """Per-band z-score normalisation. Stats computed on train split only (§5.5.1)."""

    def __init__(self, mean: np.ndarray, std: np.ndarray):
        # mean, std: shape (num_bands,)
        self.mean = torch.from_numpy(mean.astype(np.float32))
        self.std = torch.from_numpy(std.astype(np.float32)).clamp(min=1e-8)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # x: (C, H, W) — normalise per band
        return (x - self.mean[:, None, None]) / self.std[:, None, None]


def compute_per_band_stats(dataset: Dataset, num_samples: int = 100) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-band mean and std from a subset of the (training) dataset."""
    samples = []
    for i in range(min(num_samples, len(dataset))):
        x, _ = dataset[i]
        if isinstance(x, torch.Tensor):
            x = x.numpy()
        samples.append(x)
    stack = np.stack(samples, axis=0)  # (N, C, H, W)
    mean = stack.mean(axis=(0, 2, 3))  # per-band mean
    std = stack.std(axis=(0, 2, 3)) + 1e-8
    return mean, std


# ============================================================================
# Augmented dataset wrapper
# ============================================================================


class AugmentedDataset(Dataset):
    """Wraps a base dataset with a sequence of transforms applied to the input image."""

    def __init__(self, base: Dataset, transforms: List[Callable]):
        self.base = base
        self.transforms = transforms

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y = self.base[idx]
        for t in self.transforms:
            x = t(x)
        return x, y


# ============================================================================
# Stratified split utilities (10 seeds per §5.5.6)
# ============================================================================


def stratified_split(
    labels: np.ndarray,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stratified train/val/test split given an array of labels.

    Returns indices into the labels array for each split.
    For multi-label tasks, pass argmax labels for stratification.
    """
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6, \
        f"split fractions must sum to 1, got {train_frac + val_frac + test_frac}"

    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []

    unique_labels = np.unique(labels)
    for lab in unique_labels:
        cls_idx = np.where(labels == lab)[0]
        rng.shuffle(cls_idx)
        n = len(cls_idx)
        n_train = int(n * train_frac)
        n_val = int(n * val_frac)
        train_idx.extend(cls_idx[:n_train])
        val_idx.extend(cls_idx[n_train:n_train + n_val])
        test_idx.extend(cls_idx[n_train + n_val:])

    return np.array(train_idx), np.array(val_idx), np.array(test_idx)


def make_dataloaders(
    dataset: Dataset,
    labels: Optional[np.ndarray] = None,
    batch_size: int = 32,
    seed: int = 42,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    augment_train: bool = True,
    normaliser: Optional[Callable] = None,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Build train/val/test DataLoaders with §5.5-compliant augmentation + normalisation.

    Args:
        dataset: base Dataset (must return (image, label))
        labels: array of all labels for stratification (if None, infers via __getitem__)
        batch_size: ...
        seed: split seed
        augment_train: apply FlipRot90 to train split only
        normaliser: PerBandZScore or similar (applied to all splits if provided)

    Returns:
        (train_loader, val_loader, test_loader)
    """
    if labels is None:
        labels = np.array([dataset[i][1] for i in range(len(dataset))])

    train_idx, val_idx, test_idx = stratified_split(
        labels, train_frac=train_frac, val_frac=val_frac, test_frac=1 - train_frac - val_frac, seed=seed
    )

    train_transforms: List[Callable] = []
    if normaliser is not None:
        train_transforms.append(normaliser)
    if augment_train:
        train_transforms.append(FlipRot90Transform(seed=seed + 1))

    eval_transforms: List[Callable] = []
    if normaliser is not None:
        eval_transforms.append(normaliser)

    train_ds = AugmentedDataset(Subset(dataset, train_idx.tolist()), train_transforms)
    val_ds = AugmentedDataset(Subset(dataset, val_idx.tolist()), eval_transforms)
    test_ds = AugmentedDataset(Subset(dataset, test_idx.tolist()), eval_transforms)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader


# ============================================================================
# Top-level dataset factory
# ============================================================================


def get_dataset(
    name: str,
    split: str = "all",  # "all" returns the full dataset (split via stratified_split)
    synthetic: bool = False,
    **kwargs,
) -> Dataset:
    """Factory for getting a dataset by name. P1: only synthetic is implemented.

    Args:
        name: dataset key (one of DATASET_CONFIGS keys), e.g. "m-eurosat-13b"
        split: "all" (recommended; split externally via stratified_split)
        synthetic: if True, return SyntheticSpectralDataset configured to match
                   the given dataset's input spec (num_bands, chip_size). Used
                   for pipeline development before real data is available.
        **kwargs: passed to the dataset constructor (e.g. num_samples for synthetic)
    """
    if name not in DATASET_CONFIGS:
        raise ValueError(f"Unknown dataset: {name}. Known: {list(DATASET_CONFIGS.keys())}")

    config = DATASET_CONFIGS[name]
    if synthetic:
        return SyntheticSpectralDataset(
            num_bands=config.num_bands,
            chip_size=config.chip_size,
            num_classes=min(6, config.num_classes),  # synthetic uses up to 6 classes
            config_key=name,
            **kwargs,
        )

    # Real-data loaders
    if name == "m-eurosat-13b":
        return EuroSATMSDataset(**kwargs)
    else:
        return _RealDatasetStub(name, **kwargs)


__all__ = [
    "DatasetConfig",
    "DATASET_CONFIGS",
    "SyntheticSpectralDataset",
    "EuroSATMSDataset",
    "HSIDataset",
    "IndianPinesDataset",
    "PaviaCentreDataset",
    "SalinasADataset",
    "PaviaUniversityDataset",
    "SalinasDataset",
    "MedMNISTDataset",
    "FlipRot90Transform",
    "PerBandZScore",
    "AugmentedDataset",
    "compute_per_band_stats",
    "stratified_split",
    "make_dataloaders",
    "get_dataset",
]
