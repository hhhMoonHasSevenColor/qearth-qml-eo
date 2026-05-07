"""Cherrat 2024 model reproductions for R6 implementation-correctness gate.

Per `experiments/cherrat_reproduction.md`:
  Reproduce Cherrat 2024 Table 4 RetinaMNIST results within ±0.02 AUC on
  ≥3/4 models. This validates our `specqvit/rbs.py` Q.O.L. implementation
  before any EO experiment.

Implemented models:
  - OrthoFNN          (baseline, no transformer): single Q.O.L. on image features
  - OrthoPatchWise    (trivial attention):       per-patch independent Q.O.L.
  - OrthoTransformer  (full attention):          V/W via Q.O.L., classical softmax
  - CompoundTransformer (compound matrix):       full implementation TODO

All use the fast classical-equivalent path (qol_matrix_torch) — same as Cherrat's
"Classical (JAX)" Table 4 column.
"""

from experiments.cherrat_models.ortho_models import (
    CherratOrthoFNN,
    CherratOrthoPatchWise,
    CherratOrthoTransformer,
)

__all__ = [
    "CherratOrthoFNN",
    "CherratOrthoPatchWise",
    "CherratOrthoTransformer",
]
