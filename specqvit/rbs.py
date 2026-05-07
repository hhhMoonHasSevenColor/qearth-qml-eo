"""
specqvit.rbs
============

Shared core module implementing Cherrat 2024's quantum-orthogonal-layer primitives.
Used by both QSKA (specqvit.qska) and SpecQViT-Compound (specqvit.compound).

Reference:
    Cherrat, El Amine, et al.
    "Quantum Vision Transformers."
    Quantum 8 (2024): 1265.
    arXiv:2209.08167v2

Key building blocks (all RBS-gate based, Hamming-weight preserving):

    1. RBS gate (Eq. 1 in paper)             ── rbs_gate
    2. Vector loader (§B.1, depth O(log d))  ── vector_loader
    3. Matrix loader (Fig 5)                 ── matrix_loader
    4. Quantum Orthogonal Layer (Q.O.L.) families:
       - Pyramid circuit (Fig 7, depth 2N-3)    ── pyramid_qol
       - X-circuit       (Fig 9, depth N-1)     ── x_circuit_qol
       - Butterfly       (Fig 8, depth log N)   ── butterfly_qol

Trainability inheritance:
    All Q.O.L. families preserve Hamming weight, so by Monbroussou et al.
    2023 (arXiv:2309.15547) they are not subject to standard barren plateaus.

Implementation status: vector_loader and 3 Q.O.L. families fully implemented.
matrix_loader is a basic implementation (sufficient for small N up to ~16).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pennylane as qml


# ============================================================================
# 1. RBS gate
# ============================================================================

def rbs_gate(theta: float, wires: Sequence[int]) -> None:
    """RBS (Reconfigurable Beam Splitter) gate, Cherrat 2024 Eq. (1).

    Matrix on the 2-qubit subspace (basis |00⟩, |01⟩, |10⟩, |11⟩)::

        RBS(θ) = ┌ 1     0       0    0 ┐
                 │ 0   cos(θ)  sin(θ) 0 │
                 │ 0  -sin(θ)  cos(θ) 0 │
                 └ 0     0       0    1 ┘

    Acts as identity on |00⟩ and |11⟩, rotates the |01⟩ ↔ |10⟩ subspace.
    Preserves Hamming weight by construction.

    Decomposition (Cherrat 2024 §2, Fig 6): 4 H + 2 R_y + 2 CZ.
    Note: PennyLane R_y(θ) implements `exp(-i θ Y / 2)`, so we pass `+θ` and
    `-θ` (not ±θ/2 as one might naively expect from the Fig 6 visual labels).
    Verified against Cherrat Eq. 1 in unit tests.

    Args:
        theta: rotation angle (in radians, trainable parameter).
        wires: pair of qubit indices [w1, w2].
    """
    w1, w2 = wires
    qml.Hadamard(wires=w1)
    qml.Hadamard(wires=w2)
    qml.CZ(wires=[w1, w2])
    qml.RY(+theta, wires=w1)
    qml.RY(-theta, wires=w2)
    qml.CZ(wires=[w1, w2])
    qml.Hadamard(wires=w1)
    qml.Hadamard(wires=w2)


def rbs_matrix(theta: float) -> np.ndarray:
    """Reference 4x4 matrix for RBS(θ) — used in unit tests."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([
        [1,  0,  0, 0],
        [0,  c,  s, 0],
        [0, -s,  c, 0],
        [0,  0,  0, 1],
    ], dtype=np.float64)


# ============================================================================
# 2. Vector loader (Cherrat 2024 §B.1)
# ============================================================================

def vector_loader(x: np.ndarray, wires: Sequence[int]) -> None:
    """Unary-basis vector loader, Cherrat 2024 §B.1.

    Loads a unit-norm classical vector x ∈ ℝ^d into the Hamming-weight-1
    superposition state::

        |x⟩ = Σ_{i=0..d-1} x_i |e_i⟩

    where |e_i⟩ has wires[i] in |1⟩ and all other wires in |0⟩.

    Construction: binary-tree of RBS gates, depth O(log d), gates d-1.
        - Start: X(wires[0]) → |1 0 0 ... 0⟩ (Hamming weight 1)
        - Recursively split amplitude between left and right halves.

    Args:
        x: input vector ∈ ℝ^d, must satisfy ||x|| ≈ 1.
        wires: d qubit indices to load into.
    """
    d = len(wires)
    x = np.asarray(x, dtype=np.float64)
    assert x.shape == (d,), f"x must have shape ({d},), got {x.shape}"
    norm = np.linalg.norm(x)
    assert abs(norm - 1.0) < 1e-6, f"x must be L2-normalised, got ||x||={norm}"

    # Initialize |1 0 ... 0⟩
    qml.PauliX(wires=wires[0])

    # Recursively distribute amplitude
    _vector_loader_recursive(x, list(wires))


def _vector_loader_recursive(x: np.ndarray, wires: list) -> None:
    """Helper: distributes amplitude currently on wires[0] (|1⟩) to all wires
    according to amplitudes in x (assumed unit-normalized).

    Sign-handling: at a recursion level where one side has a single leaf
    (half==1 or n-half==1), we use the signed value of that leaf directly
    in the atan2 angle. This preserves negative amplitudes through the binary
    tree. At internal levels (both sides have multiple leaves), we use
    positive sqrt-of-sum-of-squares norms.
    """
    n = len(wires)
    if n <= 1:
        return  # base case

    half = n // 2

    # Determine left and right "amplitudes" for the RBS angle:
    # - If a side has just 1 element, use signed value
    # - Otherwise use positive L2 norm
    if half == 1:
        left_amp = float(x[0])  # signed
    else:
        left_amp = float(np.sqrt(np.sum(x[:half] ** 2)))  # positive
    if (n - half) == 1:
        right_amp = float(x[half])  # signed
    else:
        right_amp = float(np.sqrt(np.sum(x[half:] ** 2)))  # positive

    # atan2(right_amp, left_amp) handles all sign combinations correctly
    if abs(left_amp) > 1e-12 or abs(right_amp) > 1e-12:
        angle = float(np.arctan2(right_amp, left_amp))
        rbs_gate(angle, [wires[0], wires[half]])

    # Recurse on each half. Note: divide by signed amplitudes to preserve sign
    # propagation. The deeper-level RBS will then re-sign correctly.
    if half > 1 and abs(left_amp) > 1e-12:
        _vector_loader_recursive(x[:half] / left_amp, wires[:half])
    if (n - half) > 1 and abs(right_amp) > 1e-12:
        _vector_loader_recursive(x[half:] / right_amp, wires[half:])


def inverse_vector_loader(x: np.ndarray, wires: Sequence[int]) -> None:
    """Inverse vector loader (adjoint of vector_loader).

    Used in Cherrat Fig 11 attention-coefficient circuit:
        After applying W on |x_j⟩ to get |W x_j⟩, applying
        ``inverse_vector_loader(x_i)`` produces a state where
        P(|1⟩ on first qubit) = |x_i^T W x_j|^2.
    """
    qml.adjoint(vector_loader)(x, wires)


# ============================================================================
# 3. Matrix loader (Cherrat 2024 Fig 5)
# ============================================================================

def matrix_loader(
    X: np.ndarray,
    top_wires: Sequence[int],
    bottom_wires: Sequence[int],
) -> None:
    """Matrix loader, Cherrat 2024 Fig 5, Hamming-weight 2 basis.

    Loads a Frobenius-normalized matrix X ∈ ℝ^{n×d} into the state::

        |X⟩ = (1/||X||_F) Σ_{i,j} X_{i,j} |e_i⟩_top |e_j⟩_bottom

    Procedure (Fig 5):
        1. vector_loader on top register loads (||x_0||, ||x_1||, ..., ||x_{n-1}||)
           where x_i is the i-th row of X.
        2. For each i: vector_loader(x_i / ||x_i||) on bottom register, conditioned
           on top qubit i being in |1⟩ (controlled application).

    Args:
        X: matrix ∈ ℝ^{n × d}, assumed Frobenius-normalised.
        top_wires: n qubit indices for the row register.
        bottom_wires: d qubit indices for the column register.
    """
    n, d = X.shape
    assert len(top_wires) == n, f"top_wires must have {n} qubits"
    assert len(bottom_wires) == d, f"bottom_wires must have {d} qubits"
    norm = float(np.linalg.norm(X))
    assert abs(norm - 1.0) < 1e-6, f"X must be Frobenius-normalised, got ||X||_F={norm}"

    # Step 1: Load row norms on top register
    row_norms = np.linalg.norm(X, axis=1)
    vector_loader(row_norms, top_wires)

    # Step 2: Conditional row loading on bottom register
    # For each row i with non-zero norm, apply vector_loader on bottom register
    # controlled by top_wires[i] being in |1⟩.
    # Since after Step 1 the top register is in superposition Σ ||x_i|| |e_i⟩,
    # the controlled loading produces Σ ||x_i|| |e_i⟩ |x_i / ||x_i||⟩ = the full |X⟩.
    for i in range(n):
        if row_norms[i] > 1e-12:
            normalized_row = X[i] / row_norms[i]
            # Apply controlled vector_loader: only execute when top_wires[i] is |1⟩
            qml.ctrl(vector_loader, control=top_wires[i])(normalized_row, bottom_wires)


# ============================================================================
# 4. Quantum Orthogonal Layer families
# ============================================================================
# Cherrat 2024 Table 1 — Comparison of the three Q.O.L. circuit families.
# All operate on N qubits in the Hamming-weight-1 basis (unary), implementing
# orthogonal d×d matrices when restricted to that basis.
#
#   Family       Connectivity        Depth       Gates           Trainable params
#   ─────────────────────────────────────────────────────────────────────────────
#   Pyramid      nearest-neighbour   2N - 3      N(N-1)/2 RBS    N(N-1)/2
#   X-circuit    nearest-neighbour   N - 1       2N - 3 RBS      2N - 3
#   Butterfly    all-to-all          log(N)      (N/2) log(N) RBS (N/2) log(N)
# ============================================================================


def pyramid_qol(thetas: np.ndarray, wires: Sequence[int]) -> None:
    """Pyramid quantum orthogonal layer, Cherrat 2024 Fig 7.

    Most expressive Q.O.L. family. Total N(N-1)/2 RBS angles arranged so that
    each pair (j, j+1) appears exactly N-1-j times, separated by adjacent-pair
    gates (preserves parameter independence).

    Construction: triangular ascending pattern. Each ascending iteration k adds
    one "row" of pair-gates from (k, k+1) down to (0, 1):
        - Iteration k=0: (0,1)
        - Iteration k=1: (1,2), (0,1)
        - Iteration k=2: (2,3), (1,2), (0,1)
        - ...

    Args:
        thetas: array of N(N-1)/2 trainable angles.
        wires: N qubit indices.
    """
    N = len(wires)
    expected = N * (N - 1) // 2
    # Note: do NOT call np.asarray here — thetas may be a torch tensor
    # with grad-tracking enabled, which we want to preserve for autograd.
    pass
    assert thetas.shape == (expected,), \
        f"pyramid_qol(N={N}) expects {expected} params, got {thetas.shape}"

    idx = 0
    for k in range(N - 1):
        # At iteration k, place gates on pairs (k, k+1), (k-1, k), ..., (0, 1)
        # (counting down from outermost to innermost adjacent pair)
        for j in range(k + 1):
            pair_idx = k - j
            rbs_gate(thetas[idx], [wires[pair_idx], wires[pair_idx + 1]])
            idx += 1
    assert idx == expected


def x_circuit_qol(thetas: np.ndarray, wires: Sequence[int]) -> None:
    """X-circuit quantum orthogonal layer, Cherrat 2024 Fig 9.

    Shallowest Q.O.L. family — fewer gates while maintaining a path from every
    input qubit to every output qubit. Less expressive but most NISQ-friendly.

    Construction: ascending sweep + descending sweep.
        - Ascending: (0,1), (1,2), ..., (N-2, N-1)        [N-1 gates]
        - Descending: (N-3, N-2), ..., (1,2), (0,1)       [N-2 gates]
    Total: 2N - 3 gates.

    Args:
        thetas: array of 2N - 3 trainable angles.
        wires: N qubit indices.
    """
    N = len(wires)
    expected = 2 * N - 3
    # Note: do NOT call np.asarray here — thetas may be a torch tensor
    # with grad-tracking enabled, which we want to preserve for autograd.
    pass
    assert thetas.shape == (expected,), \
        f"x_circuit_qol(N={N}) expects {expected} params, got {thetas.shape}"

    idx = 0
    # Ascending sweep
    for j in range(N - 1):
        rbs_gate(thetas[idx], [wires[j], wires[j + 1]])
        idx += 1
    # Descending sweep
    for j in range(N - 3, -1, -1):
        rbs_gate(thetas[idx], [wires[j], wires[j + 1]])
        idx += 1
    assert idx == expected


def butterfly_qol(thetas: np.ndarray, wires: Sequence[int]) -> None:
    """Butterfly quantum orthogonal layer, Cherrat 2024 Fig 8.

    Log-depth Q.O.L. based on Cooley-Tukey FFT butterfly structure.
    Requires N to be a power of 2 and supports all-to-all connectivity (within block).

    Construction: log_2(N) layers of (N/2) RBS gates each.
        - Layer ℓ: gates between qubits separated by span = N / 2^(ℓ+1)
        - Layer 0: span = N/2 (e.g. (0, N/2), (1, N/2+1), ...)
        - Layer log_2(N) - 1: span = 1 (adjacent pairs)
    Total: (N/2) * log_2(N) gates.

    Args:
        thetas: array of (N/2) * log_2(N) trainable angles.
        wires: N qubit indices, N must be a power of 2.
    """
    N = len(wires)
    log_N = int(np.log2(N))
    assert 2 ** log_N == N, f"butterfly_qol requires N power of 2, got N={N}"
    expected = (N // 2) * log_N
    # Note: do NOT call np.asarray here — thetas may be a torch tensor
    # with grad-tracking enabled, which we want to preserve for autograd.
    pass
    assert thetas.shape == (expected,), \
        f"butterfly_qol(N={N}) expects {expected} params, got {thetas.shape}"

    idx = 0
    for layer in range(log_N):
        span = N // (2 ** (layer + 1))
        for group_start in range(0, N, 2 * span):
            for offset in range(span):
                i = group_start + offset
                j = i + span
                rbs_gate(thetas[idx], [wires[i], wires[j]])
                idx += 1
    assert idx == expected


# ============================================================================
# 5. Family selector
# ============================================================================


def qol(family: str, thetas: np.ndarray, wires: Sequence[int]) -> None:
    """Dispatcher to one of the three Q.O.L. families.

    Args:
        family: one of {"pyramid", "x", "butterfly"}.
        thetas: trainable angle array (size depends on family + N).
        wires: N qubit indices.
    """
    if family == "pyramid":
        pyramid_qol(thetas, wires)
    elif family == "x":
        x_circuit_qol(thetas, wires)
    elif family == "butterfly":
        butterfly_qol(thetas, wires)
    else:
        raise ValueError(
            f"Unknown Q.O.L. family: {family}; expected pyramid|x|butterfly"
        )


def num_qol_params(family: str, N: int) -> int:
    """Number of trainable parameters for a Q.O.L. of given family and qubit count."""
    if family == "pyramid":
        return N * (N - 1) // 2
    elif family == "x":
        return 2 * N - 3
    elif family == "butterfly":
        log_N = int(np.log2(N))
        assert 2 ** log_N == N, f"butterfly requires N power of 2, got {N}"
        return (N // 2) * log_N
    else:
        raise ValueError(f"Unknown Q.O.L. family: {family}")


# ============================================================================
# Testing helper: extract the orthogonal matrix that a Q.O.L. implements in
# the unary basis. Used by unit tests.
# ============================================================================


def qol_orthogonal_matrix(family: str, thetas: np.ndarray, N: int) -> np.ndarray:
    """Build the N×N orthogonal matrix that a Q.O.L. implements on the unary basis.

    Procedure:
        For each unary basis state |e_i⟩ (i ∈ {0, ..., N-1}):
            - Prepare |e_i⟩ on N qubits
            - Apply Q.O.L. circuit
            - Read off amplitudes on |e_j⟩ for j ∈ {0, ..., N-1}
            - These give column i of the orthogonal matrix.
    """
    dev = qml.device("default.qubit", wires=N)

    @qml.qnode(dev)
    def circuit(start_wire):
        qml.PauliX(wires=start_wire)
        qol(family, thetas, list(range(N)))
        return qml.state()

    M = np.zeros((N, N), dtype=np.complex128)
    for i in range(N):
        state = circuit(i)
        # Read amplitude on each unary basis state |e_j⟩
        # |e_j⟩ has computational-basis index 2^(N-1-j) (qubit j in |1⟩)
        for j in range(N):
            basis_idx = 2 ** (N - 1 - j)
            M[j, i] = state[basis_idx]
    return M.real


# ============================================================================
# Fast classical-equivalent: orthogonal matrix builder in torch (autograd-aware)
# ============================================================================
# Q.O.L. on the unary basis IS a d×d orthogonal matrix (product of 2-D Givens
# rotations from each RBS gate). For simulation training (NOT hardware), we can
# construct this matrix directly in torch and use standard matrix multiplication
# instead of PennyLane circuit evaluation. This is mathematically equivalent
# (verified by unit tests) and ~100–1000× faster.
#
# This corresponds to Cherrat 2024 Table 4 "Classical (JAX)" column. PennyLane
# circuits remain the implementation of record for hardware experiments (§6
# ibm_torino X-circuit) and for verifying classical equivalence in tests.


def _pyramid_pair_sequence(N: int):
    """Yield (k_index_into_thetas, (i, j)) pairs in Pyramid order."""
    idx = 0
    for k in range(N - 1):
        for j in range(k + 1):
            pair_idx = k - j
            yield idx, (pair_idx, pair_idx + 1)
            idx += 1


def _x_circuit_pair_sequence(N: int):
    idx = 0
    # Ascending sweep
    for j in range(N - 1):
        yield idx, (j, j + 1)
        idx += 1
    # Descending sweep
    for j in range(N - 3, -1, -1):
        yield idx, (j, j + 1)
        idx += 1


def _butterfly_pair_sequence(N: int):
    log_N = int(np.log2(N))
    assert 2 ** log_N == N
    idx = 0
    for layer in range(log_N):
        span = N // (2 ** (layer + 1))
        for group_start in range(0, N, 2 * span):
            for offset in range(span):
                i = group_start + offset
                j = i + span
                yield idx, (i, j)
                idx += 1


def _pair_sequence(family: str, N: int):
    """Get the (gate_idx, (i, j)) sequence for a given Q.O.L. family."""
    if family == "pyramid":
        return _pyramid_pair_sequence(N)
    elif family == "x":
        return _x_circuit_pair_sequence(N)
    elif family == "butterfly":
        return _butterfly_pair_sequence(N)
    else:
        raise ValueError(f"Unknown Q.O.L. family: {family}")


def qol_matrix_torch(family: str, thetas, N: int):
    """Build the d×d orthogonal matrix M for a Q.O.L. on the unary basis.

    Mathematically equivalent to running the PennyLane circuit and reading off
    amplitudes on unary basis states (verified by `qol_orthogonal_matrix`), but
    fully differentiable in torch (no `.detach()` boundary, no PennyLane
    parameter-shift overhead). Use for training; use PennyLane for hardware.

    The construction: M = R_K · R_{K-1} · ... · R_1 · I, where each R_k is a
    2-D Givens rotation in the (i_k, j_k) coordinate plane induced by RBS(θ_k).

    Specifically RBS(θ) on (qubit i, qubit j) acts on the unary states (|e_i⟩, |e_j⟩) as:
        |e_i⟩ →  cos(θ) |e_i⟩ + sin(θ) |e_j⟩
        |e_j⟩ → -sin(θ) |e_i⟩ + cos(θ) |e_j⟩
    i.e. as the 2D rotation matrix [[cos, -sin], [sin, cos]] on (e_i, e_j).

    Args:
        family: 'pyramid', 'x', or 'butterfly'
        thetas: torch tensor of shape (n_params,), trainable RBS angles
        N: dimension of the unary basis (= number of qubits)

    Returns:
        M: torch tensor of shape (N, N), the orthogonal matrix.
    """
    import torch
    if not isinstance(thetas, torch.Tensor):
        thetas = torch.as_tensor(thetas, dtype=torch.float32)

    expected = num_qol_params(family, N)
    assert thetas.shape == (expected,), \
        f"thetas must have {expected} elements for {family} with N={N}, got {thetas.shape}"

    M = torch.eye(N, dtype=thetas.dtype, device=thetas.device)
    for idx, (i, j) in _pair_sequence(family, N):
        theta = thetas[idx]
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)
        # Apply 2D Givens rotation in (i, j) coordinate plane: M = R_{ij}(θ) @ M
        # New row i: cos·row_i - sin·row_j (matches RBS matrix [[cos,-sin],[sin,cos]] block)
        # New row j: sin·row_i + cos·row_j
        row_i = M[i].clone()
        row_j = M[j].clone()
        M = M.clone()
        M[i] = cos_t * row_i - sin_t * row_j
        M[j] = sin_t * row_i + cos_t * row_j
    return M


__all__ = [
    "rbs_gate",
    "rbs_matrix",
    "vector_loader",
    "inverse_vector_loader",
    "matrix_loader",
    "pyramid_qol",
    "x_circuit_qol",
    "butterfly_qol",
    "qol",
    "num_qol_params",
    "qol_orthogonal_matrix",
    "qol_matrix_torch",
]
