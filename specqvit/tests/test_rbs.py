"""Unit tests for specqvit.rbs.

Each test verifies one of the primitives against the mathematical specification
in Cherrat 2024. Pass criteria are pre-registered for the R6 implementation-
correctness gate (see experiments/cherrat_reproduction.md).
"""

import numpy as np
import pennylane as qml
import pytest

from specqvit.rbs import (
    rbs_gate,
    rbs_matrix,
    vector_loader,
    inverse_vector_loader,
    matrix_loader,
    pyramid_qol,
    x_circuit_qol,
    butterfly_qol,
    qol,
    num_qol_params,
    qol_orthogonal_matrix,
)


# ============================================================================
# Test 1: RBS gate matrix matches Cherrat Eq.1
# ============================================================================


@pytest.mark.parametrize("theta", [0.0, 0.3, 0.7, 1.5, np.pi / 2, np.pi, -0.5])
def test_rbs_matrix(theta):
    """Verify the rbs_gate decomposition matches Cherrat Eq.1 within 1e-10."""
    dev = qml.device("default.qubit", wires=2)

    @qml.qnode(dev)
    def circuit(input_state_idx):
        qml.BasisState(np.array([(input_state_idx >> 1) & 1, input_state_idx & 1]),
                        wires=[0, 1])
        rbs_gate(theta, [0, 1])
        return qml.state()

    # Build the implemented matrix by checking each basis state
    M = np.zeros((4, 4), dtype=np.complex128)
    for col in range(4):
        out = circuit(col)
        M[:, col] = out

    expected = rbs_matrix(theta)
    diff = np.max(np.abs(M.real - expected))
    assert diff < 1e-10, (
        f"RBS({theta:.3f}) decomposition error {diff:.2e} > 1e-10\n"
        f"Got:\n{M.real}\nExpected:\n{expected}"
    )


# ============================================================================
# Test 2: Vector loader produces |x⟩ in unary basis
# ============================================================================


@pytest.mark.parametrize("d", [2, 3, 4, 5, 8])
def test_vector_loader_reconstruction(d):
    """Verify vector_loader output state matches |x⟩ within 1e-8."""
    rng = np.random.default_rng(42)
    x = rng.standard_normal(d)
    x = x / np.linalg.norm(x)  # unit-normalise

    dev = qml.device("default.qubit", wires=d)

    @qml.qnode(dev)
    def circuit():
        vector_loader(x, list(range(d)))
        return qml.state()

    state = circuit()

    # Read amplitudes on unary basis states |e_j⟩
    recovered = np.zeros(d)
    for j in range(d):
        basis_idx = 2 ** (d - 1 - j)
        recovered[j] = state[basis_idx].real

    # Should match x (up to numerical precision)
    diff = np.max(np.abs(recovered - x))
    assert diff < 1e-8, (
        f"vector_loader(d={d}) reconstruction error {diff:.2e} > 1e-8\n"
        f"Input  x: {x}\n"
        f"Recovered: {recovered}"
    )

    # Hamming-weight 1 invariant: total amplitude on non-unary states should be 0
    non_unary_amplitude = 0.0
    for k in range(2 ** d):
        # Skip if k is exactly a power of 2 (unary state)
        if k > 0 and (k & (k - 1)) == 0:
            continue
        if k == 0:
            continue
        non_unary_amplitude += abs(state[k]) ** 2
    assert non_unary_amplitude < 1e-12, (
        f"vector_loader violated Hamming-weight 1: "
        f"non-unary amplitude {non_unary_amplitude:.2e}"
    )


# ============================================================================
# Test 3: Inverse vector loader (adjoint) maps |x⟩ → |e_0⟩
# ============================================================================


@pytest.mark.parametrize("d", [2, 4, 8])
def test_inverse_vector_loader(d):
    """Verify inverse_vector_loader(x) ∘ vector_loader(x) maps |0...0⟩ → |0...0⟩.

    vector_loader: |0...0⟩ → |x⟩
    inverse_vector_loader: |x⟩ → |0...0⟩
    Composed: identity on |0...0⟩.
    """
    rng = np.random.default_rng(7)
    x = rng.standard_normal(d)
    x = x / np.linalg.norm(x)

    dev = qml.device("default.qubit", wires=d)

    @qml.qnode(dev)
    def circuit():
        vector_loader(x, list(range(d)))
        inverse_vector_loader(x, list(range(d)))
        return qml.state()

    state = circuit()

    # Should be back at |0...0⟩, computational-basis index 0
    fidelity = abs(state[0]) ** 2
    assert fidelity > 1 - 1e-8, (
        f"inverse_vector_loader(d={d}): fidelity to |0...0⟩ = {fidelity:.6f} < 1 - 1e-8"
    )


@pytest.mark.parametrize("d", [2, 4, 8])
def test_inverse_loader_inner_product(d):
    """Verify Cherrat Fig 11 inner-product extraction via inverse vector loader.

    Construction:
        |0...0⟩ → vector_loader(x_j) → |x_j⟩ → vector_loader_adjoint(x_i) → state
    P(|0...0⟩) = |⟨x_i | x_j⟩|^2  (when no W in the middle, Q.O.L. = identity)

    For x_i = x_j: P(|0...0⟩) should be 1.
    For random x_i, x_j: P(|0...0⟩) = |x_i · x_j|^2.
    """
    rng = np.random.default_rng(13)
    x_j = rng.standard_normal(d)
    x_j = x_j / np.linalg.norm(x_j)
    x_i = rng.standard_normal(d)
    x_i = x_i / np.linalg.norm(x_i)
    expected = (x_i @ x_j) ** 2

    dev = qml.device("default.qubit", wires=d)

    @qml.qnode(dev)
    def circuit():
        vector_loader(x_j, list(range(d)))
        inverse_vector_loader(x_i, list(range(d)))
        return qml.state()

    state = circuit()
    measured = abs(state[0]) ** 2  # |0...0⟩ amplitude squared

    diff = abs(measured - expected)
    assert diff < 1e-8, (
        f"Inner product extraction (d={d}): measured = {measured:.6f}, expected = {expected:.6f}, "
        f"diff = {diff:.2e}"
    )


# ============================================================================
# Test 4: Q.O.L. families produce orthogonal matrices on unary basis
# ============================================================================


@pytest.mark.parametrize("family,N", [
    ("pyramid", 4), ("pyramid", 5), ("pyramid", 8),
    ("x",       4), ("x",       5), ("x",       8),
    ("butterfly", 4), ("butterfly", 8), ("butterfly", 16),
])
def test_qol_orthogonal(family, N):
    """Each Q.O.L. should produce an orthogonal N×N matrix on unary basis."""
    rng = np.random.default_rng(2024)
    n_params = num_qol_params(family, N)
    thetas = rng.uniform(-np.pi, np.pi, size=n_params)

    M = qol_orthogonal_matrix(family, thetas, N)
    # Check orthogonality: M^T M = I
    should_be_I = M.T @ M
    diff = np.max(np.abs(should_be_I - np.eye(N)))
    assert diff < 1e-8, (
        f"{family}_qol(N={N}) not orthogonal: max |M^T M - I| = {diff:.2e}\n"
        f"M^T M =\n{should_be_I}"
    )


# ============================================================================
# Test 5: Pyramid is universal (covers full SO(N)) — sanity check via random ortho recovery
# ============================================================================


def test_pyramid_param_count():
    """Pyramid should have N(N-1)/2 params — the full SO(N) parameterization."""
    for N in range(2, 10):
        assert num_qol_params("pyramid", N) == N * (N - 1) // 2


def test_x_circuit_param_count():
    """X-circuit should have 2N - 3 params."""
    for N in range(2, 10):
        assert num_qol_params("x", N) == 2 * N - 3


def test_butterfly_param_count():
    """Butterfly should have (N/2) * log_2(N) params."""
    for log_N in range(1, 5):  # N ∈ {2, 4, 8, 16}
        N = 2 ** log_N
        assert num_qol_params("butterfly", N) == (N // 2) * log_N


# ============================================================================
# Test 6: RBS gate preserves Hamming weight
# ============================================================================


def test_rbs_preserves_hamming_weight():
    """RBS(θ) should map Hamming-weight-1 states to superposition of weight-1 states."""
    theta = 0.4
    dev = qml.device("default.qubit", wires=2)

    @qml.qnode(dev)
    def circuit_from_01():
        qml.BasisState(np.array([0, 1]), wires=[0, 1])
        rbs_gate(theta, [0, 1])
        return qml.state()

    @qml.qnode(dev)
    def circuit_from_10():
        qml.BasisState(np.array([1, 0]), wires=[0, 1])
        rbs_gate(theta, [0, 1])
        return qml.state()

    state01 = circuit_from_01()
    state10 = circuit_from_10()

    # Amplitude should remain in {|01⟩, |10⟩} (indices 1, 2 in computational basis)
    for state, label in [(state01, "|01⟩"), (state10, "|10⟩")]:
        amp_00 = abs(state[0]) ** 2
        amp_11 = abs(state[3]) ** 2
        assert amp_00 + amp_11 < 1e-10, (
            f"RBS from {label} leaked amplitude to weight-0 or weight-2 states: "
            f"|⟨00|⟩|^2 = {amp_00:.2e}, |⟨11|⟩|^2 = {amp_11:.2e}"
        )


# ============================================================================
# Test 7: Vector loader with edge cases
# ============================================================================


def test_vector_loader_one_hot():
    """Vector loader with one-hot input should produce |e_i⟩ exactly."""
    d = 4
    for i in range(d):
        x = np.zeros(d)
        x[i] = 1.0

        dev = qml.device("default.qubit", wires=d)

        @qml.qnode(dev)
        def circuit():
            vector_loader(x, list(range(d)))
            return qml.state()

        state = circuit()
        target_idx = 2 ** (d - 1 - i)
        amplitude = abs(state[target_idx]) ** 2
        assert amplitude > 1 - 1e-10, (
            f"vector_loader(one_hot[{i}]) produced amplitude {amplitude:.6f} on |e_{i}⟩"
        )


# ============================================================================
# Test 8: Matrix loader produces correct Hamming-weight-2 superposition
# ============================================================================


def test_matrix_loader_small():
    """matrix_loader for a small 2x2 matrix produces correct |X⟩ state."""
    n, d = 2, 2
    rng = np.random.default_rng(13)
    X = rng.standard_normal((n, d))
    X = X / np.linalg.norm(X)  # Frobenius-normalise

    dev = qml.device("default.qubit", wires=n + d)

    @qml.qnode(dev)
    def circuit():
        top_wires = list(range(n))
        bottom_wires = list(range(n, n + d))
        matrix_loader(X, top_wires, bottom_wires)
        return qml.state()

    state = circuit()

    # Read amplitude on Hamming-weight-2 states (one |1⟩ in top, one |1⟩ in bottom)
    # |e_i⟩_top |e_j⟩_bottom: indices = (1 << (n - 1 - i)) << d | (1 << (d - 1 - j))
    recovered = np.zeros((n, d))
    for i in range(n):
        for j in range(d):
            top_part = 1 << (n - 1 - i)  # qubit i (top register) in |1⟩
            bottom_part = 1 << (d - 1 - j)  # qubit j (bottom register) in |1⟩
            full_idx = (top_part << d) | bottom_part
            recovered[i, j] = state[full_idx].real

    diff = np.max(np.abs(recovered - X))
    assert diff < 1e-8, (
        f"matrix_loader reconstruction error {diff:.2e} > 1e-8\n"
        f"Input X:\n{X}\nRecovered:\n{recovered}"
    )


# ============================================================================
# Test 9: qol_matrix_torch matches PennyLane qol_orthogonal_matrix
# ============================================================================


@pytest.mark.parametrize("family,N", [
    ("pyramid", 4), ("pyramid", 8),
    ("x",       4), ("x",       8),
    ("butterfly", 4), ("butterfly", 8),
])
def test_qol_matrix_torch_matches_pennylane(family, N):
    """Fast classical-equivalent matrix construction must equal PennyLane simulation
    within 1e-6 (verifies our claim of mathematical equivalence)."""
    import torch
    from specqvit.rbs import qol_matrix_torch
    rng = np.random.default_rng(2026)
    n_params = num_qol_params(family, N)
    thetas_np = rng.uniform(-np.pi, np.pi, size=n_params).astype(np.float32)

    # PennyLane reference
    M_pennylane = qol_orthogonal_matrix(family, thetas_np, N)

    # Torch fast version
    thetas_torch = torch.from_numpy(thetas_np)
    M_torch = qol_matrix_torch(family, thetas_torch, N).numpy()

    diff = np.max(np.abs(M_torch - M_pennylane))
    assert diff < 1e-6, (
        f"qol_matrix_torch({family}, N={N}) differs from PennyLane by {diff:.2e}\n"
        f"Torch:\n{M_torch}\nPennyLane:\n{M_pennylane}"
    )


def test_qol_matrix_torch_orthogonal():
    """qol_matrix_torch output must be orthogonal."""
    import torch
    from specqvit.rbs import qol_matrix_torch
    for family in ["pyramid", "x", "butterfly"]:
        n_params = num_qol_params(family, 4)
        thetas = torch.randn(n_params)
        M = qol_matrix_torch(family, thetas, 4)
        I = M @ M.T
        diff = (I - torch.eye(4)).abs().max().item()
        assert diff < 1e-6, f"{family}: M^T M ≠ I, error {diff:.2e}"


def test_qol_matrix_torch_autograd():
    """Gradients should flow through qol_matrix_torch (verifying torch interface)."""
    import torch
    from specqvit.rbs import qol_matrix_torch
    thetas = torch.randn(4, requires_grad=True)  # Butterfly N=4 has 4 params
    M = qol_matrix_torch("butterfly", thetas, 4)
    # Some scalar loss
    loss = (M ** 2).sum()
    loss.backward()
    assert thetas.grad is not None
    assert torch.all(torch.isfinite(thetas.grad))


if __name__ == "__main__":
    # Allow running directly: `python tests/test_rbs.py`
    pytest.main([__file__, "-v"])
