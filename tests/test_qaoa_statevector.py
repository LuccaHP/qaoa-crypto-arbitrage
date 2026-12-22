"""The NumPy QAOA state equals Qiskit's Statevector for the same circuits (Section IV-E)."""
import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from arbq.qaoa_qiskit import qaoa_circuit, qubo_to_ising, standardized_ising
from arbq.solvers import bit_table, interp, qaoa_state, standardized_energies

from conftest import random_instance


@pytest.mark.parametrize("n_routes,p", [(2, 1), (3, 2), (3, 3), (4, 3)])
def test_numpy_state_matches_qiskit(n_routes, p):
    inst = random_instance(n_routes=n_routes, seed=n_routes + p)
    rng = np.random.default_rng(p)
    gammas, betas = rng.uniform(0, np.pi, p), rng.uniform(0, np.pi / 2, p)
    h, J, _ = standardized_ising(inst)
    sv = Statevector(qaoa_circuit(h, J, gammas, betas)).data
    ps = qaoa_state(standardized_energies(inst), gammas, betas)
    fidelity = abs(np.vdot(sv, ps)) ** 2
    assert fidelity == pytest.approx(1.0, abs=1e-9)


def test_ising_mapping_reproduces_qubo_energy(rng):
    n = 7
    Q = np.triu(rng.normal(size=(n, n)))
    h, J, const = qubo_to_ising(Q)
    X = bit_table(n).astype(float)
    Z = 1 - 2 * X
    e_qubo = np.einsum("si,ij,sj->s", X, Q, X)
    e_ising = const + Z @ h + np.einsum("si,ij,sj->s", Z, np.triu(J, 1), Z)
    np.testing.assert_allclose(e_ising, e_qubo, atol=1e-10)


def test_standardized_energies_have_zero_mean_unit_variance(instance):
    E = standardized_energies(instance)
    assert E.mean() == pytest.approx(0.0, abs=1e-10)
    assert E.std() == pytest.approx(1.0, abs=1e-10)


def test_bit_order_is_little_endian():
    X = bit_table(3)
    assert X[1].tolist() == [1, 0, 0]  # basis index 1 -> qubit 0 set
    assert X[4].tolist() == [0, 0, 1]


def test_state_is_normalized_and_uniform_at_zero_angles(instance):
    E = standardized_energies(instance)
    psi = qaoa_state(E, [0.0], [0.0])
    np.testing.assert_allclose(np.abs(psi) ** 2, 1 / E.size)
    psi = qaoa_state(E, [0.7, 0.2], [0.3, 0.9])
    assert np.sum(np.abs(psi) ** 2) == pytest.approx(1.0)


def test_interp_matches_zhou_et_al():
    # p = 1 -> 2: gamma = (g1, g1), beta = (b1, b1)
    np.testing.assert_allclose(interp(np.array([0.4, 0.2])), [0.4, 0.4, 0.2, 0.2])
    # p = 2 -> 3: [g1, (g1 + g2)/2, g2]
    out = interp(np.array([0.2, 0.6, 0.5, 0.1]))
    np.testing.assert_allclose(out, [0.2, 0.4, 0.6, 0.5, 0.3, 0.1])
