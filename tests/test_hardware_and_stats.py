"""Hardware-time model (Eq. 12) and the statistical procedures of Section IV-A."""
import numpy as np
import pytest

from arbq.qaoa_qiskit import hardware_time, qaoa_circuit, structure_cost, transpile, circuit_cost
from arbq.stats import (holm, hodges_lehmann, rank_biserial, required_days, wilcoxon_greater)

from conftest import random_instance


def test_hardware_time_formula():
    # N_eval [S (tau_circ + tau_rep) + tau_job]
    assert hardware_time(100, 50e-6, shots=1000, tau_rep=250e-6, tau_job=1.0) == pytest.approx(
        100 * (1000 * 300e-6 + 1.0))


def test_hardware_time_defaults_match_table_iii():
    t = hardware_time(1, 0.0, tau_job=0.0)
    assert t == pytest.approx(1024 * 250e-6)


def test_transpiled_circuit_uses_native_gates():
    inst = random_instance(n_routes=2)
    from arbq.qaoa_qiskit import standardized_ising

    h, J, _ = standardized_ising(inst)
    tqc = transpile(qaoa_circuit(h, J, [0.3], [0.2], measure=True))
    ops = set(tqc.count_ops())
    assert ops <= {"cz", "rz", "sx", "x", "measure", "barrier", "delay"}
    cost = circuit_cost(tqc)
    assert cost["two_qubit_gates"] > 0 and cost["duration_s"] > 0
    assert structure_cost(inst, 1)["two_qubit_gates"] == cost["two_qubit_gates"]


def test_hodges_lehmann_and_rank_biserial():
    d = np.array([1.0, 2.0, 3.0])
    assert hodges_lehmann(d) == pytest.approx(2.0)
    assert rank_biserial(d) == 1.0
    assert rank_biserial(-d) == -1.0


def test_wilcoxon_one_sided():
    assert wilcoxon_greater(np.arange(1, 18, dtype=float)) < 0.001
    assert wilcoxon_greater(-np.arange(1, 18, dtype=float)) > 0.99
    assert wilcoxon_greater(np.zeros(5)) == 1.0


def test_holm():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03, 0.2]), [0.04, 0.09, 0.09, 0.2])


def test_power_grows_with_effect():
    assert required_days(1.0, 1.0, 0.0125) < required_days(0.5, 1.0, 0.0125)
