"""Qiskit side of the study: QAOA circuits, FakeTorino transpilation and noisy
sampling with Qiskit Aer, and the hardware-time model of Eq. (12).

The optimisation loop runs on the NumPy statevector of :mod:`arbq.solvers`
(much faster for repeated evaluation); ``tests/test_qaoa_statevector.py``
checks that it matches Qiskit's ``Statevector`` for the same circuits.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .config import CFG, Config
from .planning import Instance
from .solvers import best_feasible, bit_table, sample_stats


# --------------------------------------------------------------------- Ising mapping
def qubo_to_ising(Q: np.ndarray):
    """Map E(x) = x^T Q x (upper-triangular Q) to h, J, const with x = (1 - z) / 2.

    E = const + sum_k h_k z_k + sum_{k<l} J_kl z_k z_l   (Eq. 4).
    """
    n = Q.shape[0]
    d = np.diag(Q).copy()
    U = np.triu(Q, 1)
    J = U / 4.0
    h = -d / 2.0 - (U.sum(1) + U.sum(0)) / 4.0
    const = d.sum() / 2.0 + U.sum() / 4.0
    return h, J, const


def standardized_ising(inst: Instance):
    """Ising coefficients of the standardized energy (E - mean) / sd used by QAOA."""
    Q = inst.qubo()
    E = inst.energy(bit_table(inst.n), Q)
    mu, sd = E.mean(), E.std()
    sd = sd if sd > 0 else 1.0
    h, J, const = qubo_to_ising(Q)
    return h / sd, J / sd, (const - mu) / sd


def qaoa_circuit(h: np.ndarray, J: np.ndarray, gammas, betas, measure: bool = False):
    """QAOA circuit with RZ / RZZ cost layers and the RX (transverse-field) mixer."""
    from qiskit import QuantumCircuit

    n = len(h)
    qc = QuantumCircuit(n)
    qc.h(range(n))
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n) if abs(J[a, b]) > 1e-14]
    for g, b in zip(gammas, betas):
        for k in range(n):
            if abs(h[k]) > 1e-14:
                qc.rz(2 * g * h[k], k)
        for a, c in pairs:
            qc.rzz(2 * g * J[a, c], a, c)
        qc.rx(2 * b, range(n))
    if measure:
        qc.measure_all()
    return qc


# --------------------------------------------------------------------- backend
@lru_cache(maxsize=1)
def backend():
    from qiskit_ibm_runtime.fake_provider import FakeTorino

    return FakeTorino()


@lru_cache(maxsize=1)
def pass_manager():
    from qiskit.transpiler import generate_preset_pass_manager

    sc = CFG.solver
    return generate_preset_pass_manager(optimization_level=sc.transpile_optimization_level,
                                        backend=backend(), seed_transpiler=sc.seed_transpiler)


@lru_cache(maxsize=1)
def noisy_simulator():
    from qiskit_aer import AerSimulator

    return AerSimulator.from_backend(backend())


def transpile(qc):
    return pass_manager().run(qc)


def circuit_cost(tqc) -> dict:
    """Two-qubit gate count, depth and scheduled duration of a transpiled circuit."""
    ops = tqc.count_ops()
    twoq = sum(v for k, v in ops.items() if k in ("cz", "cx", "ecr"))
    return {"two_qubit_gates": int(twoq), "depth": int(tqc.depth()),
            "duration_s": float(tqc.estimate_duration(backend().target, unit="s"))}


_COST_CACHE: dict = {}


def structure_cost(inst: Instance, depth: int = 3) -> dict:
    """Circuit cost for the coupling structure of ``inst`` (cached by structure).

    Angles do not change the transpiled gate count, so a generic angle is used.
    """
    h, J, _ = standardized_ising(inst)
    key = (inst.n, depth, tuple((a, b) for a in range(inst.n) for b in range(a + 1, inst.n)
                                if abs(J[a, b]) > 1e-14))
    if key not in _COST_CACHE:
        qc = qaoa_circuit(np.ones(inst.n), np.where(np.abs(J) > 1e-14, 1.0, 0.0),
                          [0.37] * depth, [0.21] * depth, measure=True)
        _COST_CACHE[key] = circuit_cost(transpile(qc))
    return _COST_CACHE[key]


# --------------------------------------------------------------------- noisy sampling
def sample_noisy(inst: Instance, theta: np.ndarray, shots: int | None = None, seed: int = 0,
                 cfg: Config = CFG):
    """Sample the QAOA circuit with angles ``theta`` under the FakeTorino noise model."""
    shots = shots or cfg.solver.shots
    p = len(theta) // 2
    h, J, _ = standardized_ising(inst)
    qc = qaoa_circuit(h, J, theta[:p], theta[p:], measure=True)
    tqc = transpile(qc)
    counts = noisy_simulator().run(tqc, shots=shots, seed_simulator=seed).result().get_counts()
    idx = np.concatenate([np.full(c, int(k.replace(" ", ""), 2)) for k, c in counts.items()])
    X = bit_table(inst.n)[idx]
    sol = best_feasible(inst, X)
    sol.info.update(sample_stats(inst, X))
    sol.info.update(circuit_cost(tqc))
    return sol


# --------------------------------------------------------------------- hardware time
def hardware_time(n_eval: int, tau_circ: float, shots: int | None = None,
                  tau_rep: float | None = None, tau_job: float | None = None,
                  cfg: Config = CFG) -> float:
    """Eq. (12): T = N_eval * [S (tau_circ + tau_rep) + tau_job].  Queueing is ignored."""
    sc = cfg.solver
    shots = sc.shots if shots is None else shots
    tau_rep = sc.tau_rep_s if tau_rep is None else tau_rep
    tau_job = sc.tau_job_s if tau_job is None else tau_job
    return n_eval * (shots * (tau_circ + tau_rep) + tau_job)
