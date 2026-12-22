"""Allocation solvers (Section IV-E): exact enumeration, greedy allocation,
simulated annealing, a uniform random sampler and QAOA on a NumPy statevector.

Every solver returns a :class:`Solution`.  Solvers are compared on the economic
objective ``f`` of the :class:`~arbq.planning.Instance`, never on QUBO energies.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize

from .config import CFG, Config
from .planning import Instance


@dataclass
class Solution:
    x: np.ndarray  # bitstring, x[k] for variable k
    feasible: bool
    f: float
    info: dict = field(default_factory=dict)


@lru_cache(maxsize=32)
def bit_table(n: int) -> np.ndarray:
    """All 2^n bitstrings; row ``s`` has x_k = (s >> k) & 1 (Qiskit's little-endian order)."""
    s = np.arange(2**n, dtype=np.int64)
    return ((s[:, None] >> np.arange(n)) & 1).astype(np.int8)


def best_feasible(inst: Instance, X: np.ndarray) -> Solution:
    """Classical extraction: the best feasible bitstring among ``X`` ranked by ``f``.

    The empty allocation is not added: if no row is feasible the answer is
    infeasible and the system falls back to the empty allocation.
    """
    X = np.unique(np.atleast_2d(X).astype(np.int8), axis=0)
    feas = inst.feasible(X)
    if not feas.any():
        return Solution(np.zeros(inst.n, dtype=np.int8), False, 0.0)
    Xf = X[feas]
    fv = inst.f(Xf)
    k = int(np.argmax(fv))
    return Solution(Xf[k], True, float(fv[k]))


# --------------------------------------------------------------------- classical
def solve_exact(inst: Instance) -> Solution:
    """Exhaustive enumeration of the constrained problem; certified optimal for n <= 16."""
    X = bit_table(inst.n)
    feas = inst.feasible(X)
    fv = np.where(feas, inst.f(X), -np.inf)
    k = int(np.argmax(fv))
    return Solution(X[k].copy(), True, float(fv[k]))


def solve_greedy(inst: Instance) -> Solution:
    """Start empty; repeatedly add or upgrade the (route, size) that most increases f."""
    n = inst.n
    x = np.zeros(n, dtype=np.int8)
    fx = 0.0
    routes = np.array([v[0] for v in inst.vars])
    while True:
        best_gain, best_x = 1e-12, None
        for k in range(n):
            if x[k]:
                continue
            y = x.copy()
            y[routes == routes[k]] = 0  # add a new route or switch the size of an existing one
            y[k] = 1
            if not inst.feasible(y)[0]:
                continue
            gain = float(inst.f(y)[0]) - fx
            if gain > best_gain:
                best_gain, best_x = gain, y
        if best_x is None:
            return Solution(x, True, fx)
        x, fx = best_x, fx + best_gain


def solve_sa(inst: Instance, seed: int = 0, cfg: Config = CFG) -> Solution:
    """Simulated annealing on the QUBO energy: restarts x sweeps, geometric schedule.

    Candidates are the final and the best state of each restart; the answer is
    the best feasible candidate by f.
    """
    rng = np.random.default_rng(seed)
    n, R, sweeps = inst.n, cfg.solver.sa_restarts, cfg.solver.sa_sweeps
    Q = inst.qubo()
    S = Q + Q.T
    np.fill_diagonal(S, 0.0)
    d = np.diag(Q).copy()
    scale = max(inst.A, 1e-9)
    temps = scale * np.geomspace(1.0, 1e-3, sweeps)
    x = rng.integers(0, 2, (R, n)).astype(float)
    e = np.einsum("ri,ij,rj->r", x, Q, x)
    best_x, best_e = x.copy(), e.copy()
    for T in temps:
        for k in rng.permutation(n):
            delta = (1 - 2 * x[:, k]) * (d[k] + x @ S[:, k])
            accept = (delta <= 0) | (rng.random(R) < np.exp(-np.clip(delta, 0, None) / T))
            x[accept, k] = 1 - x[accept, k]
            e = e + np.where(accept, delta, 0.0)
            better = e < best_e
            best_x[better] = x[better]
            best_e[better] = e[better]
    return best_feasible(inst, np.vstack([x, best_x]))


def solve_random(inst: Instance, shots: int | None = None, seed: int = 0, cfg: Config = CFG) -> Solution:
    """Uniform random sampler with the same number of shots as QAOA."""
    rng = np.random.default_rng(seed)
    shots = shots or cfg.solver.shots
    X = rng.integers(0, 2, (shots, inst.n), dtype=np.int8)
    sol = best_feasible(inst, X)
    sol.info.update(sample_stats(inst, X))
    return sol


def sample_stats(inst: Instance, X: np.ndarray) -> dict:
    """Distribution measures: share of feasible samples and mean sampled objective.

    In the mean, an infeasible sample counts as f = 0, since the system would
    fall back to the empty allocation.
    """
    feas = inst.feasible(X)
    fv = np.where(feas, inst.f(X), 0.0)
    return {"feasible_share": float(feas.mean()), "mean_f": float(fv.mean())}


# --------------------------------------------------------------------- QAOA (NumPy)
def standardized_energies(inst: Instance) -> np.ndarray:
    """QUBO energy of every basis state, standardized to zero mean and unit variance."""
    E = inst.energy(bit_table(inst.n), inst.qubo())
    sd = E.std()
    return (E - E.mean()) / (sd if sd > 0 else 1.0)


def qaoa_state(energies: np.ndarray, gammas, betas) -> np.ndarray:
    """|gamma, beta> of Eq. (5) with the X mixer, for a diagonal cost ``energies``.

    Basis index ``s`` encodes qubit k in bit k (little-endian, as in Qiskit).
    """
    N = energies.size
    n = int(np.log2(N))
    psi = np.full(N, 1 / np.sqrt(N), dtype=np.complex128)
    for g, b in zip(gammas, betas):
        psi *= np.exp(-1j * g * energies)
        c, s = np.cos(b), -1j * np.sin(b)
        for k in range(n):
            v = psi.reshape(-1, 2, 2**k)
            a0 = v[:, 0, :].copy()
            v[:, 0, :] = c * a0 + s * v[:, 1, :]
            v[:, 1, :] = c * v[:, 1, :] + s * a0
    return psi


def qaoa_expectation(energies: np.ndarray, theta: np.ndarray) -> float:
    p = len(theta) // 2
    psi = qaoa_state(energies, theta[:p], theta[p:])
    return float(np.dot(np.abs(psi) ** 2, energies))


def interp(theta: np.ndarray) -> np.ndarray:
    """INTERP initialisation of Zhou et al. (2020): angles of depth p -> p + 1."""
    p = len(theta) // 2
    out = []
    for ang in (theta[:p], theta[p:]):
        a = np.concatenate([[0.0], ang, [0.0]])
        new = [((i - 1) / p) * a[i - 1] + ((p - i + 1) / p) * a[i] for i in range(1, p + 2)]
        out.append(np.array(new))
    return np.concatenate(out)


def _optimize(E, theta0, maxiter, rhobeg, tol=None):
    count = [0]

    def fun(th):
        count[0] += 1
        return qaoa_expectation(E, th)

    opts = {"maxiter": maxiter, "rhobeg": rhobeg}
    res = minimize(fun, theta0, method="COBYLA", options=opts, tol=tol)
    return np.asarray(res.x), count[0], float(res.fun)


def solve_qaoa(inst: Instance, depth: int = 3, seed: int = 0, warm_theta: np.ndarray | None = None,
               shots: int | None = None, energies: np.ndarray | None = None,
               cfg: Config = CFG) -> Solution:
    """QAOA with the procedure of Section IV-E.

    Cold start: best point of a 12 x 12 grid at p = 1, then INTERP to each
    deeper level, COBYLA (at most 200 iterations) at every depth.  Warm start
    (``warm_theta`` given): COBYLA at ``depth`` only, from the previous angles,
    with a small initial step and a loose tolerance.

    ``info`` holds the angles of every depth, the number of objective
    evaluations, the sample statistics and the most frequent bitstring.
    """
    sc = cfg.solver
    rng = np.random.default_rng(seed)
    shots = shots or sc.shots
    E = standardized_energies(inst) if energies is None else energies
    n_eval = 0
    thetas = {}
    if warm_theta is not None and len(warm_theta) == 2 * depth:
        theta, k, _ = _optimize(E, np.asarray(warm_theta, float), sc.cobyla_maxiter,
                                sc.warm_rhobeg, sc.warm_tol)
        n_eval += k
        thetas[depth] = theta
    else:
        g = np.pi * (np.arange(sc.grid) + 0.5) / sc.grid
        b = 0.5 * np.pi * (np.arange(sc.grid) + 0.5) / sc.grid
        vals = np.array([[qaoa_expectation(E, np.array([gi, bi])) for bi in b] for gi in g])
        n_eval += vals.size
        gi, bi = np.unravel_index(np.argmin(vals), vals.shape)
        theta = np.array([g[gi], b[bi]]) + rng.normal(0, sc.init_perturbation, 2)
        for p in range(1, depth + 1):
            if p > 1:
                theta = interp(theta)
            theta, k, _ = _optimize(E, theta, sc.cobyla_maxiter, 0.2)
            n_eval += k
            thetas[p] = theta
    sol = sample_angles(inst, E, theta, shots, rng)
    sol.info.update({"theta": theta, "thetas": thetas, "n_eval": n_eval})
    return sol


def sample_angles(inst: Instance, E: np.ndarray, theta: np.ndarray, shots: int,
                  rng: np.random.Generator) -> Solution:
    """Sample the ideal QAOA distribution at angles ``theta`` and extract the answer."""
    p = len(theta) // 2
    probs = np.abs(qaoa_state(E, theta[:p], theta[p:])) ** 2
    probs /= probs.sum()
    idx = rng.choice(probs.size, size=shots, p=probs)
    X = bit_table(inst.n)[idx]
    sol = best_feasible(inst, X)
    vals, counts = np.unique(idx, return_counts=True)
    top = bit_table(inst.n)[vals[np.argmax(counts)]]
    sol.info.update(sample_stats(inst, X))
    sol.info.update({"most_frequent": top, "mf_feasible": bool(inst.feasible(top)[0]),
                     "mf_f": float(inst.f(top)[0])})
    return sol


def gap(f_star: float, sol: Solution) -> float:
    """Optimality gap of Eq. (7); an infeasible answer counts as g = 1."""
    if not sol.feasible:
        return 1.0
    return (f_star - sol.f) / f_star
