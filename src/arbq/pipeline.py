"""Experiment tasks shared by the numbered scripts in ``scripts/``.

Each task is a top-level function so that it can run in a worker process.
"""
from __future__ import annotations

import dataclasses
import json
import os
import pickle
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .config import CFG, Config, N_ROUTES, RESULTS
from .planning import (build_instance, cached_day_data, features, history_stats, joint_counts,
                       prepare_day, select_variables, window_labels)
from .solvers import (gap, sample_angles, solve_exact, solve_greedy, solve_qaoa, solve_random,
                      solve_sa, standardized_energies)


# --------------------------------------------------------------------- I/O
def _default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def save_json(obj, name: str) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    path.write_text(json.dumps(obj, indent=2, default=_default))
    return path


def load_json(name: str):
    return json.loads((RESULTS / name).read_text())


def save_pickle(obj, name: str) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    with open(path, "wb") as fh:
        pickle.dump(obj, fh)
    return path


def load_pickle(name: str):
    with open(RESULTS / name, "rb") as fh:
        return pickle.load(fh)


def workers() -> int:
    return int(os.environ.get("ARBQ_WORKERS", os.cpu_count() or 1))


_GLOBAL: dict = {}


def _init(globals_: dict) -> None:
    _GLOBAL.update(globals_)


def pmap(fn, items, globals_: dict | None = None, chunksize: int = 1):
    """Ordered parallel map over a process pool (serial if ARBQ_WORKERS=1)."""
    items = list(items)
    globals_ = globals_ or {}
    if workers() <= 1 or len(items) <= 1:
        _init(globals_)
        return [fn(x) for x in items]
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(var, "1")  # one BLAS thread per worker process
    ctx = get_context("spawn")
    with ctx.Pool(min(workers(), len(items)), initializer=_init, initargs=(globals_,)) as pool:
        return pool.map(fn, items, chunksize=chunksize)


def chosen_alpha() -> float:
    """Penalty weight selected by scripts/03_penalty.py (config default if not yet run)."""
    path = RESULTS / "penalty_calibration.json"
    if path.exists():
        return float(json.loads(path.read_text())["selected_alpha"])
    return CFG.solver.alpha


# --------------------------------------------------------------------- forecasts
def forecast_rows(day_index: int, cfg: Config = CFG) -> dict:
    """Features, labels, weights and the non-learned estimate of every (window, route, size)."""
    dd = prepare_day(day_index, with_labels=True, cfg=cfg)
    w_s = cfg.planning.window_s
    X, y, w, c_nl, meta = [], [], [], [], []
    for t0 in dd.windows(w_s):
        stats = history_stats(dd, int(t0), cfg)
        F = features(dd, int(t0), stats, cfg)
        yy, ww = window_labels(dd, int(t0), w_s)
        for r in range(N_ROUTES):
            for l in range(yy.shape[1]):
                if ww[r, l] > 0:
                    X.append(F[r * yy.shape[1] + l])
                    y.append(yy[r, l])
                    w.append(ww[r, l])
                    c_nl.append(stats[1][r, l])
                    meta.append((day_index, int(t0), r, l))
    return {"X": np.asarray(X), "y": np.asarray(y), "w": np.asarray(w),
            "c_nl": np.asarray(c_nl), "meta": np.asarray(meta)}


def forecast_metrics(pred, y, w) -> dict:
    w = np.asarray(w, float)
    err = np.asarray(pred) - np.asarray(y)
    ybar = np.average(y, weights=w)
    r2 = 1 - np.sum(w * err**2) / np.sum(w * (np.asarray(y) - ybar) ** 2)
    return {"mae": float(np.average(np.abs(err), weights=w)),
            "bias": float(np.average(err, weights=w)), "r2": float(r2), "windows": int(len(y))}


def deciles(pred, y, w, k: int = 10) -> dict:
    """Mean forecast and mean realized profit per trade by decile of the forecast (weighted)."""
    order = np.argsort(pred)
    pred, y, w = np.asarray(pred)[order], np.asarray(y)[order], np.asarray(w, float)[order]
    cw = np.cumsum(w) / w.sum()
    bins = np.minimum((cw * k).astype(int), k - 1)
    out = {"forecast": [], "realized": []}
    for b in range(k):
        m = bins == b
        out["forecast"].append(float(np.average(pred[m], weights=w[m])))
        out["realized"].append(float(np.average(y[m], weights=w[m])))
    return out


# --------------------------------------------------------------------- replays
def replay_task(spec: dict) -> dict:
    from .replay import replay_day

    res = replay_day(spec["day"], spec["solver"], spec["forecast"], spec["window_s"],
                     spec["latency"], model=_GLOBAL.get("model"), alpha=_GLOBAL.get("alpha"))
    cached_day_data.cache_clear()
    out = res.summary()
    out["condition"] = spec["condition"]
    if spec.get("keep_windows"):
        out["windows"] = [{k: w[k] for k in ("t0", "cash", "btc")} for w in res.windows]
    return out


# --------------------------------------------------------------------- benchmark
def make_instance(day: int, t0: int, cash, btc, n: int, model, alpha: float, cfg: Config = CFG):
    dd = cached_day_data(day)
    stats = history_stats(dd, t0, cfg)
    c = model.predict(features(dd, t0, stats, cfg)).reshape(N_ROUTES, -1)
    inst = build_instance(dd, t0, np.asarray(cash), np.asarray(btc), c,
                          select_variables(n, stats[0]), cfg.planning.window_s, alpha,
                          stats=stats, joint=joint_counts(dd, t0, cfg), cfg=cfg)
    return inst


def draw_instances(states: list, sizes, per_size: int, model, alpha: float, seed: int,
                   require_active: bool = False, cfg: Config = CFG) -> dict:
    """Draw instances at random from replay windows, keeping those with f* > 0.

    ``states`` is a list of (day, t0, cash, btc).  Returns {n: [Instance, ...]}.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for n in sizes:
        order = rng.permutation(len(states))
        keep = []
        for k in order:
            day, t0, cash, btc = states[k]
            inst = make_instance(day, t0, cash, btc, n, model, alpha, cfg)
            if require_active and not inst.active.any():
                continue
            ex = solve_exact(inst)
            if ex.f <= 1e-9:
                continue
            inst.meta["f_star"] = ex.f
            inst.meta["x_star"] = ex.x
            keep.append(inst)
            if len(keep) == per_size:
                break
        out[n] = keep
    return out


def benchmark_task(inst) -> dict:
    """Every solver on one instance (three seeds for the stochastic ones)."""
    from .qaoa_qiskit import structure_cost

    cfg = CFG
    f_star = inst.meta["f_star"]
    E = standardized_energies(inst)
    out = {"n": inst.n, "f_star": f_star, "active": bool(inst.active.any()),
           "day": inst.meta["day"], "t0": inst.meta["t0"]}
    out["greedy"] = gap(f_star, solve_greedy(inst))
    out["sa"], out["random"], out["random_feasible_share"] = [], [], []
    qa = {p: {"gap": [], "feasible": [], "feasible_share": [], "mean_f": [], "mf_gap": [],
              "mf_feasible": []} for p in cfg.solver.depths}
    out["n_eval"], out["theta_p3"] = [], []
    for s in range(cfg.solver.seeds):
        out["sa"].append(gap(f_star, solve_sa(inst, seed=s)))
        rs = solve_random(inst, seed=1000 + s)
        out["random"].append(gap(f_star, rs))
        out["random_feasible_share"].append(rs.info["feasible_share"])
        q = solve_qaoa(inst, depth=max(cfg.solver.depths), seed=s, energies=E)
        out["n_eval"].append(q.info["n_eval"])
        out["theta_p3"].append(q.info["theta"])
        for p in cfg.solver.depths:
            sol = q if p == max(cfg.solver.depths) else sample_angles(
                inst, E, q.info["thetas"][p], cfg.solver.shots, np.random.default_rng(10_000 + s))
            qa[p]["gap"].append(gap(f_star, sol))
            qa[p]["feasible"].append(bool(sol.feasible))
            qa[p]["feasible_share"].append(sol.info["feasible_share"])
            qa[p]["mean_f"].append(sol.info["mean_f"] / f_star)
            mf_ok = sol.info["mf_feasible"]
            qa[p]["mf_feasible"].append(mf_ok)
            qa[p]["mf_gap"].append((f_star - sol.info["mf_f"]) / f_star if mf_ok else 1.0)
    out["qaoa"] = {str(p): v for p, v in qa.items()}
    out["circuit"] = structure_cost(inst, 3)
    return out


def noisy_task(args) -> dict:
    """Ideal vs FakeTorino-noisy sampling of the same optimized p = 3 circuit (seed 0)."""
    from .qaoa_qiskit import sample_noisy

    inst, theta = args
    f_star = inst.meta["f_star"]
    E = standardized_energies(inst)
    ideal = sample_angles(inst, E, np.asarray(theta), CFG.solver.shots, np.random.default_rng(0))
    noisy = sample_noisy(inst, np.asarray(theta), seed=0)
    return {"n": inst.n, "f_star": f_star,
            "ideal": {"feasible_share": ideal.info["feasible_share"],
                      "mean_f": ideal.info["mean_f"] / f_star, "gap": gap(f_star, ideal)},
            "noisy": {"feasible_share": noisy.info["feasible_share"],
                      "mean_f": noisy.info["mean_f"] / f_star, "gap": gap(f_star, noisy),
                      "two_qubit_gates": noisy.info["two_qubit_gates"],
                      "depth": noisy.info["depth"], "duration_s": noisy.info["duration_s"]}}


def penalty_task(args) -> dict:
    """QAOA (p = 3, one seed) on one n = 12 instance for one penalty weight."""
    inst, alpha = args
    inst = dataclasses.replace(inst, alpha=alpha)
    f_star = inst.meta["f_star"]
    q = solve_qaoa(inst, depth=3, seed=0)
    return {"alpha": alpha, "gap": gap(f_star, q), "feasible": bool(q.feasible),
            "feasible_share": q.info["feasible_share"], "mean_f": q.info["mean_f"] / f_star}


def ground_state_task(args) -> dict:
    """Feasibility and objective ratio of the exact QUBO ground state for one alpha."""
    from .solvers import bit_table

    inst, alpha = args
    inst = dataclasses.replace(inst, alpha=alpha)
    X = bit_table(inst.n)
    x = X[int(np.argmin(inst.energy(X)))]
    feas = bool(inst.feasible(x)[0])
    ratio = float(inst.f(x)[0]) / inst.meta["f_star"] if feas else 0.0
    return {"alpha": alpha, "n": inst.n, "feasible": feas, "ratio": ratio}
