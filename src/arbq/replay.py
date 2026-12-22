"""Two-timescale replay (Fig. 1 and Section IV-B of the paper).

Every ``window_s`` seconds a QUBO instance is built from the current balances
and forecasts and solved.  The new allocation takes effect only after the
estimated solve latency; if that exceeds the window, the result is discarded
and the allocation in force stays.  Between updates a fixed classical policy
fires an order on an allocated route whenever the observed net edge at the
allocated size reaches the trigger, subject to a per-route cooldown and to the
balances.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import CFG, Config, N_ROUTES, ROUTES
from .execution import ExecState, can_afford, decision_edge, execute_route
from .planning import (DayData, build_instance, cached_day_data, features, history_stats,
                       joint_counts)
from .qaoa_qiskit import hardware_time, structure_cost
from .solvers import solve_exact, solve_greedy, solve_qaoa, solve_random, solve_sa

SOLVERS = ("exact", "greedy", "sa", "random", "qaoa")
LATENCY_MODES = ("none", "cold", "warm")


@dataclass
class ReplayResult:
    day: int
    solver: str
    forecast: str
    window_s: int
    latency: str
    profit: float = 0.0
    trades: int = 0
    unmatched: int = 0
    updates: int = 0
    windows: list = field(default_factory=list)

    @property
    def unmatched_share(self) -> float:
        return self.unmatched / self.trades if self.trades else 0.0

    def summary(self) -> dict:
        lat = [w["latency_s"] for w in self.windows]
        neval = [w["n_eval"] for w in self.windows if w["n_eval"] is not None]
        return {"day": self.day, "solver": self.solver, "forecast": self.forecast,
                "window_s": self.window_s, "latency": self.latency, "profit": self.profit,
                "trades": self.trades, "unmatched_share": self.unmatched_share,
                "updates": self.updates,
                "orders_per_update": self.trades / max(1, len(self.windows)),
                "activated_share": float(np.mean([w["activated"] for w in self.windows])),
                "late_share": float(np.mean([w["late"] for w in self.windows])),
                "median_latency_s": float(np.median(lat)) if lat else 0.0,
                "median_activation_s": float(np.median([w["latency_s"] for w in self.windows
                                                        if w["activated"]] or [np.nan])),
                "n_eval": neval}


def forecast_c(dd: DayData, t0: int, stats, mode: str, model) -> np.ndarray:
    """Forecast net profit per trade (bps), shape (routes, sizes)."""
    if mode == "nonlearned":
        return stats[1].copy()  # mean observed edge of the triggers of the previous hour
    if mode == "learned":
        return model.predict(features(dd, t0, stats)).reshape(N_ROUTES, -1)
    raise ValueError(mode)


def _solve(inst, solver: str, latency: str, seed: int, warm_theta, cfg: Config):
    """Return (solution, latency seconds, number of evaluations)."""
    if solver == "exact":
        return solve_exact(inst), 0.0, None
    if solver == "greedy":
        return solve_greedy(inst), 0.0, None
    if solver == "sa":
        return solve_sa(inst, seed=seed, cfg=cfg), 0.0, None
    if solver == "random":
        return solve_random(inst, seed=seed, cfg=cfg), 0.0, None
    if solver == "qaoa":
        sol = solve_qaoa(inst, depth=3, seed=seed,
                         warm_theta=warm_theta if latency == "warm" else None, cfg=cfg)
        n_eval = sol.info["n_eval"]
        if latency == "none":
            return sol, 0.0, n_eval
        tau = structure_cost(inst, 3)["duration_s"]
        return sol, hardware_time(n_eval, tau, cfg=cfg), n_eval
    raise ValueError(solver)


def run_segment(dd: DayData, lo: int, hi: int, alloc: np.ndarray, state: ExecState,
                last_fire: np.ndarray, res: ReplayResult, cfg: Config) -> int:
    """Execute the classical policy on [lo, hi) with allocation ``alloc`` (size index per route)."""
    ex = cfg.execution
    from .config import SIZES

    events = []
    for r in np.flatnonzero(alloc >= 0):
        l = alloc[r]
        ts = np.flatnonzero(dd.edges[r, l, lo:hi] >= ex.trigger_bps) + lo
        events.extend((int(t), int(r)) for t in ts)
    events.sort()
    n = 0
    for t, r in events:
        if t - last_fire[r] < ex.cooldown_s:
            continue
        i, j = ROUTES[r]
        q = SIZES[alloc[r]]
        edge, lim = decision_edge(dd.day, t, i, j, q, state, cfg)
        if edge < ex.trigger_bps or not can_afford(state, i, j, q, lim, cfg):
            continue
        tr = execute_route(dd.day, t, i, j, q, lim, state, cfg)
        last_fire[r] = t
        res.profit += tr.pnl
        res.trades += 1
        res.unmatched += int(tr.unmatched)
        n += 1
    return n


def replay_day(day_index: int, solver: str = "exact", forecast: str = "learned",
               window_s: int | None = None, latency: str = "none", model=None,
               alpha: float | None = None, cfg: Config = CFG) -> ReplayResult:
    window_s = window_s or cfg.planning.window_s
    alpha = cfg.solver.alpha if alpha is None else alpha
    dd = cached_day_data(day_index)
    state = ExecState.initial(cfg)
    res = ReplayResult(day_index, solver, forecast, window_s, latency)
    variables = [(r, l) for r in range(N_ROUTES) for l in cfg.planning.replay_sizes]
    in_force = -np.ones(N_ROUTES, dtype=int)
    last_fire = np.full(N_ROUTES, -np.inf)
    warm_theta = None
    for k, t0 in enumerate(dd.windows(window_s)):
        t0 = int(t0)
        stats = history_stats(dd, t0, cfg)
        c = forecast_c(dd, t0, stats, forecast, model)
        inst = build_instance(dd, t0, state.cash, state.btc, c, variables, window_s, alpha,
                              stats=stats, joint=joint_counts(dd, t0, cfg), cfg=cfg)
        seed = day_index * 100_003 + k
        sol, lat, n_eval = _solve(inst, solver, latency, seed, warm_theta, cfg)
        if solver == "qaoa":
            warm_theta = sol.info["theta"]
        new = inst.decode(sol.x) if sol.feasible else -np.ones(N_ROUTES, dtype=int)
        late = lat > window_s
        act = t0 + int(np.ceil(lat))
        info = {"k": k, "t0": t0, "cash": state.cash.copy(), "btc": state.btc.copy(),
                "latency_s": float(lat), "late": bool(late), "activated": not late,
                "n_eval": n_eval, "f": float(sol.f), "feasible": bool(sol.feasible)}
        end = t0 + window_s
        if late:
            run_segment(dd, t0, end, in_force, state, last_fire, res, cfg)
        else:
            run_segment(dd, t0, act, in_force, state, last_fire, res, cfg)
            in_force = new
            res.updates += 1
            run_segment(dd, act, end, in_force, state, last_fire, res, cfg)
        res.windows.append(info)
    return res
