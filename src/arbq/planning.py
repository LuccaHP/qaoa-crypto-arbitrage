"""Forecast features and labels, and QUBO instances (Sections IV-C and IV-D).

Notation follows the paper: a variable ``x_{r,l}`` means that route ``r`` is
traded at size ``q_l`` during the window; ``pi`` is its expected window profit
(Eq. 8), ``kappa`` the liquidity interaction between two variables that buy or
sell on the same venue, and the balance constraints (Eq. 10) limit the expected
usage of cash on each buy venue and of BTC on each sell venue.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .config import CFG, Config, N_ROUTES, N_VENUES, ROUTES, SIZES
from .execution import ExecState, cooldown_triggers, decision_edge, execute_route, observed_edges
from .market import Day, generate_day

N_SIZES = len(SIZES)
FEATURE_NAMES = (
    ["edge_mean", "edge_std", "edge_share_gt5", "trigger_count", "size_btc",
     "rv_short", "rv_long", "spread_buy", "spread_sell", "depth_buy", "depth_sell",
     "imb_buy", "imb_sell", "lead_move_bps"] + [f"route_{i}{j}" for i, j in ROUTES])
assert len(FEATURE_NAMES) == 20


# --------------------------------------------------------------------- per-day data
@dataclass
class DayData:
    day: Day
    edges: np.ndarray  # (routes, sizes, T) observed net edge, bps
    trig_t: list  # [r][l] -> trigger seconds (observed, with cooldown)
    trig_e: list  # [r][l] -> observed edge at those seconds
    rv_cum: np.ndarray  # cumulative squared 1 s log returns of the leading venue
    label_t: list = field(default_factory=list)  # [r][l] -> executed trigger seconds
    label_bps: list = field(default_factory=list)  # [r][l] -> realized bps per trade

    @property
    def start(self) -> int:
        return self.day.start

    def windows(self, window_s: int) -> np.ndarray:
        n = (self.day.T - self.start) // window_s
        return self.start + window_s * np.arange(n)


def prepare_day(index: int, with_labels: bool = False, cfg: Config = CFG) -> DayData:
    day = generate_day(index, cfg)
    ex = cfg.execution
    edges = np.empty((N_ROUTES, N_SIZES, day.T), dtype=np.float32)
    trig_t, trig_e = [], []
    for r, route in enumerate(ROUTES):
        tt, ee = [], []
        for l, q in enumerate(SIZES):
            e = observed_edges(day, route, q, cfg)
            edges[r, l] = e
            t = cooldown_triggers(e, ex.trigger_bps, ex.cooldown_s)
            tt.append(t)
            ee.append(e[t])
        trig_t.append(tt)
        trig_e.append(ee)
    lr = np.diff(np.log(day.mid[0]), prepend=np.log(day.mid[0, 0]))
    dd = DayData(day=day, edges=edges, trig_t=trig_t, trig_e=trig_e, rv_cum=np.cumsum(lr**2))
    if with_labels:
        compute_labels(dd, cfg)
    return dd


@lru_cache(maxsize=24)
def cached_day_data(index: int, with_labels: bool = False) -> DayData:
    return prepare_day(index, with_labels)


def simulate_series(day: Day, route, q: float, lo: int, hi: int, cfg: Config = CFG):
    """Execute every trigger of one route and size in isolation (unlimited balances).

    The policy is the one of the replay: fire when the edge at decision time,
    including our own depletion, reaches the trigger, with a cooldown.
    """
    ex = cfg.execution
    i, j = route
    e = observed_edges(day, route, q, cfg)
    cand = np.flatnonzero(e[lo:hi] >= ex.trigger_bps) + lo
    state = ExecState.initial(cfg, unlimited=True)
    times, bps = [], []
    last = -np.inf
    for t in cand:
        if t - last < ex.cooldown_s:
            continue
        edge, lim = decision_edge(day, t, i, j, q, state, cfg)
        if edge < ex.trigger_bps:
            continue
        tr = execute_route(day, t, i, j, q, lim, state, cfg)
        times.append(t)
        bps.append(tr.bps)
        last = t
    return np.asarray(times, dtype=int), np.asarray(bps)


def compute_labels(dd: DayData, cfg: Config = CFG) -> None:
    dd.label_t, dd.label_bps = [], []
    for route in ROUTES:
        lt, lb = [], []
        for q in SIZES:
            t, b = simulate_series(dd.day, route, q, dd.start, dd.day.T, cfg)
            lt.append(t)
            lb.append(b)
        dd.label_t.append(lt)
        dd.label_bps.append(lb)


# --------------------------------------------------------------------- statistics
def history_stats(dd: DayData, t0: int, cfg: Config = CFG):
    """Trigger statistics of the previous hour for every route and size.

    Returns arrays (routes, sizes): count, mean edge, std edge, share above 5 bps.
    """
    lo = t0 - cfg.planning.history_s
    cnt = np.zeros((N_ROUTES, N_SIZES))
    mean = np.zeros_like(cnt)
    std = np.zeros_like(cnt)
    share = np.zeros_like(cnt)
    for r in range(N_ROUTES):
        for l in range(N_SIZES):
            t = dd.trig_t[r][l]
            a, b = np.searchsorted(t, [lo, t0])
            if b > a:
                e = dd.trig_e[r][l][a:b]
                cnt[r, l] = b - a
                mean[r, l] = e.mean()
                std[r, l] = e.std()
                share[r, l] = (e > 5.0).mean()
    return cnt, mean, std, share


def features(dd: DayData, t0: int, stats=None, cfg: Config = CFG) -> np.ndarray:
    """The 20 inputs of the learned forecast for every (route, size), shape (6*3, 20)."""
    day = dd.day
    cnt, mean, std, share = stats if stats is not None else history_stats(dd, t0, cfg)
    s = t0 - 1
    rv_short = np.sqrt(max(dd.rv_cum[s] - dd.rv_cum[s - 60], 0.0) / 60) * 1e4
    rv_long = np.sqrt(max(dd.rv_cum[s] - dd.rv_cum[s - cfg.planning.history_s], 0.0)
                      / cfg.planning.history_s) * 1e4
    lead = np.log(day.mid[0, s] / day.mid[0, s - 10]) * 1e4
    X = np.zeros((N_ROUTES * N_SIZES, 20))
    for r, (i, j) in enumerate(ROUTES):
        for l, q in enumerate(SIZES):
            k = r * N_SIZES + l
            X[k, :14] = [mean[r, l], std[r, l], share[r, l], cnt[r, l], q, rv_short, rv_long,
                         day.half_spread[i, s], day.half_spread[j, s], day.top_ask[i, s],
                         day.top_bid[j, s], day.imbalance[i, s], day.imbalance[j, s], lead]
            X[k, 14 + r] = 1.0
    return X


def window_labels(dd: DayData, t0: int, window_s: int):
    """Mean realized bps per trade in [t0, t0 + window) and trade count, (routes, sizes)."""
    y = np.full((N_ROUTES, N_SIZES), np.nan)
    w = np.zeros((N_ROUTES, N_SIZES))
    for r in range(N_ROUTES):
        for l in range(N_SIZES):
            t = dd.label_t[r][l]
            a, b = np.searchsorted(t, [t0, t0 + window_s])
            if b > a:
                y[r, l] = dd.label_bps[r][l][a:b].mean()
                w[r, l] = b - a
    return y, w


def joint_counts(dd: DayData, t0: int, cfg: Config = CFG) -> np.ndarray:
    """Seconds of the previous hour in which two (route, size) pairs triggered together."""
    lo = t0 - cfg.planning.history_s
    sets = []
    for r in range(N_ROUTES):
        for l in range(N_SIZES):
            t = dd.trig_t[r][l]
            a, b = np.searchsorted(t, [lo, t0])
            sets.append(t[a:b])
    m = len(sets)
    J = np.zeros((m, m))
    for a in range(m):
        ra = a // N_SIZES
        for b in range(a + 1, m):
            rb = b // N_SIZES
            if ra == rb or not shares_venue(ROUTES[ra], ROUTES[rb]):
                continue
            J[a, b] = J[b, a] = np.intersect1d(sets[a], sets[b], assume_unique=True).size
    return J


def shares_venue(r1, r2) -> bool:
    """Two different routes interact if they buy on the same venue or sell on the same venue."""
    return r1 != r2 and (r1[0] == r2[0] or r1[1] == r2[1])


# --------------------------------------------------------------------- QUBO instance
@dataclass
class Instance:
    """One allocation problem.  Variables are (route index, size index) pairs."""

    vars: list
    pi: np.ndarray  # expected window profit of each variable (USDT)
    kappa: np.ndarray  # (n, n) symmetric liquidity interaction (USDT), zero diagonal
    usage: np.ndarray  # (6, n): cash usage on buy venues (rows 0-2), BTC usage on sell venues (3-5)
    caps: np.ndarray  # (6,) 90% of current balances
    active: np.ndarray  # (6,) bool, constraints in the penalty set
    alpha: float
    oh_factor: float = 2.0
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.vars)

    @property
    def A(self) -> float:
        return float(np.max(np.abs(self.pi))) if self.n else 0.0

    # -- economic objective and constraints (vectorised over rows of X)
    def f(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X).astype(float)
        K = np.triu(self.kappa, 1)
        return X @ self.pi - np.einsum("si,ij,sj->s", X, K, X)

    def feasible(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X).astype(float)
        routes = np.array([v[0] for v in self.vars])
        per_route = np.stack([X[:, routes == r].sum(1) for r in np.unique(routes)], 1)
        onehot = (per_route <= 1).all(1)
        bal = ((X @ self.usage.T) <= self.caps[None, :] + 1e-9).all(1)
        return onehot & bal

    def qubo(self) -> np.ndarray:
        """Upper-triangular Q with E(x) = x^T Q x (Eq. 11)."""
        n = self.n
        A = self.A
        Q = np.zeros((n, n))
        Q[np.diag_indices(n)] -= self.pi
        Q += np.triu(self.kappa, 1)
        p_oh = self.oh_factor * A
        for a in range(n):
            for b in range(a + 1, n):
                if self.vars[a][0] == self.vars[b][0]:
                    Q[a, b] += p_oh
        for c in np.flatnonzero(self.active):
            u = self.usage[c] / max(self.caps[c], 1e-6)
            Q += self.alpha * A * (np.triu(np.outer(u, u), 1) * 2 + np.diag(u**2))
        return Q

    def energy(self, X: np.ndarray, Q: np.ndarray | None = None) -> np.ndarray:
        Q = self.qubo() if Q is None else Q
        X = np.atleast_2d(X).astype(float)
        return np.einsum("si,ij,sj->s", X, Q, X)

    def decode(self, x) -> np.ndarray:
        """Bitstring -> size index per route (-1 = not traded)."""
        alloc = -np.ones(N_ROUTES, dtype=int)
        for k, bit in enumerate(np.asarray(x).astype(int)):
            if bit:
                r, l = self.vars[k]
                alloc[r] = l if alloc[r] < 0 else max(alloc[r], l)
        return alloc


def select_variables(n: int, cnt: np.ndarray) -> list:
    """Variables of the benchmark sizes (Section IV-D).

    n = 6: six routes at 0.15 BTC; n = 8, 10, 12: the 4, 5 or 6 most active
    routes at 0.05 and 0.15 BTC; n = 14, 16: six routes at two sizes, with the
    2 or 4 most active also allowed 0.30 BTC.
    """
    activity = cnt.sum(1)
    order = list(np.argsort(-activity, kind="stable"))
    if n == 6:
        return [(r, 1) for r in range(N_ROUTES)]
    if n in (8, 10, 12):
        routes = sorted(order[: n // 2])
        return [(r, l) for r in routes for l in (0, 1)]
    if n in (14, 16):
        extra = set(order[: (n - 12)])
        return [(r, l) for r in range(N_ROUTES) for l in ((0, 1, 2) if r in extra else (0, 1))]
    raise ValueError(f"unsupported instance size {n}")


def build_instance(dd: DayData, t0: int, cash: np.ndarray, btc: np.ndarray, c_bps: np.ndarray,
                   variables: list, window_s: int, alpha: float, stats=None, joint=None,
                   cfg: Config = CFG) -> Instance:
    """QUBO instance of the window starting at ``t0`` (Eqs. 8-11).

    ``c_bps`` is the forecast net profit per trade, shape (routes, sizes).
    """
    day = dd.day
    stats = stats if stats is not None else history_stats(dd, t0, cfg)
    cnt = stats[0]
    scale = window_s / cfg.planning.history_s
    nhat = cnt * scale  # trade-count forecast shared by both estimates
    P = float(day.mid[0, t0 - 1])
    n = len(variables)
    pi = np.array([nhat[r, l] * SIZES[l] * P * c_bps[r, l] / 1e4 for r, l in variables])

    # liquidity interaction: gamma_e = level step / mean top depth (bps per BTC)
    m = cfg.market
    gamma = np.asarray(m.level_step_bps) / np.asarray(m.top_depth_btc)
    J = joint if joint is not None else joint_counts(dd, t0, cfg)
    kappa = np.zeros((n, n))
    for a, (ra, la) in enumerate(variables):
        for b, (rb, lb) in enumerate(variables):
            if b <= a or not shares_venue(ROUTES[ra], ROUTES[rb]):
                continue
            ia, ja = ROUTES[ra]
            ib, jb = ROUTES[rb]
            g = (gamma[ia] if ia == ib else 0.0) + (gamma[ja] if ja == jb else 0.0)
            joint_n = J[ra * N_SIZES + la, rb * N_SIZES + lb] * scale
            kappa[a, b] = kappa[b, a] = joint_n * g * SIZES[la] * SIZES[lb] * P / 1e4

    usage = np.zeros((2 * N_VENUES, n))
    for k, (r, l) in enumerate(variables):
        i, j = ROUTES[r]
        usage[i, k] = nhat[r, l] * SIZES[l] * P  # cash spent on the buy venue
        usage[N_VENUES + j, k] = nhat[r, l] * SIZES[l]  # BTC spent on the sell venue
    share = cfg.execution.usable_share
    caps = np.concatenate([share * np.maximum(cash, 0.0), share * np.maximum(btc, 0.0)])

    # Penalise only constraints that the most profitable size of each route could violate.
    best = np.zeros(n)
    for r in {v[0] for v in variables}:
        ks = [k for k, v in enumerate(variables) if v[0] == r]
        kbest = max(ks, key=lambda k: pi[k])
        if pi[kbest] > 0:
            best[kbest] = 1.0
    active = usage @ best > caps + 1e-9
    return Instance(vars=list(variables), pi=pi, kappa=kappa, usage=usage, caps=caps,
                    active=active, alpha=alpha, oh_factor=cfg.solver.oh_factor,
                    meta={"day": dd.day.index, "t0": int(t0), "P": P})
