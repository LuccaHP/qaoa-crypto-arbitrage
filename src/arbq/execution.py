"""Order execution against the synthetic books.

Implements Eq. (1) of the paper (net edge of a route by walking both books),
latency, immediate-or-cancel (IOC) limit orders with partial fills, market
closure of unmatched legs, depletion of liquidity by our own fills and
per-venue cash / BTC balances.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import CFG, Config, N_VENUES, fee_frac
from .market import Day, level_multipliers

_K = None


def _levels(cfg: Config = CFG):
    global _K
    if _K is None or len(_K[0]) != cfg.market.levels:
        mult = level_multipliers(cfg)
        cum_prev = np.concatenate([[0.0], np.cumsum(mult)[:-1]])
        _K = (np.arange(cfg.market.levels, dtype=float), mult, cum_prev)
    return _K


# --------------------------------------------------------------------- vectorised
def walk_offsets(q: float, top: np.ndarray, hs: np.ndarray, step: np.ndarray,
                 cfg: Config = CFG) -> tuple[np.ndarray, np.ndarray]:
    """Average price offset (bps from mid) and last level touched to fill ``q`` BTC.

    Vectorised over snapshots: ``top``, ``hs`` and ``step`` are arrays of equal
    shape.  Undepleted books only.  Returns ``nan`` where the book is too thin.
    """
    k, mult, cum_prev = _levels(cfg)
    u = (q / np.asarray(top, dtype=float))[..., None]  # quantity in units of top depth
    fill = np.clip(u - cum_prev, 0.0, mult)
    filled = fill.sum(-1)
    kbar = (fill * k).sum(-1) / u[..., 0]
    last = (fill > 0).sum(-1) - 1
    avg = hs + step * kbar
    avg = np.where(filled >= u[..., 0] - 1e-12, avg, np.nan)
    return avg, last


def observed_edges(day: Day, route: tuple[int, int], q: float, cfg: Config = CFG) -> np.ndarray:
    """Observed net edge (bps of the buy-venue mid) of ``route`` at size ``q`` for every second.

    This is Eq. (1) divided by the notional, computed on the displayed books
    (no latency, no depletion).
    """
    i, j = route
    f = fee_frac(cfg)
    off_a, _ = walk_offsets(q, day.top_ask[i], day.half_spread[i], day.step[i], cfg)
    off_b, _ = walk_offsets(q, day.top_bid[j], day.half_spread[j], day.step[j], cfg)
    a = day.mid[i] * (1 + off_a / 1e4)
    b = day.mid[j] * (1 - off_b / 1e4)
    return (b * (1 - f[j]) - a * (1 + f[i])) / day.mid[i] * 1e4


def cooldown_triggers(edges: np.ndarray, threshold: float, cooldown: float,
                      lo: int = 0, hi: int | None = None) -> np.ndarray:
    """Seconds in [lo, hi) where ``edges >= threshold``, keeping a cooldown between fires."""
    hi = len(edges) if hi is None else hi
    cand = np.flatnonzero(edges[lo:hi] >= threshold) + lo
    out = []
    last = -np.inf
    for t in cand:
        if t - last >= cooldown:
            out.append(t)
            last = t
    return np.asarray(out, dtype=int)


# --------------------------------------------------------------------- state
@dataclass
class ExecState:
    """Balances and liquidity depletion during a replay."""

    cash: np.ndarray
    btc: np.ndarray
    # depletion[venue, side]: consumed BTC at time dep_t[venue, side]; side 0 = ask, 1 = bid
    depletion: np.ndarray = field(default_factory=lambda: np.zeros((N_VENUES, 2)))
    dep_t: np.ndarray = field(default_factory=lambda: np.zeros((N_VENUES, 2)))

    @classmethod
    def initial(cls, cfg: Config = CFG, unlimited: bool = False) -> "ExecState":
        ex = cfg.execution
        big = 1e12 if unlimited else 1.0
        return cls(cash=np.full(N_VENUES, ex.initial_usdt * big),
                   btc=np.full(N_VENUES, ex.initial_btc * big))

    def copy(self) -> "ExecState":
        return ExecState(self.cash.copy(), self.btc.copy(), self.depletion.copy(), self.dep_t.copy())

    def depleted(self, venue: int, side: int, t: float, cfg: Config = CFG) -> float:
        dt = max(0.0, t - self.dep_t[venue, side])
        return self.depletion[venue, side] * 0.5 ** (dt / cfg.execution.depletion_half_life_s)

    def consume(self, venue: int, side: int, t: float, qty: float, cfg: Config = CFG) -> None:
        self.depletion[venue, side] = self.depleted(venue, side, t, cfg) + qty
        self.dep_t[venue, side] = max(t, self.dep_t[venue, side])


def available_depth(top: float, depleted: float, cfg: Config = CFG) -> np.ndarray:
    _, mult, cum_prev = _levels(cfg)
    depth = top * mult
    return np.maximum(0.0, depth - np.maximum(0.0, depleted - top * cum_prev))


def walk(off: np.ndarray, depth: np.ndarray, q: float, max_off: float = np.inf):
    """Fill up to ``q`` on levels with offset <= ``max_off``.  Returns (filled, avg_off, last)."""
    eligible = off <= max_off + 1e-12
    d = np.where(eligible, depth, 0.0)
    cum = np.cumsum(d)
    prev = cum - d
    fill = np.clip(q - prev, 0.0, d)
    filled = float(fill.sum())
    if filled <= 0:
        return 0.0, np.nan, -1
    avg = float((fill * off).sum() / filled)
    last = int(np.flatnonzero(fill > 0)[-1])
    return filled, avg, last


def _snapshot(day: Day, venue: int, t: float, side: int, state: ExecState, cfg: Config):
    s = int(min(max(round(t), 0), day.T - 1))
    k = np.arange(cfg.market.levels)
    off = float(day.half_spread[venue, s]) + k * float(day.step[venue, s])
    top = float(day.top_ask[venue, s] if side == 0 else day.top_bid[venue, s])
    return off, available_depth(top, state.depleted(venue, side, t, cfg), cfg)


def mid_at(day: Day, venue: int, t: float, z: float) -> float:
    """Mid price at a sub-second time via a Brownian bridge between snapshots."""
    s = int(np.floor(t))
    if s >= day.T - 1:
        return float(day.mid[venue, -1])
    frac = t - s
    l0, l1 = np.log(day.mid[venue, s]), np.log(day.mid[venue, s + 1])
    sd = day.vol[s] * np.sqrt(frac * (1 - frac))
    return float(np.exp(l0 + frac * (l1 - l0) + sd * z))


def decision_edge(day: Day, t: int, i: int, j: int, q: float, state: ExecState,
                  cfg: Config = CFG):
    """Observed edge (bps) at decision time including our own depletion, and IOC limits."""
    f = fee_frac(cfg)
    off_a, dep_a = _snapshot(day, i, t, 0, state, cfg)
    off_b, dep_b = _snapshot(day, j, t, 1, state, cfg)
    fa, avg_a, last_a = walk(off_a, dep_a, q)
    fb, avg_b, last_b = walk(off_b, dep_b, q)
    if fa < q - 1e-12 or fb < q - 1e-12:
        return -np.inf, None
    mi, mj = day.mid[i, t], day.mid[j, t]
    a = mi * (1 + avg_a / 1e4)
    b = mj * (1 - avg_b / 1e4)
    edge = (b * (1 - f[j]) - a * (1 + f[i])) / mi * 1e4
    tol = cfg.execution.ioc_tolerance_bps
    limit_buy = mi * (1 + (off_a[last_a] + tol) / 1e4)
    limit_sell = mj * (1 - (off_b[last_b] + tol) / 1e4)
    return edge, (limit_buy, limit_sell)


@dataclass
class Trade:
    t: int
    route: tuple
    q: float
    pnl: float  # USDT, change in total cash including the unmatched-leg close
    notional: float
    filled_buy: float
    filled_sell: float
    unmatched: bool

    @property
    def bps(self) -> float:
        return self.pnl / self.notional * 1e4


def execute_route(day: Day, t: int, i: int, j: int, q: float, limits, state: ExecState,
                  cfg: Config = CFG) -> Trade:
    """Send both IOC legs at second ``t`` and settle them, closing any unmatched excess."""
    f = fee_frac(cfg)
    ex = cfg.execution
    limit_buy, limit_sell = limits
    pnl = 0.0

    # buy leg on i
    ta = t + float(day.latency[i, t])
    ma = mid_at(day, i, ta, float(day.bridge_z[i, t]))
    off, dep = _snapshot(day, i, ta, 0, state, cfg)
    fb, avg, _ = walk(off, dep, q, max_off=(limit_buy / ma - 1) * 1e4)
    if fb > 0:
        px = ma * (1 + avg / 1e4)
        state.cash[i] -= fb * px * (1 + f[i])
        pnl -= fb * px * (1 + f[i])
        state.btc[i] += fb
        state.consume(i, 0, ta, fb, cfg)

    # sell leg on j
    tb = t + float(day.latency[j, t])
    mb = mid_at(day, j, tb, float(day.bridge_z[j, t]))
    off, dep = _snapshot(day, j, tb, 1, state, cfg)
    fs, avg, _ = walk(off, dep, q, max_off=(1 - limit_sell / mb) * 1e4)
    if fs > 0:
        px = mb * (1 - avg / 1e4)
        state.cash[j] += fs * px * (1 - f[j])
        pnl += fs * px * (1 - f[j])
        state.btc[j] -= fs
        state.consume(j, 1, tb, fs, cfg)

    # unmatched leg: close the excess at market one second later where it sits
    excess = fb - fs
    unmatched = abs(excess) > 1e-12
    if unmatched:
        tc = max(ta, tb) + ex.unmatched_close_delay_s
        if excess > 0:  # extra BTC bought on i -> sell it on i
            v, side, sign = i, 1, -1.0
        else:  # sold more than bought on j -> buy back on j
            v, side, sign = j, 0, 1.0
        qty = abs(excess)
        mc = mid_at(day, v, tc, float(day.close_z[v, min(t, day.T - 1)]))
        off, dep = _snapshot(day, v, tc, side, state, cfg)
        done, avg, _ = walk(off, dep, qty)
        if done < qty - 1e-12:  # book exhausted: remainder at the worst level (rare)
            avg = (avg * done + off[-1] * (qty - done)) / qty if done > 0 else off[-1]
        px = mc * (1 + sign * avg / 1e4)
        if sign < 0:
            state.cash[v] += qty * px * (1 - f[v])
            pnl += qty * px * (1 - f[v])
            state.btc[v] -= qty
        else:
            state.cash[v] -= qty * px * (1 + f[v])
            pnl -= qty * px * (1 + f[v])
            state.btc[v] += qty
        state.consume(v, side, tc, qty, cfg)

    return Trade(t=int(t), route=(i, j), q=q, pnl=float(pnl), notional=q * float(day.mid[i, t]),
                 filled_buy=fb, filled_sell=fs, unmatched=unmatched)


def can_afford(state: ExecState, i: int, j: int, q: float, limits, cfg: Config = CFG) -> bool:
    f = fee_frac(cfg)
    return state.cash[i] >= q * limits[0] * (1 + f[i]) and state.btc[j] >= q
