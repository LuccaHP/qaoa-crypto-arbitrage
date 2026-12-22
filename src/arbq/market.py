"""Synthetic level-2 order books for BTC/USDT on three stylized venues.

Each day is generated deterministically from its index and a fixed seed, so no
market data has to be stored or shared.  The generator contains the structure
described in Section IV-B of the paper:

* a common efficient log price following a random walk with stochastic
  volatility (log-volatility AR(1), one-hour half-life) and rare common jumps;
* per-venue price-discovery lags (A leads, C lags by two seconds);
* a local deviation per venue that mean-reverts with an 8 s half-life, receives
  liquidity shocks of 6-20 bps about once every 40 minutes and drifts in the
  direction of the venue's order book imbalance;
* an AR(1) order book imbalance that also tilts bid and ask depth;
* spreads that widen and depth that thins when volatility rises.

A book snapshot is stored compactly as (mid, half spread, level step, top bid
depth, top ask depth).  Level ``k`` (0-based) of the ask side sits at
``mid * (1 + (half_spread + k * step) / 1e4)`` and holds
``top_ask * (1 + 0.25 k)`` BTC; the bid side is symmetric.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.signal import lfilter

from .config import CFG, Config, N_VENUES


def _ar1(innov: np.ndarray, phi: float, axis: int = -1) -> np.ndarray:
    """x_t = phi * x_{t-1} + innov_t (zero initial state), vectorised."""
    return lfilter([1.0], [1.0, -phi], innov, axis=axis)


def _phi(half_life: float) -> float:
    return 0.5 ** (1.0 / half_life)


@dataclass
class Day:
    """One simulated day.  Arrays have shape (3, T) with T = history + 86 400."""

    index: int
    mid: np.ndarray  # USDT
    half_spread: np.ndarray  # bps
    step: np.ndarray  # bps
    top_bid: np.ndarray  # BTC
    top_ask: np.ndarray  # BTC
    imbalance: np.ndarray  # in (-1, 1)
    vol: np.ndarray  # (T,) per-second volatility of the efficient price
    latency: np.ndarray  # (3, T) order latency (s) of an order sent at second t
    bridge_z: np.ndarray  # (3, T) standard normals for the Brownian bridge at arrival
    close_z: np.ndarray  # (3, T) standard normals for unmatched-leg closes
    start: int  # first trading second (= history length)

    @property
    def T(self) -> int:
        return self.mid.shape[1]


def level_multipliers(cfg: Config = CFG) -> np.ndarray:
    k = np.arange(cfg.market.levels)
    return 1.0 + cfg.market.depth_growth_per_level * k


def day_seed(index: int, cfg: Config = CFG) -> int:
    return cfg.market.base_seed + 1_000 * index


def generate_day(index: int, cfg: Config = CFG) -> Day:
    m = cfg.market
    ex = cfg.execution
    rng = np.random.default_rng(day_seed(index, cfg))
    H = m.history_seconds
    T = H + m.seconds_per_day

    # --- efficient price with stochastic volatility and jumps
    phi_h = _phi(m.logvol_half_life_s)
    h = _ar1(rng.normal(0.0, m.logvol_sd * np.sqrt(1 - phi_h**2), T), phi_h)
    h += rng.normal(0.0, m.logvol_sd)  * phi_h ** np.arange(T)  # stationary start
    vol = m.vol_per_s * np.exp(h - 0.5 * m.logvol_sd**2)
    jumps = (rng.random(T) < m.jump_rate_per_s) * rng.normal(0.0, m.jump_sd_bps / 1e4, T)
    logp = np.log(m.initial_price) + np.cumsum(vol * rng.standard_normal(T) + jumps)
    vratio = vol / m.vol_per_s

    # --- order book imbalance (AR(1) passed through tanh)
    phi_i = _phi(m.imbalance_half_life_s)
    y = _ar1(rng.normal(0.0, m.imbalance_sd * np.sqrt(1 - phi_i**2), (N_VENUES, T)), phi_i)
    imbalance = np.tanh(y)

    # --- local deviation: OU + shocks + imbalance drift
    phi_d = _phi(m.local_dev_half_life_s)
    innov = rng.normal(0.0, m.local_dev_sd_bps, (N_VENUES, T)) * np.sqrt(vratio)
    shocks = (rng.random((N_VENUES, T)) < m.shock_rate_per_s) * (
        rng.uniform(*m.shock_bps, (N_VENUES, T)) * rng.choice([-1.0, 1.0], (N_VENUES, T)))
    drift = np.zeros((N_VENUES, T))
    drift[:, 1:] = m.imbalance_drift_bps * imbalance[:, :-1]
    dev = _ar1(innov + shocks + drift, phi_d) / 1e4

    mid = np.empty((N_VENUES, T))
    for e in range(N_VENUES):
        lag = m.lag_s[e]
        lagged = np.concatenate([np.full(lag, logp[0]), logp[: T - lag]]) if lag else logp
        mid[e] = np.exp(lagged + dev[e])

    hs = np.asarray(m.half_spread_bps)[:, None] * vratio[None, :] ** m.spread_vol_elasticity
    step = np.asarray(m.level_step_bps)[:, None] * vratio[None, :] ** m.spread_vol_elasticity
    top = (np.asarray(m.top_depth_btc)[:, None] * vratio[None, :] ** (-m.depth_vol_elasticity)
           * np.exp(rng.normal(-0.5 * m.depth_noise_sd**2, m.depth_noise_sd, (N_VENUES, T))))
    tilt = m.imbalance_depth_tilt * imbalance
    top_bid = top * (1.0 + tilt)
    top_ask = top * (1.0 - tilt)

    # --- execution randomness fixed per day (shared by every condition and solver)
    rng_x = np.random.default_rng(day_seed(index, cfg) + 7)
    med = np.asarray(ex.median_latency_s)[:, None]
    latency = med * np.exp(ex.latency_sigma * rng_x.standard_normal((N_VENUES, T)))
    bridge_z = rng_x.standard_normal((N_VENUES, T))
    close_z = rng_x.standard_normal((N_VENUES, T))

    f32 = np.float32
    return Day(index=index, mid=mid, half_spread=hs.astype(f32), step=step.astype(f32),
               top_bid=top_bid.astype(f32), top_ask=top_ask.astype(f32),
               imbalance=imbalance.astype(f32), vol=vol, latency=latency,
               bridge_z=bridge_z.astype(f32), close_z=close_z.astype(f32), start=H)


@lru_cache(maxsize=4)
def cached_day(index: int) -> Day:
    return generate_day(index)


def book_levels(day: Day, venue: int, t: int, side: str, cfg: Config = CFG):
    """Price offsets (bps from mid, signed away from mid) and depths of one side."""
    k = np.arange(cfg.market.levels)
    off = day.half_spread[venue, t] + k * day.step[venue, t]
    top = day.top_ask[venue, t] if side == "ask" else day.top_bid[venue, t]
    return off.astype(float), float(top) * level_multipliers(cfg)
