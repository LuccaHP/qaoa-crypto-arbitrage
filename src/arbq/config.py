"""Every fixed parameter of the study (Table III of the paper).

All modules read their constants from here, so a change in this file is the
only thing needed to rerun the pipeline under a different setting.  Setting the
environment variable ``ARBQ_QUICK=1`` shrinks the data split and the benchmark
so that the whole pipeline runs in a few minutes (used by CI and smoke tests);
the numbers it produces are *not* the ones reported in the paper.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

QUICK = os.environ.get("ARBQ_QUICK", "0") == "1"

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(os.environ.get("ARBQ_RESULTS", ROOT / ("results_quick" if QUICK else "results")))
FIGURES = Path(os.environ.get("ARBQ_FIGURES", ROOT / ("figures_quick" if QUICK else "figures")))

# ---------------------------------------------------------------- venues
VENUES = ("A", "B", "C")
N_VENUES = 3
# Directed routes (buy venue, sell venue): six for three exchanges.
ROUTES = tuple((i, j) for i in range(N_VENUES) for j in range(N_VENUES) if i != j)
N_ROUTES = len(ROUTES)
SIZES = (0.05, 0.15, 0.30)  # BTC size levels q_l


@dataclass(frozen=True)
class MarketConfig:
    """Synthetic order book generator (Section IV-B, Table III)."""

    seconds_per_day: int = 86_400
    history_seconds: int = 3_600  # extra pre-history so the first window has 1 h of statistics
    levels: int = 10
    initial_price: float = 60_000.0
    lag_s: tuple = (0, 1, 2)  # price-discovery lag per venue
    half_spread_bps: tuple = (0.4, 0.8, 1.5)
    level_step_bps: tuple = (0.5, 0.8, 1.2)
    top_depth_btc: tuple = (0.6, 0.35, 0.2)
    depth_growth_per_level: float = 0.25  # level k holds top * (1 + 0.25 k)
    depth_noise_sd: float = 0.25  # lognormal noise of top-level depth per snapshot
    vol_per_s: float = 1.2e-4  # ~3.5% daily
    logvol_half_life_s: float = 3_600.0
    logvol_sd: float = 0.35
    jump_rate_per_s: float = 1.0 / 10_800
    jump_sd_bps: float = 12.0
    local_dev_half_life_s: float = 8.0
    local_dev_sd_bps: float = 1.1  # innovation sd per second of the local deviation
    shock_rate_per_s: float = 1.0 / 2_400
    shock_bps: tuple = (6.0, 20.0)
    imbalance_half_life_s: float = 30.0
    imbalance_sd: float = 0.8
    imbalance_drift_bps: float = 0.25  # drift of the local deviation per unit imbalance per second
    imbalance_depth_tilt: float = 0.5
    spread_vol_elasticity: float = 0.5  # spreads widen with volatility
    depth_vol_elasticity: float = 0.7  # depth thins with volatility
    base_seed: int = 20_250_601


@dataclass(frozen=True)
class ExecutionConfig:
    """Replay simulator (Section IV-B)."""

    taker_fee_bps: tuple = (2.5, 3.0, 4.5)
    median_latency_s: tuple = (0.120, 0.250, 0.500)
    latency_sigma: float = 0.6
    ioc_tolerance_bps: float = 2.0
    trigger_bps: float = 1.0
    cooldown_s: float = 5.0
    unmatched_close_delay_s: float = 1.0
    depletion_half_life_s: float = 10.0
    initial_usdt: float = 120_000.0
    initial_btc: float = 2.0
    usable_share: float = 0.90


@dataclass(frozen=True)
class PlanningConfig:
    window_s: int = 300  # main setting, 5 minutes
    window_variants_s: tuple = (60, 300, 900)
    history_s: int = 3_600
    replay_sizes: tuple = (0, 1)  # indices into SIZES: 0.05 and 0.15 BTC -> n = 12


@dataclass(frozen=True)
class SolverConfig:
    shots: int = 1_024
    seeds: int = 3
    depths: tuple = (1, 2, 3)
    grid: int = 12
    cobyla_maxiter: int = 200
    init_perturbation: float = 0.02
    warm_rhobeg: float = 0.05
    warm_tol: float = 1e-2
    sa_restarts: int = 8
    sa_sweeps: int = 200
    alpha: float = 1.0
    alpha_grid: tuple = (0.25, 0.5, 1.0, 2.0, 4.0)
    oh_factor: float = 2.0  # P_oh = 2A
    tau_rep_s: float = 250e-6
    tau_job_s: float = 1.0
    transpile_optimization_level: int = 1
    seed_transpiler: int = 7


@dataclass(frozen=True)
class SplitConfig:
    train_days: int = 20
    valid_days: int = 10
    test_days: int = 17

    @property
    def train(self) -> list[int]:
        return list(range(self.train_days))

    @property
    def valid(self) -> list[int]:
        return list(range(self.train_days, self.train_days + self.valid_days))

    @property
    def test(self) -> list[int]:
        s = self.train_days + self.valid_days
        return list(range(s, s + self.test_days))


@dataclass(frozen=True)
class BenchmarkConfig:
    sizes: tuple = (6, 8, 10, 12, 14, 16)
    instances_per_size: int = 30
    noisy_sizes: tuple = (6, 8, 10, 12)
    noisy_instances: int = 8
    calibration_instances: int = 40
    penalty_instances: int = 15
    penalty_n: int = 12
    instance_seed: int = 4242


@dataclass(frozen=True)
class ForecastConfig:
    max_iter: int = 300
    learning_rate: float = 0.05
    max_leaf_nodes: int = 31
    min_samples_leaf: int = 50
    random_state: int = 0


@dataclass(frozen=True)
class StatsConfig:
    alpha: float = 0.05
    n_hypotheses: int = 4
    power: float = 0.8
    bootstrap: int = 5_000
    noninferiority_share: float = 0.05  # delta = 5% of the exact solver's mean daily profit
    h2_feasible_rate: float = 0.90
    h2_max_median_gap: float = 0.05
    seed: int = 11


@dataclass(frozen=True)
class Config:
    market: MarketConfig = field(default_factory=MarketConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    planning: PlanningConfig = field(default_factory=PlanningConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    bench: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    forecast: ForecastConfig = field(default_factory=ForecastConfig)
    stats: StatsConfig = field(default_factory=StatsConfig)


def get_config() -> Config:
    if not QUICK:
        return Config()
    return Config(
        market=MarketConfig(seconds_per_day=6 * 3_600),
        solver=SolverConfig(cobyla_maxiter=60),
        split=SplitConfig(train_days=3, valid_days=2, test_days=3),
        bench=BenchmarkConfig(instances_per_size=4, noisy_instances=2, calibration_instances=6,
                              penalty_instances=3, sizes=(6, 8, 10, 12, 14), noisy_sizes=(6, 8)),
        stats=StatsConfig(bootstrap=500),
    )


CFG = get_config()


def fee_frac(cfg: Config = CFG) -> np.ndarray:
    return np.asarray(cfg.execution.taker_fee_bps) / 1e4
