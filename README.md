# Quantum Route Selection for Cryptocurrency Cross-Exchange Arbitrage

**Evaluating QAOA for trade-size and capital allocation: code, data generator and results**

[![tests](https://github.com/pag-lucca/qaoa-crypto-arbitrage/actions/workflows/tests.yml/badge.svg)](https://github.com/pag-lucca/qaoa-crypto-arbitrage/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![Qiskit](https://img.shields.io/badge/qiskit-2.6-6929c4)

This repository accompanies the paper

> L. H. Pereira, M. do Carmo Guedes, V. M. Flor and O. de Carvalho Vasconcelos,
> *Quantum Route Selection for Cryptocurrency Cross-Exchange Arbitrage: Evaluating QAOA for
> Trade-Size and Capital Allocation*, Instituto de Tecnologia e Liderança (Inteli), São Paulo, Brazil.

It contains the synthetic order book generator, the execution and replay simulator, the
QUBO formulation, every solver (exact, greedy, simulated annealing, uniform random
sampling and QAOA on ideal and noisy simulators), the statistical analysis and the
scripts that regenerate every table and figure. No external data is needed: each
synthetic day is generated from its index and a fixed seed.

---

## Contents

- [The problem in one paragraph](#the-problem-in-one-paragraph)
- [Architecture](#architecture)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Reproducing the paper](#reproducing-the-paper)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Tests](#tests)
- [Limitations](#limitations)
- [Citation](#citation)

## The problem in one paragraph

A cross-exchange arbitrage buys BTC on one venue and sells it on another. With three
exchanges there are six directed routes, and each can be traded at one of several sizes
or skipped. Once fees, order book depth, latency and partial fills are counted, the
displayed price gap overstates the profit, and larger trades earn less per BTC. Money
cannot be moved between venues fast enough, so every route spends pre-positioned
balances (USDT on the buy venue, BTC on the sell venue), and routes compete for them.
Choosing routes and sizes under these shared limits is a small combinatorial problem,
re-solved every few minutes. We write it as a **QUBO** (6 to 16 binary variables), solve
it with **QAOA**, and measure the **net profit** the allocations earn once executed.

## Architecture

```
every Δt (5 min)                                     between updates (milliseconds)
┌──────────────────────────────────────────────┐     ┌──────────────────────────────────┐
│ previous hour of triggers ─► forecasts c_rℓ  │     │ for each allocated route:         │
│ balances ─► QUBO (Eq. 11) ─► solver          │ ──► │   observed net edge ≥ 1 bps,      │
│ QAOA latency T (Eq. 12): active at t0 + T,   │     │   5 s cooldown, enough balance    │
│ discarded if T > Δt                          │     │   ─► two IOC legs, close leftover │
└──────────────────────────────────────────────┘     └──────────────────────────────────┘
```

One QAOA run serves many orders. The paper's Fig. 1 shows the timeline, and
`src/arbq/replay.py` implements it.

## Installation

Python ≥ 3.12 (required by the pinned NumPy 2.5).

```bash
git clone https://github.com/pag-lucca/qaoa-crypto-arbitrage.git
cd qaoa-crypto-arbitrage
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # exact versions used for the results
pip install -e .
```

## Quick start

```python
import numpy as np
from arbq.planning import prepare_day, history_stats, select_variables, build_instance
from arbq.solvers import solve_exact, solve_greedy, solve_qaoa
from arbq.qaoa_qiskit import structure_cost, hardware_time

dd = prepare_day(30)                       # first test day, generated from its seed
t0 = int(dd.windows(300)[100])             # a 5-minute window
stats = history_stats(dd, t0)              # trigger statistics of the previous hour
inst = build_instance(dd, t0, cash=np.full(3, 120_000.0), btc=np.full(3, 2.0),
                      c_bps=stats[1],      # non-learned estimate: mean observed edge
                      variables=select_variables(12, stats[0]),
                      window_s=300, alpha=1.0, stats=stats)

exact = solve_exact(inst)
qaoa = solve_qaoa(inst, depth=3, seed=0)   # 12x12 grid -> INTERP -> COBYLA, 1024 shots
print(exact.f, solve_greedy(inst).f, qaoa.f, qaoa.info["feasible_share"])

tau = structure_cost(inst)["duration_s"]   # FakeTorino (IBM Heron) schedule
print("estimated hardware time:", hardware_time(qaoa.info["n_eval"], tau), "s")
```

## Reproducing the paper

```bash
scripts/run_all.sh                    # full study, ~10 min on 16 cores, a few hours on 2
ARBQ_QUICK=1 scripts/run_all.sh       # smoke run in ~3 min (results_quick/)
```

| # | Script | Paper | Output |
|---|---|---|---|
| 1 | `scripts/01_forecasts.py` | Step S2, Table IV, Fig. 2 | `results/forecasts.json`, `forecast_model.pkl` |
| 2 | `scripts/02_power.py` | Number of test days (Sec. IV-A) | `results/power.json` |
| 3 | `scripts/03_penalty.py` | Step S3, calibration of α (Table VI) | `results/penalty_calibration.json` |
| 4 | `scripts/04_replay.py` | Step S5, Table VII, window length | `results/replays.json` |
| 5 | `scripts/05_benchmark.py` | Step S4, Tables V and VI | `results/benchmark.json`, `noise.json`, `penalty_qaoa.json` |
| 6 | `scripts/06_analysis.py` | Step S6, Table VIII, Fig. 3, all of Sec. V | `results/summary.json`, `REPORT.md`, `tables/`, `figures/` |

[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) maps every table and figure to its
file and covers determinism and runtime. [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md)
links every equation to the code and lists the implementation choices the paper does
not state.

## Results

The committed `results/` directory comes from one full run of `scripts/run_all.sh`
with the versions in `requirements.txt`. `results/summary.json` holds every number, and
`results/REPORT.md` has the formatted tables.

**Hypothesis tests** (Holm–Bonferroni across H1–H4):

| | Hypothesis | Holm p | H0 |
|---|---|---|---|
| H1 | Learned forecasts earn more per test day than the non-learned estimate (exact solver, 17 days) | < 0.001 | rejected |
| H2 | QAOA p = 3 feasible ≥ 90% with median gap ≤ 5% at every n ∈ {6,…,16}, and beats uniform sampling where it cannot cover 2^n | 0.001 | rejected |
| H3 | FakeTorino noise lowers the feasible share and the mean sampled objective, and the loss grows with n | < 0.001 | rejected |
| H4 | Without latency, QAOA allocations are non-inferior in daily profit to exact ones (δ = 5%) | < 0.001 | rejected |

**Replay of 17 test days, 5-minute windows:**

| Solver | Forecast | Profit/day (USDT) | Trades/day | Unmatched | vs. exact |
|---|---|---|---|---|---|
| Exact | non-learned | 4662 ± 418 | 4199 | 10.6% | |
| Exact | learned | 4938 ± 368 | 4030 | 9.0% | |
| Greedy | learned | 4913 ± 378 | 3966 | 9.1% | −24 (non-inferior) |
| Simulated annealing | learned | 4665 ± 347 | 3548 | 8.4% | −272 |
| Random sampling | learned | 4736 ± 399 | 4039 | 9.4% | −201 |
| QAOA, no latency | learned | 4868 ± 377 | 3976 | 8.9% | −70 (non-inferior) |
| QAOA, cold start + latency | learned | 0 | 0 | — | every update late |
| QAOA, warm start + latency | learned | 4753 ± 325 | 3863 | 9.0% | −184 (non-inferior, p = 0.049) |

**Main findings:**

* **Forecasts matter more than solvers.** The learned forecast earned more on all 17
  test days (Hodges–Lehmann +230 USDT/day). The non-learned estimate is about 1.2 bps
  too optimistic per trade.
* **QAOA allocations are good but not better than greedy.** QAOA was feasible in every
  run, with a median gap ≤ 3.3% up to 16 qubits, and it beat uniform sampling at
  n = 12, 14 and 16. Greedy was optimal in 87–100% of instances.
* **Noise erodes the sampled distribution.** On average it removed 17.8 points of
  feasible share and 10.9 points of mean sampled objective, and the loss grew with n
  (ρ = 0.62). The best sample stayed optimal.
* **Time is the bottleneck.** A cold start takes about 743 evaluations, or about
  16 minutes under Eq. (12), so it never fits a 5-minute window. Reusing the previous
  window's angles (warm start) cuts this to about 58 evaluations, or about 76 s.

<p align="center">
  <img src="figures/fig2_forecast.png" width="45%" alt="Realized vs forecast profit per trade by decile">
  <img src="figures/fig3_hardware_time.png" width="45%" alt="Estimated QAOA update time vs overhead per evaluation">
</p>

## Repository layout

```
src/arbq/
  config.py        every parameter of Table III (and the quick/smoke setting)
  market.py        synthetic level-2 order book generator (3 venues, 1 s snapshots, 10 levels)
  execution.py     book walking (Eq. 1), latency, IOC partial fills, unmatched legs, depletion, balances
  planning.py      forecast features/labels, trigger statistics, QUBO instances (Eqs. 8-11)
  solvers.py       exact, greedy, simulated annealing, random sampler, NumPy-statevector QAOA
  qaoa_qiskit.py   Ising mapping, Qiskit circuits, FakeTorino transpilation + noisy Aer runs, Eq. 12
  replay.py        two-timescale replay with solve latency (Fig. 1)
  stats.py         Wilcoxon, Hodges-Lehmann, rank-biserial, bootstrap, Holm, power analysis
  pipeline.py      experiment tasks shared by the scripts, parallel map, I/O
scripts/           01_forecasts.py ... 06_analysis.py, run_all.sh
tests/             unit tests (pytest)
results/           JSON/pickle outputs of each script, summary.json, REPORT.md, LaTeX tables
figures/           figures of the paper (PDF + PNG)
docs/              METHODOLOGY.md, REPRODUCIBILITY.md
```

## Tests

```bash
pytest -v
```

The 76 tests cover:

* **QAOA correctness.** The NumPy QAOA state equals Qiskit's `Statevector` (fidelity
  1 − 10⁻⁹) for p = 1–3. The Ising mapping reproduces the QUBO energy on every
  bitstring. INTERP matches Zhou et al. Qubit ordering is little-endian.
* **QUBO.** The energy matches Eq. (11) term by term. The one-hot penalty is exact.
  Constraint violations are detected. α only changes the penalty.
* **Execution.** Eq. (1) is checked against a hand computation. IOC limits produce
  partial fills. Depletion decays with a 10 s half-life. BTC is conserved and profit
  equals the cash change after unmatched legs are closed. Larger sizes have worse
  edges.
* **Market generator.** Days are deterministic. Venue ordering follows Table III.
  Latency medians are right. Venue C lags A by two seconds.
* **Solvers.** Exact is optimal. Every answer is feasible and bounded by exact. The
  warm start uses fewer evaluations. QAOA concentrates more feasible mass than uniform
  sampling.
* **Statistics and hardware time.** Eq. (12), native-gate transpilation, the Wilcoxon,
  Holm and Hodges–Lehmann procedures, and the power analysis.

CI (`.github/workflows/tests.yml`) runs the tests on Python 3.12 and 3.13, then runs
the whole pipeline in quick mode.

## Limitations

* **Synthetic market.** The order books are synthetic, and the generator contains
  structure a model can learn: imbalance drift, fixed lags, and depth that thins with
  volatility. The size of the forecast effect is specific to the generator.
* **Estimated hardware time.** Hardware time is an estimate from Eq. (12): it assumes
  1 s of overhead per evaluation, no queueing, and exact expectations during
  optimization. No job was run on quantum hardware.
* **Noise model.** The noise results rest on one device model (FakeTorino), with
  angles optimized on the ideal simulator.
* **Small instances.** With at most 16 variables, enumeration is instant and greedy is
  near-optimal. QAOA has no practical advantage at this scale.

## Citation

See [`CITATION.cff`](CITATION.cff). Please cite the paper if you use this code.

## License

[MIT](LICENSE)
