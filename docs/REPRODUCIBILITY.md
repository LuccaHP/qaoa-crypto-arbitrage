# Reproducing the results

## Environment

* Python 3.12 or later (the results were produced with Python 3.12 on macOS, arm64)
* Exact package versions: `requirements.txt`

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest                      # 76 unit tests, a few seconds
```

## Full pipeline

```bash
scripts/run_all.sh          # or run scripts/01_*.py ... scripts/06_*.py in order
```

| Order | Script | Reads | Writes |
|---|---|---|---|
| 1 | `01_forecasts.py` | — | `results/forecast_model.pkl`, `results/forecasts.json` |
| 2 | `02_power.py` | forecast model | `results/power.json`, `results/validation_states.pkl` |
| 3 | `03_penalty.py` | model, validation states | `results/penalty_calibration.json` |
| 4 | `04_replay.py` | model, selected α | `results/replays.json`, `results/test_states.pkl` |
| 5 | `05_benchmark.py` | model, α, test states | `results/benchmark.json`, `results/noise.json`, `results/penalty_qaoa.json` |
| 6 | `06_analysis.py` | all of the above | `results/summary.json`, `results/REPORT.md`, `results/tables/*.tex`, `figures/*.pdf` |

### Where each table and figure of the paper comes from

| Paper element | Produced by | File |
|---|---|---|
| Fig. 1 (timeline) | drawn in TikZ in the manuscript; the logic is `replay.replay_day` | — |
| Table II (sample sizes) | `config.py` (`SplitConfig`, `BenchmarkConfig`) | — |
| Table III (parameters) | `config.py` | — |
| Table IV (forecast error) | `01_forecasts.py` → `06_analysis.py` | `results/tables/table4_forecast.tex` |
| Fig. 2 (forecast deciles) | `06_analysis.py` | `figures/fig2_forecast.pdf` |
| Table V (benchmark) | `05_benchmark.py` → `06_analysis.py` | `results/tables/table5_benchmark.tex` |
| Table VI (penalty) | `03_penalty.py`, `05_benchmark.py` → `06_analysis.py` | `results/tables/table6_penalty.tex` |
| Table VII (replay) | `04_replay.py` → `06_analysis.py` | `results/tables/table7_replay.tex` |
| Fig. 3 (hardware time) | `06_analysis.py` | `figures/fig3_hardware_time.pdf` |
| Table VIII (hypotheses) | `06_analysis.py` | `results/tables/table8_hypotheses.tex` |
| Every number in Section V | `06_analysis.py` | `results/summary.json` |

## Runtime

On an 18-core Apple M-series machine with `ARBQ_WORKERS=16`, the whole pipeline
takes about 30 minutes. The QAOA replays (cold and warm start, 288 windows per
day) and the noisy FakeTorino simulations take most of that time. On a two-core
machine expect a few hours. `ARBQ_WORKERS` sets the number of worker processes
(the default is all cores); `ARBQ_WORKERS=1` runs everything serially.

## Smoke run

`ARBQ_QUICK=1 scripts/run_all.sh` shrinks the split to 3/2/3 six-hour days, caps COBYLA at 60 evaluations per depth and shrinks the
benchmark to a few instances per size. It writes to `results_quick/` and
`figures_quick/` and finishes in a few minutes. CI runs it on every push. Its
numbers are not the paper's: the samples are far too small for the hypothesis
tests.

## Determinism

* Each market day is a pure function of its index and `MarketConfig.base_seed`.
* Latency, Brownian-bridge and close draws are fixed per day and shared by every
  condition and solver, so all comparisons are paired by market scenario.
* Solver seeds come from the day and window indices (replays) or from the seed
  index (benchmark). The transpiler (`seed_transpiler = 7`) and the Aer simulator
  (`seed_simulator = 0`) are seeded.
* Rerunning with the same package versions on the same platform gives identical
  outputs. Different BLAS builds or CPU architectures can change COBYLA
  trajectories in the last digits. That can move individual QAOA results but not
  the conclusions.

## Changing the setting

Every constant is in `src/arbq/config.py`. For example, to rerun with 23 test
days, set `SplitConfig.test_days = 23` and rerun from `04_replay.py`.
