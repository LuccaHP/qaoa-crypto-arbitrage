# Methodology and implementation notes

This document links every element of the paper to the code that implements it.
It also records the implementation choices that the paper does not state. Section,
equation and table numbers refer to the manuscript.

## 1. Research design (Section IV-A)

| Step | What it does | Script | Main modules |
|---|---|---|---|
| S1 | Generate 47 synthetic days (20 train / 10 validation / 17 test) and build the replay simulator | — (generated on demand) | `market.py`, `execution.py` |
| S2 | Train the learned forecast; define the non-learned estimate | `01_forecasts.py` | `planning.py` |
| — | Power analysis that fixes the number of test days | `02_power.py` | `stats.py` |
| S3 | Build one QUBO instance per window; calibrate the penalty weight α | `03_penalty.py` | `planning.py` |
| S4 | Solver benchmark, ideal and noisy | `05_benchmark.py` | `solvers.py`, `qaoa_qiskit.py` |
| S5 | Replay the test days for every forecast × solver condition | `04_replay.py` | `replay.py` |
| S6 | Hardware-time sensitivity, window length, statistics | `06_analysis.py` | `stats.py`, `qaoa_qiskit.py` |

`04_replay.py` runs before `05_benchmark.py` because the benchmark instances use
the balances observed in the exact-solver replay of the test days (Section IV-G).

### Hypotheses and tests

| | Statement (alternative) | Test in `06_analysis.py` |
|---|---|---|
| H1 | Learned forecasts give a higher net profit per test day than the non-learned estimate (exact solver) | one-sided paired Wilcoxon over test days |
| H2 | QAOA (p = 3, ideal): (a) feasible in ≥ 90% of runs and median gap ≤ 5% at every n; (b) a lower gap than the random sampler, paired by instance, at every n where 1024 samples cannot cover 2^n states | (a) descriptive criterion; (b) one-sided paired Wilcoxon per size, p = max |
| H3 | FakeTorino noise lowers the share of feasible samples and the mean sampled objective, and the loss in feasible share grows with n | two one-sided Wilcoxon tests + one-sided Spearman, p = max |
| H4 | Without latency, QAOA's daily profit is non-inferior to exact, δ = 5% of the exact mean | one-sided Wilcoxon on `d_i + δ` |

A hypothesis with several parts gets the largest p-value of its parts. Holm–Bonferroni is
applied across H1–H4. Effect sizes are the Hodges–Lehmann median difference and the
matched-pairs rank-biserial correlation, each with a percentile bootstrap interval
over the paired units (`stats.py`).

## 2. Synthetic market (`market.py`)

Each day is generated from `base_seed + 1000 * day_index`. Nothing is downloaded or stored.

* **Efficient price.** The log price is a random walk with per-second volatility
  `vol_t = 1.2e-4 · exp(h_t − σ_h²/2)`. Here `h_t` is an AR(1) process with a one-hour
  half-life and stationary sd 0.35. Common jumps occur at rate 1/10 800 s⁻¹ with
  sd 12 bps.
* **Venues.** Each venue quotes the efficient price with a lag of 0 / 1 / 2 s,
  plus a local deviation. The deviation is an AR(1) process with an 8 s half-life,
  innovation sd 1.1 bps·√(vol ratio), liquidity shocks of ±6–20 bps at rate
  1/2400 s⁻¹, and a drift of 0.25 bps per unit of imbalance per second.
* **Imbalance.** `tanh` of an AR(1) process (30 s half-life). It tilts the depth:
  bid × (1 + 0.5 I) and ask × (1 − 0.5 I).
* **Book shape.** Ten levels per side. Level k sits `half_spread + k · step` bps
  from the mid and holds `top · (1 + 0.25 k)` BTC. Half spread and step scale with
  `(vol ratio)^0.5`; depth scales with `(vol ratio)^-0.7` times lognormal noise (sd 0.25).
* **Pre-history.** 3600 extra seconds are generated before each day, so the first
  window already has one hour of statistics. Trading uses only the 86 400 s of the day.

Table III fixes the venue parameters (lags, spreads, level steps, depths, volatility,
shock size and rate, fees, latencies). They are reproduced in `config.py`. The
remaining generator constants (innovation sd, imbalance drift and tilt, elasticities,
jump parameters, depth noise) are not given in the paper. Their values are in
`MarketConfig`.

## 3. Execution simulator (`execution.py`)

* **Net edge, Eq. (1).** Both books are walked for size q, and both taker fees are
  subtracted. `observed_edges` computes it for every second of a day, without
  depletion. `decision_edge` computes it at decision time, including the depletion
  our own trades have caused.
* **Latency.** One lognormal draw per venue and second (median from Table III,
  σ = 0.6), fixed per day. Every condition and solver therefore sees the same
  latencies.
* **Book at arrival.** The mid is interpolated with a Brownian bridge between the
  two neighbouring snapshots, using a fixed per-day normal draw. Depth comes from
  the nearest snapshot.
* **IOC legs.** The limit is the worst level needed at decision time ± 2 bps. A leg
  fills only on levels within the limit, so it can fill partially.
* **Unmatched legs.** The excess is closed at market 1 s after the later leg
  arrives, on the venue where it sits, paying the taker fee.
* **Depletion.** Consumed quantity per venue and side decays with a 10 s half-life
  and is removed from the top of the book.
* **Balances.** 120 000 USDT and 2 BTC per venue, with no transfers. An order is
  skipped if the buy venue lacks cash or the sell venue lacks BTC.
* **Profit.** Every unmatched leg is closed, so total BTC never changes and profit
  equals the change in total cash. `tests/test_execution.py` checks this for every
  trade.

## 4. Forecasts (`planning.py`, `01_forecasts.py`)

* **Triggers.** A trigger is a second in which the observed edge reaches 1 bps,
  with a 5 s cooldown per route and size.
* **Non-learned estimate.** The mean observed edge of the triggers of the
  previous hour.
* **Learned forecast.** `HistGradientBoostingRegressor` with 300 iterations,
  learning rate 0.05, 31 leaves and at least 50 samples per leaf. It uses 20
  inputs (`FEATURE_NAMES`): edge mean, sd, share above 5 bps and trigger count of
  the previous hour; size; realized volatility over 60 s and 1 h; half spreads,
  top depths and imbalances on the buy and sell venues; the 10 s move of the
  leading venue A; and a one-hot route indicator.
* **Label.** Every trigger of each route and size is executed in isolation, with
  unlimited balances and the replay's own policy and depletion. The label is the
  mean realized bps per trade in the window, and the sample weight is the number
  of trades.
* **Trade count.** Both estimates use the same forecast `N̂`: the trigger count of
  the previous hour scaled to the window. The two conditions therefore differ only
  in the cost of execution.

## 5. QUBO (`planning.py`, class `Instance`)

* **Objective, Eq. (8).** `π_{rℓ} = N̂_{rℓ} · q_ℓ · P · c_{rℓ} / 10⁴`.
* **Liquidity interaction.** `κ_ab` applies to variables of different routes that
  buy on the same venue or sell on the same venue. It equals (joint triggers in
  the previous hour, scaled to the window) × `γ_e q_a q_b P / 10⁴`, with
  `γ_e = level step / mean top depth` from Table III. When two routes share both
  venues the two γ are added. A joint trigger is a second in which both
  (route, size) pairs triggered.
* **Constraints, Eqs. (9)–(10).**
  * At most one size per route.
  * Expected cash usage `N̂ q P` on each buy venue ≤ 90% of its USDT.
  * Expected BTC usage `N̂ q` on each sell venue ≤ 90% of its BTC.
* **Energy, Eq. (11).** `E = −f + P_oh Σ one-hot pairs + Σ_{c∈𝒜} α A (u_c·x / C_c)²`,
  with `A = max|π|` and `P_oh = 2A`.
  * `𝒜` holds the constraints that would be violated if each route took its most
    profitable size, provided that size has π > 0.
  * `tests/test_qubo.py` checks that dropping a duplicated size always lowers the
    energy, so the one-hot penalty is exact.
* **Instance sizes.** `select_variables` builds them; "most active" means the
  highest trigger count in the previous hour, summed over sizes.

## 6. Solvers (`solvers.py`, `qaoa_qiskit.py`)

* **Exact.** Enumerates all 2^n allocations. The empty allocation (f = 0) is always
  feasible.
* **Greedy.** Starts from empty. At each step it adds a route, or switches a
  route's size, choosing the feasible move with the largest increase in f, and
  stops when no move improves f.
* **Simulated annealing.** 8 restarts × 200 sweeps on the QUBO energy, with a
  geometric temperature schedule from A down to 10⁻³A. The candidates are the
  final and best state of each restart. SA minimises the penalized energy, so it
  inherits the penalty's distortion: the QUBO ground state is not always the
  constrained optimum (Table VI).
* **Random sampler.** S uniform bitstrings.
* **Answer extraction (all samplers).** The best feasible bitstring, ranked by f.
  If no sample is feasible, the answer is infeasible (gap = 1) and the system falls
  back to the empty allocation.
* **QAOA.**
  * Energies are standardized to zero mean and unit variance. The mixer is the
    standard X mixer, and the state is simulated on a NumPy statevector in
    little-endian order, as in Qiskit.
  * p = 1 starts from the best point of a 12 × 12 grid, with
    γ ∈ (0, π) and β ∈ (0, π/2) at cell centres. Each seed adds a perturbation of
    sd 0.02 to that point.
  * p = 2 and 3 start from INTERP.
  * COBYLA runs at every depth with at most 200 evaluations; the cold start uses
    `rhobeg` 0.2.
  * `N_eval` counts the 144 grid points plus every COBYLA evaluation, so it is at
    most 744.
  * Warm start: p = 3 only, from the previous window's angles, `rhobeg` 0.05,
    `tol` 10⁻². It is not used in the first window of a day.
  * The p = 1 and p = 2 results of the benchmark sample the intermediate optima of
    the same INTERP run.
* **Distribution measures.**
  * The feasible share is the fraction of feasible samples.
  * The mean sampled objective counts an infeasible sample as f = 0 (the fallback)
    and is divided by f*.
* **Noisy runs.** The circuit is built from the standardized Ising coefficients
  (RZ, RZZ, RX). It is transpiled with the level-1 preset pass manager for
  `FakeTorino` (seed 7) and sampled with `AerSimulator.from_backend(FakeTorino())`
  using the ideal-optimized angles, seed 0.
* **Hardware time, Eq. (12).** `T = N_eval [S (τ_circ + τ_rep) + τ_job]`.
  `τ_circ` is the scheduled duration of the transpiled p = 3 circuit
  (`estimate_duration` on the FakeTorino target), cached per coupling structure.

## 7. Replay (`replay.py`)

In each window k, starting at t₀:

1. Compute the statistics and forecasts of the previous hour.
2. Build the n = 12 instance (six routes at 0.05 and 0.15 BTC) from the current
   balances, then solve it.
3. The new allocation becomes active at `t₀ + ⌈T⌉`. If `T > Δt`, it is discarded
   and the allocation in force stays (Fig. 1). An infeasible answer means the empty
   allocation.
4. Between updates, the policy fires on each allocated route when the edge at the
   allocated size, including depletion, reaches 1 bps, subject to a 5 s cooldown
   per route and to the balances.

Only the QAOA cold- and warm-start conditions have nonzero latency. Every other
solver activates at once.

## 8. Implementation choices not stated in the paper

The paper leaves these points open. Changing them changes the numbers.

* The generator constants listed at the end of Section 2.
* The p = 1 grid ranges, the cold-start COBYLA `rhobeg` (0.2) and the perturbation
  size (0.02).
* The SA temperature range: geometric from A to 10⁻³A.
* The definition of a joint trigger (same second) and of the active set `𝒜`
  (most profitable size of each route).
* The label: every trigger is executed in isolation with unlimited balances.
* The definitions of the forecast input features listed in Section 4.
* How infeasible samples enter the mean sampled objective: they count as f = 0.
* The unmatched-leg close time: 1 s after the later of the two legs arrives.
* The forecast trained on 5-minute windows is also used with 1- and 15-minute
  windows; only the trade-count forecast is rescaled.
