"""Step S4: solver benchmark on ideal and noisy simulators, and the QAOA penalty
sensitivity (Tables V and VI).

Instances are drawn at random from the windows of the test days, with the
balances observed in the exact-solver replay with learned forecasts, and kept
if f* > 0.  Every solver is applied to every instance (three seeds for the
stochastic ones).  The first 8 instances of each size n <= 12 are sampled under
the FakeTorino noise model with the angles optimized on the ideal simulator.

Outputs: results/benchmark.json, results/noise.json, results/penalty_qaoa.json
"""
import time

from arbq.config import CFG
from arbq.pipeline import (benchmark_task, chosen_alpha, draw_instances, load_pickle, noisy_task,
                           penalty_task, pmap, save_json)


def main():
    t = time.time()
    model = load_pickle("forecast_model.pkl")
    states = load_pickle("test_states.pkl")
    b = CFG.bench
    alpha = chosen_alpha()
    inst = draw_instances(states, b.sizes, b.instances_per_size, model, alpha, seed=b.instance_seed)
    flat = [i for n in sorted(b.sizes, reverse=True) for i in inst[n]]  # largest first
    bench = pmap(benchmark_task, flat)
    bench.sort(key=lambda r: r["n"])
    save_json(bench, "benchmark.json")
    print(f"benchmark: {len(bench)} instances in {time.time() - t:.0f}s")

    by_key = {(r["day"], r["t0"], r["n"]): r for r in bench}
    jobs = [(i, by_key[(i.meta["day"], i.meta["t0"], i.n)]["theta_p3"][0])
            for n in b.noisy_sizes for i in inst[n][: b.noisy_instances]]
    noise = pmap(noisy_task, sorted(jobs, key=lambda j: -j[0].n))
    save_json(sorted(noise, key=lambda r: r["n"]), "noise.json")
    print(f"noise: {len(noise)} instances in {time.time() - t:.0f}s")

    n12 = inst.get(b.penalty_n, [])[: b.penalty_instances]
    pen = pmap(penalty_task, [(i, a) for i in n12 for a in CFG.solver.alpha_grid])
    save_json(pen, "penalty_qaoa.json")
    print(f"penalty sensitivity: {len(pen)} runs, total {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
