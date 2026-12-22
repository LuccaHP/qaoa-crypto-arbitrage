"""Step S3: calibrate the balance-penalty weight alpha (Section IV-D, Table VI left).

For 40 validation instances per size with an active balance constraint, finds
the QUBO ground state by enumeration for each alpha in the grid, and selects
the alpha with the highest mean ratio f(x_QUBO) / f* among those whose ground
state is feasible in at least 95% of instances.

Outputs: results/penalty_calibration.json (read by every later script)
"""
import numpy as np

from arbq.config import CFG
from arbq.pipeline import draw_instances, ground_state_task, load_pickle, pmap, save_json


def main():
    model = load_pickle("forecast_model.pkl")
    states = load_pickle("validation_states.pkl")
    b = CFG.bench
    inst = draw_instances(states, b.sizes, b.calibration_instances, model, CFG.solver.alpha,
                          seed=b.instance_seed + 1, require_active=True)
    jobs = [(i, a) for n in b.sizes for i in inst[n] for a in CFG.solver.alpha_grid]
    res = pmap(ground_state_task, jobs, chunksize=8)
    table = []
    for a in CFG.solver.alpha_grid:
        rows = [r for r in res if r["alpha"] == a]
        table.append({"alpha": a, "feasible": float(np.mean([r["feasible"] for r in rows])),
                      "ratio": float(np.mean([r["ratio"] for r in rows])),
                      "by_size": {n: {"feasible": float(np.mean([r["feasible"] for r in rows if r["n"] == n])),
                                      "ratio": float(np.mean([r["ratio"] for r in rows if r["n"] == n]))}
                                  for n in b.sizes}})
    ok = [t for t in table if t["feasible"] >= 0.95] or table
    selected = max(ok, key=lambda t: t["ratio"])["alpha"]
    out = {"instances_per_size": {n: len(v) for n, v in inst.items()}, "grid": table,
           "rule": "highest mean f(x_QUBO)/f* among alphas with ground state feasible in >= 95%",
           "selected_alpha": selected}
    save_json(out, "penalty_calibration.json")
    for t in table:
        print(f"alpha={t['alpha']:<5} feasible={t['feasible']:.2f} ratio={t['ratio']:.2f}")
    print("selected alpha:", selected)


if __name__ == "__main__":
    main()
