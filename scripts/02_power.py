"""Power analysis on the validation days (Section IV-A).

Replays the validation days with the exact solver and both forecasts, takes
half of the mean daily difference (learned - non-learned) as the planned
effect and finds the number of days a one-sided Wilcoxon test needs for power
0.8 at the Holm worst-case level 0.05 / 4.  Also stores the validation window
states used by scripts/03_penalty.py.

Outputs: results/power.json, results/validation_states.pkl
"""
import numpy as np

from arbq.config import CFG
from arbq.pipeline import load_pickle, pmap, replay_task, save_json, save_pickle
from arbq.stats import required_days, wilcoxon_power


def main():
    model = load_pickle("forecast_model.pkl")
    specs = [{"condition": f"exact_{f}", "day": d, "solver": "exact", "forecast": f,
              "window_s": CFG.planning.window_s, "latency": "none", "keep_windows": f == "learned"}
             for f in ("learned", "nonlearned") for d in CFG.split.valid]
    res = pmap(replay_task, specs, {"model": model})
    prof = {f: np.array([r["profit"] for r in res if r["forecast"] == f])
            for f in ("learned", "nonlearned")}
    d = prof["learned"] - prof["nonlearned"]
    effect, sd = d.mean() / 2, d.std(ddof=1)
    level = CFG.stats.alpha / CFG.stats.n_hypotheses
    n_req = required_days(effect, sd, level, CFG.stats.power)
    out = {"validation_daily_profit": {k: v.tolist() for k, v in prof.items()},
           "mean_difference": float(d.mean()), "sd_difference": float(sd),
           "planned_effect": float(effect), "level": level, "target_power": CFG.stats.power,
           "required_days": n_req, "configured_test_days": CFG.split.test_days,
           "power_at_configured_days": wilcoxon_power(effect, sd, CFG.split.test_days, level)}
    save_json(out, "power.json")
    states = [(r["day"], w["t0"], w["cash"], w["btc"]) for r in res if r["forecast"] == "learned"
              for w in r["windows"]]
    save_pickle(states, "validation_states.pkl")
    print(out)
    if n_req > CFG.split.test_days:
        print(f"WARNING: the power analysis asks for {n_req} test days, "
              f"but the split has {CFG.split.test_days}.")


if __name__ == "__main__":
    main()
