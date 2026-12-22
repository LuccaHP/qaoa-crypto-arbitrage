"""Step S5: replay the test days for every forecast x solver condition (Table VII).

Main setting (5-minute windows), 17 test days each:
  exact with non-learned and learned forecasts; greedy, simulated annealing,
  random sampler and QAOA without latency (learned); QAOA with the latency rule
  and a cold start in every window, and with a warm start.
Window variants: 1 and 15 minutes with the exact solver (both forecasts);
15 minutes with cold-start QAOA (first 8 test days) and warm-start QAOA.

Outputs: results/replays.json (one summary per day and condition),
         results/test_states.pkl (window balances of the exact/learned replay)
"""
import time

from arbq.config import CFG
from arbq.pipeline import chosen_alpha, load_pickle, pmap, replay_task, save_json, save_pickle


def conditions():
    test = CFG.split.test
    w = CFG.planning.window_s
    main = [("exact_N", "exact", "nonlearned", "none"), ("exact_L", "exact", "learned", "none"),
            ("greedy_L", "greedy", "learned", "none"), ("sa_L", "sa", "learned", "none"),
            ("random_L", "random", "learned", "none"), ("qaoa_nolat_L", "qaoa", "learned", "none"),
            ("qaoa_cold_L", "qaoa", "learned", "cold"), ("qaoa_warm_L", "qaoa", "learned", "warm")]
    specs = [dict(condition=c, solver=s, forecast=f, latency=l, window_s=w, day=d,
                  keep_windows=(c == "exact_L"))
             for c, s, f, l in main for d in test]
    for ws in CFG.planning.window_variants_s:
        if ws == w:
            continue
        for c, f in (("exact_L", "learned"), ("exact_N", "nonlearned")):
            specs += [dict(condition=f"{c}@{ws}", solver="exact", forecast=f, latency="none",
                           window_s=ws, day=d) for d in test]
    ws = max(CFG.planning.window_variants_s)
    specs += [dict(condition=f"qaoa_cold_L@{ws}", solver="qaoa", forecast="learned",
                   latency="cold", window_s=ws, day=d) for d in test[:8]]
    specs += [dict(condition=f"qaoa_warm_L@{ws}", solver="qaoa", forecast="learned",
                   latency="warm", window_s=ws, day=d) for d in test]
    return specs


def main():
    t = time.time()
    model = load_pickle("forecast_model.pkl")
    specs = conditions()
    # the slowest (QAOA) tasks first, so the pool stays busy
    specs.sort(key=lambda s: (s["solver"] != "qaoa", s["latency"] == "warm"))
    res = pmap(replay_task, specs, {"model": model, "alpha": chosen_alpha()})
    states = [(r["day"], w["t0"], w["cash"], w["btc"]) for r in res
              if r["condition"] == "exact_L" for w in r.pop("windows")]
    for r in res:
        r.pop("windows", None)
    save_pickle(states, "test_states.pkl")
    save_json(sorted(res, key=lambda r: (r["condition"], r["day"])), "replays.json")
    print(f"{len(res)} day replays in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
