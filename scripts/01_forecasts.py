"""Step S2: train the learned forecast and evaluate both estimates (Table IV, Fig. 2).

Builds one row per (5-minute window, route, size) with at least one executed
trigger: the 20 features known at the start of the window, the mean realized
net profit per trade in the window (label) and the trade count (weight).

Outputs: results/forecast_model.pkl, results/forecasts.json
"""
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from arbq.config import CFG
from arbq.pipeline import deciles, forecast_metrics, forecast_rows, pmap, save_json, save_pickle


def stack(rows):
    return {k: np.concatenate([r[k] for r in rows if len(r[k])]) for k in rows[0]}


def main():
    t = time.time()
    sp = CFG.split
    days = sp.train + sp.valid + sp.test
    rows = dict(zip(days, pmap(forecast_rows, days)))
    data = {name: stack([rows[d] for d in ds])
            for name, ds in (("train", sp.train), ("valid", sp.valid), ("test", sp.test))}
    fc = CFG.forecast
    model = HistGradientBoostingRegressor(max_iter=fc.max_iter, learning_rate=fc.learning_rate,
                                          max_leaf_nodes=fc.max_leaf_nodes,
                                          min_samples_leaf=fc.min_samples_leaf,
                                          random_state=fc.random_state)
    model.fit(data["train"]["X"], data["train"]["y"], sample_weight=data["train"]["w"])
    save_pickle(model, "forecast_model.pkl")

    out = {"n_train_rows": int(len(data["train"]["y"]))}
    for split in ("valid", "test"):
        d = data[split]
        pred = model.predict(d["X"])
        out[split] = {"learned": forecast_metrics(pred, d["y"], d["w"]),
                      "nonlearned": forecast_metrics(d["c_nl"], d["y"], d["w"])}
        if split == "test":
            out["deciles"] = {"learned": deciles(pred, d["y"], d["w"]),
                              "nonlearned": deciles(d["c_nl"], d["y"], d["w"])}
    save_json(out, "forecasts.json")
    print({s: out[s] for s in ("valid", "test")})
    print(f"done in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
