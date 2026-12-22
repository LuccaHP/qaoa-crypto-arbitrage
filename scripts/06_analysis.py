"""Step S6 and Section V: statistics, tables, figures and results/summary.json.

Reads the outputs of scripts 01-05 and writes
  results/summary.json        every number reported in the Results section
  results/tables/*.tex        LaTeX tables (IV-VIII of the paper)
  results/REPORT.md           human-readable report, including the comparison
                              with the values printed in the manuscript
  figures/fig2_forecast.pdf   realized vs forecast profit by decile
  figures/fig3_hardware_time.pdf  estimated QAOA update time vs overhead per evaluation
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from arbq.config import CFG, FIGURES, RESULTS  # noqa: E402
from arbq.pipeline import load_json, save_json  # noqa: E402
from arbq.qaoa_qiskit import hardware_time  # noqa: E402
from arbq.stats import (bootstrap_ci, effect_sizes, holm, spearman_greater,  # noqa: E402
                        wilcoxon_greater)

BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"

# Values printed in the manuscript (for the reproduction report only).
PAPER = {
    "forecast_test_learned": {"mae": 1.37, "bias": -0.02, "r2": 0.25},
    "forecast_test_nonlearned": {"mae": 2.59, "bias": 2.18, "r2": -1.16},
    "replay_profit": {"exact_N": 1674, "exact_L": 2696, "greedy_L": 2706, "sa_L": 2574,
                      "random_L": 2553, "qaoa_nolat_L": 2685, "qaoa_cold_L": 0,
                      "qaoa_warm_L": 2610},
    "qaoa_median_gap_pct": {"12": 0.0, "14": 0.37, "16": 1.97},
    "random_median_gap_pct": {"12": 3.13, "14": 7.03, "16": 20.88},
    "two_qubit_gates": {"6": 24, "16": 674},
    "noise_feasible_loss_pts": 18.6, "noise_objective_loss_pts": 10.0, "noise_spearman": 0.62,
    "cold_n_eval_median": 593, "warm_n_eval_median": 40, "warm_median_time_s": 51,
    "selected_alpha": 1.0, "required_test_days": 17,
    "dt_exact_L_profit": {"60": 2918, "300": 2696, "900": 1802},
}


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def per_instance_mean(rows, key):
    return np.array([np.mean(r[key]) for r in rows])


# --------------------------------------------------------------------- sections
def forecasts():
    fc = load_json("forecasts.json")
    return fc


def benchmark():
    bench = load_json("benchmark.json")
    S = CFG.solver.shots
    out = {"active_share": float(np.mean([r["active"] for r in bench])), "by_n": {}}
    h2a_ok, h2b_p = True, []
    for n in sorted({r["n"] for r in bench}):
        rows = [r for r in bench if r["n"] == n]
        q3 = [r["qaoa"]["3"] for r in rows]
        g_q = np.array([np.mean(q["gap"]) for q in q3])
        g_r = per_instance_mean(rows, "random")
        g_sa = per_instance_mean(rows, "sa")
        g_gr = np.array([r["greedy"] for r in rows])
        feas = float(np.mean([f for q in q3 for f in q["feasible"]]))
        d = {"instances": len(rows), "coverage_pct": 100 * min(1.0, S / 2**n),
             "qaoa_feasible": feas,
             "median_gap": {"qaoa": float(np.median(g_q)), "random": float(np.median(g_r)),
                            "sa": float(np.median(g_sa)), "greedy": float(np.median(g_gr))},
             "qaoa_median_gap_ci": bootstrap_ci(g_q, np.median, CFG.stats.bootstrap),
             "median_gap_by_depth": {p: float(np.median([np.mean(r["qaoa"][p]["gap"]) for r in rows]))
                                     for p in rows[0]["qaoa"]},
             "greedy_optimal_share": float(np.mean(g_gr < 1e-9)), "greedy_mean_gap": float(g_gr.mean()),
             "qaoa_wins": int(np.sum(g_q < g_r - 1e-12)), "ties": int(np.sum(np.abs(g_q - g_r) <= 1e-12)),
             "mf_median_gap": float(np.median([np.mean(q["mf_gap"]) for q in q3])),
             "mf_infeasible": float(1 - np.mean([f for q in q3 for f in q["mf_feasible"]])),
             "feasible_share": float(np.mean([np.mean(q["feasible_share"]) for q in q3])),
             "mean_f": float(np.mean([np.mean(q["mean_f"]) for q in q3])),
             "two_qubit_gates": float(np.median([r["circuit"]["two_qubit_gates"] for r in rows])),
             "circuit_depth": float(np.median([r["circuit"]["depth"] for r in rows])),
             "duration_s": float(np.median([r["circuit"]["duration_s"] for r in rows])),
             "n_eval_median": float(np.median([e for r in rows for e in r["n_eval"]]))}
        if S < 2**n:  # sampler cannot cover the state space: part (b)
            d["p_qaoa_lt_random"] = wilcoxon_greater(g_r - g_q)
            h2b_p.append(d["p_qaoa_lt_random"])
        else:
            d["p_qaoa_lt_random"] = None
        h2a_ok &= feas >= CFG.stats.h2_feasible_rate and d["median_gap"]["qaoa"] <= CFG.stats.h2_max_median_gap
        out["by_n"][n] = d
    out["h2"] = {"part_a_met": bool(h2a_ok), "part_b_pvalues": h2b_p,
                 "p": float(max(h2b_p)) if (h2a_ok and h2b_p) else 1.0}
    return out


def noise():
    rows = load_json("noise.json")
    n = np.array([r["n"] for r in rows])
    lf = np.array([r["ideal"]["feasible_share"] - r["noisy"]["feasible_share"] for r in rows])
    lo = np.array([r["ideal"]["mean_f"] - r["noisy"]["mean_f"] for r in rows])
    lg = np.array([r["noisy"]["gap"] - r["ideal"]["gap"] for r in rows])
    p_f, p_o = wilcoxon_greater(lf), wilcoxon_greater(lo)
    rho, p_rho = spearman_greater(n, lf)
    by_n = {int(k): {"ideal_feasible": float(np.mean([r["ideal"]["feasible_share"] for r in rows if r["n"] == k])),
                     "noisy_feasible": float(np.mean([r["noisy"]["feasible_share"] for r in rows if r["n"] == k])),
                     "ideal_mean_f": float(np.mean([r["ideal"]["mean_f"] for r in rows if r["n"] == k])),
                     "noisy_mean_f": float(np.mean([r["noisy"]["mean_f"] for r in rows if r["n"] == k])),
                     "noisy_median_gap": float(np.median([r["noisy"]["gap"] for r in rows if r["n"] == k])),
                     "noisy_all_feasible_best": bool(all(r["noisy"]["gap"] < 1 for r in rows if r["n"] == k))}
            for k in sorted(set(n.tolist()))}
    return {"pairs": len(rows), "mean_feasible_loss": float(lf.mean()), "p_feasible": p_f,
            "mean_objective_loss": float(lo.mean()), "p_objective": p_o,
            "spearman_rho": rho, "p_spearman": p_rho, "p_gap": wilcoxon_greater(lg),
            "by_n": by_n, "h3": {"p": float(max(p_f, p_o, p_rho))}}


def penalty():
    cal = load_json("penalty_calibration.json")
    q = load_json("penalty_qaoa.json")
    qa = {a: {"median_gap": float(np.median([r["gap"] for r in q if r["alpha"] == a])),
              "feasible": float(np.mean([r["feasible"] for r in q if r["alpha"] == a])),
              "feasible_share": float(np.mean([r["feasible_share"] for r in q if r["alpha"] == a])),
              "mean_f": float(np.mean([r["mean_f"] for r in q if r["alpha"] == a]))}
          for a in CFG.solver.alpha_grid}
    return {"calibration": cal, "qaoa": qa}


def replays():
    rep = load_json("replays.json")
    cond = {}
    for r in rep:
        cond.setdefault(r["condition"], []).append(r)
    for v in cond.values():
        v.sort(key=lambda r: r["day"])

    def prof(c, days=None):
        rows = cond.get(c, [])
        return np.array([r["profit"] for r in rows if days is None or r["day"] in days])

    ref = prof("exact_L")
    delta = CFG.stats.noninferiority_share * ref.mean()
    table = {}
    for c in ("exact_N", "exact_L", "greedy_L", "sa_L", "random_L", "qaoa_nolat_L", "qaoa_cold_L",
              "qaoa_warm_L"):
        if c not in cond:
            continue
        p = prof(c)
        rows = cond[c]
        e = {"profit_mean": float(p.mean()), "profit_sd": float(p.std(ddof=1)) if p.size > 1 else 0.0,
             "trades": float(np.mean([r["trades"] for r in rows])),
             "unmatched_share": float(np.mean([r["unmatched_share"] for r in rows]))}
        if c not in ("exact_N", "exact_L"):
            d = p - ref
            e["diff"] = float(d.mean())
            e["p_noninferior"] = wilcoxon_greater(d + delta)
            e.update(effect_sizes(d, CFG.stats.bootstrap))
        table[c] = e
    d1 = ref - prof("exact_N")
    h1 = {"p": wilcoxon_greater(d1), "days_learned_better": int(np.sum(d1 > 0)), "days": int(d1.size),
          **effect_sizes(d1, CFG.stats.bootstrap)}
    h4 = {"p": table["qaoa_nolat_L"]["p_noninferior"], "delta": float(delta)}

    lat = {}
    for c in ("qaoa_cold_L", "qaoa_warm_L"):
        ne = np.array([e for r in cond.get(c, []) for e in r["n_eval"]])
        if ne.size:
            lat[c] = {"n_eval_min": int(ne.min()), "n_eval_median": float(np.median(ne)),
                      "n_eval_p90": float(np.percentile(ne, 90)), "n_eval_max": int(ne.max()),
                      "median_time_s": float(np.median([r["median_latency_s"] for r in cond[c]])),
                      "late_share": float(np.mean([r["late_share"] for r in cond[c]]))}
    dt = {}
    for ws in CFG.planning.window_variants_s:
        sfx = "" if ws == CFG.planning.window_s else f"@{ws}"
        if f"exact_L{sfx}" in cond:
            dt[ws] = {"exact_L": float(prof(f"exact_L{sfx}").mean()),
                      "exact_N": float(prof(f"exact_N{sfx}").mean()),
                      "orders_per_update": float(np.mean([r["orders_per_update"]
                                                          for r in cond[f"exact_L{sfx}"]]))}
    ws = max(CFG.planning.window_variants_s)
    cold = cond.get(f"qaoa_cold_L@{ws}", [])
    if cold:
        days = [r["day"] for r in cold]
        dt["cold_at_max"] = {"window_s": ws, "days": len(days),
                             "activated_share": float(np.mean([r["activated_share"] for r in cold])),
                             "median_activation_s": float(np.nanmedian([r["median_activation_s"] for r in cold])),
                             "profit": float(prof(f"qaoa_cold_L@{ws}").mean()),
                             "exact_same_days": float(prof(f"exact_L@{ws}", set(days)).mean())}
    warm = cond.get(f"qaoa_warm_L@{ws}", [])
    if warm:
        dt["warm_at_max"] = {"window_s": ws, "days": len(warm), "profit": float(prof(f"qaoa_warm_L@{ws}").mean()),
                             "exact": float(prof(f"exact_L@{ws}").mean())}
    return {"table": table, "h1": h1, "h4": h4, "latency": lat, "window": dt}


# --------------------------------------------------------------------- figures
def style():
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                         "grid.linewidth": 0.6, "legend.frameon": False, "pdf.fonttype": 42})


def fig_forecast(fc):
    style()
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    for key, col, mk, lab in (("learned", BLUE, "o", "Learned"), ("nonlearned", ORANGE, "s", "Non-learned")):
        d = fc["deciles"][key]
        ax.plot(d["forecast"], d["realized"], color=col, marker=mk, ms=4, lw=2, label=lab)
    lim = [min(min(fc["deciles"][k]["forecast"] + fc["deciles"][k]["realized"]) for k in fc["deciles"]),
           max(max(fc["deciles"][k]["forecast"] + fc["deciles"][k]["realized"]) for k in fc["deciles"])]
    ax.plot(lim, lim, color=INK2, lw=0.8, ls="--", label="Realized = forecast")
    ax.set_xlabel("Mean forecast net profit per trade (bps)")
    ax.set_ylabel("Mean realized (bps)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "fig2_forecast.pdf")
    fig.savefig(FIGURES / "fig2_forecast.png", dpi=200)
    plt.close(fig)


def fig_hardware(lat, tau_circ):
    style()
    tj = np.linspace(0, 3, 301)
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    window = CFG.planning.window_s
    out = {}
    for key, col, lab in (("qaoa_cold_L", BLUE, "Cold start"), ("qaoa_warm_L", ORANGE, "Warm start")):
        if key not in lat:
            continue
        ne = lat[key]["n_eval_median"]
        T = np.array([hardware_time(ne, tau_circ, tau_job=x) for x in tj])
        ax.plot(tj, T / 60, color=col, lw=2, label=f"{lab} ({ne:.0f} evaluations)")
        shots_s = CFG.solver.shots * (tau_circ + CFG.solver.tau_rep_s)
        out[key] = {"n_eval": ne, "time_at_zero_overhead_s": float(hardware_time(ne, tau_circ, tau_job=0.0)),
                    "max_overhead_for_window_s": float(window / ne - shots_s)}
    ax.axhline(window / 60, color=INK2, lw=0.8, ls="--")
    ax.text(3, window / 60, f" {window // 60}-min window", va="bottom", ha="right", color=INK2, fontsize=7)
    ax.set_xlabel(r"Overhead per evaluation $\tau_{\mathrm{job}}$ (s)")
    ax.set_ylabel("Estimated update time (min)")
    ax.set_yscale("log")
    ax.legend(loc="lower right")
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "fig3_hardware_time.pdf")
    fig.savefig(FIGURES / "fig3_hardware_time.png", dpi=200)
    plt.close(fig)
    return out


# --------------------------------------------------------------------- tables
def write_tables(s):
    tdir = RESULTS / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    fc = s["forecast"]
    lines = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
             r"Days & Estimate & MAE & Bias & $R^2$ & Windows \\", r"\midrule"]
    for split, name in (("valid", "Validation"), ("test", "Test")):
        for k, lab in (("learned", "Learned"), ("nonlearned", "Non-learned")):
            m = fc[split][k]
            lines.append(f"{name if k == 'learned' else ''} & {lab} & {m['mae']:.2f} & {m['bias']:.2f} & "
                         f"{m['r2']:.2f} & {m['windows']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (tdir / "table4_forecast.tex").write_text("\n".join(lines))

    b, nz = s["benchmark"]["by_n"], s["noise"]["by_n"]
    lines = [r"\begin{tabular}{@{}rrrrrrrrrcc@{}}", r"\toprule",
             r"$n$ & $S/2^n$ (\%) & QAOA feas. (\%) & QAOA & Random & SA & Greedy & $p$ & 2Q gates & Feas. ideal/noisy & $\bar f/f^*$ ideal/noisy \\",
             r"\midrule"]
    for n, d in b.items():
        mg = d["median_gap"]
        p = fmt_p(d["p_qaoa_lt_random"]) if d["p_qaoa_lt_random"] is not None else "--"
        z = nz.get(int(n))
        fz = f"{100 * z['ideal_feasible']:.0f} / {100 * z['noisy_feasible']:.0f}" if z else "--"
        oz = f"{100 * z['ideal_mean_f']:.0f} / {100 * z['noisy_mean_f']:.0f}" if z else "--"
        lines.append(f"{n} & {d['coverage_pct']:.1f} & {100 * d['qaoa_feasible']:.0f} & {100 * mg['qaoa']:.2f} & "
                     f"{100 * mg['random']:.2f} & {100 * mg['sa']:.2f} & {100 * mg['greedy']:.2f} & {p} & "
                     f"{d['two_qubit_gates']:.0f} & {fz} & {oz} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (tdir / "table5_benchmark.tex").write_text("\n".join(lines))

    pen = s["penalty"]
    lines = [r"\begin{tabular}{@{}rrrrr@{}}", r"\toprule",
             r"$\alpha$ & Feas. (\%) & $f/f^*$ (\%) & Feas. (\%) & $\bar{f}/f^*$ (\%) \\", r"\midrule"]
    for g in pen["calibration"]["grid"]:
        q = pen["qaoa"].get(g["alpha"]) or pen["qaoa"].get(str(g["alpha"]))
        lines.append(f"{g['alpha']} & {100 * g['feasible']:.0f} & {100 * g['ratio']:.0f} & "
                     f"{100 * q['feasible_share']:.0f} & {100 * q['mean_f']:.0f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (tdir / "table6_penalty.tex").write_text("\n".join(lines))

    names = {"exact_N": ("Exact", "N"), "exact_L": ("Exact", "L"), "greedy_L": ("Greedy", "L"),
             "sa_L": ("SA", "L"), "random_L": ("Random", "L"), "qaoa_nolat_L": ("QAOA, no lat.", "L"),
             "qaoa_cold_L": ("QAOA, cold", "L"), "qaoa_warm_L": ("QAOA, warm", "L")}
    lines = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
             r"Solver & F. & Profit/day (USDT) & Trades & Unm.\ (\%) & Diff. & $p$ \\", r"\midrule"]
    for c, e in s["replay"]["table"].items():
        a, f = names[c]
        diff = f"{e['diff']:+.0f}" if "diff" in e else "--"
        p = fmt_p(e["p_noninferior"]) if "p_noninferior" in e else "--"
        lines.append(f"{a} & {f} & {e['profit_mean']:.0f} $\\pm${e['profit_sd']:.0f} & {e['trades']:.0f} & "
                     f"{100 * e['unmatched_share']:.0f} & {diff} & {p} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (tdir / "table7_replay.tex").write_text("\n".join(lines))

    h = s["hypotheses"]
    lines = [r"\begin{tabular}{@{}lrrl@{}}", r"\toprule", r" & $p$ & Holm $p$ & $H_0$ \\", r"\midrule"]
    for k in ("H1", "H2", "H3", "H4"):
        lines.append(f"{k} & {fmt_p(h[k]['p'])} & {fmt_p(h[k]['holm_p'])} & "
                     f"{'rejected' if h[k]['rejected'] else 'not rejected'} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (tdir / "table8_hypotheses.tex").write_text("\n".join(lines))


def report(s):
    r, b, n, h = s["replay"], s["benchmark"], s["noise"], s["hypotheses"]
    L = ["# Results report", "",
         "Generated by `scripts/06_analysis.py` from the outputs of scripts 01-05. "
         "Every number below is also in `summary.json`.", "",
         "## Hypothesis tests (Holm-Bonferroni across H1-H4)", "",
         "| Hypothesis | p | Holm p | H0 |", "|---|---|---|---|"]
    for k in ("H1", "H2", "H3", "H4"):
        L.append(f"| {k} | {fmt_p(h[k]['p'])} | {fmt_p(h[k]['holm_p'])} | "
                 f"{'rejected' if h[k]['rejected'] else 'not rejected'} |")
    L += ["", "## Replay of the test days (5-minute windows)", "",
          "| Condition | Profit/day (USDT) | Trades | Unmatched | Diff. vs exact | Non-inferiority p |",
          "|---|---|---|---|---|---|"]
    for c, e in r["table"].items():
        L.append(f"| {c} | {e['profit_mean']:.0f} ± {e['profit_sd']:.0f} | {e['trades']:.0f} | "
                 f"{100 * e['unmatched_share']:.1f}% | {e.get('diff', float('nan')):+.0f} | "
                 f"{fmt_p(e['p_noninferior']) if 'p_noninferior' in e else '--'} |")
    L += ["", "## Solver benchmark (QAOA p = 3, ideal simulator)", "",
          "| n | S/2^n | QAOA feasible | QAOA gap | Random gap | SA gap | Greedy gap | p (QAOA < random) | 2Q gates |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, d in b["by_n"].items():
        mg = d["median_gap"]
        p = fmt_p(d["p_qaoa_lt_random"]) if d["p_qaoa_lt_random"] is not None else "--"
        L.append(f"| {k} | {d['coverage_pct']:.1f}% | {100 * d['qaoa_feasible']:.0f}% | {100 * mg['qaoa']:.2f}% | "
                 f"{100 * mg['random']:.2f}% | {100 * mg['sa']:.2f}% | {100 * mg['greedy']:.2f}% | {p} | "
                 f"{d['two_qubit_gates']:.0f} |")
    L += ["", f"Noise (FakeTorino, {n['pairs']} pairs): mean loss in feasible share "
          f"{100 * n['mean_feasible_loss']:.1f} pts (p {fmt_p(n['p_feasible'])}), in mean sampled objective "
          f"{100 * n['mean_objective_loss']:.1f} pts (p {fmt_p(n['p_objective'])}), Spearman rho(n, loss) = "
          f"{n['spearman_rho']:.2f} (p {fmt_p(n['p_spearman'])}).", ""]
    L += ["## Reproduction vs. values printed in the manuscript", "",
          "The manuscript's numbers must be taken from this repository's `summary.json`. "
          "The table flags where the two differ.", "",
          "| Quantity | Manuscript | This run |", "|---|---|---|"]
    for c, v in PAPER["replay_profit"].items():
        got = r["table"].get(c, {}).get("profit_mean", float("nan"))
        L.append(f"| Profit/day {c} (USDT) | {v} | {got:.0f} |")
    for k in ("mae", "bias", "r2"):
        L.append(f"| Forecast test learned {k} | {PAPER['forecast_test_learned'][k]} | "
                 f"{s['forecast']['test']['learned'][k]:.2f} |")
        L.append(f"| Forecast test non-learned {k} | {PAPER['forecast_test_nonlearned'][k]} | "
                 f"{s['forecast']['test']['nonlearned'][k]:.2f} |")
    for k, v in PAPER["qaoa_median_gap_pct"].items():
        d = b["by_n"].get(int(k)) or b["by_n"].get(k)
        if d:
            L.append(f"| QAOA median gap n={k} (%) | {v} | {100 * d['median_gap']['qaoa']:.2f} |")
            L.append(f"| Random median gap n={k} (%) | {PAPER['random_median_gap_pct'][k]} | "
                     f"{100 * d['median_gap']['random']:.2f} |")
    for k, v in PAPER["two_qubit_gates"].items():
        d = b["by_n"].get(int(k)) or b["by_n"].get(k)
        if d:
            L.append(f"| Two-qubit gates n={k} | {v} | {d['two_qubit_gates']:.0f} |")
    L.append(f"| Noise: feasible-share loss (pts) | {PAPER['noise_feasible_loss_pts']} | {100 * n['mean_feasible_loss']:.1f} |")
    L.append(f"| Noise: objective loss (pts) | {PAPER['noise_objective_loss_pts']} | {100 * n['mean_objective_loss']:.1f} |")
    L.append(f"| Noise: Spearman rho | {PAPER['noise_spearman']} | {n['spearman_rho']:.2f} |")
    lat = r["latency"]
    if "qaoa_cold_L" in lat:
        L.append(f"| Cold-start evaluations (median) | {PAPER['cold_n_eval_median']} | {lat['qaoa_cold_L']['n_eval_median']:.0f} |")
    if "qaoa_warm_L" in lat:
        L.append(f"| Warm-start evaluations (median) | {PAPER['warm_n_eval_median']} | {lat['qaoa_warm_L']['n_eval_median']:.0f} |")
        L.append(f"| Warm-start median update time (s) | {PAPER['warm_median_time_s']} | {lat['qaoa_warm_L']['median_time_s']:.0f} |")
    L.append(f"| Selected alpha | {PAPER['selected_alpha']} | {s['penalty']['calibration']['selected_alpha']} |")
    L.append(f"| Required test days (power) | {PAPER['required_test_days']} | {s['power']['required_days']} |")
    for k, v in PAPER["dt_exact_L_profit"].items():
        got = r["window"].get(int(k), r["window"].get(k, {})).get("exact_L", float("nan"))
        L.append(f"| Exact/learned profit, window {k} s | {v} | {got:.0f} |")
    (RESULTS / "REPORT.md").write_text("\n".join(L) + "\n")


def main():
    s = {"quick_mode": RESULTS.name.endswith("quick")}
    s["forecast"] = forecasts()
    s["power"] = load_json("power.json")
    s["benchmark"] = benchmark()
    s["noise"] = noise()
    s["penalty"] = penalty()
    s["replay"] = replays()
    tau12 = [d["duration_s"] for k, d in s["benchmark"]["by_n"].items() if int(k) == 12]
    tau = tau12[0] if tau12 else list(s["benchmark"]["by_n"].values())[-1]["duration_s"]
    shots_s = CFG.solver.shots * (tau + CFG.solver.tau_rep_s)
    s["hardware_time"] = {"tau_circ_n12_s": tau, "shots_time_per_eval_s": shots_s,
                          "overhead_share_at_1s": CFG.solver.tau_job_s / (shots_s + CFG.solver.tau_job_s),
                          **fig_hardware(s["replay"]["latency"], tau)}
    fig_forecast(s["forecast"])

    ps = {"H1": s["replay"]["h1"]["p"], "H2": s["benchmark"]["h2"]["p"], "H3": s["noise"]["h3"]["p"],
          "H4": s["replay"]["h4"]["p"]}
    adj = holm(list(ps.values()))
    s["hypotheses"] = {k: {"p": p, "holm_p": a, "rejected": bool(a < CFG.stats.alpha)}
                       for (k, p), a in zip(ps.items(), adj)}
    save_json(s, "summary.json")
    write_tables(s)
    report(s)
    print(json.dumps(s["hypotheses"], indent=1))
    print("wrote", RESULTS / "summary.json", "and", RESULTS / "REPORT.md")


if __name__ == "__main__":
    main()
