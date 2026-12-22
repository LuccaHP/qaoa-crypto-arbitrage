"""Statistical procedures of Section IV-A: one-sided Wilcoxon signed-rank tests,
Hodges-Lehmann estimates, matched-pairs rank-biserial correlation, bootstrap
confidence intervals, Holm-Bonferroni correction and the power analysis that
fixes the number of test days.
"""
from __future__ import annotations

import numpy as np
from scipy import stats as st


def wilcoxon_greater(d) -> float:
    """One-sided paired Wilcoxon signed-rank p-value for H1: median(d) > 0.

    Zero differences are dropped (Wilcoxon's method); if every difference is
    zero the p-value is 1.
    """
    d = np.asarray(d, float)
    if np.all(np.abs(d) < 1e-12):
        return 1.0
    return float(st.wilcoxon(d, alternative="greater", zero_method="wilcox").pvalue)


def hodges_lehmann(d) -> float:
    """Median of the Walsh averages (d_i + d_j) / 2, i <= j."""
    d = np.asarray(d, float)
    i, j = np.triu_indices(d.size)
    return float(np.median((d[i] + d[j]) / 2))


def rank_biserial(d) -> float:
    """Matched-pairs rank-biserial correlation (W+ - W-) / (W+ + W-), zeros dropped."""
    d = np.asarray(d, float)
    d = d[np.abs(d) > 1e-12]
    if d.size == 0:
        return 0.0
    r = st.rankdata(np.abs(d))
    wp, wm = r[d > 0].sum(), r[d < 0].sum()
    return float((wp - wm) / (wp + wm))


def bootstrap_ci(d, fn, n_boot: int = 5000, level: float = 0.95, seed: int = 0):
    """Percentile bootstrap interval of ``fn(d)``, resampling the paired units."""
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, (n_boot, d.size))
    vals = np.array([fn(d[k]) for k in idx])
    a = (1 - level) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))


def effect_sizes(d, n_boot: int = 5000, seed: int = 0) -> dict:
    return {"hodges_lehmann": hodges_lehmann(d),
            "hl_ci": bootstrap_ci(d, hodges_lehmann, n_boot, seed=seed),
            "rank_biserial": rank_biserial(d),
            "rb_ci": bootstrap_ci(d, rank_biserial, n_boot, seed=seed + 1)}


def spearman_greater(x, y):
    """One-sided Spearman correlation test for a positive association."""
    res = st.spearmanr(x, y, alternative="greater")
    return float(res.statistic), float(res.pvalue)


def holm(pvalues) -> list[float]:
    """Holm-Bonferroni adjusted p-values (monotone, capped at 1)."""
    p = np.asarray(pvalues, float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, k in enumerate(order):
        running = max(running, (m - rank) * p[k])
        adj[k] = min(1.0, running)
    return adj.tolist()


def wilcoxon_power(effect: float, sd: float, n: int, alpha: float, sims: int = 2000,
                   seed: int = 0) -> float:
    """Monte Carlo power of the one-sided Wilcoxon test for normal paired differences."""
    rng = np.random.default_rng(seed)
    d = rng.normal(effect, sd, (sims, n))
    p = st.wilcoxon(d, alternative="greater", axis=1).pvalue
    return float(np.mean(p < alpha))


def required_days(effect: float, sd: float, alpha: float, power: float = 0.8,
                  n_max: int = 200, seed: int = 0) -> int:
    """Smallest number of paired days reaching the target power."""
    for n in range(4, n_max + 1):
        if wilcoxon_power(effect, sd, n, alpha, seed=seed) >= power:
            return n
    return n_max
