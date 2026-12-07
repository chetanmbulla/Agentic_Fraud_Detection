"""Statistical tests (Section 12.9 of the protocol).

* Paired Wilcoxon signed-rank with Holm correction for two-system comparisons.
* Friedman test + Nemenyi critical difference for comparing several methods [Demsar 2006].
* Paired bootstrap CI for a metric difference on one test set.

Power note: with only 5 seeds the smallest possible two-sided Wilcoxon p-value is 0.0625,
so seed-level tests can never reach alpha = 0.05. Comparisons therefore pair over
(seed x test window) blocks (20 pairs) or (seed x fault rate x mode) blocks (100 pairs).
``wilcoxon_paired`` reports ``underpowered`` when fewer than 6 non-zero pairs exist.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def wilcoxon_paired(x: np.ndarray, y: np.ndarray, alternative: str = "two-sided") -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x - y
    nz = int(np.sum(d != 0))
    out = {"n_pairs": int(len(d)), "n_nonzero": nz, "median_diff": float(np.median(d)),
           "mean_diff": float(np.mean(d)), "underpowered": nz < 6}
    if nz == 0:
        out.update({"statistic": None, "p_value": 1.0, "effect_size_r": 0.0})
        return out
    res = stats.wilcoxon(x, y, alternative=alternative, zero_method="wilcox")
    # matched-pairs rank-biserial correlation as effect size
    r = d[d != 0]; ranks = stats.rankdata(np.abs(r))
    rbc = (ranks[r > 0].sum() - ranks[r < 0].sum()) / ranks.sum()
    out.update({"statistic": float(res.statistic), "p_value": float(res.pvalue), "effect_size_r": float(rbc)})
    return out


def holm(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items); out = {}; running = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p)); running = adj
        out[k] = {"p_raw": p, "p_holm": adj, "reject": adj < alpha}
    return out


def friedman_nemenyi(scores: np.ndarray, names: list[str], alpha: float = 0.05, higher_is_better: bool = True) -> dict:
    """scores: blocks x methods. Returns Friedman p, mean ranks and the Nemenyi critical difference."""
    scores = np.asarray(scores, float)
    N, k = scores.shape
    chi2, p = stats.friedmanchisquare(*[scores[:, j] for j in range(k)])
    ranks = stats.rankdata(-scores if higher_is_better else scores, axis=1)
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6.0 * N))
    return {"friedman_chi2": float(chi2), "p_value": float(p), "n_blocks": N,
            "mean_rank": {n: float(r) for n, r in zip(names, ranks.mean(axis=0))}, "nemenyi_cd": float(cd)}


def paired_bootstrap_diff(metric, y: np.ndarray, s1: np.ndarray, s2: np.ndarray, n_boot: int = 200,
                          seed: int = 0, alpha: float = 0.05) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y); diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].sum() == 0:
            continue
        diffs.append(metric(y[i], s1[i]) - metric(y[i], s2[i]))
    diffs = np.array(diffs)
    return {"diff_mean": float(diffs.mean()), "ci_low": float(np.quantile(diffs, alpha / 2)),
            "ci_high": float(np.quantile(diffs, 1 - alpha / 2)), "n_boot": int(len(diffs))}
