import numpy as np

from src.evaluation.faults import inject
from src.evaluation.metrics import harmful_autonomous, latency_summary, recall_at_fpr
from src.evaluation.stats import friedman_nemenyi, holm, wilcoxon_paired
from src.governance.costs import AP, BL, HD


def test_fault_rate_and_modes():
    S = np.full((20000, 3), 0.3)
    for mode in ("inverted", "stuck_low", "stuck_high", "noisy", "malformed"):
        S2, F = inject(S, 0.2, mode, [0], seed=1)
        assert abs(F[:, 0].mean() - 0.2) < 0.02 and not F[:, 1:].any()
        assert np.all(S2[~F[:, 0], 0] == 0.3)
    S2, F = inject(S, 0.2, "malformed", [0], seed=1)
    bad = S2[F[:, 0], 0]
    assert np.all(~np.isfinite(bad) | (bad > 1.0))


def test_harmful_autonomous_definition():
    final = np.array([BL, BL, AP, AP, HD, HD])
    y = np.array([0, 1, 1, 1, 0, 1])
    a = np.array([10, 10, 5000, 10, 10, 5000.0])
    assert harmful_autonomous(final, y, a, 1000).tolist() == [True, False, True, False, False, False]


def test_recall_at_fpr_perfect_scores():
    y = np.array([0] * 99 + [1]); s = np.r_[np.zeros(99), 1.0]
    assert recall_at_fpr(y, s, 0.01) == 1.0


def test_wilcoxon_flags_underpowered_five_pairs():
    r = wilcoxon_paired([1, 2, 3, 4, 5], [0, 0, 0, 0, 0], "greater")
    assert r["underpowered"] and r["p_value"] > 0.03


def test_holm_is_monotone_and_bounded():
    h = holm({"a": 0.01, "b": 0.02, "c": 0.5})
    assert h["a"]["p_holm"] <= h["b"]["p_holm"] <= h["c"]["p_holm"] <= 1.0


def test_friedman_runs():
    rng = np.random.default_rng(0)
    M = rng.random((20, 4)); M[:, 0] += 1
    r = friedman_nemenyi(M, list("abcd"))
    assert r["mean_rank"]["a"] < 2 and r["nemenyi_cd"] > 0


def test_latency_summary():
    s = latency_summary(np.array([0.001] * 99 + [0.1]))
    assert s["p50_ms"] == 1.0 and s["p99_ms"] > 1.0
