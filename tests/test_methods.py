import numpy as np

from src.agents.drift_monitor import DriftMonitor
from src.agents.orchestrator import Orchestrator


def test_orchestrator_drops_unhealthy_agent_to_neutral():
    rng = np.random.default_rng(0)
    S = rng.random((500, 3)); y = (S[:, 0] + 0.2 * rng.random(500) > 0.9).astype(int)
    orch = Orchestrator(["supervised", "anomaly", "rule"]).fit(S, y)
    H = np.ones_like(S, dtype=int)
    S_bad = S.copy(); S_bad[:, 1] = np.nan; H_bad = H.copy(); H_bad[:, 1] = 0
    p_bad, u_bad = orch.combine(S_bad, H_bad)
    assert np.all(np.isfinite(p_bad)) and np.all((p_bad >= 0) & (p_bad <= 1)) and np.all(np.isfinite(u_bad))
    S_mean = S.copy(); S_mean[:, 1] = 0.0; H2 = H.copy(); H2[:, 1] = 0
    p2, _ = orch.combine(S_mean, H2)
    np.testing.assert_allclose(p_bad, p2)   # an unhealthy agent's value never matters


def test_drift_monitor_flags_a_shift_and_not_the_reference():
    rng = np.random.default_rng(1)
    ref = rng.beta(1, 20, 5000)
    mon = DriftMonitor(ref, window=1000, threshold=0.2, recompute_every=100)
    flags_same = [mon.update(v) for v in rng.beta(1, 20, 3000)]
    assert sum(flags_same) == 0
    flags_shift = [mon.update(v) for v in rng.beta(5, 5, 3000)]
    assert flags_shift[-1] == 1


def test_built_system_has_sane_thresholds(built):
    _, prep, sys_ = built
    thr = sys_.thresholds
    assert 0 < thr.tau_low <= 1.01 and 0 < thr.tau_block <= 1.01 and thr.a_max > 0
    assert sys_.budget_per_day > 0 and sys_.costs.unit > 0
    assert set(sys_.orchestrator.coefficients) == {"intercept", "supervised", "anomaly", "rule"}


def test_rule_agent_reasons_match_scores(built):
    from src.pipeline.stream import extra_cols
    _, prep, sys_ = built
    idx = prep.split.test[:500]
    s, reasons = sys_.rule.score(prep.X.iloc[idx], prep.a[idx], extra_cols(prep, idx))
    assert all((si > 0) == (len(r) > 0) for si, r in zip(s, reasons))
