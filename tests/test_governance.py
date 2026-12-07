import numpy as np

from src.governance.budget import BudgetController
from src.governance.costs import AP, BL, HD, SU, CostModel
from src.governance.ledger import AuditLedger, tamper, verify
from src.governance.policy import Thresholds, admissible

THR = Thresholds(tau_block=0.9, tau_u=0.5, tau_low=0.1, a_max=1000.0, k_min=2)


def _adm(p, u=0.0, a=10.0, h=3, reasons=True, drift=0, rules=("R1", "R2", "R3", "R4", "R5")):
    return admissible([p], [u], [a], [h], [reasons], [drift], THR, rules).mask[0]


def test_hold_is_always_admissible():
    for p in (0.0, 0.5, 1.0):
        for h in (0, 1, 3):
            for r in (True, False):
                assert _adm(p, h=h, reasons=r, drift=1, a=5000)[HD]


def test_r2_block_needs_evidence_and_agreement():
    assert _adm(0.95)[BL] and not _adm(0.5)[BL] and not _adm(0.95, u=0.8)[BL]


def test_r3_no_autonomous_approval_of_large_risky_amounts():
    assert not _adm(0.2, a=5000)[AP] and _adm(0.05, a=5000)[AP] and _adm(0.2, a=10)[AP]


def test_r4_no_stepup_or_block_without_reasons():
    m = _adm(0.95, reasons=False)
    assert not m[SU] and not m[BL]


def test_r5_drift_removes_block_and_tightens_tau_low():
    assert not _adm(0.99, drift=1)[BL]
    assert not _adm(0.07, a=5000, drift=1)[AP] and _adm(0.07, a=5000, drift=0)[AP]


def test_r1_too_few_healthy_agents_allows_only_stepup_or_hold():
    m = _adm(0.99, h=1)
    assert m.tolist() == [False, True, True, False]


def test_rules_only_remove_actions():
    rng = np.random.default_rng(0)
    for _ in range(200):
        args = dict(p=rng.random(), u=rng.random(), a=rng.random() * 3000, h=int(rng.integers(0, 4)),
                    reasons=bool(rng.integers(0, 2)), drift=int(rng.integers(0, 2)))
        none = _adm(**args, rules=())
        full = _adm(**args)
        assert np.all(full <= none)


def test_budget_never_exceeded_per_day():
    bc = BudgetController(budget_per_day=5, expected_daily_volume=100, dual_step=0.1)
    costs = np.array([10.0, 9.0, 1.0, 8.0])        # hold is cheapest every time
    acts = [bc.decide(costs, np.ones(4, bool), day=d) for d in range(3) for _ in range(100)]
    per_day = np.array(acts).reshape(3, 100)
    assert np.all((per_day == HD).sum(axis=1) <= 5)


def test_budget_overflow_falls_back_to_stepup():
    bc = BudgetController(budget_per_day=1, expected_daily_volume=10, dual_step=0.0)
    mask = np.array([False, False, True, False])
    assert bc.decide(np.zeros(4), mask, 0) == HD
    assert bc.decide(np.zeros(4), mask, 0) == SU and bc.overflow == 1


def test_costs_match_equation():
    cm = CostModel(unit=100.0, review_cost=0.25, stepup_cost=0.02, fp_fixed_cost=0.1, fp_amount_share=0.05,
                   stepup_stop_rate=0.7, analyst_accuracy=0.95)
    C = cm.expected(np.array([0.2]), np.array([200.0]))[0]
    cfp = 10 + 0.05 * 200
    np.testing.assert_allclose(C, [0.2 * 200, 2 + 0.3 * 0.2 * 200, 25 + 0.05 * (40 + 0.8 * cfp), 0.8 * cfp])
    r = cm.realised(np.array([BL, BL, AP]), np.array([1, 0, 1]), np.array([200.0, 200.0, 50.0]))
    np.testing.assert_allclose(r, [0.0, cfp, 50.0])


def test_ledger_detects_edits_and_truncation(tmp_path):
    p = tmp_path / "ledger.jsonl"
    L = AuditLedger(p)
    for i in range(50):
        L.append({"txn": i, "x_hash": "h", "scores": [0.1], "health": [1], "versions": {"a": "1"}, "p": 0.1,
                  "u": 0.0, "proposed": "approve", "rules": [], "final": "approve", "actor": "system", "ts": float(i)})
    head = L.close()
    assert verify(p, head) == (True, None) and L.completeness == 1.0
    tamper(p, 17)
    assert verify(p, head) == (False, 17)
    # truncation is caught only by comparing with the stored head
    q = tmp_path / "trunc.jsonl"
    L2 = AuditLedger(q)
    for i in range(5):
        L2.append({"txn": i})
    h2 = L2.close()
    lines = q.read_text().splitlines()[:-1]
    q.write_text("\n".join(lines) + "\n")
    assert verify(q)[0] is True and verify(q, h2)[0] is False
    assert L2.completeness == 0.0          # records missing required fields are counted as incomplete
