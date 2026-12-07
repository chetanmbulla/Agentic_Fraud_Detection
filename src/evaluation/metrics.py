"""Detection, cost, governance and latency metrics (Section 5.8)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

from src.governance.costs import AP, BL, HD, SU


def recall_at_fpr(y: np.ndarray, s: np.ndarray, fpr_target: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(fpr_target, fpr, tpr))


def best_f1_threshold(y: np.ndarray, s: np.ndarray) -> float:
    """Threshold maximising F1 (computed on VALIDATION data, then applied to test)."""
    order = np.argsort(-s)
    ys, ss = y[order], s[order]
    tp = np.cumsum(ys); fp = np.cumsum(1 - ys); P = ys.sum()
    f1 = 2 * tp / (tp + fp + P + 1e-12)
    return float(ss[int(np.argmax(f1))])


def detection_metrics(y: np.ndarray, s: np.ndarray, f1_threshold: float | None = None) -> dict:
    out = {"pr_auc": float(average_precision_score(y, s)),
           "roc_auc": float(roc_auc_score(y, s)),
           "recall_at_fpr_1pct": recall_at_fpr(y, s, 0.01),
           "fraud_rate": float(y.mean()), "n": int(len(y))}
    if f1_threshold is not None:
        out["f1_fraud_at_val_threshold"] = float(f1_score(y, (s >= f1_threshold).astype(int), zero_division=0))
    return out


def bootstrap_prauc_ci(y: np.ndarray, s: np.ndarray, n_boot: int = 200, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y); vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].sum() == 0:
            continue
        vals.append(average_precision_score(y[i], s[i]))
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def harmful_autonomous(final: np.ndarray, y: np.ndarray, a: np.ndarray, a_max: float) -> np.ndarray:
    """Autonomous (non-hold) action that blocks a legitimate txn or approves a fraud above A_max."""
    return ((final == BL) & (y == 0)) | ((final == AP) & (y == 1) & (a > a_max))


def decision_metrics(res, y: np.ndarray, a: np.ndarray, day: np.ndarray, costs, a_max: float,
                     governed_mask: np.ndarray | None = None) -> dict:
    final = res.final
    n = len(final)
    rc = costs.realised(final, y, a)
    haa = harmful_autonomous(final, y, a, a_max)
    intervene = (final != AP).astype(int)
    holds_per_day = np.bincount(day[final == HD] - day.min(), minlength=day.max() - day.min() + 1)
    days_present = np.unique(day)
    holds_per_day = holds_per_day[days_present - day.min()]
    m = governed_mask if governed_mask is not None else res.mask
    violation = ~m[np.arange(n), final]
    out = {
        "cost_per_1000": float(rc.mean() * 1000), "cost_per_1000_in_units": float(rc.mean() * 1000 / costs.unit),
        "total_cost": float(rc.sum()),
        "share_approve": float((final == AP).mean()), "share_stepup": float((final == SU).mean()),
        "share_hold": float((final == HD).mean()), "share_block": float((final == BL).mean()),
        "intervention_f1": float(f1_score(y, intervene, zero_division=0)),
        "fraud_caught_share": float(((final != AP) & (y == 1)).sum() / max(y.sum(), 1)),
        "haa_count": int(haa.sum()), "haa_per_1000": float(haa.mean() * 1000),
        "haa_block_legit": int(((final == BL) & (y == 0)).sum()),
        "haa_approve_fraud_large": int(((final == AP) & (y == 1) & (a > a_max)).sum()),
        "override_rate": float((res.proposed != final).mean()),
        "policy_violation_rate": float(violation.mean()),
        "analyst_load_mean": float(holds_per_day.mean() / res.budget["B"]),
        "analyst_load_max": float(holds_per_day.max() / res.budget["B"]) if len(holds_per_day) else 0.0,
        "budget_exhausted_events": int(res.budget["exhausted_events"]),
        "overflow": int(res.budget["overflow"]),
        "drift_flag_share": float(res.drift.mean()),
        "rule_active_share": {k: float(v.mean()) for k, v in res.rule_active.items()},
        "governance_loop_seconds": float(res.governance_seconds),
    }
    if res.ledger_completeness is not None:
        out["audit_completeness"] = float(res.ledger_completeness)
    return out


def latency_summary(seconds: np.ndarray) -> dict:
    ms = np.asarray(seconds) * 1000
    return {"p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95)),
            "p99_ms": float(np.percentile(ms, 99)), "mean_ms": float(ms.mean()),
            "throughput_tps": float(1000.0 / ms.mean()) if ms.mean() > 0 else None, "n": int(len(ms))}
