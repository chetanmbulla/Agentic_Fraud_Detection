"""Builds the governed multi-agent system and runs Algorithm 1 over a transaction stream.

Two execution paths share the same decision code:
* ``run_stream``: agent scores are computed in batch, then governance, budget and audit run
  transaction by transaction in time order (used for all accuracy, cost and governance results).
* ``process_one``: the full single-transaction path (features -> agents -> governance -> audit),
  used for the latency measurement. ``tests/test_reproducibility.py`` checks that both paths
  give identical decisions.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.agents.drift_monitor import DriftMonitor
from src.agents.explanation import ExplanationAgent
from src.agents.models import TunedModel, tune
from src.agents.orchestrator import Orchestrator
from src.agents.rules import RuleAgent
from src.data.loaders import Dataset, daily_volume, downsample_train, temporal_split
from src.features.ingestion import IngestionAgent, build_model_frame, compute_features
from src.governance.budget import BudgetController
from src.governance.costs import ACTIONS, AP, BL, HD, CostModel
from src.governance.ledger import AuditLedger
from src.governance.policy import ALL_RULES, Thresholds, admissible

AGENTS = ("supervised", "anomaly", "rule")


# --------------------------------------------------------------------------- preparation
@dataclass
class Prepared:
    ds: Dataset
    X: pd.DataFrame
    y: np.ndarray
    a: np.ndarray
    day: np.ndarray
    split: object
    train_fit: np.ndarray
    cost_unit: float
    daily_volume: float
    window_hours: float


def prepare(ds: Dataset, cfg: dict, seed: int) -> Prepared:
    window = cfg["features"]["window_hours"]
    beh, _ = compute_features(ds.df, window, ds.has_counterparty)
    X = build_model_frame(ds.df, beh, ds.static_num, ds.static_cat)
    sp = temporal_split(ds.df, cfg["split"]["train"], cfg["split"]["validation"], cfg["split"]["test_windows"])
    y = ds.df["label"].to_numpy().astype(int)
    a = ds.df["amount"].to_numpy().astype(float)
    day = np.floor(ds.df["time"].to_numpy() / 24.0).astype(int)
    tr_fit = downsample_train(sp.train, y, cfg["split"]["train_max_rows"], seed)
    # Drop columns with no observed value in the training period (they cannot be learned from).
    empty = [c for c in X.columns if X[c].iloc[tr_fit].isna().all()]
    if empty:
        X = X.drop(columns=empty)
    return Prepared(ds, X, y, a, day, sp, tr_fit, float(np.median(a[sp.train])),
                    daily_volume(ds.df, sp.train), window)


# --------------------------------------------------------------------------- system
@dataclass
class GovernedSystem:
    supervised: TunedModel
    anomaly: TunedModel
    rule: RuleAgent
    explanation: ExplanationAgent
    orchestrator: Orchestrator
    thresholds: Thresholds
    costs: CostModel
    budget_per_day: float
    expected_daily_volume: float
    p_val: np.ndarray
    gcfg: dict
    versions: dict = field(default_factory=dict)


def extra_cols(prep: Prepared, idx: np.ndarray) -> pd.DataFrame:
    cols = [c for c in ("txn_type", "P_emaildomain", "R_emaildomain") if c in prep.ds.df.columns]
    return prep.ds.df.iloc[idx][cols]


def agent_scores(sys_: GovernedSystem, prep: Prepared, idx: np.ndarray) -> tuple[np.ndarray, list[list[str]]]:
    Xi = prep.X.iloc[idx]
    s_sup = sys_.supervised.score(Xi)
    s_an = sys_.anomaly.score(Xi)
    s_rule, rule_reasons = sys_.rule.score(Xi, prep.a[idx], extra_cols(prep, idx))
    reasons = sys_.explanation.reasons(Xi, rule_reasons)
    return np.column_stack([s_sup, s_an, s_rule]), reasons


def thresholds_from_validation(p_val: np.ndarray, y_val: np.ndarray, a_train: np.ndarray, g: dict) -> Thresholds:
    order = np.argsort(-p_val)
    ps, ys = p_val[order], y_val[order]
    prec = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    ok = np.flatnonzero(prec >= g["tau_block_min_val_precision"])
    # Lowest threshold whose top-set precision still meets the target; 1.01 = never block autonomously.
    tau_block = float(ps[ok.max()]) if len(ok) else 1.01
    legit = p_val[y_val == 0]
    tau_low = float(np.quantile(legit, g["tau_low_val_legit_quantile"])) if len(legit) else 0.5
    return Thresholds(tau_block=tau_block, tau_u=float(g["tau_u"]), tau_low=tau_low,
                      a_max=float(np.quantile(a_train, g["a_max_train_quantile"])),
                      k_min=int(g["k_min_healthy"]), restricted_tau_low_factor=float(g["restricted_tau_low_factor"]))


def build_system(prep: Prepared, cfg: dict, seed: int, fixed: dict | None = None,
                 models: dict | None = None) -> GovernedSystem:
    """``fixed``: selected hyperparameters per model name; ``models``: already-fitted TunedModels."""
    tr, va = prep.train_fit, prep.split.val
    Xtr, Xva, ytr, yva = prep.X.iloc[tr], prep.X.iloc[va], prep.y[tr], prep.y[va]
    fixed, models = fixed or {}, models or {}
    sup = models.get("hgb") or tune("hgb", cfg["tuning"]["hgb"], Xtr, ytr, Xva, yva, seed, fixed.get("hgb"))
    ano = models.get("isolation_forest") or tune("isolation_forest", cfg["tuning"]["isolation_forest"],
                                                 Xtr, ytr, Xva, yva, seed, fixed.get("isolation_forest"))
    rule = RuleAgent(prep.ds.name).fit(Xtr, prep.a[tr], extra_cols(prep, tr))
    expl = ExplanationAgent().fit(Xtr)
    orch = Orchestrator(list(AGENTS))
    partial = GovernedSystem(sup, ano, rule, expl, orch, None, None, 0, 0, None, cfg["governance"])
    S_val, _ = agent_scores(partial, prep, va)
    orch.fit(S_val, yva)
    p_val, _ = orch.combine(S_val, np.ones_like(S_val))
    thr = thresholds_from_validation(p_val, yva, prep.a[prep.split.train], cfg["governance"])
    costs = CostModel.from_config(cfg["costs"], prep.cost_unit)
    B = cfg["governance"]["budget_share_of_daily_volume"] * prep.daily_volume
    versions = {n: hashlib.sha256(repr(m).encode()).hexdigest()[:12]
                for n, m in (("supervised", sup.params), ("anomaly", ano.params), ("rule", rule.thr))}
    return GovernedSystem(sup, ano, rule, expl, orch, thr, costs, B, prep.daily_volume, p_val,
                          cfg["governance"], versions)


# --------------------------------------------------------------------------- stream run
@dataclass
class StreamResult:
    proposed: np.ndarray
    final: np.ndarray
    p: np.ndarray
    u: np.ndarray
    mask: np.ndarray
    rule_active: dict
    drift: np.ndarray
    n_healthy: np.ndarray
    budget: dict
    ledger_path: str | None = None
    ledger_head: str | None = None
    ledger_completeness: float | None = None
    governance_seconds: float = 0.0


def health_check(S: np.ndarray, registered: bool = True) -> np.ndarray:
    """R1 health: score present, finite and inside [0, 1], from a registered model version."""
    ok = np.isfinite(S) & (S >= 0.0) & (S <= 1.0)
    return (ok & registered).astype(int)


def run_stream(sys_: GovernedSystem, S: np.ndarray, a: np.ndarray, day: np.ndarray, has_reasons: np.ndarray,
               governed: bool = True, rules: tuple[str, ...] = ALL_RULES, ledger_path: str | None = None,
               txn_ids: np.ndarray | None = None, x_hashes: list[str] | None = None) -> StreamResult:
    """Algorithm 1 over a whole stream. Ungoverned = cost rule + analyst budget (R6) only."""
    n = len(a)
    t0 = time.perf_counter()
    if governed and "R1" in rules:
        H = health_check(S)
        S_in = S
    else:   # naive handling an ungoverned system would apply: NaN -> 0, clip to [0, 1]
        S_in = np.clip(np.nan_to_num(S, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        H = np.ones_like(S_in, dtype=int)
    p, u = sys_.orchestrator.combine(S_in, H)
    C = sys_.costs.expected(p, a)
    proposed = np.argmin(C, axis=1)
    n_h = H.sum(axis=1)

    g = sys_.gcfg
    drift = np.zeros(n, dtype=int)
    if governed and "R5" in rules:
        mon = DriftMonitor(sys_.p_val, window=int(sys_.expected_daily_volume), bins=g["drift_bins"],
                           threshold=g["drift_psi_threshold"],
                           recompute_every=int(sys_.expected_daily_volume * g["drift_recompute_every"]))
        for i in range(n):
            drift[i] = mon.update(p[i])

    if governed:
        pol = admissible(p, u, a, n_h, has_reasons, drift, sys_.thresholds, rules)
        mask, active = pol.mask, pol.active
    else:
        mask, active = np.ones((n, 4), dtype=bool), {}

    bc = BudgetController(sys_.budget_per_day, sys_.expected_daily_volume, g["dual_step"] * sys_.costs.unit,
                          enabled=(not governed) or ("R6" in rules))
    ledger = AuditLedger(ledger_path) if (governed and "R7" in rules and ledger_path) else None
    final = np.empty(n, dtype=int)
    for i in range(n):
        act = bc.decide(C[i], mask[i], int(day[i]))
        final[i] = act
        if ledger is not None:
            ledger.append({
                "txn": int(txn_ids[i]) if txn_ids is not None else i,
                "x_hash": x_hashes[i] if x_hashes is not None else "na",
                "scores": [None if not np.isfinite(v) else round(float(v), 6) for v in S[i]],
                "health": [int(v) for v in H[i]], "versions": sys_.versions,
                "p": round(float(p[i]), 6), "u": round(float(u[i]), 6),
                "proposed": ACTIONS[proposed[i]],
                "rules": [r for r, m in active.items() if m[i]],
                "final": ACTIONS[act], "actor": "analyst_queue" if act == HD else "system",
                "ts": float(i),
            })
    head = ledger.close() if ledger is not None else None
    secs = time.perf_counter() - t0
    return StreamResult(proposed, final, p, u, mask, active, drift, n_h,
                        {"B": bc.B, "exhausted_events": bc.exhausted_events, "overflow": bc.overflow,
                         "final_mu": bc.mu},
                        str(ledger_path) if ledger is not None else None, head,
                        ledger.completeness if ledger is not None else None, secs)


# --------------------------------------------------------------------------- single-transaction path
class OnlineRunner:
    """Processes one raw transaction at a time through every agent (latency measurement)."""

    def __init__(self, sys_: GovernedSystem, prep: Prepared, start_index: int, ledger_path: str,
                 horizon: int = 5000):
        self.sys, self.prep = sys_, prep
        df = prep.ds.df
        self.ing = IngestionAgent(prep.window_hours, prep.ds.has_counterparty)
        t, acc, amt = df["time"].to_numpy(), df["account"].to_numpy(), df["amount"].to_numpy()
        cp = df["counterparty"].to_numpy() if prep.ds.has_counterparty else np.array([None] * len(df))
        # Warm the state with every earlier row that touches an account or counterparty seen in the
        # next ``horizon`` rows (exact state for those keys, without holding millions of accounts).
        sl = slice(start_index, min(start_index + horizon, len(df)))
        keys_a = set(acc[sl]); keys_c = set(cp[sl]) if prep.ds.has_counterparty else set()
        pre = np.flatnonzero(pd.Series(acc[:start_index]).isin(keys_a).to_numpy()
                             | (pd.Series(cp[:start_index]).isin(keys_c).to_numpy() if keys_c else False))
        for i in pre:
            self.ing.update(t[i], acc[i], amt[i], cp[i])
        g = sys_.gcfg
        self.mon = DriftMonitor(sys_.p_val, window=int(sys_.expected_daily_volume), bins=g["drift_bins"],
                                threshold=g["drift_psi_threshold"],
                                recompute_every=int(sys_.expected_daily_volume * g["drift_recompute_every"]))
        self.bc = BudgetController(sys_.budget_per_day, sys_.expected_daily_volume, g["dual_step"] * sys_.costs.unit)
        self.ledger = AuditLedger(ledger_path)
        self.static_cols = [c for c in prep.X.columns if c not in self.ing.feature_names]

    def process_one(self, i: int) -> tuple[int, float, float]:
        """Returns (final action, total seconds, governance+audit seconds) for row i."""
        df, prep, s = self.prep.ds.df, self.prep, self.sys
        t0 = time.perf_counter()
        r = df.iloc[i]
        f = self.ing.update(r["time"], r["account"], r["amount"], r["counterparty"] if prep.ds.has_counterparty else None)
        x = pd.DataFrame([f], columns=self.ing.feature_names)
        for c in self.static_cols:
            x[c] = pd.Series([prep.X[c].iloc[i]], dtype=prep.X[c].dtype).values
        x = x[prep.X.columns]
        s_sup = s.supervised.score(x)
        s_an = s.anomaly.score(x)
        s_rule, rr = s.rule.score(x, np.array([r["amount"]]), extra_cols(prep, np.array([i])))
        reasons = s.explanation.reasons(x, rr)
        S = np.column_stack([s_sup, s_an, s_rule])
        tg = time.perf_counter()
        H = health_check(S)
        p, u = s.orchestrator.combine(S, H)
        C = s.costs.expected(p, np.array([r["amount"]]))
        d = self.mon.update(p[0])
        pol = admissible(p, u, np.array([r["amount"]]), H.sum(axis=1), np.array([len(reasons[0]) > 0]),
                         np.array([d]), s.thresholds)
        act = self.bc.decide(C[0], pol.mask[0], int(np.floor(r["time"] / 24.0)))
        self.ledger.append({"txn": int(i), "x_hash": hashlib.sha256(x.to_numpy().tobytes()).hexdigest()[:16],
                            "scores": [round(float(v), 6) for v in S[0]], "health": [int(v) for v in H[0]],
                            "versions": s.versions, "p": round(float(p[0]), 6), "u": round(float(u[0]), 6),
                            "proposed": ACTIONS[int(np.argmin(C[0]))],
                            "rules": [k for k, m in pol.active.items() if m[0]], "final": ACTIONS[act],
                            "actor": "analyst_queue" if act == HD else "system", "ts": float(i)})
        t1 = time.perf_counter()
        return act, t1 - t0, t1 - tg
