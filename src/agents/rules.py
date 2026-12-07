"""Rule agent: expert rules written from each dataset's documentation, not tuned on test data.

Rule weights are fixed priors (not fitted). Thresholds are quantiles of the TRAINING period.
The agent returns a score in [0, 1] (the largest weight among fired rules) and reason codes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RULE_WEIGHTS = {
    "high_amount_transfer": 0.6,
    "mule_receiver": 0.6,
    "first_txn_high_amount": 0.5,
    "amount_spike_vs_history": 0.5,
    "velocity_burst": 0.4,
    "email_domain_mismatch": 0.3,
}


class RuleAgent:
    name = "rule"

    def __init__(self, dataset: str):
        self.dataset = dataset
        self.thr: dict[str, float] = {}

    def fit(self, X: pd.DataFrame, amount: np.ndarray, extra: pd.DataFrame | None = None) -> "RuleAgent":
        self.thr["amount_q95"] = float(np.quantile(amount, 0.95))
        self.thr["vel_q99"] = float(np.quantile(X["acct_cnt_w"], 0.99))
        if "cp_in_cnt_w" in X:
            self.thr["cp_q99"] = float(np.quantile(X["cp_in_cnt_w"], 0.99))
        return self

    def fired(self, X: pd.DataFrame, amount: np.ndarray, extra: pd.DataFrame | None = None) -> dict[str, np.ndarray]:
        f = {}
        high = amount >= self.thr["amount_q95"]
        if self.dataset == "paysim":
            ttype = extra["txn_type"].astype(str).to_numpy()
            transfer = np.isin(ttype, ["TRANSFER", "CASH_OUT"])
            f["high_amount_transfer"] = transfer & high
            f["mule_receiver"] = transfer & (X["cp_in_cnt_w"].to_numpy() >= max(self.thr["cp_q99"], 2))
            f["first_txn_high_amount"] = transfer & (X["is_first_txn"].to_numpy() == 1) & high
        else:
            f["first_txn_high_amount"] = (X["is_first_txn"].to_numpy() == 1) & high
            f["amount_spike_vs_history"] = X["amt_ratio_hist"].to_numpy() >= 5.0
            f["velocity_burst"] = X["acct_cnt_w"].to_numpy() >= max(self.thr["vel_q99"], 3)
            if extra is not None and {"P_emaildomain", "R_emaildomain"} <= set(extra.columns):
                p = extra["P_emaildomain"].astype(str).to_numpy()
                r = extra["R_emaildomain"].astype(str).to_numpy()
                f["email_domain_mismatch"] = (p != "nan") & (r != "nan") & (p != r)
        return f

    def score(self, X: pd.DataFrame, amount: np.ndarray, extra: pd.DataFrame | None = None) -> tuple[np.ndarray, list[list[str]]]:
        f = self.fired(X, amount, extra)
        n = len(X)
        s = np.zeros(n)
        for k, m in f.items():
            s = np.maximum(s, np.where(m, RULE_WEIGHTS[k], 0.0))
        names = list(f.keys())
        stack = np.column_stack([f[k] for k in names]) if names else np.zeros((n, 0), bool)
        reasons = [[names[j] for j in np.flatnonzero(row)] for row in stack]
        return s, reasons
