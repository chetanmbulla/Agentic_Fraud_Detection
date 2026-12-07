"""Explanation agent: reason codes for each decision.

Reasons = fired rule names + behavioural features whose standardised deviation from the
TRAINING distribution is at least ``z_min`` (default 2.0). If neither exists, the reason list
is empty and governance rule R4 forbids step-up or block without a human.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.ingestion import BEHAVIOUR_FEATURES, COUNTERPARTY_FEATURES


class ExplanationAgent:
    name = "explanation"

    def __init__(self, z_min: float = 2.0, top_k: int = 3):
        self.z_min, self.top_k = z_min, top_k
        self.cols: list[str] = []
        self.mu = self.sd = None

    def fit(self, X: pd.DataFrame) -> "ExplanationAgent":
        self.cols = [c for c in BEHAVIOUR_FEATURES + COUNTERPARTY_FEATURES if c in X.columns]
        M = X[self.cols].to_numpy(dtype=float)
        self.mu = M.mean(axis=0)
        self.sd = M.std(axis=0) + 1e-9
        return self

    def reasons(self, X: pd.DataFrame, rule_reasons: list[list[str]]) -> list[list[str]]:
        Z = np.abs((X[self.cols].to_numpy(dtype=float) - self.mu) / self.sd)
        out = []
        for i in range(len(Z)):
            z = Z[i]
            top = np.argsort(-z)[: self.top_k]
            feats = [f"{self.cols[j]}(z={z[j]:.1f})" for j in top if z[j] >= self.z_min]
            out.append(list(rule_reasons[i]) + feats)
        return out
