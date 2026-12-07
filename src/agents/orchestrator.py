"""Orchestrator: combines healthy agents' scores into one calibrated probability (Eq. 5.2).

Implementation note (to be reflected in the manuscript): each agent's transformed score is
centred on its validation mean, z_k = g_k(s_k) - mean_k, so that dropping an unhealthy agent
(h_k = 0) sets its term to the neutral value 0 rather than to an arbitrary score.
p = sigmoid(b0 + sum_k h_k * b_k * z_k);  u = max over healthy k of |q_k - p|, with q_k the agent's
own calibrated probability (manuscript Eq. 5.2 must be updated to use q_k instead of s_k).
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


def g_transform(S: np.ndarray, logit_cols: list[int]) -> np.ndarray:
    G = S.astype(float).copy()
    for j in logit_cols:
        s = np.clip(G[:, j], EPS, 1 - EPS)
        G[:, j] = np.log(s / (1 - s))
    return G


class Orchestrator:
    name = "orchestrator"

    def __init__(self, agent_names: list[str], logit_agents: tuple[str, ...] = ("supervised",)):
        self.agent_names = list(agent_names)
        self.logit_cols = [i for i, n in enumerate(agent_names) if n in logit_agents]
        self.center = None
        self.lr = None

    def fit(self, S_val: np.ndarray, y_val: np.ndarray) -> "Orchestrator":
        G = g_transform(S_val, self.logit_cols)
        self.center = G.mean(axis=0)
        Z = G - self.center
        self.lr = LogisticRegression(C=1.0, max_iter=1000).fit(Z, y_val)
        # Per-agent calibration (univariate), so that disagreement u compares probabilities on
        # one scale; raw agent scores (e.g. the anomaly CDF) are not probabilities.
        self.single = [LogisticRegression(C=1.0, max_iter=1000).fit(Z[:, [k]], y_val) for k in range(Z.shape[1])]
        return self

    def combine(self, S: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """S: n x K scores (NaN allowed where unhealthy); H: n x K health in {0,1}.

        p = calibrated combined probability; u = max over healthy agents of |q_k - p|, where q_k is
        agent k's own calibrated probability.
        """
        Hb = H.astype(bool)
        S_safe = np.where(Hb, np.nan_to_num(S, nan=0.0), 0.0)
        Z = g_transform(np.clip(S_safe, 0, 1), self.logit_cols) - self.center
        logit = self.lr.intercept_[0] + (Z * H) @ self.lr.coef_[0]
        p = 1.0 / (1.0 + np.exp(-logit))
        Q = np.column_stack([1.0 / (1.0 + np.exp(-(m.intercept_[0] + Z[:, k] * m.coef_[0, 0])))
                             for k, m in enumerate(self.single)]) if Z.shape[1] else np.zeros((len(p), 0))
        diff = np.where(Hb, np.abs(Q - p[:, None]), 0.0)
        u = diff.max(axis=1) if diff.shape[1] else np.zeros(len(p))
        return p, u

    @property
    def coefficients(self) -> dict:
        return {"intercept": float(self.lr.intercept_[0]),
                **{n: float(c) for n, c in zip(self.agent_names, self.lr.coef_[0])}}
