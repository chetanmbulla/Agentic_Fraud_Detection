"""Drift monitor: population stability index of the probability stream (Eq. 5.7)."""
from __future__ import annotations

import numpy as np

EPS = 1e-6


def psi(expected_share: np.ndarray, observed_share: np.ndarray) -> float:
    e = np.clip(expected_share, EPS, None)
    o = np.clip(observed_share, EPS, None)
    return float(np.sum((o - e) * np.log(o / e)))


class DriftMonitor:
    name = "drift_monitor"

    def __init__(self, reference_scores: np.ndarray, window: int, bins: int = 10,
                 threshold: float = 0.2, recompute_every: int | None = None):
        qs = np.quantile(reference_scores, np.linspace(0, 1, bins + 1)[1:-1])
        self.edges = np.unique(qs)
        self.expected = np.bincount(np.searchsorted(self.edges, reference_scores, side="right"),
                                    minlength=len(self.edges) + 1) / len(reference_scores)
        self.window = max(int(window), 10)
        self.buf = np.empty(self.window)
        self.n = 0
        self.threshold = threshold
        self.every = max(int(recompute_every or self.window // 10), 1)
        self.flag = 0
        self.last_psi = 0.0

    def update(self, p: float) -> int:
        self.buf[self.n % self.window] = p
        self.n += 1
        if self.n >= self.window and self.n % self.every == 0:
            obs = np.bincount(np.searchsorted(self.edges, self.buf, side="right"),
                              minlength=len(self.edges) + 1) / self.window
            self.last_psi = psi(self.expected, obs)
            self.flag = int(self.last_psi > self.threshold)
        return self.flag
