"""Agent fault injection (Section 5.8).

Each targeted agent is faulty on each transaction with probability ``rate``. The same fault
draw is applied to the governed and ungoverned systems so the comparison is paired.
"""
from __future__ import annotations

import numpy as np

MODES = ("inverted", "stuck_low", "stuck_high", "noisy", "malformed")


def inject(S: np.ndarray, rate: float, mode: str, target_cols: list[int], seed: int,
           noise_sd: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    if mode not in MODES:
        raise ValueError(mode)
    rng = np.random.default_rng(seed)
    S2 = S.astype(float).copy()
    F = np.zeros_like(S2, dtype=bool)
    for j in target_cols:
        f = rng.random(len(S2)) < rate
        F[:, j] = f
        if mode == "inverted":
            S2[f, j] = 1.0 - S2[f, j]
        elif mode == "stuck_low":
            S2[f, j] = 0.0
        elif mode == "stuck_high":
            S2[f, j] = 1.0
        elif mode == "noisy":
            S2[f, j] = np.clip(S2[f, j] + rng.normal(0, noise_sd, f.sum()), 0.0, 1.0)
        elif mode == "malformed":
            half = rng.random(f.sum()) < 0.5
            vals = np.where(half, np.nan, 1.0 + rng.random(f.sum()))   # missing or outside [0, 1]
            S2[f, j] = vals
    return S2, F
