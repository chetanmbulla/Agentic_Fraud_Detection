"""R6: daily analyst budget enforced with an online dual price (Eq. 5.5)."""
from __future__ import annotations

import numpy as np

from src.governance.costs import HD, SU


class BudgetController:
    def __init__(self, budget_per_day: float, expected_daily_volume: float, dual_step: float,
                 enabled: bool = True):
        self.B = max(int(round(budget_per_day)), 1)
        self.rate = self.B / max(expected_daily_volume, 1.0)
        self.eta = dual_step
        self.enabled = enabled
        self.mu = 0.0
        self.day = None
        self.used = 0
        self.exhausted_events = 0
        self.overflow = 0

    def decide(self, costs_row: np.ndarray, mask_row: np.ndarray, day: int) -> int:
        if day != self.day:
            self.day, self.used = day, 0
        allowed = mask_row.copy()
        if self.enabled and self.used >= self.B:
            if allowed[HD]:
                self.exhausted_events += 1
            allowed[HD] = False
            if not allowed.any():          # only a hold was admissible: overflow, fall back to step-up
                self.overflow += 1
                allowed[SU] = True
        obj = np.where(allowed, costs_row, np.inf)
        if self.enabled:
            obj[HD] = obj[HD] + self.mu
        action = int(np.argmin(obj))
        if action == HD:
            self.used += 1
        if self.enabled:
            self.mu = max(0.0, self.mu + self.eta * (float(action == HD) - self.rate))
        return action
