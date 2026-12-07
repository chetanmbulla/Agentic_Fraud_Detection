"""Expected and realised costs of the four actions (Eq. 5.3).

Actions: 0 = approve (AP), 1 = step-up (SU), 2 = hold for review (HD), 3 = block (BL).
Cost parameters are multiples of the cost unit m (median training amount), except the
dimensionless kappa, rho and q.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

AP, SU, HD, BL = 0, 1, 2, 3
ACTIONS = ("approve", "step_up", "hold", "block")


@dataclass
class CostModel:
    unit: float
    review_cost: float
    stepup_cost: float
    fp_fixed_cost: float
    fp_amount_share: float
    stepup_stop_rate: float
    analyst_accuracy: float

    @classmethod
    def from_config(cls, ccfg: dict, unit: float) -> "CostModel":
        return cls(unit=float(unit), **{k: float(v) for k, v in ccfg.items()})

    @property
    def c_r(self) -> float:
        return self.review_cost * self.unit

    @property
    def c_s(self) -> float:
        return self.stepup_cost * self.unit

    def c_fp(self, a: np.ndarray) -> np.ndarray:
        return self.fp_fixed_cost * self.unit + self.fp_amount_share * a

    def expected(self, p: np.ndarray, a: np.ndarray) -> np.ndarray:
        """n x 4 matrix of expected costs given probability p and amount a."""
        p = np.asarray(p, float); a = np.asarray(a, float)
        cfp = self.c_fp(a); q = self.analyst_accuracy; rho = self.stepup_stop_rate
        C = np.empty((len(p), 4))
        C[:, AP] = p * a
        C[:, SU] = self.c_s + (1 - rho) * p * a
        C[:, HD] = self.c_r + (1 - q) * (p * a + (1 - p) * cfp)
        C[:, BL] = (1 - p) * cfp
        return C

    def realised(self, actions: np.ndarray, y: np.ndarray, a: np.ndarray) -> np.ndarray:
        """Cost of the chosen action given the TRUE label (expectation over step-up/analyst outcomes)."""
        y = np.asarray(y, float); a = np.asarray(a, float); cfp = self.c_fp(a)
        q = self.analyst_accuracy; rho = self.stepup_stop_rate
        out = np.empty(len(actions))
        m = actions == AP; out[m] = y[m] * a[m]
        m = actions == SU; out[m] = self.c_s + (1 - rho) * y[m] * a[m]
        m = actions == HD; out[m] = self.c_r + (1 - q) * (y[m] * a[m] + (1 - y[m]) * cfp[m])
        m = actions == BL; out[m] = (1 - y[m]) * cfp[m]
        return out
