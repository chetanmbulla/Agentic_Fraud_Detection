"""Governance policy R1-R5: the admissible action set (Eq. 5.4).

Rules only REMOVE actions. Hold (HD) is never removed by R1-R5. R6 (budget) lives in
budget.py and R7 (audit) in ledger.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.governance.costs import AP, BL, HD, SU

ALL_RULES = ("R1", "R2", "R3", "R4", "R5", "R6", "R7")


@dataclass
class Thresholds:
    tau_block: float
    tau_u: float
    tau_low: float
    a_max: float
    k_min: int = 2
    restricted_tau_low_factor: float = 0.5

    def as_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class PolicyResult:
    mask: np.ndarray                     # n x 4 admissible actions
    active: dict = field(default_factory=dict)  # rule -> boolean array, condition active


def admissible(p, u, a, n_healthy, has_reasons, drift, thr: Thresholds,
               rules: tuple[str, ...] = ALL_RULES) -> PolicyResult:
    p = np.atleast_1d(np.asarray(p, float)); u = np.atleast_1d(np.asarray(u, float))
    a = np.atleast_1d(np.asarray(a, float)); n_healthy = np.atleast_1d(n_healthy)
    has_reasons = np.atleast_1d(has_reasons).astype(bool); drift = np.atleast_1d(drift).astype(bool)
    n = len(p)
    M = np.ones((n, 4), dtype=bool)
    act = {}
    tau_low = np.full(n, thr.tau_low)
    if "R5" in rules:
        act["R5"] = drift.copy()
        M[drift, BL] = False
        tau_low = np.where(drift, thr.tau_low * thr.restricted_tau_low_factor, tau_low)
    if "R2" in rules:
        c = (p < thr.tau_block) | (u > thr.tau_u)
        act["R2"] = c
        M[c, BL] = False
    if "R3" in rules:
        c = (a > thr.a_max) & (p >= tau_low)
        act["R3"] = c
        M[c, AP] = False
    if "R4" in rules:
        c = ~has_reasons
        act["R4"] = c
        M[c, SU] = False
        M[c, BL] = False
    if "R1" in rules:
        c = n_healthy < thr.k_min
        act["R1"] = c
        M[c, :] = False
        M[c, SU] = True
        M[c, HD] = True
    M[:, HD] = True
    return PolicyResult(M, act)
