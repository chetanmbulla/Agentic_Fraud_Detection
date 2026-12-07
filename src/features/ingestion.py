"""Ingestion agent: causal, per-account sliding-window features.

Every feature for transaction t uses only transactions that came BEFORE t in time order
(strictly earlier rows in the sorted stream). The same ``IngestionAgent.update`` code is used
to build the training matrix (one pass over the whole stream) and in the single-transaction
latency path, so training and serving features are identical by construction.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

BEHAVIOUR_FEATURES = [
    "log_amount", "hour_of_day",
    "acct_cnt_w", "acct_sum_w", "acct_n_hist", "acct_mean_hist", "amt_ratio_hist",
    "acct_dt_last", "is_first_txn",
]
COUNTERPARTY_FEATURES = ["cp_in_cnt_w", "cp_in_sum_w", "cp_n_hist_in"]


class _Window:
    __slots__ = ("q", "s", "n_hist", "sum_hist", "last_t")

    def __init__(self):
        self.q: deque = deque()
        self.s = 0.0
        self.n_hist = 0
        self.sum_hist = 0.0
        self.last_t = None

    def evict(self, t: float, w: float) -> None:
        q = self.q
        while q and q[0][0] <= t - w:
            self.s -= q.popleft()[1]


class IngestionAgent:
    name = "ingestion"

    def __init__(self, window_hours: float = 24.0, use_counterparty: bool = False):
        self.w = float(window_hours)
        self.use_cp = use_counterparty
        self.acct: dict[str, _Window] = {}
        self.cp: dict[str, _Window] = {}

    @property
    def feature_names(self) -> list[str]:
        return BEHAVIOUR_FEATURES + (COUNTERPARTY_FEATURES if self.use_cp else [])

    def update(self, t: float, account: str, amount: float, counterparty: str | None = None) -> list[float]:
        """Return features for this transaction from past state, then add it to the state."""
        a = self.acct.get(account)
        if a is None:
            a = self.acct[account] = _Window()
        a.evict(t, self.w)
        if a.n_hist:
            mean_hist = a.sum_hist / a.n_hist
            ratio = amount / mean_hist if mean_hist > 0 else -1.0
            dt_last = t - a.last_t
            first = 0.0
        else:
            mean_hist, ratio, dt_last, first = -1.0, -1.0, -1.0, 1.0
        f = [float(np.log1p(amount)), float(t % 24.0), float(len(a.q)), a.s, float(a.n_hist),
             mean_hist, ratio, dt_last, first]
        if self.use_cp:
            c = self.cp.get(counterparty)
            if c is None:
                c = self.cp[counterparty] = _Window()
            c.evict(t, self.w)
            f += [float(len(c.q)), c.s, float(c.n_hist)]
            c.q.append((t, amount)); c.s += amount; c.n_hist += 1; c.sum_hist += amount; c.last_t = t
        a.q.append((t, amount)); a.s += amount; a.n_hist += 1; a.sum_hist += amount; a.last_t = t
        return f


def compute_features_streaming(df: pd.DataFrame, window_hours: float, use_counterparty: bool) -> tuple[pd.DataFrame, IngestionAgent]:
    """Reference implementation: one causal pass with the online agent (memory-heavy on millions of accounts)."""
    agent = IngestionAgent(window_hours, use_counterparty)
    t = df["time"].to_numpy()
    acc = df["account"].to_numpy()
    amt = df["amount"].to_numpy()
    cp = df["counterparty"].to_numpy() if use_counterparty else [None] * len(df)
    rows = [agent.update(t[i], acc[i], amt[i], cp[i]) for i in range(len(df))]
    feats = pd.DataFrame(np.asarray(rows, dtype=np.float64), columns=agent.feature_names, index=df.index)
    return feats, agent


def _group_window_stats(keys: np.ndarray, t: np.ndarray, amt: np.ndarray, w: float) -> dict[str, np.ndarray]:
    """Vectorised per-key history statistics, identical in definition to ``IngestionAgent.update``.

    Rows must already be in stream (time) order. For each row: number and sum of earlier rows of
    the same key with time > t - w, all-time count and sum of earlier rows, time of the previous row.
    """
    n = len(keys)
    gid = pd.factorize(keys, sort=False)[0].astype(np.int64)
    order = np.lexsort((np.arange(n), gid))            # by key, then stream position (time order kept)
    g, ts, am = gid[order], t[order], amt[order]
    start = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
    gstart = np.repeat(start, np.diff(np.r_[start, n]))
    pos = np.arange(n)
    n_hist = pos - gstart
    csum = np.r_[0.0, np.cumsum(am)]
    sum_hist = csum[pos] - csum[gstart]
    span = float(t.max() - t.min() + w + 1.0)
    comp = g * span + (ts - t.min())
    left = np.searchsorted(comp, comp - w, side="right")
    left = np.maximum(left, gstart)
    cnt_w = pos - left
    sum_w = csum[pos] - csum[left]
    prev_t = np.where(n_hist > 0, np.r_[np.nan, ts[:-1]], np.nan)
    out = {}
    for k, v in (("cnt_w", cnt_w), ("sum_w", sum_w), ("n_hist", n_hist), ("sum_hist", sum_hist), ("prev_t", prev_t)):
        r = np.empty(n, dtype=np.float64)
        r[order] = v
        out[k] = r
    return out


def compute_features(df: pd.DataFrame, window_hours: float, use_counterparty: bool) -> tuple[pd.DataFrame, None]:
    """Causal features for the whole time-sorted stream (vectorised; equals the streaming agent).

    ``tests/test_data.py`` checks equality with ``compute_features_streaming`` on fixture data.
    """
    t = df["time"].to_numpy(dtype=np.float64)
    amt = df["amount"].to_numpy(dtype=np.float64)
    a = _group_window_stats(df["account"].to_numpy(), t, amt, window_hours)
    has = a["n_hist"] > 0
    mean_hist = np.where(has, a["sum_hist"] / np.where(has, a["n_hist"], 1), -1.0)
    ratio = np.where(has & (mean_hist > 0), amt / np.where(mean_hist > 0, mean_hist, 1), -1.0)
    feats = {
        "log_amount": np.log1p(amt), "hour_of_day": t % 24.0,
        "acct_cnt_w": a["cnt_w"], "acct_sum_w": a["sum_w"], "acct_n_hist": a["n_hist"],
        "acct_mean_hist": mean_hist, "amt_ratio_hist": ratio,
        "acct_dt_last": np.where(has, t - a["prev_t"], -1.0), "is_first_txn": (~has).astype(np.float64),
    }
    if use_counterparty:
        c = _group_window_stats(df["counterparty"].to_numpy(), t, amt, window_hours)
        feats.update({"cp_in_cnt_w": c["cnt_w"], "cp_in_sum_w": c["sum_w"], "cp_n_hist_in": c["n_hist"]})
    cols = BEHAVIOUR_FEATURES + (COUNTERPARTY_FEATURES if use_counterparty else [])
    return pd.DataFrame({k: feats[k] for k in cols}, index=df.index), None


def build_model_frame(df: pd.DataFrame, behaviour: pd.DataFrame, static_num: list[str],
                      static_cat: list[str]) -> pd.DataFrame:
    """Join behavioural features with static dataset columns (categoricals kept as pandas category)."""
    X = behaviour.copy()
    for c in static_num:
        X[c] = df[c].astype(np.float32).values
    for c in static_cat:
        X[c] = df[c].astype("category").values
    return X
