"""Dataset loaders that map PaySim and IEEE-CIS onto one canonical schema.

Canonical columns
-----------------
time          float, hours since the start of the dataset (monotone after sorting)
account       str, the paying account (PaySim: nameOrig; IEEE-CIS: card1|addr1|P_emaildomain proxy)
counterparty  str or None, the receiving account (PaySim: nameDest; IEEE-CIS: not available)
amount        float
label         int, 1 = fraud
txn_type      category
plus dataset-specific static feature columns listed in ``Dataset.static_num`` / ``static_cat``.

Leakage controls
----------------
* PaySim balance columns and ``isFlaggedFraud`` are never loaded (see configs/default.yaml).
* No label-derived or post-event column is used as a feature.
* IEEE-CIS V-column selection uses missing rates on the training period only (no labels).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Dataset:
    name: str
    df: pd.DataFrame
    static_num: list[str] = field(default_factory=list)
    static_cat: list[str] = field(default_factory=list)
    has_counterparty: bool = False
    source_path: str | None = None

    @property
    def fraud_rate(self) -> float:
        return float(self.df["label"].mean())


# --------------------------------------------------------------------------- PaySim
PAYSIM_COLUMNS = ["step", "type", "amount", "nameOrig", "nameDest", "isFraud"]


def load_paysim(path: str, exclude_columns: list[str] | None = None, nrows: int | None = None) -> Dataset:
    """Load PaySim without the leaking balance columns or the simulator flag."""
    exclude = set(exclude_columns or [])
    usecols = [c for c in PAYSIM_COLUMNS if c not in exclude]
    df = pd.read_csv(path, usecols=usecols, nrows=nrows,
                     dtype={"step": np.int32, "type": "category", "amount": np.float64,
                            "nameOrig": str, "nameDest": str, "isFraud": np.int8})
    out = pd.DataFrame({
        "time": df["step"].astype(np.float64),
        "account": df["nameOrig"].values,
        "counterparty": df["nameDest"].values,
        "amount": df["amount"].values,
        "label": df["isFraud"].astype(np.int8).values,
        "txn_type": df["type"].astype("category").values,
    })
    # Static, non-leaking: whether the receiver is a merchant (documented PaySim convention).
    out["dest_is_merchant"] = out["counterparty"].str.startswith("M").astype(np.int8)
    out = _sort_by_time(out)
    return Dataset("paysim", out, static_num=["dest_is_merchant"], static_cat=["txn_type"],
                   has_counterparty=True, source_path=str(path))


# --------------------------------------------------------------------------- IEEE-CIS
IEEE_BASE_NUM = (["TransactionAmt", "card1", "card2", "card3", "card5", "addr1", "addr2", "dist1", "dist2"]
                 + [f"C{i}" for i in range(1, 15)] + [f"D{i}" for i in range(1, 16)])
IEEE_BASE_CAT = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"] + [f"M{i}" for i in range(1, 10)]
IEEE_ID_NUM = [f"id_{i:02d}" for i in range(1, 12)]
IEEE_ID_CAT = ["DeviceType"] + [f"id_{i}" for i in (12, 15, 16, 28, 29, 31, 35, 36, 37, 38)]


def load_ieee_cis(transaction_path: str, identity_path: str | None = None, max_v_columns: int = 60,
                  train_share_for_selection: float = 0.6, nrows: int | None = None) -> Dataset:
    """Load IEEE-CIS train_transaction (+ identity) onto the canonical schema."""
    header = pd.read_csv(transaction_path, nrows=0).columns
    v_cols = [c for c in header if c.startswith("V")]
    usecols = ["TransactionID", "isFraud", "TransactionDT"] + [c for c in IEEE_BASE_NUM + IEEE_BASE_CAT if c in header]
    dtypes = {c: np.float32 for c in IEEE_BASE_NUM + v_cols}
    dtypes.update({c: "category" for c in IEEE_BASE_CAT})
    tx = pd.read_csv(transaction_path, usecols=usecols + v_cols, dtype=dtypes, nrows=nrows)
    tx = tx.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)

    # V-column selection: lowest missing rate on the training period only (no labels used).
    n_sel = int(len(tx) * train_share_for_selection)
    miss = tx.loc[: n_sel - 1, v_cols].isna().mean().sort_values(kind="mergesort")
    keep_v = list(miss.index[:max_v_columns])
    tx = tx.drop(columns=[c for c in v_cols if c not in keep_v])

    id_num, id_cat = [], []
    if identity_path:
        ih = pd.read_csv(identity_path, nrows=0).columns
        id_num = [c for c in IEEE_ID_NUM if c in ih]
        id_cat = [c for c in IEEE_ID_CAT if c in ih]
        idf = pd.read_csv(identity_path, usecols=["TransactionID"] + id_num + id_cat,
                          dtype={**{c: np.float32 for c in id_num}, **{c: "category" for c in id_cat}})
        tx = tx.merge(idf, on="TransactionID", how="left")

    acct = (tx["card1"].astype("Int64").astype(str) + "|" + tx["addr1"].astype("Int64").astype(str)
            + "|" + tx["P_emaildomain"].astype(str))
    out = pd.DataFrame({
        "time": tx["TransactionDT"].astype(np.float64) / 3600.0,
        "account": acct.values,
        "counterparty": None,
        "amount": tx["TransactionAmt"].astype(np.float64).values,
        "label": tx["isFraud"].astype(np.int8).values,
        "txn_type": tx["ProductCD"].astype("category").values,
    })
    num_cols = [c for c in IEEE_BASE_NUM if c in tx.columns and c != "TransactionAmt"] + keep_v + id_num
    cat_cols = [c for c in IEEE_BASE_CAT if c in tx.columns and c != "ProductCD"] + id_cat
    for c in num_cols:
        out[c] = tx[c].values
    for c in cat_cols:
        out[c] = tx[c].astype("category").values
    out = _sort_by_time(out)
    return Dataset("ieee_cis", out, static_num=num_cols, static_cat=["txn_type"] + cat_cols,
                   has_counterparty=False, source_path=str(transaction_path))


# --------------------------------------------------------------------------- splits
def _sort_by_time(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values("time", kind="mergesort").reset_index(drop=True)


@dataclass
class TemporalSplit:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    test_windows: list[np.ndarray]
    cut_times: tuple[float, float]


def temporal_split(df: pd.DataFrame, train: float = 0.6, val: float = 0.2, n_windows: int = 4) -> TemporalSplit:
    """Split by time. Rows sharing a timestamp always fall in the same split."""
    t = df["time"].to_numpy()
    n = len(t)
    t1 = t[int(n * train) - 1]
    t2 = t[int(n * (train + val)) - 1]
    idx = np.arange(n)
    tr, va, te = idx[t <= t1], idx[(t > t1) & (t <= t2)], idx[t > t2]
    if len(va) == 0 or len(te) == 0:
        raise ValueError("Temporal split produced an empty validation or test set; check time column.")
    windows = [w for w in np.array_split(te, n_windows) if len(w)]
    return TemporalSplit(tr, va, te, windows, (float(t1), float(t2)))


def downsample_train(train_idx: np.ndarray, labels: np.ndarray, max_rows: int | None, seed: int) -> np.ndarray:
    """Keep every fraud; sample legitimate rows so the training set has at most ``max_rows`` rows.

    Applied to TRAINING data only. Returned indices stay in time order.
    """
    if not max_rows or len(train_idx) <= max_rows:
        return train_idx
    rng = np.random.default_rng(seed)
    y = labels[train_idx]
    pos = train_idx[y == 1]
    neg = train_idx[y == 0]
    n_neg = max(max_rows - len(pos), 0)
    neg = rng.choice(neg, size=min(n_neg, len(neg)), replace=False)
    return np.sort(np.concatenate([pos, neg]))


def daily_volume(df: pd.DataFrame, idx: np.ndarray) -> float:
    """Mean number of transactions per 24-hour day over the given rows."""
    days = np.floor(df["time"].to_numpy()[idx] / 24.0)
    return float(pd.Series(days).value_counts().mean())
