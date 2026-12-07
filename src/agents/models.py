"""Scoring models: the supervised agent, the anomaly agent and the single-model baselines.

All models get the same tuning budget (6 configurations, chosen on validation PR-AUC)
and the same training rows. Nothing here sees validation or test labels except the
validation PR-AUC used for model selection.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MAX_HGB_CATEGORIES = 250


def to_numeric(X: pd.DataFrame, fill: float | None = None) -> np.ndarray:
    """Categories -> integer codes (missing = -1); optional NaN fill. Returns float32 matrix."""
    cols = []
    for c in X.columns:
        s = X[c]
        if isinstance(s.dtype, pd.CategoricalDtype):
            cols.append(s.cat.codes.to_numpy().astype(np.float32))
        else:
            cols.append(s.to_numpy(dtype=np.float32, na_value=np.nan))
    M = np.column_stack(cols).astype(np.float32)
    if fill is not None:
        M = np.where(np.isnan(M), fill, M)
    return M


def hgb_frame(X: pd.DataFrame) -> pd.DataFrame:
    """HGB accepts pandas categoricals natively up to 255 levels; larger ones become codes."""
    X = X.copy()
    for c in X.columns:
        if isinstance(X[c].dtype, pd.CategoricalDtype) and len(X[c].cat.categories) > MAX_HGB_CATEGORIES:
            X[c] = X[c].cat.codes.astype(np.float32)
    return X


@dataclass
class TunedModel:
    name: str
    model: object
    params: dict
    val_prauc: float
    tuning_log: list
    kind: str  # "supervised" or "anomaly"

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return _score(self.name, self.model, X)

    def score_one(self, x_row: pd.DataFrame) -> float:
        return float(self.score(x_row)[0])


def _score(name: str, model, X: pd.DataFrame) -> np.ndarray:
    if name == "hgb":
        return model.predict_proba(hgb_frame(X))[:, 1]
    if name == "random_forest":
        return model.predict_proba(to_numeric(X, fill=-999.0))[:, 1]
    if name == "logistic_regression":
        return model.predict_proba(X)[:, 1]
    if name == "isolation_forest":
        iso, ref = model
        raw = -iso.score_samples(to_numeric(X, fill=-999.0))   # higher = more anomalous
        return np.searchsorted(ref, raw, side="right") / len(ref)  # empirical CDF on training scores
    raise ValueError(name)


def _fit(name: str, params: dict, X: pd.DataFrame, y: np.ndarray, seed: int):
    if name == "hgb":
        m = HistGradientBoostingClassifier(max_iter=params["max_iter"], learning_rate=params["learning_rate"],
                                           max_leaf_nodes=params["max_leaf_nodes"], early_stopping=False,
                                           categorical_features="from_dtype", class_weight="balanced",
                                           random_state=seed)
        return m.fit(hgb_frame(X), y)
    if name == "random_forest":
        m = RandomForestClassifier(n_estimators=params["n_estimators"], max_depth=params["max_depth"],
                                   min_samples_leaf=params["min_samples_leaf"], class_weight="balanced_subsample",
                                   max_samples=params.get("max_samples"), n_jobs=-1, random_state=seed)
        return m.fit(to_numeric(X, fill=-999.0), y)
    if name == "logistic_regression":
        num = [c for c in X.columns if not isinstance(X[c].dtype, pd.CategoricalDtype)]
        cat = [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]
        pre = ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                              ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=30))]), cat),
        ])
        m = Pipeline([("pre", pre), ("lr", LogisticRegression(C=params["C"], class_weight="balanced",
                                                             max_iter=2000))])
        return m.fit(X, y)
    if name == "isolation_forest":
        Xn = to_numeric(X, fill=-999.0)
        iso = IsolationForest(n_estimators=params["n_estimators"], max_samples=min(params["max_samples"], len(Xn)),
                              random_state=seed, n_jobs=-1).fit(Xn)
        ref = np.sort(-iso.score_samples(Xn))
        return (iso, ref)
    raise ValueError(name)


def grid(name: str, tcfg: dict) -> list[dict]:
    if name == "hgb":
        return [{"learning_rate": lr, "max_leaf_nodes": ml, "max_iter": tcfg["max_iter"]}
                for lr, ml in itertools.product(tcfg["learning_rate"], tcfg["max_leaf_nodes"])]
    if name == "random_forest":
        return [{"max_depth": d, "min_samples_leaf": l, "n_estimators": tcfg["n_estimators"],
                 "max_samples": tcfg.get("max_samples")}
                for d, l in itertools.product(tcfg["max_depth"], tcfg["min_samples_leaf"])]
    if name == "logistic_regression":
        return [{"C": c} for c in tcfg["C"]]
    if name == "isolation_forest":
        return [{"n_estimators": n, "max_samples": s}
                for n, s in itertools.product(tcfg["n_estimators"], tcfg["max_samples"])]
    raise ValueError(name)


def tune(name: str, tcfg: dict, Xtr: pd.DataFrame, ytr: np.ndarray, Xva: pd.DataFrame, yva: np.ndarray,
         seed: int, fixed_params: dict | None = None) -> TunedModel:
    """Fit every configuration in the grid; keep the best by validation PR-AUC.

    With ``fixed_params`` only that configuration is fitted (refit of a configuration
    selected earlier on seed ``tune_on_seed``).
    """
    best, log = None, []
    for params in ([fixed_params] if fixed_params else grid(name, tcfg)):
        # Unsupervised: the anomaly model never sees labels when it is fitted.
        model = _fit(name, params, Xtr, ytr, seed)
        s = _score(name, model, Xva)
        ap = float(average_precision_score(yva, s))
        log.append({"params": params, "val_prauc": ap})
        if best is None or ap > best[2]:
            best = (params, model, ap)
    kind = "anomaly" if name == "isolation_forest" else "supervised"
    return TunedModel(name, best[1], best[0], best[2], log, kind)
