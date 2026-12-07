"""Resolve a dataset name to a loaded canonical Dataset using the config paths."""
from __future__ import annotations

from pathlib import Path

from src.data.loaders import Dataset, load_ieee_cis, load_paysim
from src.utils.config import REPO_ROOT


def load_dataset(name: str, cfg: dict, nrows: int | None = None, path_override: str | None = None) -> Dataset:
    dcfg = cfg["datasets"]
    if name == "paysim":
        path = path_override or str(REPO_ROOT / dcfg["paysim"]["path"])
        _require(path, "PaySim CSV (Kaggle: ealaxi/paysim1)")
        return load_paysim(path, dcfg["paysim"]["exclude_columns"], nrows=nrows)
    if name == "ieee_cis":
        tp = path_override or str(REPO_ROOT / dcfg["ieee_cis"]["transaction_path"])
        ip = str(REPO_ROOT / dcfg["ieee_cis"]["identity_path"])
        _require(tp, "IEEE-CIS train_transaction.csv (Kaggle competition: ieee-fraud-detection)")
        return load_ieee_cis(tp, ip if Path(ip).exists() else None, dcfg["ieee_cis"]["max_v_columns"], nrows=nrows)
    raise ValueError(f"unknown dataset {name}")


def _require(path: str, what: str) -> None:
    if not Path(path).exists():
        raise FileNotFoundError(f"{what} not found at {path}. See data/README.md for where to place it.")
