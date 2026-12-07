"""Shared steps for every experiment: load data, fit models once per (dataset, seed), cache scores.

Cache layout (results/processed/<dataset>/seed<k>/):
  system.joblib    fitted GovernedSystem (agents, orchestrator, thresholds, costs)
  baselines.joblib fitted single-model baselines (LR, RF, HGB, IF)
  arrays.npz       validation/test labels, amounts, days, agent and baseline scores, reason flags
  meta.json        dataset hash, split cut times, tuning logs, selected hyperparameters
Every later experiment reads this cache, so all experiments use identical fitted models.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.models import tune  # noqa: E402
from src.agents.orchestrator import Orchestrator  # noqa: E402
from src.data.registry import load_dataset  # noqa: E402
from src.pipeline.stream import AGENTS, agent_scores, build_system, prepare  # noqa: E402
from src.utils.config import REPO_ROOT, file_sha256, load_config  # noqa: E402

BASELINES = ("logistic_regression", "random_forest", "hgb", "isolation_forest")


def parse_args(desc: str) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "default.yaml"))
    ap.add_argument("--datasets", nargs="+", default=["ieee_cis", "paysim"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--nrows", type=int, default=None, help="read only the first N rows (debug)")
    ap.add_argument("--data-path", default=None, help="override dataset path (e.g. test fixture)")
    ap.add_argument("--results-dir", default=None)
    return ap.parse_args()


def setup(args) -> tuple[dict, Path, list[int]]:
    cfg = load_config(args.config)
    results = Path(args.results_dir) if args.results_dir else REPO_ROOT / cfg["experiment"]["results_dir"]
    seeds = args.seeds if args.seeds is not None else cfg["experiment"]["seeds"]
    return cfg, results, seeds


def cache_dir(results: Path, ds: str, seed: int) -> Path:
    return results / "processed" / ds / f"seed{seed}"


def selected_params(results: Path, ds: str, cfg: dict) -> dict | None:
    meta = cache_dir(results, ds, cfg["tuning"]["tune_on_seed"]) / "meta.json"
    if meta.exists():
        return json.loads(meta.read_text())["selected_params"]
    return None


def fit_and_cache(ds_name: str, cfg: dict, seed: int, results: Path, nrows=None, data_path=None,
                  force: bool = False) -> Path:
    out = cache_dir(results, ds_name, seed)
    if (out / "arrays.npz").exists() and not force:
        return out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ds = load_dataset(ds_name, cfg, nrows=nrows, path_override=data_path)
    prep = prepare(ds, cfg, seed)
    tune_seed = cfg["tuning"]["tune_on_seed"]
    fixed = None if seed == tune_seed else selected_params(results, ds_name, cfg)
    if seed != tune_seed and fixed is None:
        raise RuntimeError(f"Run seed {tune_seed} first: hyperparameters are selected on that seed.")

    tr, va, te = prep.train_fit, prep.split.val, prep.split.test
    Xtr, Xva, Xte = prep.X.iloc[tr], prep.X.iloc[va], prep.X.iloc[te]
    ytr, yva = prep.y[tr], prep.y[va]
    base = {}
    for name in BASELINES:
        base[name] = tune(name, cfg["tuning"][name if name != "hgb" else "hgb"], Xtr, ytr, Xva, yva, seed,
                          (fixed or {}).get(name))
    sys_ = build_system(prep, cfg, seed, models={"hgb": base["hgb"], "isolation_forest": base["isolation_forest"]})

    S_val, r_val = agent_scores(sys_, prep, va)
    S_te, r_te = agent_scores(sys_, prep, te)
    arrays = {
        "val_idx": va, "test_idx": te, "y_val": yva, "y_test": prep.y[te],
        "a_val": prep.a[va], "a_test": prep.a[te], "day_val": prep.day[va], "day_test": prep.day[te],
        "S_val": S_val, "S_test": S_te,
        "has_reasons_val": np.array([len(r) > 0 for r in r_val]),
        "has_reasons_test": np.array([len(r) > 0 for r in r_te]),
        "window_id_test": np.concatenate([np.full(len(w), k) for k, w in enumerate(prep.split.test_windows)]),
        "a_train": prep.a[prep.split.train],
    }
    for name, m in base.items():
        arrays[f"base_{name}_val"] = m.score(Xva)
        arrays[f"base_{name}_test"] = m.score(Xte)
    np.savez_compressed(out / "arrays.npz", **arrays)
    joblib.dump(sys_, out / "system.joblib", compress=3)
    joblib.dump(base, out / "baselines.joblib", compress=3)
    src = ds.source_path
    meta = {
        "dataset": ds_name, "seed": seed, "rows": int(len(ds.df)), "fraud_rate": ds.fraud_rate,
        "source_path": src, "source_sha256": file_sha256(src) if src and Path(src).exists() else None,
        "n_train_total": int(len(prep.split.train)), "n_train_fit": int(len(tr)), "n_val": int(len(va)),
        "n_test": int(len(te)), "cut_times_hours": prep.split.cut_times,
        "fraud_rate_train": float(prep.y[prep.split.train].mean()), "fraud_rate_val": float(yva.mean()),
        "fraud_rate_test": float(prep.y[te].mean()),
        "cost_unit_median_train_amount": prep.cost_unit, "daily_volume_train": prep.daily_volume,
        "budget_per_day": sys_.budget_per_day, "thresholds": sys_.thresholds.as_dict(),
        "orchestrator": sys_.orchestrator.coefficients,
        "selected_params": {n: m.params for n, m in base.items()},
        "val_prauc": {n: m.val_prauc for n, m in base.items()},
        "tuning_logs": {n: m.tuning_log for n, m in base.items()},
        "feature_columns": list(prep.X.columns), "fit_seconds": time.time() - t0,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=float))
    return out


def load_cache(results: Path, ds: str, seed: int):
    d = cache_dir(results, ds, seed)
    arr = dict(np.load(d / "arrays.npz", allow_pickle=False))
    sys_ = joblib.load(d / "system.joblib")
    meta = json.loads((d / "meta.json").read_text())
    return sys_, arr, meta


def refit_orchestrator(sys_, S_val, y_val, keep: list[int]) -> Orchestrator:
    """Orchestrator over a subset of agents (ablation / single-model baselines), fitted on validation."""
    names = [AGENTS[k] for k in keep] if max(keep) < len(AGENTS) else [f"agent{k}" for k in keep]
    return Orchestrator(names).fit(S_val[:, keep], y_val)


def save_json(obj, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float))
    return path


def per_window(res, arr: dict, sys_) -> dict:
    """Per test window: PR-AUC on p, realised cost per 1000 (cost units), harmful autonomous actions."""
    from src.evaluation.metrics import detection_metrics, harmful_autonomous

    y, a = arr["y_test"][: len(res.final)], arr["a_test"][: len(res.final)]
    wid = arr["window_id_test"][: len(res.final)]
    rc = sys_.costs.realised(res.final, y, a) / sys_.costs.unit
    haa = harmful_autonomous(res.final, y, a, sys_.thresholds.a_max)
    out = {}
    for w in np.unique(wid):
        m = wid == w
        out[int(w)] = {"pr_auc": detection_metrics(y[m], res.p[m])["pr_auc"] if y[m].sum() else None,
                       "cost_per_1000_units": float(rc[m].mean() * 1000), "haa": int(haa[m].sum()),
                       "n": int(m.sum())}
    return out
