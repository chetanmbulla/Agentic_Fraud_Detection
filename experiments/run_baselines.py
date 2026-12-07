"""Single-model baselines with the same cost rule and analyst budget (no governance rules).

Baselines: logistic regression, random forest, gradient boosting (HGB), isolation forest, rules only.
Each baseline's score is calibrated on the validation period with the same orchestrator code,
then decisions use the cost rule of Eq. 5.3 and the budget of Eq. 5.5.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import BASELINES, fit_and_cache, load_cache, parse_args, per_window, save_json, setup  # noqa: E402
from src.agents.orchestrator import Orchestrator  # noqa: E402
from src.evaluation.metrics import (bootstrap_prauc_ci, best_f1_threshold, decision_metrics,  # noqa: E402
                                    detection_metrics)
from src.pipeline.stream import run_stream  # noqa: E402
from src.utils.config import RunTracker  # noqa: E402


def baseline_scores(arr: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = {n: (arr[f"base_{n}_val"], arr[f"base_{n}_test"]) for n in BASELINES}
    out["rules_only"] = (arr["S_val"][:, 2], arr["S_test"][:, 2])
    return out


def run_single(sys_, name, s_val, s_te, arr):
    logit = ("supervised",) if name in ("hgb", "random_forest", "logistic_regression") else ()
    orch = Orchestrator(["supervised" if logit else name], logit_agents=logit).fit(s_val[:, None], arr["y_val"])
    sys_b = replace(sys_, orchestrator=orch)
    res = run_stream(sys_b, s_te[:, None], arr["a_test"], arr["day_test"], arr["has_reasons_test"], governed=False)
    p_val, _ = orch.combine(s_val[:, None], np.ones((len(s_val), 1)))
    return res, best_f1_threshold(arr["y_val"], p_val)


def main():
    args = parse_args(__doc__)
    cfg, results, seeds = setup(args)
    index = {}
    for ds in args.datasets:
        for seed in seeds:
            fit_and_cache(ds, cfg, seed, results, args.nrows, args.data_path)
            sys_, arr, meta = load_cache(results, ds, seed)
            tracker = RunTracker(results, "baselines", cfg, seed, ds, meta["source_sha256"])
            y, a, day = arr["y_test"], arr["a_test"], arr["day_test"]
            for name, (s_val, s_te) in baseline_scores(arr).items():
                res, thr = run_single(sys_, name, s_val, s_te, arr)
                det = detection_metrics(y, res.p, thr)
                det["pr_auc_ci95"] = bootstrap_prauc_ci(y, res.p, cfg["tuning"]["bootstrap_resamples"], seed)
                tracker.log_metrics({"detection": det,
                                     "decision": decision_metrics(res, y, a, day, sys_.costs, sys_.thresholds.a_max),
                                     "per_window": per_window(res, arr, sys_),
                                     "selected_params": meta["selected_params"].get(name)}, name)
                print(f"[{ds} seed {seed}] {name:20s} PR-AUC={det['pr_auc']:.4f}")
            index.setdefault(ds, {})[seed] = str(tracker.save())
    save_json(index, results / "metrics" / "baselines_index.json")


if __name__ == "__main__":
    main()
