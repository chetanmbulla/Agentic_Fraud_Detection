"""Sensitivity: one parameter at a time, governed system, all other settings at their defaults."""
from __future__ import annotations

import copy
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import fit_and_cache, load_cache, parse_args, save_json, setup  # noqa: E402
from src.evaluation.metrics import decision_metrics  # noqa: E402
from src.governance.costs import CostModel  # noqa: E402
from src.pipeline.stream import run_stream, thresholds_from_validation  # noqa: E402
from src.utils.config import RunTracker  # noqa: E402

GRID = {
    ("costs", "review_cost"): [0.1, 0.25, 0.5],
    ("costs", "analyst_accuracy"): [0.90, 0.95, 0.99],
    ("costs", "stepup_stop_rate"): [0.5, 0.7, 0.9],
    ("governance", "budget_share_of_daily_volume"): [0.0025, 0.005, 0.01],
    ("governance", "tau_u"): [0.3, 0.5, 0.7],
    ("governance", "tau_block_min_val_precision"): [0.8, 0.9, 0.95],
    ("governance", "drift_psi_threshold"): [0.1, 0.2, 0.3],
}


def variant(sys_, arr, meta, cfg, section, key, value):
    c = copy.deepcopy(cfg)
    c[section][key] = value
    p_val = sys_.p_val
    thr = thresholds_from_validation(p_val, arr["y_val"], arr["a_train"], c["governance"])
    costs = CostModel.from_config(c["costs"], sys_.costs.unit)
    B = c["governance"]["budget_share_of_daily_volume"] * sys_.expected_daily_volume
    return replace(sys_, thresholds=thr, costs=costs, budget_per_day=B, gcfg=c["governance"]), costs


def main():
    args = parse_args(__doc__)
    cfg, results, seeds = setup(args)
    index = {}
    for ds in args.datasets:
        for seed in seeds:
            fit_and_cache(ds, cfg, seed, results, args.nrows, args.data_path)
            sys_, arr, meta = load_cache(results, ds, seed)
            y, a, day, S, has = arr["y_test"], arr["a_test"], arr["day_test"], arr["S_test"], arr["has_reasons_test"]
            tracker = RunTracker(results, "sensitivity", cfg, seed, ds, meta["source_sha256"])
            out = []
            for (section, key), values in GRID.items():
                for v in values:
                    sys_v, costs_v = variant(sys_, arr, meta, cfg, section, key, v)
                    res = run_stream(sys_v, S, a, day, has, governed=True)
                    d = decision_metrics(res, y, a, day, costs_v, sys_v.thresholds.a_max)
                    out.append({"parameter": f"{section}.{key}", "value": v,
                                **{k: d[k] for k in ("cost_per_1000_in_units", "haa_count", "fraud_caught_share",
                                                     "analyst_load_mean", "share_block", "share_hold",
                                                     "drift_flag_share")}})
            tracker.log_metrics({"grid": out})
            index.setdefault(ds, {})[seed] = str(tracker.save())
            print(f"[{ds} seed {seed}] sensitivity: {len(out)} variants")
    save_json(index, results / "metrics" / "sensitivity_index.json")


if __name__ == "__main__":
    main()
