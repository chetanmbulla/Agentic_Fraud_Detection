"""Ablation: remove each detection agent (H4) and each governance rule (component contribution, H5 for R5).

Agent removal refits the orchestrator and the validation thresholds without that agent.
Rule removal runs the governed system with one rule switched off.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import fit_and_cache, load_cache, parse_args, per_window, save_json, setup  # noqa: E402
from src.agents.orchestrator import Orchestrator  # noqa: E402
from src.evaluation.metrics import decision_metrics, detection_metrics  # noqa: E402
from src.governance.policy import ALL_RULES  # noqa: E402
from src.pipeline.stream import AGENTS, run_stream, thresholds_from_validation  # noqa: E402
from src.utils.config import RunTracker  # noqa: E402


def summarise(res, arr, sys_):
    y, a, day = arr["y_test"], arr["a_test"], arr["day_test"]
    d = decision_metrics(res, y, a, day, sys_.costs, sys_.thresholds.a_max)
    return {"pr_auc": detection_metrics(y, res.p)["pr_auc"],
            "cost_per_1000_in_units": d["cost_per_1000_in_units"], "haa_count": d["haa_count"],
            "fraud_caught_share": d["fraud_caught_share"], "analyst_load_mean": d["analyst_load_mean"],
            "share_block": d["share_block"], "override_rate": d["override_rate"],
            "per_window": per_window(res, arr, sys_)}


def main():
    args = parse_args(__doc__)
    cfg, results, seeds = setup(args)
    index = {}
    for ds in args.datasets:
        for seed in seeds:
            fit_and_cache(ds, cfg, seed, results, args.nrows, args.data_path)
            sys_, arr, meta = load_cache(results, ds, seed)
            tracker = RunTracker(results, "ablation", cfg, seed, ds, meta["source_sha256"])
            S, Sv, a, day, has = arr["S_test"], arr["S_val"], arr["a_test"], arr["day_test"], arr["has_reasons_test"]
            full = run_stream(sys_, S, a, day, has, governed=True)
            tracker.log_metrics(summarise(full, arr, sys_), "full")
            for k, name in enumerate(AGENTS):
                keep = [j for j in range(len(AGENTS)) if j != k]
                orch = Orchestrator([AGENTS[j] for j in keep]).fit(Sv[:, keep], arr["y_val"])
                p_val, _ = orch.combine(Sv[:, keep], np.ones((len(Sv), len(keep))))
                thr = thresholds_from_validation(p_val, arr["y_val"], arr["a_train"], cfg["governance"])
                sys_k = replace(sys_, orchestrator=orch, thresholds=thr, p_val=p_val)
                res = run_stream(sys_k, S[:, keep], a, day, has, governed=True)
                tracker.log_metrics(summarise(res, arr, sys_k), f"without_agent_{name}")
                print(f"[{ds} seed {seed}] without {name}: PR-AUC={tracker.record['metrics'][f'without_agent_{name}']['pr_auc']:.4f}")
            for r in ALL_RULES:
                rules = tuple(x for x in ALL_RULES if x != r)
                res = run_stream(sys_, S, a, day, has, governed=True, rules=rules)
                tracker.log_metrics(summarise(res, arr, sys_), f"without_rule_{r}")
            index.setdefault(ds, {})[seed] = str(tracker.save())
    save_json(index, results / "metrics" / "ablation_index.json")


if __name__ == "__main__":
    main()
