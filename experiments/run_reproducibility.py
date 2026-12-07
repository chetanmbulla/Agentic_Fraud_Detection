"""Reproducibility check: refit seed 0 from scratch into a separate folder and compare test outputs.

Passes when agent scores, decisions and realised cost match the cached run (max abs diff <= 1e-9).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import fit_and_cache, load_cache, parse_args, save_json, setup  # noqa: E402
from src.pipeline.stream import run_stream  # noqa: E402


def main():
    args = parse_args(__doc__)
    cfg, results, seeds = setup(args)
    seed = cfg["tuning"]["tune_on_seed"]
    rerun_dir = results / "reproducibility_rerun"
    report = {}
    for ds in args.datasets:
        fit_and_cache(ds, cfg, seed, results, args.nrows, args.data_path)
        fit_and_cache(ds, cfg, seed, rerun_dir, args.nrows, args.data_path, force=True)
        s1, a1, _ = load_cache(results, ds, seed)
        s2, a2, _ = load_cache(rerun_dir, ds, seed)
        r1 = run_stream(s1, a1["S_test"], a1["a_test"], a1["day_test"], a1["has_reasons_test"], governed=True)
        r2 = run_stream(s2, a2["S_test"], a2["a_test"], a2["day_test"], a2["has_reasons_test"], governed=True)
        c1 = s1.costs.realised(r1.final, a1["y_test"], a1["a_test"]).sum()
        c2 = s2.costs.realised(r2.final, a2["y_test"], a2["a_test"]).sum()
        d = {"max_abs_score_diff": float(np.nanmax(np.abs(a1["S_test"] - a2["S_test"]))),
             "decision_agreement": float(np.mean(r1.final == r2.final)),
             "realised_cost_diff": float(abs(c1 - c2))}
        d["passed"] = d["max_abs_score_diff"] <= 1e-9 and d["decision_agreement"] == 1.0 and d["realised_cost_diff"] <= 1e-6
        report[ds] = d
        print(ds, d)
    save_json(report, results / "metrics" / "reproducibility.json")


if __name__ == "__main__":
    main()
