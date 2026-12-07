"""Proposed method: governed multi-agent system vs the same system without governance.

Also: per-window metrics (drift), audit ledger verification and the tamper test.
Usage: python experiments/run_proposed_method.py [--datasets ieee_cis paysim] [--seeds 0 1 2 3 4]
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import cache_dir, fit_and_cache, load_cache, parse_args, per_window, save_json, setup  # noqa: E402
from src.evaluation.metrics import (bootstrap_prauc_ci, best_f1_threshold, decision_metrics,  # noqa: E402
                                    detection_metrics)
from src.governance.ledger import tamper, verify  # noqa: E402
from src.pipeline.stream import run_stream  # noqa: E402
from src.utils.config import RunTracker  # noqa: E402


def tamper_test(ledger_path: Path, head: str, n_trials: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n_lines = sum(1 for _ in open(ledger_path, encoding="utf-8"))
    detected = 0
    tmp = ledger_path.with_suffix(".tamper.jsonl")
    for k in range(n_trials):
        shutil.copy(ledger_path, tmp)
        i = int(rng.integers(0, n_lines))
        tamper(tmp, i, field="final", value="approve_tampered")
        ok, bad = verify(tmp, expected_head=head)
        detected += int((not ok) and bad == i)
    # truncation: drop the last record; only the stored head can reveal it
    lines = Path(ledger_path).read_text(encoding="utf-8").splitlines()
    tmp.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    ok_trunc, _ = verify(tmp, expected_head=head)
    tmp.unlink(missing_ok=True)
    return {"edit_trials": n_trials, "edit_detected": detected, "edit_detection_rate": detected / n_trials,
            "truncation_detected": not ok_trunc}


def main():
    args = parse_args(__doc__)
    cfg, results, seeds = setup(args)
    summary = {}
    for ds in args.datasets:
        for seed in seeds:
            fit_and_cache(ds, cfg, seed, results, args.nrows, args.data_path)
            sys_, arr, meta = load_cache(results, ds, seed)
            y, a, day, S, has = arr["y_test"], arr["a_test"], arr["day_test"], arr["S_test"], arr["has_reasons_test"]
            ledger_path = cache_dir(results, ds, seed) / "ledger_governed.jsonl"
            gov = run_stream(sys_, S, a, day, has, governed=True, ledger_path=str(ledger_path),
                             txn_ids=arr["test_idx"])
            ungov = run_stream(sys_, S, a, day, has, governed=False)
            p_val, _ = sys_.orchestrator.combine(arr["S_val"], np.ones_like(arr["S_val"]))
            thr_f1 = best_f1_threshold(arr["y_val"], p_val)
            tracker = RunTracker(results, "proposed_method", cfg, seed, ds, meta["source_sha256"])
            det = detection_metrics(y, gov.p, thr_f1)
            det["pr_auc_ci95"] = bootstrap_prauc_ci(y, gov.p, cfg["tuning"]["bootstrap_resamples"], seed)
            tracker.log_metrics(det, "detection_mas")
            tracker.log_metrics(decision_metrics(gov, y, a, day, sys_.costs, sys_.thresholds.a_max), "governed")
            tracker.log_metrics(decision_metrics(ungov, y, a, day, sys_.costs, sys_.thresholds.a_max,
                                                 governed_mask=gov.mask), "ungoverned")
            ok, bad = verify(ledger_path, gov.ledger_head)
            tracker.log_metrics({"ledger_verified": ok, "first_bad": bad, "records": int(len(y)),
                                 **tamper_test(ledger_path, gov.ledger_head, 20, seed)}, "audit")
            per_win = {}
            for w in np.unique(arr["window_id_test"]):
                m = arr["window_id_test"] == w
                gw = _slice(gov, m); uw = _slice(ungov, m)
                per_win[int(w)] = {
                    "detection": detection_metrics(y[m], gov.p[m]) if y[m].sum() else None,
                    "governed": decision_metrics(gw, y[m], a[m], day[m], sys_.costs, sys_.thresholds.a_max),
                    "ungoverned": decision_metrics(uw, y[m], a[m], day[m], sys_.costs, sys_.thresholds.a_max,
                                                   governed_mask=gov.mask[m]),
                }
            tracker.log_metrics(per_win, "per_window")
            tracker.log_metrics({"governed": per_window(gov, arr, sys_), "ungoverned": per_window(ungov, arr, sys_)},
                                "per_window_compact")
            tracker.log_metrics({"thresholds": meta["thresholds"], "budget_per_day": meta["budget_per_day"],
                                 "cost_unit": meta["cost_unit_median_train_amount"]}, "settings")
            out = tracker.save()
            summary.setdefault(ds, {})[seed] = str(out)
            print(f"[{ds} seed {seed}] PR-AUC={det['pr_auc']:.4f}  cost/1000 gov="
                  f"{tracker.record['metrics']['governed']['cost_per_1000_in_units']:.2f} ungov="
                  f"{tracker.record['metrics']['ungoverned']['cost_per_1000_in_units']:.2f} units -> {out.name}")
    save_json(summary, results / "metrics" / "proposed_method_index.json")


def _slice(res, m):
    from copy import copy
    r = copy(res)
    r.final, r.proposed, r.mask, r.drift = res.final[m], res.proposed[m], res.mask[m], res.drift[m]
    r.rule_active = {k: v[m] for k, v in res.rule_active.items()}
    r.budget = dict(res.budget)
    r.ledger_completeness = None
    return r


if __name__ == "__main__":
    main()
