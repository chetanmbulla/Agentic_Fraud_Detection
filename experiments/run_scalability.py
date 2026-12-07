"""Latency and scalability (H2).

1. Single-transaction path (OnlineRunner): every agent, governance and audit per transaction,
   timed with perf_counter on the first N test transactions; governance+audit overhead reported
   separately. Also checks that its decisions equal the batch path on the same rows.
2. Governance loop throughput versus stream length.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import cache_dir, fit_and_cache, load_cache, parse_args, save_json, setup  # noqa: E402
from src.data.registry import load_dataset  # noqa: E402
from src.evaluation.metrics import latency_summary  # noqa: E402
from src.pipeline.stream import OnlineRunner, Prepared, prepare, run_stream  # noqa: E402
from src.utils.config import RunTracker  # noqa: E402


def main():
    args = parse_args(__doc__)
    cfg, results, seeds = setup(args)
    lcfg = cfg["latency"]
    index = {}
    seed = seeds[0]
    for ds_name in args.datasets:
        fit_and_cache(ds_name, cfg, seed, results, args.nrows, args.data_path)
        sys_, arr, meta = load_cache(results, ds_name, seed)
        ds = load_dataset(ds_name, cfg, nrows=args.nrows, path_override=args.data_path)
        prep: Prepared = prepare(ds, cfg, seed)
        start = int(arr["test_idx"][0])
        n = min(lcfg["n_transactions"] + lcfg["warmup"], len(arr["test_idx"]))
        runner = OnlineRunner(sys_, prep, start, str(cache_dir(results, ds_name, seed) / "ledger_online.jsonl"))
        acts, tot, gov = [], [], []
        for i in range(start, start + n):
            act, t_all, t_gov = runner.process_one(i)
            acts.append(act); tot.append(t_all); gov.append(t_gov)
        w = lcfg["warmup"]
        batch = run_stream(sys_, arr["S_test"][:n], arr["a_test"][:n], arr["day_test"][:n],
                           arr["has_reasons_test"][:n], governed=True)
        same = float(np.mean(np.array(acts) == batch.final))
        sizes = [s for s in (10_000, 50_000, 100_000, len(arr["y_test"])) if s <= len(arr["y_test"])]
        thr = []
        for s in sorted(set(sizes)):
            r = run_stream(sys_, arr["S_test"][:s], arr["a_test"][:s], arr["day_test"][:s],
                           arr["has_reasons_test"][:s], governed=True,
                           ledger_path=str(cache_dir(results, ds_name, seed) / "ledger_scal.jsonl"))
            thr.append({"rows": s, "seconds": r.governance_seconds, "tps": s / r.governance_seconds})
        tracker = RunTracker(results, "scalability", cfg, seed, ds_name, meta["source_sha256"])
        tracker.log_metrics({"end_to_end": latency_summary(np.array(tot[w:])),
                             "governance_overhead": latency_summary(np.array(gov[w:])),
                             "h2_target_ms": cfg["experiment"]["h2_latency_p95_ms"],
                             "online_vs_batch_decision_agreement": same,
                             "governance_throughput": thr})
        index[ds_name] = str(tracker.save())
        m = tracker.record["metrics"]
        print(f"[{ds_name}] end-to-end p95={m['end_to_end']['p95_ms']:.2f} ms, governance p95="
              f"{m['governance_overhead']['p95_ms']:.3f} ms, online=batch on {same:.3%} of rows")
    save_json(index, results / "metrics" / "scalability_index.json")


if __name__ == "__main__":
    main()
