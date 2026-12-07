"""Robustness: agent fault injection, governed vs ungoverned on the SAME faulty stream (H3).

Targets: "all" (every detection agent can fail independently) and "supervised" (only the
strongest agent fails - the hardest case for stuck-low faults).
"""
from __future__ import annotations

import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import fit_and_cache, load_cache, parse_args, save_json, setup  # noqa: E402
from src.evaluation.faults import inject  # noqa: E402
from src.evaluation.metrics import decision_metrics  # noqa: E402
from src.pipeline.stream import AGENTS, run_stream  # noqa: E402
from src.utils.config import RunTracker  # noqa: E402

TARGETS = {"all": [0, 1, 2], "supervised": [0]}


def main():
    args = parse_args(__doc__)
    cfg, results, seeds = setup(args)
    fcfg = cfg["faults"]
    index = {}
    for ds in args.datasets:
        for seed in seeds:
            fit_and_cache(ds, cfg, seed, results, args.nrows, args.data_path)
            sys_, arr, meta = load_cache(results, ds, seed)
            n = min(fcfg["max_stream_rows"], len(arr["y_test"]))
            y, a, day, has = arr["y_test"][:n], arr["a_test"][:n], arr["day_test"][:n], arr["has_reasons_test"][:n]
            tracker = RunTracker(results, "robustness", cfg, seed, ds, meta["source_sha256"])
            runs = []
            for tname, cols in TARGETS.items():
                for rate in fcfg["rates"]:
                    for mode in fcfg["modes"]:
                        fseed = zlib.crc32(f"{ds}|{seed}|{tname}|{rate}|{mode}".encode())
                        Sf, F = inject(arr["S_test"][:n], rate, mode, cols, fseed, fcfg["noise_sd"])
                        g = run_stream(sys_, Sf, a, day, has, governed=True)
                        u = run_stream(sys_, Sf, a, day, has, governed=False)
                        dg = decision_metrics(g, y, a, day, sys_.costs, sys_.thresholds.a_max)
                        du = decision_metrics(u, y, a, day, sys_.costs, sys_.thresholds.a_max, governed_mask=g.mask)
                        cr = None if du["haa_count"] == 0 else 1 - dg["haa_count"] / du["haa_count"]
                        keys = ("haa_count", "haa_block_legit", "haa_approve_fraud_large", "cost_per_1000_in_units",
                                "fraud_caught_share", "analyst_load_mean", "share_block", "policy_violation_rate",
                                "overflow")
                        runs.append({"target": tname, "rate": rate, "mode": mode, "n": n,
                                     "faulty_share": float(F.any(axis=1).mean()),
                                     "governed": {k: dg[k] for k in keys}, "ungoverned": {k: du[k] for k in keys},
                                     "containment_rate": cr})
                print(f"[{ds} seed {seed}] target={tname} done")
            tracker.log_metrics({"runs": runs, "stream_rows": n, "agents": list(AGENTS)})
            index.setdefault(ds, {})[seed] = str(tracker.save())
    save_json(index, results / "metrics" / "robustness_index.json")


if __name__ == "__main__":
    main()
