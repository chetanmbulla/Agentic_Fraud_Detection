"""Hypothesis tests H1-H5 from the saved run records (results/raw/*.json via the index files).

Pairing units (see src/evaluation/stats.py for the power note):
  H1, H2-cost, H4, H5: (seed x test window) blocks
  H3: (seed x fault rate x fault mode) blocks, per fault target
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import parse_args, save_json, setup  # noqa: E402
from src.evaluation.stats import friedman_nemenyi, holm, wilcoxon_paired  # noqa: E402

SINGLE = ("logistic_regression", "random_forest", "hgb", "isolation_forest", "rules_only")


def load_index(results: Path, name: str) -> dict:
    p = results / "metrics" / f"{name}_index.json"
    if not p.exists():
        return {}
    idx = json.loads(p.read_text())
    return {ds: {int(s): json.loads(Path(f).read_text()) for s, f in v.items()} if isinstance(v, dict) else
            json.loads(Path(v).read_text()) for ds, v in idx.items()}


def blocks(per_window: dict, key: str) -> list:
    return [per_window[w][key] for w in sorted(per_window, key=int)]


def main():
    args = parse_args(__doc__)
    cfg, results, _ = setup(args)
    alpha = cfg["experiment"]["alpha"]; margin = cfg["experiment"]["h1_noninferiority_margin_prauc"]
    prop, base = load_index(results, "proposed_method"), load_index(results, "baselines")
    abl, rob, scal = load_index(results, "ablation"), load_index(results, "robustness"), load_index(results, "scalability")
    out = {}
    for ds in prop:
        seeds = sorted(prop[ds])
        r = {}
        # ---- H1: MAS non-inferior on PR-AUC vs the best single model (chosen by validation PR-AUC, seed 0)
        meta_val = base[ds][seeds[0]]["metrics"] if ds in base else None
        if meta_val:
            best = max(("logistic_regression", "random_forest", "hgb", "isolation_forest"),
                       key=lambda n: _val_prauc(results, ds, seeds[0], n))
            mas_pr, b_pr, mas_c, b_c = [], [], [], []
            for s in seeds:
                pw_m = prop[ds][s]["metrics"]["per_window_compact"]["governed"]
                pw_b = base[ds][s]["metrics"][best]["per_window"]
                for w in sorted(pw_m, key=int):
                    if pw_m[w]["pr_auc"] is None:
                        continue
                    mas_pr.append(pw_m[w]["pr_auc"]); b_pr.append(pw_b[w]["pr_auc"])
                    mas_c.append(pw_m[w]["cost_per_1000_units"]); b_c.append(pw_b[w]["cost_per_1000_units"])
            r["H1"] = {"best_single_model_by_validation": best, "margin": margin,
                       "prauc_noninferiority": wilcoxon_paired(np.array(mas_pr) + margin, b_pr, "greater"),
                       "cost_lower": wilcoxon_paired(mas_c, b_c, "less")}
            # Friedman across all methods on PR-AUC (blocks = seed x window)
            names = list(SINGLE) + ["mas"]
            M = []
            for s in seeds:
                pw_m = prop[ds][s]["metrics"]["per_window_compact"]["governed"]
                for w in sorted(pw_m, key=int):
                    if pw_m[w]["pr_auc"] is None:
                        continue
                    M.append([base[ds][s]["metrics"][n]["per_window"][w]["pr_auc"] for n in SINGLE] + [pw_m[w]["pr_auc"]])
            if len(M) >= 2:
                r["friedman_prauc"] = friedman_nemenyi(np.array(M), names, alpha)
        # ---- H2: governance effect on realised cost (two-sided) + latency vs target
        g_c, u_c = [], []
        for s in seeds:
            pw = prop[ds][s]["metrics"]["per_window_compact"]
            g_c += blocks(pw["governed"], "cost_per_1000_units"); u_c += blocks(pw["ungoverned"], "cost_per_1000_units")
        r["H2"] = {"cost_governed_vs_ungoverned": wilcoxon_paired(g_c, u_c, "two-sided"),
                   "note": "PR-AUC is identical by construction: governance changes actions, not the probability p."}
        if ds in scal:
            m = scal[ds]["metrics"]
            r["H2"]["governance_overhead_p95_ms"] = m["governance_overhead"]["p95_ms"]
            r["H2"]["target_ms"] = cfg["experiment"]["h2_latency_p95_ms"]
            r["H2"]["latency_target_met"] = m["governance_overhead"]["p95_ms"] < cfg["experiment"]["h2_latency_p95_ms"]
        # ---- H3: harmful autonomous actions under faults
        if ds in rob:
            h3 = {}
            for target in ("all", "supervised"):
                g, u = [], []
                for s in sorted(rob[ds]):
                    for run in rob[ds][s]["metrics"]["runs"]:
                        if run["target"] == target:
                            g.append(run["governed"]["haa_count"]); u.append(run["ungoverned"]["haa_count"])
                h3[target] = wilcoxon_paired(g, u, "less")
                h3[target]["total_haa_governed"] = int(np.sum(g)); h3[target]["total_haa_ungoverned"] = int(np.sum(u))
                h3[target]["pooled_containment_rate"] = (1 - np.sum(g) / np.sum(u)) if np.sum(u) else None
            h3["holm"] = holm({t: h3[t]["p_value"] for t in ("all", "supervised")}, alpha)
            r["H3"] = h3
        # ---- H4: removing each agent raises cost; H5: R5 lowers cost in later windows
        if ds in abl:
            h4 = {}
            for agent in ("supervised", "anomaly", "rule"):
                full, wo = [], []
                for s in sorted(abl[ds]):
                    m = abl[ds][s]["metrics"]
                    full += blocks(m["full"]["per_window"], "cost_per_1000_units")
                    wo += blocks(m[f"without_agent_{agent}"]["per_window"], "cost_per_1000_units")
                h4[agent] = wilcoxon_paired(wo, full, "greater")
            h4["holm"] = holm({k: h4[k]["p_value"] for k in ("supervised", "anomaly", "rule")}, alpha)
            r["H4"] = h4
            with_r5, without_r5 = [], []
            for s in sorted(abl[ds]):
                m = abl[ds][s]["metrics"]
                ws = sorted(m["full"]["per_window"], key=int)[len(m["full"]["per_window"]) // 2:]
                with_r5 += [m["full"]["per_window"][w]["cost_per_1000_units"] for w in ws]
                without_r5 += [m["without_rule_R5"]["per_window"][w]["cost_per_1000_units"] for w in ws]
            r["H5"] = wilcoxon_paired(with_r5, without_r5, "less")
            r["H5"]["windows"] = "later half of the test period"
        out[ds] = r
    save_json(out, results / "statistical_tests" / "hypothesis_tests.json")
    print(json.dumps(out, indent=1, default=float)[:3000])


def _val_prauc(results: Path, ds: str, seed: int, name: str) -> float:
    meta = json.loads((results / "processed" / ds / f"seed{seed}" / "meta.json").read_text())
    return meta["val_prauc"][name]


if __name__ == "__main__":
    main()
