"""Generate every table (CSV, XLSX, LaTeX) and figure (PNG 300 dpi, PDF, SVG) from saved results only.

Numbers are aggregated as mean +/- SD over seeds (n stated in each table). Nothing is typed by hand.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import load_cache, parse_args, setup  # noqa: E402
from experiments.run_baselines import baseline_scores, run_single  # noqa: E402
from experiments.run_statistical_tests import load_index  # noqa: E402
from src.pipeline.stream import run_stream  # noqa: E402

# Validated reference categorical palette (dataviz skill, light mode), fixed order per method.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6b6b6b"]
METHODS = [("logistic_regression", "Logistic regression"), ("random_forest", "Random forest"),
           ("hgb", "Gradient boosting"), ("isolation_forest", "Isolation forest"), ("rules_only", "Rules only"),
           ("mas_ungoverned", "MAS, ungoverned"), ("mas_governed", "MAS, governed")]
# The proposed system takes slot 1 and its ungoverned twin slot 2; baselines follow in fixed order.
COLOR = {"mas_governed": PALETTE[0], "mas_ungoverned": PALETTE[1], "logistic_regression": PALETTE[2],
         "random_forest": PALETTE[3], "hgb": PALETTE[4], "isolation_forest": PALETTE[5], "rules_only": PALETTE[6]}
MARK = dict(zip([k for k, _ in METHODS], ["o", "s", "^", "D", "v", "P", "X"]))
DS_LABEL = {"ieee_cis": "IEEE-CIS", "paysim": "PaySim (simulated)"}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 2})


def ms(vals, fmt="{:.4f}"):
    v = np.array([x for x in vals if x is not None], float)
    if not len(v):
        return "N/A"
    return (fmt + " ± " + fmt).format(v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0)


def export(df: pd.DataFrame, name: str, out: Path, caption: str):
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{name}.csv", index=False)
    df.to_excel(out / f"{name}.xlsx", index=False)
    (out / f"{name}.tex").write_text(df.to_latex(index=False, caption=caption, label=f"tab:{name}",
                                                 escape=True), encoding="utf-8")


def savefig(fig, name: str, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / f"{name}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args(__doc__)
    cfg, results, _ = setup(args)
    T, F = results / "tables", results / "figures"
    prop, base, abl = load_index(results, "proposed_method"), load_index(results, "baselines"), load_index(results, "ablation")
    rob, sens, scal = load_index(results, "robustness"), load_index(results, "sensitivity"), load_index(results, "scalability")

    # ---- Table: dataset characteristics
    rows = []
    for ds in prop:
        s0 = sorted(prop[ds])[0]
        meta = json.loads((results / "processed" / ds / f"seed{s0}" / "meta.json").read_text())
        rows.append({"Dataset": DS_LABEL.get(ds, ds), "Rows": meta["rows"], "Train (fit)": meta["n_train_fit"],
                     "Validation": meta["n_val"], "Test": meta["n_test"],
                     "Fraud % train": round(100 * meta["fraud_rate_train"], 3),
                     "Fraud % val": round(100 * meta["fraud_rate_val"], 3),
                     "Fraud % test": round(100 * meta["fraud_rate_test"], 3),
                     "Cost unit (median amount)": round(meta["cost_unit_median_train_amount"], 2),
                     "Reviews per day (B)": round(meta["budget_per_day"], 1),
                     "tau_block": round(meta["thresholds"]["tau_block"], 4),
                     "tau_low": round(meta["thresholds"]["tau_low"], 4),
                     "A_max": round(meta["thresholds"]["a_max"], 2)})
    if rows:
        export(pd.DataFrame(rows), "table_datasets", T, "Dataset characteristics and settings derived from training/validation data.")

    # ---- Table: method comparison
    rows = []
    for ds in prop:
        seeds = sorted(prop[ds])
        for key, label in METHODS:
            if key.startswith("mas"):
                part = "governed" if key == "mas_governed" else "ungoverned"
                det = [prop[ds][s]["metrics"]["detection_mas"] for s in seeds]
                dec = [prop[ds][s]["metrics"][part] for s in seeds]
            else:
                if ds not in base:
                    continue
                det = [base[ds][s]["metrics"][key]["detection"] for s in seeds]
                dec = [base[ds][s]["metrics"][key]["decision"] for s in seeds]
            rows.append({"Dataset": DS_LABEL.get(ds, ds), "Method": label, "n seeds": len(seeds),
                         "PR-AUC": ms([d["pr_auc"] for d in det]),
                         "Recall @1% FPR": ms([d["recall_at_fpr_1pct"] for d in det]),
                         "F1 (fraud)": ms([d.get("f1_fraud_at_val_threshold") for d in det]),
                         "ROC-AUC": ms([d["roc_auc"] for d in det]),
                         "Cost per 1,000 (units)": ms([d["cost_per_1000_in_units"] for d in dec], "{:.2f}"),
                         "Fraud intercepted": ms([d["fraud_caught_share"] for d in dec], "{:.3f}"),
                         "Harmful autonomous actions": ms([d["haa_count"] for d in dec], "{:.1f}")})
    if rows:
        export(pd.DataFrame(rows), "table_method_comparison", T,
               "Test-period results, mean ± SD over seeds. Cost in multiples of the median training amount.")

    # ---- Table: governance metrics
    rows = []
    for ds in prop:
        seeds = sorted(prop[ds])
        for part in ("governed", "ungoverned"):
            dec = [prop[ds][s]["metrics"][part] for s in seeds]
            aud = [prop[ds][s]["metrics"]["audit"] for s in seeds]
            rows.append({"Dataset": DS_LABEL.get(ds, ds), "System": part,
                         "Policy-violation rate": ms([d["policy_violation_rate"] for d in dec]),
                         "Override rate": ms([d["override_rate"] for d in dec]),
                         "Analyst load (mean, ÷B)": ms([d["analyst_load_mean"] for d in dec], "{:.3f}"),
                         "Overflow cases": ms([d["overflow"] for d in dec], "{:.1f}"),
                         "Audit completeness": ms([d.get("audit_completeness") for d in dec]) if part == "governed" else "No ledger",
                         "Tamper edits detected": ms([a["edit_detection_rate"] for a in aud], "{:.3f}") if part == "governed" else "No ledger",
                         "Share blocked": ms([d["share_block"] for d in dec]),
                         "Share held": ms([d["share_hold"] for d in dec])})
    if rows:
        export(pd.DataFrame(rows), "table_governance", T, "Governance metrics on the test period, mean ± SD over seeds.")

    # ---- Table: ablation
    rows = []
    for ds in abl:
        seeds = sorted(abl[ds])
        variants = [k for k in abl[ds][seeds[0]]["metrics"] if k == "full" or k.startswith("without")]
        for v in variants:
            vals = [abl[ds][s]["metrics"][v] for s in seeds]
            rows.append({"Dataset": DS_LABEL.get(ds, ds), "Variant": v.replace("_", " "),
                         "PR-AUC": ms([x["pr_auc"] for x in vals]),
                         "Cost per 1,000 (units)": ms([x["cost_per_1000_in_units"] for x in vals], "{:.2f}"),
                         "Harmful autonomous actions": ms([x["haa_count"] for x in vals], "{:.1f}"),
                         "Fraud intercepted": ms([x["fraud_caught_share"] for x in vals], "{:.3f}"),
                         "Analyst load": ms([x["analyst_load_mean"] for x in vals], "{:.3f}")})
    if rows:
        export(pd.DataFrame(rows), "table_ablation", T, "Ablation, mean ± SD over seeds.")

    # ---- Table + figure: robustness
    rows = []
    for ds in rob:
        df = pd.DataFrame([{"seed": s, "target": r["target"], "rate": r["rate"], "mode": r["mode"],
                            "haa_gov": r["governed"]["haa_count"], "haa_ungov": r["ungoverned"]["haa_count"],
                            "cost_gov": r["governed"]["cost_per_1000_in_units"],
                            "cost_ungov": r["ungoverned"]["cost_per_1000_in_units"]}
                           for s in rob[ds] for r in rob[ds][s]["metrics"]["runs"]])
        g = df.groupby(["target", "mode"]).agg(haa_gov=("haa_gov", "sum"), haa_ungov=("haa_ungov", "sum"),
                                               cost_gov=("cost_gov", "mean"), cost_ungov=("cost_ungov", "mean")).reset_index()
        for _, r in g.iterrows():
            rows.append({"Dataset": DS_LABEL.get(ds, ds), "Faulty agents": r["target"], "Fault mode": r["mode"],
                         "HAA governed (sum)": int(r["haa_gov"]), "HAA ungoverned (sum)": int(r["haa_ungov"]),
                         "Containment rate": "N/A" if r["haa_ungov"] == 0 else f"{1 - r['haa_gov'] / r['haa_ungov']:.3f}",
                         "Cost governed": f"{r['cost_gov']:.2f}", "Cost ungoverned": f"{r['cost_ungov']:.2f}"})
        sub = df[df.target == "all"]
        modes = list(dict.fromkeys(sub["mode"]))
        fig, axes = plt.subplots(1, len(modes), figsize=(2.2 * len(modes), 2.4), sharey=True)
        for ax, mode in zip(np.atleast_1d(axes), modes):
            m = sub[sub["mode"] == mode].groupby("rate").agg(g=("haa_gov", "mean"), u=("haa_ungov", "mean"),
                                                            gs=("haa_gov", "std"), us=("haa_ungov", "std")).reset_index()
            ax.errorbar(m["rate"], m["u"], yerr=m["us"], color=COLOR["mas_ungoverned"], marker=MARK["mas_ungoverned"],
                        ms=5, capsize=2, label="Ungoverned")
            ax.errorbar(m["rate"], m["g"], yerr=m["gs"], color=COLOR["mas_governed"], marker=MARK["mas_governed"],
                        ms=5, capsize=2, label="Governed")
            ax.set_title(mode.replace("_", " "), fontsize=9); ax.set_xlabel("Fault rate")
        np.atleast_1d(axes)[0].set_ylabel("Harmful autonomous actions")
        np.atleast_1d(axes)[-1].legend(frameon=False, fontsize=8)
        fig.suptitle(f"{DS_LABEL.get(ds, ds)}: harmful autonomous actions under agent faults (mean ± SD over seeds)", fontsize=9, y=1.06)
        fig.tight_layout()
        savefig(fig, f"fig_faults_{ds}", F)
    if rows:
        export(pd.DataFrame(rows), "table_robustness", T, "Fault injection, summed over seeds and fault rates.")

    # ---- Table: sensitivity
    rows = []
    for ds in sens:
        df = pd.DataFrame([{**g} for s in sens[ds] for g in sens[ds][s]["metrics"]["grid"]])
        agg = df.groupby(["parameter", "value"]).agg(["mean", "std"]).reset_index()
        for _, r in agg.iterrows():
            rows.append({"Dataset": DS_LABEL.get(ds, ds), "Parameter": r[("parameter", "")], "Value": r[("value", "")],
                         "Cost per 1,000 (units)": f"{r[('cost_per_1000_in_units', 'mean')]:.2f} ± {r[('cost_per_1000_in_units', 'std')]:.2f}",
                         "Harmful autonomous actions": f"{r[('haa_count', 'mean')]:.1f}",
                         "Fraud intercepted": f"{r[('fraud_caught_share', 'mean')]:.3f}",
                         "Analyst load": f"{r[('analyst_load_mean', 'mean')]:.3f}"})
    if rows:
        export(pd.DataFrame(rows), "table_sensitivity", T, "One-at-a-time sensitivity, mean (± SD) over seeds.")

    # ---- Table: latency
    rows = []
    for ds, rec in scal.items():
        m = rec["metrics"]
        for part in ("end_to_end", "governance_overhead"):
            rows.append({"Dataset": DS_LABEL.get(ds, ds), "Path": part.replace("_", " "),
                         "p50 ms": round(m[part]["p50_ms"], 3), "p95 ms": round(m[part]["p95_ms"], 3),
                         "p99 ms": round(m[part]["p99_ms"], 3), "Throughput (tx/s)": round(m[part]["throughput_tps"], 1),
                         "n": m[part]["n"]})
    if rows:
        export(pd.DataFrame(rows), "table_latency", T, "Single-process CPU latency per transaction.")

    # ---- Figures: PR curves (first seed) and per-window PR-AUC
    for ds in prop:
        s0 = sorted(prop[ds])[0]
        sys_, arr, _ = load_cache(results, ds, s0)
        y = arr["y_test"]
        fig, ax = plt.subplots(figsize=(4.2, 3.4))
        for key, label in METHODS:
            if key == "mas_ungoverned":
                continue
            if key == "mas_governed":
                p = run_stream(sys_, arr["S_test"], arr["a_test"], arr["day_test"], arr["has_reasons_test"], True).p
                label = "MAS (governance does not change p)"
            else:
                sv, st = baseline_scores(arr)[key]
                p = run_single(sys_, key, sv, st, arr)[0].p
            pr, rc, _ = precision_recall_curve(y, p)
            ax.step(rc, pr, where="post", color=COLOR[key], label=label, linewidth=1.6)
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
        ax.set_title(f"{DS_LABEL.get(ds, ds)}: precision-recall, test period, seed {s0}", fontsize=9)
        ax.legend(frameon=False, fontsize=7)
        savefig(fig, f"fig_pr_curves_{ds}", F)

        if ds in base:
            seeds = sorted(prop[ds])
            fig, ax = plt.subplots(figsize=(4.2, 3.0))
            wins = sorted(prop[ds][seeds[0]]["metrics"]["per_window_compact"]["governed"], key=int)
            for key, label in METHODS:
                if key == "mas_ungoverned":
                    continue
                vals = np.array([[(prop[ds][s]["metrics"]["per_window_compact"]["governed"][w]["pr_auc"]
                                   if key == "mas_governed" else base[ds][s]["metrics"][key]["per_window"][w]["pr_auc"])
                                  or np.nan for w in wins] for s in seeds], float)
                ax.errorbar([int(w) + 1 for w in wins], np.nanmean(vals, 0), yerr=np.nanstd(vals, 0),
                            color=COLOR[key], marker=MARK[key], ms=5, capsize=2, label=label)
            ax.set_xlabel("Test window (time order)"); ax.set_ylabel("PR-AUC")
            ax.set_xticks([int(w) + 1 for w in wins])
            ax.set_title(f"{DS_LABEL.get(ds, ds)}: PR-AUC by later window (mean ± SD)", fontsize=9)
            ax.legend(frameon=False, fontsize=7, ncol=2)
            savefig(fig, f"fig_window_prauc_{ds}", F)

    # ---- Figure: budget sensitivity
    for ds in sens:
        df = pd.DataFrame([g for s in sens[ds] for g in sens[ds][s]["metrics"]["grid"]])
        d = df[df.parameter == "governance.budget_share_of_daily_volume"].groupby("value").agg(
            c=("cost_per_1000_in_units", "mean"), cs=("cost_per_1000_in_units", "std")).reset_index()
        if len(d):
            fig, ax = plt.subplots(figsize=(3.6, 2.8))
            ax.errorbar(100 * d["value"], d["c"], yerr=d["cs"], color=COLOR["mas_governed"], marker="o", capsize=2)
            ax.set_xlabel("Analyst budget (% of daily volume)"); ax.set_ylabel("Cost per 1,000 (units)")
            ax.set_title(f"{DS_LABEL.get(ds, ds)}: cost vs analyst budget", fontsize=9)
            savefig(fig, f"fig_budget_sensitivity_{ds}", F)
    print("tables ->", T, "\nfigures ->", F)


if __name__ == "__main__":
    main()
