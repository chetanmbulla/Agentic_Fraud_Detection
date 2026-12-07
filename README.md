# research-experiment-evaluation

Code for the paper *A Governance-Based Multi-Agent Systems Architecture for Agentic Artificial
Intelligence–Driven Fraud Detection and Real-Time Transaction Monitoring in the Finance Domain*.

**Status:** implementation complete and tested (Phase 6). **No experiment on real data has been
run yet**; every result is *Not Measured* until `run_all_experiments.py` is executed on the two
datasets (Phase 7). The files under `tests/` and `src/data/fixture.py` use small generated test
fixtures that show the code runs; their numbers say nothing about fraud detection.

## What the system does

Detection agents (gradient boosting, isolation forest, expert rules) score every transaction. An
orchestrator combines the scores into a calibrated probability and proposes the cheapest of four
actions: approve, step-up, hold for an analyst, or block. A governance agent then applies policy
rules R1–R7 at run time, enforces a daily analyst budget through a dual price, and writes every
decision to a SHA-256 hash-chained audit ledger before release.

| Manuscript element | Code |
| --- | --- |
| Ingestion agent (features) | `src/features/ingestion.py` |
| Supervised / anomaly agents, baselines, tuning | `src/agents/models.py` |
| Rule agent | `src/agents/rules.py` |
| Explanation agent | `src/agents/explanation.py` |
| Eq. 5.2 combination and disagreement | `src/agents/orchestrator.py` |
| Eq. 5.3 action costs | `src/governance/costs.py` |
| Eq. 5.4 admissible actions (R1–R5) | `src/governance/policy.py` |
| Eq. 5.5 analyst budget, dual price (R6) | `src/governance/budget.py` |
| Eq. 5.6 audit ledger (R7) | `src/governance/ledger.py` |
| Eq. 5.7 drift flag | `src/agents/drift_monitor.py` |
| Section 5.8 faults and metrics | `src/evaluation/faults.py`, `src/evaluation/metrics.py` |
| Statistical tests | `src/evaluation/stats.py` |
| Algorithm 1 (batch and single-transaction paths) | `src/pipeline/stream.py` |
| Optional LLM narrative agent (disabled) | `src/llm/narrative.py` |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                                   # 30 tests, about 10 s
# place the datasets as described in data/README.md, then:
python experiments/run_all_experiments.py             # both datasets, seeds 0-4
```

Useful options for every script: `--datasets ieee_cis paysim`, `--seeds 0 1 2 3 4`,
`--nrows N` (debug on the first N rows), `--results-dir DIR`.

Smoke test on generated fixture data (about 1 minute):

```bash
python -c "from src.data.fixture import make_paysim_like_csv as m; m('/tmp/ps.csv', n=30000)"
python experiments/run_all_experiments.py --datasets paysim --seeds 0 1 --data-path /tmp/ps.csv --results-dir /tmp/smoke
```

## Experiments

| Script | Protocol category | Output |
| --- | --- | --- |
| `run_proposed_method.py` | Proposed method, governed vs ungoverned, per-window (drift), audit and tamper tests | `results/raw/proposed_method-*.json` |
| `run_baselines.py` | Baseline comparison (LR, RF, HGB, IF, rules) | `results/raw/baselines-*.json` |
| `run_ablation.py` | Component contribution and ablation (each agent, each rule) | `results/raw/ablation-*.json` |
| `run_robustness.py` | Robustness: agent fault injection, 2 targets × 4 rates × 5 modes | `results/raw/robustness-*.json` |
| `run_sensitivity.py` | Sensitivity: 7 parameters, one at a time | `results/raw/sensitivity-*.json` |
| `run_scalability.py` | Latency (single-transaction path) and throughput | `results/raw/scalability-*.json` |
| `run_reproducibility.py` | Fresh refit of seed 0 compared with the cached run | `results/metrics/reproducibility.json` |
| `run_statistical_tests.py` | H1–H5 tests | `results/statistical_tests/hypothesis_tests.json` |
| `make_tables_figures.py` | Tables (CSV, XLSX, LaTeX) and figures (PNG 300 dpi, PDF, SVG) | `results/tables`, `results/figures` |

Every run writes a JSON record with experiment ID, timestamp, dataset SHA-256, full configuration,
seed, library versions, hardware and git commit (if under version control).

## Settings

All settings are in `configs/default.yaml` (recommended values approved on 2026-12-07). Thresholds
are fitted on the validation period only. See `docs/experimental_protocol.md` for the full list of
assumptions and why each value was chosen.

## Data licences

* **IEEE-CIS Fraud Detection** (Vesta / IEEE-CIS, Kaggle 2019): competition rules allow
  non-commercial research use; the data and models trained on it may not be redistributed.
  This repository contains neither. Download it yourself after accepting the rules.
* **PaySim** (Lopez-Rojas et al., Kaggle `ealaxi/paysim1`): simulated data; check the licence on
  the Kaggle page before redistribution. Findings on PaySim are labelled "on simulated data".

## Licence

Code: choose a licence before release (MIT suggested). Not yet decided by the authors.
