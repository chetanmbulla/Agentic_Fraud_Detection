# Experimental protocol

Fixed before any run on real data (Phase 6, 2026-12-07). Changing any item after results are seen
must be recorded in `docs/results_interpretation.md` with the reason.

## Data and splits
* Datasets: IEEE-CIS (real) and PaySim (simulated; balance columns and `isFlaggedFraud` removed).
* Time-ordered split 60 / 20 / 20 (train / validation / test); test cut into 4 consecutive windows.
* Training negatives downsampled to at most 1,000,000 rows (all frauds kept) on the training period only.
* Hyperparameters chosen once on seed 0 by validation PR-AUC (6 configurations per model);
  seeds 0–4 refit the chosen configuration. Validation data also fit the orchestrator and every
  threshold. The test period is used only for reporting.

## Methods compared
| Method | Decisions |
| --- | --- |
| Logistic regression, random forest, gradient boosting, isolation forest, rules only | Score calibrated on validation; cost rule (Eq. 5.3) + analyst budget (R6) |
| MAS, ungoverned | All three agents combined; cost rule + R6; NaN scores set to 0 and clipped |
| MAS, governed (proposed) | R1–R7 |

The ungoverned systems keep R6 because analysts physically cannot review more than B cases.

## Parameters and assumptions (configs/default.yaml)
| Parameter | Value | Basis | Sensitivity range |
| --- | --- | --- | --- |
| Cost unit m | Median training amount | Makes datasets comparable | — |
| Review cost c_r | 0.25 m | Assumption | 0.1, 0.25, 0.5 |
| Step-up friction c_s | 0.02 m | Assumption | — |
| Block cost c_fp | 0.10 m + 5% of amount | Assumption | — |
| Step-up stop rate ρ | 0.70 | Assumption | 0.5, 0.7, 0.9 |
| Analyst accuracy q | 0.95 | Assumption (A14) | 0.90, 0.95, 0.99 |
| Budget B | 0.5% of mean daily training volume | Assumption (A13) | 0.25%, 0.5%, 1% |
| τ_block | Lowest p with validation precision ≥ 0.90 | Validation | precision 0.8, 0.9, 0.95 |
| τ_low | 99th percentile of validation p on legitimate txns | Validation | — |
| A_max | 99th percentile of training amounts | Training | — |
| τ_u | 0.5 | Assumption | 0.3, 0.5, 0.7 |
| K_min | 2 healthy agents | Design | — |
| Drift δ (PSI) | 0.2 over a one-day window, 10 bins | Practitioner convention (Assumption) | 0.1, 0.2, 0.3 |
| Dual step η | 0.01 m | Assumption | — |
| Fault rates / modes | 5, 10, 20, 30% × 5 modes; targets: all agents, supervised only | Design | — |
| Fault stream | First 200,000 test transactions | Compute limit | — |
| Seeds | 0–4 | Protocol | — |
| H1 margin | 0.01 PR-AUC | Approved assumption | — |
| H2 target | Governance overhead p95 < 10 ms | Approved assumption | — |

## Hypotheses and tests
| H | Test | Pairing unit |
| --- | --- | --- |
| H1 | One-sided Wilcoxon on (MAS PR-AUC + 0.01) vs best single model (chosen by validation PR-AUC); cost: one-sided Wilcoxon | seed × window (20) |
| H2 | Governance overhead p95 vs 10 ms (descriptive); realised cost governed vs ungoverned, two-sided Wilcoxon | seed × window |
| H3 | One-sided Wilcoxon on harmful autonomous actions, governed < ungoverned; Holm over 2 targets | seed × rate × mode (100 per target) |
| H4 | One-sided Wilcoxon, cost without agent > full; Holm over 3 agents | seed × window |
| H5 | One-sided Wilcoxon, cost with R5 < without R5 in the later half of the test period | seed × later windows (10) |
| All methods | Friedman + Nemenyi critical difference on PR-AUC | seed × window |

**Power note.** Five seeds alone cannot give a two-sided Wilcoxon p below 0.0625; that is why
blocks combine seeds with windows or fault settings. Windows are not independent samples, so
p-values are reported with effect sizes and confidence intervals, not as sole evidence.

## Known limitations fixed in advance
* PR-AUC of the governed and ungoverned MAS are identical by construction (governance changes
  actions, not p). H2's PR-AUC clause is therefore uninformative; H2 is assessed on cost, fraud
  intercepted and latency.
* Tamper detection by the hash chain is guaranteed by construction; the tamper test checks the
  implementation only.
* Analysts are simulated (capacity B, accuracy q). Models are not retrained during the test period.
* Realised costs use expectations over step-up and analyst outcomes given the true label.
