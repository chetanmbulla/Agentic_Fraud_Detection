# Research methodology (implementation view)

This file links the manuscript (DRAFT Part 1, Sections 4–5) to the code and records every place
where the implementation refines the draft. Phase 8 must update the manuscript to match.

## Decision loop (Algorithm 1)
1. Ingestion agent computes causal behaviour features (`src/features/ingestion.py`).
2. Supervised (HGB), anomaly (isolation forest, empirical-CDF scaled) and rule agents score.
3. Explanation agent lists fired rules and features with |z| ≥ 2 against the training distribution.
4. Health check (R1): a score is healthy if present, finite and in [0, 1].
5. Orchestrator: p from logistic stacking of centred agent terms; unhealthy terms set to 0.
6. Proposed action = cheapest of Eq. 5.3.
7. Admissible set from R1–R5; R6 dual price and daily cap; R7 ledger append; release.

## Refinements to the manuscript draft (to apply in Phase 8)
| Draft | Implementation | Reason |
| --- | --- | --- |
| Eq. 5.2: u = max_k abs(s_k − p) | u = max_k abs(q_k − p), q_k = agent k's own calibrated probability (fitted on validation) | Raw agent scores are on different scales (the anomaly score is a CDF, not a probability); without calibration u exceeded τ_u almost always in the smoke test |
| Eq. 5.2: g_k(s_k) | Centred terms g_k(s_k) − mean_k(validation) | Dropping an unhealthy agent then sets its term to a neutral 0 |
| R1 | Score dropped; only SU or HD allowed when fewer than K_min = 2 agents are healthy | Already in the draft after revision |
| R6 | If only HD is admissible and the budget is used up, the case falls back to SU and is counted as overflow | Keeps every transaction decided |
| Features | Columns with no observed value in the training period are dropped | Cannot be learned from |
| H2 | PR-AUC clause is uninformative by construction | See experimental protocol |
