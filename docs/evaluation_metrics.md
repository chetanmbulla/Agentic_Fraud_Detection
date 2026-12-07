# Evaluation metrics

| Metric | Definition | Why it is used |
| --- | --- | --- |
| PR-AUC (primary) | Average precision of p on the test period | Informative under heavy class imbalance |
| Recall at 1% FPR | TPR interpolated at FPR = 0.01 | Matches a fixed false-alarm tolerance |
| F1 (fraud) | F1 at the threshold that maximised F1 on validation | Single operating point, chosen without test data |
| ROC-AUC (secondary) | Area under ROC | Reported for comparability only |
| Cost per 1,000 | Mean realised cost × 1,000, in cost units (median training amount) | The decision objective |
| Fraud intercepted | Share of frauds whose action is not approve | Business outcome of decisions |
| Harmful autonomous actions (HAA) | Non-held action that blocks a legitimate txn or approves a fraud above A_max | Governance harm measure (H3) |
| Containment rate | 1 − HAA_governed / HAA_ungoverned on the same faulty stream | Fault containment |
| Policy-violation rate | Share of final actions outside the admissible set | Must be 0 for the governed system |
| Override rate | Share where final ≠ proposed action | How often governance intervenes |
| Analyst load | Holds per day ÷ B (mean, max) | Budget use |
| Overflow | Cases where only a hold was allowed after the budget was used | Hidden-load check |
| Audit completeness | Share of ledger records with every required field | Record-keeping |
| Tamper detection | Share of single-record edits detected at the edited line | Implementation check |
| Latency | p50 / p95 / p99 ms per transaction, single CPU process; end-to-end and governance overhead | H2 |
| Throughput | Transactions per second of the governance loop | Scalability |

Accuracy is never a primary metric. Every metric is reported as mean ± SD over 5 seeds.
