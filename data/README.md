# Data

No data are included. Place the files exactly here:

```
data/raw/paysim/PS_20174392719_1491204439457_log.csv      # Kaggle: ealaxi/paysim1
data/raw/ieee_cis/train_transaction.csv                   # Kaggle competition: ieee-fraud-detection
data/raw/ieee_cis/train_identity.csv
```

Paths can be changed in `configs/default.yaml` (`datasets:`).

## Provenance and licence

| Dataset | Source | Type | Licence notes |
| --- | --- | --- | --- |
| PaySim | Lopez-Rojas, Elmir and Axelsson (EMSS 2016); Kaggle `ealaxi/paysim1` | Simulated from aggregated logs of a real mobile-money service | Check the Kaggle page |
| IEEE-CIS | Vesta Corporation and IEEE-CIS, Kaggle 2019 | Real card-not-present e-commerce transactions | Non-commercial research and education; no redistribution of data or trained models |

The SHA-256 of each file is recorded in every run record (`results/raw/*.json`).

## Leakage controls applied by the loaders

* PaySim: `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest` and `isFlaggedFraud`
  are never read. The balance columns reveal the label because fraudulent transactions are cancelled.
* Both: rows are sorted by time; train / validation / test are consecutive time periods
  (60 / 20 / 20%), and rows with the same timestamp never cross a boundary.
* Behaviour features use only earlier transactions (tested in `tests/test_data.py`).
* Negative downsampling (all frauds kept, at most 1,000,000 rows) touches the training period only.
* IEEE-CIS: the 60 V-columns kept are those with the lowest missing rate in the training period
  (no labels used).
