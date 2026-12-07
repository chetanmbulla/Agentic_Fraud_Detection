# Reproducibility guide

1. Python 3.11+ (developed on 3.13.18). `pip install -r requirements.txt` (exact versions pinned).
2. Place the data as in `data/README.md`; check SHA-256 against the run records.
3. `python -m pytest -q` — all tests must pass.
4. `python experiments/run_all_experiments.py` — runs every step in order; seed 0 must run first
   because it selects hyperparameters.
5. `results/metrics/reproducibility.json` must show `passed: true` (fresh refit of seed 0 gives
   identical scores, decisions and cost).

Hardware used for development: 2 CPU cores, 7 GB RAM, no GPU. Expected run time on that machine
is to be recorded in Phase 7.

Determinism: every random step takes an explicit seed (downsampling, models, fault draws via
CRC32 of the run key, bootstrap). Gradient boosting without early stopping is deterministic, so
its scores vary across seeds only through the training sample.
