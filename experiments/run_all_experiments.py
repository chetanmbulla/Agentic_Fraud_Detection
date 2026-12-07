"""Run every experiment in order. Usage: python experiments/run_all_experiments.py [--datasets ...] [--seeds ...]

Order matters: seed 0 selects hyperparameters, later seeds refit them (see experiments/common.py).
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["run_proposed_method.py", "run_baselines.py", "run_ablation.py", "run_robustness.py",
         "run_sensitivity.py", "run_scalability.py", "run_reproducibility.py",
         "run_statistical_tests.py", "make_tables_figures.py"]


def main():
    extra = sys.argv[1:]
    for step in STEPS:
        t = time.time()
        print(f"\n=== {step} ===", flush=True)
        r = subprocess.run([sys.executable, str(HERE / step), *extra])
        if r.returncode != 0:
            sys.exit(f"{step} failed with exit code {r.returncode}")
        print(f"=== {step} finished in {time.time() - t:.0f} s ===", flush=True)


if __name__ == "__main__":
    main()
