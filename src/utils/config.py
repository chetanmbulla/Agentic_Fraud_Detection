"""Configuration loading and run tracking utilities."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import platform
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | os.PathLike | None = None, overrides: dict | None = None) -> dict:
    """Load the YAML config and apply nested overrides (dict merge)."""
    path = Path(path) if path else REPO_ROOT / "configs" / "default.yaml"
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if overrides:
        cfg = deep_update(cfg, overrides)
    return cfg


def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def file_sha256(path: str | os.PathLike, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def environment_info() -> dict:
    import numpy, pandas, scipy, sklearn  # noqa: E401

    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
    }
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                                capture_output=True, text=True, timeout=5)
        info["git_commit"] = commit.stdout.strip() or None
    except Exception:  # pragma: no cover
        info["git_commit"] = None
    return info


class RunTracker:
    """Writes one JSON record per run (Section 12.11 of the protocol)."""

    def __init__(self, results_dir: str | os.PathLike, experiment: str, config: dict,
                 seed: int | None = None, dataset: str | None = None, data_hash: str | None = None):
        self.results_dir = Path(results_dir)
        (self.results_dir / "raw").mkdir(parents=True, exist_ok=True)
        self.record: dict[str, Any] = {
            "experiment_id": f"{experiment}-{dataset}-s{seed}-{uuid.uuid4().hex[:8]}",
            "experiment": experiment,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "dataset": dataset,
            "dataset_sha256": data_hash,
            "seed": seed,
            "config": config,
            "environment": environment_info(),
            "metrics": {},
            "outputs": [],
        }

    def log_metrics(self, metrics: dict, prefix: str | None = None) -> None:
        if prefix:
            self.record["metrics"][prefix] = metrics
        else:
            self.record["metrics"].update(metrics)

    def add_output(self, path: str) -> None:
        self.record["outputs"].append(str(path))

    def save(self) -> Path:
        out = self.results_dir / "raw" / f"{self.record['experiment_id']}.json"
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(self.record, fh, indent=2, default=_json_default)
        return out


def _json_default(o):
    import numpy as np

    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
