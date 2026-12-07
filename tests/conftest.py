import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.fixture import make_paysim_like_csv  # noqa: E402
from src.utils.config import load_config  # noqa: E402


@pytest.fixture(scope="session")
def fixture_csv(tmp_path_factory):
    p = tmp_path_factory.mktemp("data") / "paysim_fixture.csv"
    return make_paysim_like_csv(str(p), n=8000, n_accounts=1500, n_steps=120, seed=7)


@pytest.fixture(scope="session")
def cfg():
    return load_config(overrides={"tuning": {"hgb": {"max_iter": 40, "learning_rate": [0.1], "max_leaf_nodes": [15]},
                                             "isolation_forest": {"n_estimators": [50], "max_samples": [256]}}})


@pytest.fixture(scope="session")
def built(fixture_csv, cfg):
    from src.data.loaders import load_paysim
    from src.pipeline.stream import build_system, prepare

    ds = load_paysim(fixture_csv, cfg["datasets"]["paysim"]["exclude_columns"])
    prep = prepare(ds, cfg, 0)
    return ds, prep, build_system(prep, cfg, 0)
