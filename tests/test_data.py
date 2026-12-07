import numpy as np
import pandas as pd

from src.data.loaders import downsample_train, load_paysim, temporal_split
from src.features.ingestion import compute_features


def test_paysim_excludes_leaking_columns(fixture_csv, cfg):
    ds = load_paysim(fixture_csv, cfg["datasets"]["paysim"]["exclude_columns"])
    for c in ("oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "isFlaggedFraud"):
        assert c not in ds.df.columns
    assert ds.df["time"].is_monotonic_increasing


def test_temporal_split_is_ordered_and_disjoint(fixture_csv, cfg):
    ds = load_paysim(fixture_csv, cfg["datasets"]["paysim"]["exclude_columns"])
    sp = temporal_split(ds.df, 0.6, 0.2, 4)
    t = ds.df["time"].to_numpy()
    assert t[sp.train].max() < t[sp.val].min() and t[sp.val].max() < t[sp.test].min()
    assert len(set(sp.train) | set(sp.val) | set(sp.test)) == len(ds.df)
    assert sum(len(w) for w in sp.test_windows) == len(sp.test)


def test_downsampling_keeps_every_fraud_and_only_touches_train():
    labels = np.array([0] * 900 + [1] * 100)
    tr = np.arange(800)
    sub = downsample_train(tr, labels, max_rows=300, seed=0)
    assert set(np.flatnonzero(labels[:800] == 1)) <= set(sub)
    assert len(sub) == 300 and sub.max() < 800 and np.all(np.diff(sub) > 0)


def test_features_are_causal(fixture_csv, cfg):
    ds = load_paysim(fixture_csv, cfg["datasets"]["paysim"]["exclude_columns"])
    full, _ = compute_features(ds.df, 24.0, True)
    k = 3000
    prefix, _ = compute_features(ds.df.iloc[: k + 1], 24.0, True)
    pd.testing.assert_series_equal(full.iloc[k], prefix.iloc[k], check_names=False)


def test_ieee_loader_and_pipeline_run(tmp_path, cfg):
    from src.data.fixture import make_ieee_like_csvs
    from src.data.loaders import load_ieee_cis
    from src.pipeline.stream import agent_scores, build_system, prepare, run_stream

    tp, ip = make_ieee_like_csvs(str(tmp_path))
    ds = load_ieee_cis(tp, ip, max_v_columns=10)
    assert not ds.has_counterparty and ds.df["time"].is_monotonic_increasing
    assert sum(c.startswith("V") for c in ds.static_num) == 10
    prep = prepare(ds, cfg, 0)
    sys_ = build_system(prep, cfg, 0)
    S, r = agent_scores(sys_, prep, prep.split.test)
    res = run_stream(sys_, S, prep.a[prep.split.test], prep.day[prep.split.test],
                     np.array([len(x) > 0 for x in r]), True)
    assert len(res.final) == len(prep.split.test)


def test_vectorised_features_equal_streaming_agent(fixture_csv, cfg):
    from src.features.ingestion import compute_features_streaming
    ds = load_paysim(fixture_csv, cfg["datasets"]["paysim"]["exclude_columns"])
    fast, _ = compute_features(ds.df, 24.0, True)
    ref, _ = compute_features_streaming(ds.df, 24.0, True)
    np.testing.assert_allclose(fast.to_numpy(), ref.to_numpy(), rtol=1e-9, atol=1e-6)
