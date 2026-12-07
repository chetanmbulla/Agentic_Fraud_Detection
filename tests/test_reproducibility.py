import numpy as np

from src.pipeline.stream import OnlineRunner, agent_scores, build_system, prepare, run_stream


def test_same_seed_same_scores_and_decisions(built, cfg):
    ds, prep, sys_ = built
    sys2 = build_system(prepare(ds, cfg, 0), cfg, 0)
    te = prep.split.test
    S1, r1 = agent_scores(sys_, prep, te)
    S2, r2 = agent_scores(sys2, prep, te)
    np.testing.assert_array_equal(S1, S2)
    h1 = np.array([len(r) > 0 for r in r1])
    a1 = run_stream(sys_, S1, prep.a[te], prep.day[te], h1, True).final
    a2 = run_stream(sys2, S2, prep.a[te], prep.day[te], h1, True).final
    np.testing.assert_array_equal(a1, a2)


def test_online_path_equals_batch_path(built, tmp_path):
    _, prep, sys_ = built
    te = prep.split.test
    n = 300
    S, reasons = agent_scores(sys_, prep, te[:n])
    has = np.array([len(r) > 0 for r in reasons])
    batch = run_stream(sys_, S, prep.a[te[:n]], prep.day[te[:n]], has, governed=True)
    runner = OnlineRunner(sys_, prep, int(te[0]), str(tmp_path / "online.jsonl"))
    online = [runner.process_one(int(i))[0] for i in te[:n]]
    np.testing.assert_array_equal(np.array(online), batch.final)
