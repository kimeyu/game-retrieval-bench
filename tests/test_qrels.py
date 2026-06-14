import pytest

from game_retrieval_bench.bench.qrels import build_qrels, drop_unjudged_queries, to_harness_qrels


def test_flat_rows_to_nested():
    rows = [
        {"query_id": "q1", "game_id": "a", "grade": 2},
        {"query_id": "q1", "game_id": "b", "grade": 0},
        {"query_id": "q2", "game_id": "c", "grade": 1},
    ]
    assert to_harness_qrels(rows) == {"q1": {"a": 2, "b": 0}, "q2": {"c": 1}}


def test_drop_unjudged_queries_warns():
    msgs = []
    kept = drop_unjudged_queries({"q1": {"a": 2}, "q2": {"b": 0, "c": 0}}, msgs.append)
    assert set(kept) == {"q1"}
    assert any("q2" in m for m in msgs)


def test_build_qrels_validates_and_drops():
    corpus = {"a": "x", "b": "y", "c": "z"}
    rows = [
        {"query_id": "q1", "game_id": "a", "grade": 2},
        {"query_id": "q2", "game_id": "b", "grade": 0},
        {"query_id": "q2", "game_id": "c", "grade": 0},
    ]
    qrels = build_qrels(rows, corpus, lambda s: None)
    assert set(qrels) == {"q1"}  # q2 dropped (no positive judgment)


def test_build_qrels_hard_fails_on_stray_game_id():
    rows = [{"query_id": "q1", "game_id": "ghost", "grade": 2}]
    with pytest.raises(ValueError):
        build_qrels(rows, {"a": "x"}, lambda s: None)
