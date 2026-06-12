import pytest

from game_retrieval_bench.eval.bakeoff import format_table, select_best


def test_select_best_by_ndcg():
    rows = [
        {"model": "a", "ndcg@10": 0.50},
        {"model": "b", "ndcg@10": 0.70},
        {"model": "c", "ndcg@10": 0.60},
    ]
    assert select_best(rows) == "b"


def test_select_best_empty_raises():
    with pytest.raises(ValueError):
        select_best([])


def test_format_table_is_ascii_and_contains_values():
    rows = [{"model": "bge-small", "ndcg@10": 0.66, "recall@10": 0.77, "encode_seconds": 12.3}]
    table = format_table(rows)
    assert "bge-small" in table
    assert "0.6600" in table
    assert all(ord(ch) < 128 for ch in table)
