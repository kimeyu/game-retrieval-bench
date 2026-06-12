import math

import pytest

from game_retrieval_bench.eval.metrics import mrr, ndcg_at_k, recall_at_k


def test_recall_at_k():
    qrels = {"a": 1, "b": 1}
    assert recall_at_k(["a", "b", "c"], qrels, 2) == 1.0
    assert recall_at_k(["x", "a"], {"a": 1}, 1) == 0.0
    assert recall_at_k(["x", "a"], {"a": 1}, 2) == 1.0


def test_recall_empty_qrels_is_zero():
    assert recall_at_k(["a"], {}, 5) == 0.0
    assert recall_at_k(["a"], {"a": 0}, 5) == 0.0


def test_mrr():
    assert mrr(["a", "b"], {"a": 1}) == 1.0
    assert mrr(["x", "a"], {"a": 1}) == 0.5
    assert mrr(["x", "y"], {"a": 1}) == 0.0


def test_ndcg_perfect_is_one():
    assert ndcg_at_k(["a", "b"], {"a": 1, "b": 1}, 2) == pytest.approx(1.0)


def test_ndcg_relevant_lower_down():
    # gains [0, 1]; dcg = 1/log2(3); idcg = 1/log2(2) = 1
    assert ndcg_at_k(["x", "a"], {"a": 1}, 2) == pytest.approx(1 / math.log2(3))


def test_ndcg_graded_ordering_matters():
    qrels = {"a": 2, "b": 1}
    assert ndcg_at_k(["a", "b"], qrels, 2) == pytest.approx(1.0)
    assert ndcg_at_k(["b", "a"], qrels, 2) == pytest.approx(0.79670, abs=1e-4)


def test_ndcg_empty_qrels_is_zero():
    assert ndcg_at_k(["a"], {}, 5) == 0.0
