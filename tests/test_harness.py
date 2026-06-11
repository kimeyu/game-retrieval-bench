import math

import pytest

from game_retrieval_bench.eval.datasets import validate_qrels_against_corpus
from game_retrieval_bench.eval.harness import evaluate, ranked_ids
from game_retrieval_bench.retrieval.types import ScoredDoc


class FakeRetriever:
    def __init__(self, per_query):
        self.per_query = per_query  # query text -> ranked doc_ids
        self.calls = 0

    def search(self, query, k):
        self.calls += 1
        return [ScoredDoc(d, float(k - i)) for i, d in enumerate(self.per_query[query])][:k]


def test_validate_qrels_passes_when_judged_docs_present():
    validate_qrels_against_corpus({"a": "x", "b": "y"}, {"q1": {"a": 1}})


def test_validate_qrels_hard_fails_on_missing_doc():
    with pytest.raises(ValueError):
        validate_qrels_against_corpus({"a": "x"}, {"q1": {"zzz": 1}})


def test_ranked_ids_handles_scoreddoc_results():
    class R:
        def search(self, q, k):
            return [ScoredDoc("a", 1.0), ScoredDoc("b", 0.5)]

    assert ranked_ids(R(), "q", 5) == ["a", "b"]


def test_evaluate_computes_metrics():
    ret = FakeRetriever({"find a": ["x", "a"]})  # relevant 'a' at rank 2
    m = evaluate(ret, {"q1": "find a"}, {"q1": {"a": 1}}, ks=(2,), ndcg_k=2)
    assert m["recall@2"] == 1.0
    assert m["mrr"] == 0.5
    assert m["ndcg@2"] == pytest.approx(1 / math.log2(3))


def test_evaluate_skips_queries_without_positive_qrels():
    ret = FakeRetriever({"a": ["x"], "b": ["y"]})
    m = evaluate(ret, {"q1": "a", "q2": "b"}, {"q1": {"x": 1}, "q2": {}}, ks=(1,), ndcg_k=1)
    assert m["n_queries"] == 1.0


def test_evaluate_caches_rankings(tmp_path):
    ret = FakeRetriever({"a": ["a"]})
    evaluate(ret, {"q1": "a"}, {"q1": {"a": 1}}, ks=(1,), run_name="t", cache_dir=tmp_path)
    after_first = ret.calls
    evaluate(ret, {"q1": "a"}, {"q1": {"a": 1}}, ks=(1,), run_name="t", cache_dir=tmp_path)
    assert ret.calls == after_first  # second run reused the cached rankings


@pytest.mark.slow
def test_load_scifact_real():
    from game_retrieval_bench.eval.datasets import load_scifact

    corpus, queries, qrels = load_scifact()
    assert len(corpus) == 5183
    assert len(queries) == 300
    assert sum(len(j) for j in qrels.values()) == 339
