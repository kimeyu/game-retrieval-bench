from game_retrieval_bench.retrieval.protocols import Reranker
from game_retrieval_bench.retrieval.rerank import rerank


class FakeReranker:
    name = "fake"

    def score(self, query, docs):
        q = set(query.split())
        return [float(len(q & set(d.split()))) for d in docs]  # lexical overlap


def test_rerank_reorders_by_score_best_first():
    corpus = {"a": "cat dog", "b": "cat mouse bird", "c": "fish"}
    assert rerank("cat mouse", ["a", "b", "c"], corpus, FakeReranker()) == ["b", "a", "c"]


def test_rerank_top_k():
    corpus = {"a": "x", "b": "x y", "c": "z"}
    out = rerank("x y", ["a", "b", "c"], corpus, FakeReranker(), top_k=2)
    assert out == ["b", "a"]


def test_rerank_empty_candidates():
    assert rerank("q", [], {}, FakeReranker()) == []


def test_fake_reranker_satisfies_protocol():
    assert isinstance(FakeReranker(), Reranker)
