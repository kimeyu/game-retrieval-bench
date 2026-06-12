from game_retrieval_bench.retrieval.protocols import EmbeddingModel, Reranker, Retriever
from game_retrieval_bench.retrieval.types import ScoredDoc, top_k


def test_top_k_sorts_desc_and_truncates():
    docs = [ScoredDoc("a", 0.1), ScoredDoc("b", 0.9), ScoredDoc("c", 0.5)]
    assert [d.doc_id for d in top_k(docs, 2)] == ["b", "c"]


def test_top_k_breaks_ties_by_doc_id_deterministically():
    docs = [ScoredDoc("z", 0.5), ScoredDoc("a", 0.5), ScoredDoc("m", 0.5)]
    assert [d.doc_id for d in top_k(docs, 3)] == ["a", "m", "z"]


def test_top_k_handles_k_larger_than_input():
    assert len(top_k([ScoredDoc("a", 1.0)], 10)) == 1


class _Emb:
    name = "fake"

    def encode(self, texts):
        return [[float(len(t))] for t in texts]


class _Rer:
    name = "fake"

    def score(self, query, docs):
        return [float(len(d)) for d in docs]


class _Ret:
    def search(self, query, k):
        return [ScoredDoc("a", 1.0)][:k]


def test_fakes_satisfy_protocols():
    assert isinstance(_Emb(), EmbeddingModel)
    assert isinstance(_Rer(), Reranker)
    assert isinstance(_Ret(), Retriever)
