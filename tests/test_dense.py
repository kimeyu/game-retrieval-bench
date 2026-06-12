import numpy as np

from game_retrieval_bench.retrieval.dense import DenseRetriever
from game_retrieval_bench.retrieval.types import ScoredDoc

_VOCAB = ["space", "fantasy", "racing"]


class FakeEmbedder:
    name = "fake"

    def encode(self, texts):
        return np.array(
            [[1.0 if w in t else 0.0 for w in _VOCAB] for t in texts], dtype=np.float32
        )


def test_dense_ranks_nearest_vector_first():
    corpus = {"g1": "space combat", "g2": "fantasy quest", "g3": "racing game"}
    results = DenseRetriever(corpus, FakeEmbedder()).search("fantasy", k=3)
    assert isinstance(results[0], ScoredDoc)
    assert results[0].doc_id == "g2"


def test_dense_empty_corpus_returns_empty():
    assert DenseRetriever({}, FakeEmbedder()).search("x", k=5) == []


def test_dense_truncates_to_k():
    corpus = {f"d{i}": "space" for i in range(5)}
    assert len(DenseRetriever(corpus, FakeEmbedder()).search("space", k=2)) == 2
