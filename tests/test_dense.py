import numpy as np
import pytest

from game_retrieval_bench.retrieval.dense import DenseRetriever
from game_retrieval_bench.retrieval.types import ScoredDoc

_VOCAB = ["space", "fantasy", "racing"]


class FakeEmbedder:
    name = "fake"

    def __init__(self):
        self.encoded_batches = 0

    def encode(self, texts):
        self.encoded_batches += 1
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


def test_precomputed_matrix_skips_corpus_embed():
    corpus = {"g1": "space combat", "g2": "fantasy quest"}
    matrix = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    embedder = FakeEmbedder()
    retriever = DenseRetriever(corpus, embedder, precomputed=(matrix, ["g1", "g2"]))
    # the corpus was NOT encoded at init (the whole point of the fast-start path)
    assert embedder.encoded_batches == 0
    # but the embedder is still used to encode the QUERY at search time
    results = retriever.search("fantasy", k=2)
    assert results[0].doc_id == "g2"
    assert embedder.encoded_batches == 1


def test_precomputed_matrix_doc_id_mismatch_raises():
    corpus = {"g1": "space", "g2": "fantasy"}
    matrix = np.zeros((2, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="do not match corpus order"):
        DenseRetriever(corpus, FakeEmbedder(), precomputed=(matrix, ["g2", "g1"]))


def test_dense_search_timed_splits_embed_and_search():
    corpus = {"g1": "space combat", "g2": "fantasy quest"}
    retriever = DenseRetriever(corpus, FakeEmbedder())
    results, timings = retriever.search_timed("fantasy", k=2)
    assert set(timings) == {"dense_embed", "dense_search"}
    assert all(v >= 0.0 for v in timings.values())
    assert [d.doc_id for d in results] == [d.doc_id for d in retriever.search("fantasy", k=2)]
