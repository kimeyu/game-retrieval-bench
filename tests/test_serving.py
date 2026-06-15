import json
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from game_retrieval_bench.retrieval.types import ScoredDoc
from game_retrieval_bench.serving import (
    STRATEGIES,
    RetrievalPipeline,
    SearchResponse,
    SearchResult,
    _load_dense_matrix,
    _Pipeline,
    dense_corpus_hash,
)


class FakeRetriever:
    """Duck-typed stand-in: .search(query, k) -> list[ScoredDoc]. No models."""

    def __init__(self, docs: list[ScoredDoc]) -> None:
        self.docs = docs
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, k: int) -> list[ScoredDoc]:
        self.calls.append((query, k))
        return self.docs[:k]

    def search_timed(self, query: str, k: int) -> tuple[list[ScoredDoc], dict[str, float]]:
        return self.search(query, k), {"fake": 0.5}


def _pipeline() -> _Pipeline:
    docs = [ScoredDoc("1", 9.0), ScoredDoc("2", 8.0), ScoredDoc("3", 7.0)]
    names = ("bm25", "dense", "fused", "reranked")
    strategies = {name: FakeRetriever(list(docs)) for name in names}
    titles = {"1": "Alpha", "2": "Beta", "3": "Gamma"}
    return _Pipeline(strategies, titles)


def test_pipeline_satisfies_protocol():
    assert isinstance(_pipeline(), RetrievalPipeline)


def test_search_wraps_results_with_rank_and_title():
    resp = _pipeline().search("q", "bm25", 2)
    assert isinstance(resp, SearchResponse)
    assert [(r.game_id, r.rank, r.title, r.score) for r in resp.results] == [
        ("1", 1, "Alpha", 9.0),
        ("2", 2, "Beta", 8.0),
    ]
    assert resp.strategy_used == "bm25"
    assert resp.degraded is False
    assert resp.pre_rerank_results is None
    assert resp.stage_timings_ms == {"fake": 0.5}  # passed through from search_timed


def test_hybrid_maps_to_internal_fused():
    pipe = _pipeline()
    resp = pipe.search("q", "hybrid", 3)
    assert resp.strategy_used == "hybrid"
    assert [r.game_id for r in resp.results] == ["1", "2", "3"]
    # dispatched to the internal "fused" retriever, not a "hybrid" key
    assert pipe._strategies["fused"].calls == [("q", 3)]
    assert pipe._strategies["bm25"].calls == []


def test_hybrid_rerank_populates_pre_rerank_from_fused():
    pipe = _pipeline()
    resp = pipe.search("q", "hybrid_rerank", 3)
    assert resp.pre_rerank_results is not None
    assert [r.game_id for r in resp.pre_rerank_results] == ["1", "2", "3"]
    # reranked path runs, and the fused shortlist is fetched for pre_rerank
    assert pipe._strategies["reranked"].calls == [("q", 3)]
    assert pipe._strategies["fused"].calls == [("q", 3)]


def test_unknown_public_strategy_raises():
    # an internal alias is NOT a valid public strategy
    with pytest.raises(ValueError, match="unknown strategy"):
        _pipeline().search("q", "fused", 3)


def test_k_below_one_raises():
    with pytest.raises(ValueError, match="k must be"):
        _pipeline().search("q", "bm25", 0)


def test_missing_title_falls_back_to_empty_string():
    pipe = _Pipeline(
        {"bm25": FakeRetriever([ScoredDoc("999", 1.0)])},
        titles={},
    )
    resp = pipe.search("q", "bm25", 1)
    assert resp.results[0].title == ""


def test_public_enum_is_the_documented_four():
    assert STRATEGIES == ("bm25", "dense", "hybrid", "hybrid_rerank")


def test_search_result_and_response_are_frozen():
    r = SearchResult("1", 1.0, 1, "Alpha")
    with pytest.raises(FrozenInstanceError):
        r.score = 2.0  # type: ignore[misc]


def _write_matrix_dir(path, doc_ids, *, model="m1", corpus_hash=None, dim=3):
    matrix = np.zeros((len(doc_ids), dim), dtype=np.float32)
    np.save(path / "embeddings.npy", matrix)
    (path / "doc_ids.json").write_text(json.dumps(doc_ids), encoding="utf-8")
    manifest = {
        "embedding_model": model,
        "corpus_hash": corpus_hash if corpus_hash is not None else dense_corpus_hash(doc_ids),
        "doc_count": len(doc_ids),
        "dim": dim,
    }
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_load_dense_matrix_roundtrips_when_consistent(tmp_path):
    doc_ids = ["a", "b", "c"]
    _write_matrix_dir(tmp_path, doc_ids, model="m1")
    matrix, loaded_ids = _load_dense_matrix(tmp_path, embedding_model="m1", corpus_doc_ids=doc_ids)
    assert loaded_ids == doc_ids
    assert matrix.shape == (3, 3)


def test_load_dense_matrix_rejects_wrong_model(tmp_path):
    doc_ids = ["a", "b"]
    _write_matrix_dir(tmp_path, doc_ids, model="m1")
    with pytest.raises(ValueError, match="embedding_model"):
        _load_dense_matrix(tmp_path, embedding_model="m2", corpus_doc_ids=doc_ids)


def test_load_dense_matrix_rejects_wrong_corpus(tmp_path):
    doc_ids = ["a", "b"]
    _write_matrix_dir(tmp_path, doc_ids, model="m1")
    with pytest.raises(ValueError, match="stale/wrong"):
        _load_dense_matrix(tmp_path, embedding_model="m1", corpus_doc_ids=["a", "b", "c"])


def test_load_dense_matrix_rejects_corrupt_manifest_hash(tmp_path):
    doc_ids = ["a", "b"]
    _write_matrix_dir(tmp_path, doc_ids, model="m1", corpus_hash="deadbeef")
    with pytest.raises(ValueError, match="corpus_hash"):
        _load_dense_matrix(tmp_path, embedding_model="m1", corpus_doc_ids=doc_ids)
