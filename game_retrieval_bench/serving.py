"""Serving-facing facade over the retrieval pipeline (interface contract Sec 1/3/5).

This module is the single home for the contract types so the serving project's stub and
the real pipeline import the SAME definitions and cannot drift. Importing the types is
cheap -- the heavy deps (models, corpus loader) are imported lazily inside build_pipeline
/ load_pipeline, so `from game_retrieval_bench.serving import SearchResponse` does not
drag in torch or bm25s.

The adapter (strategy dispatch, ScoredDoc -> SearchResult mapping, title join, pre_rerank
population) is real and tested. Per-stage timings come from each retriever's search_timed()
and follow the contract Sec 6 key schema (bm25 / dense_embed / dense_search / fuse / rerank).

Concurrency: a single pipeline instance is reused across requests and is safe to call from a
bounded thread pool -- search()/search_timed() are reentrant (no shared mutable state; the
numpy/bm25s paths are read-only and the torch forward is GIL-safe). The SERVING side must set
torch.set_num_threads(1) at startup so request concurrency -- not torch's intra-op threads --
controls parallelism; otherwise N workers x N torch threads oversubscribes the CPU and the
saturation curve measures thread contention rather than the pipeline (contract Sec 4).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

# Public strategy enum (contract Sec 5). The benchmark's offline eval names the last two
# "fused"/"reranked"; the adapter maps the public names to those internal keys.
STRATEGIES: tuple[str, ...] = ("bm25", "dense", "hybrid", "hybrid_rerank")
_INTERNAL: dict[str, str] = {
    "bm25": "bm25",
    "dense": "dense",
    "hybrid": "fused",
    "hybrid_rerank": "reranked",
}


@dataclass(frozen=True)
class SearchResult:
    game_id: str  # stable corpus ID; joins back to corpus + qrels
    score: float  # strategy-specific, higher = better; NOT comparable across strategies
    rank: int  # 1-based final rank within this response
    title: str  # human-readable, for logging/debugging


@dataclass(frozen=True)
class SearchResponse:
    results: list[SearchResult]
    strategy_used: str
    stage_timings_ms: dict[str, float] = field(default_factory=dict)
    degraded: bool = False
    pre_rerank_results: list[SearchResult] | None = None


@runtime_checkable
class RetrievalPipeline(Protocol):
    def search(self, query: str, strategy: str, k: int) -> SearchResponse: ...


class _Pipeline:
    """Concrete RetrievalPipeline: dispatches the public strategy to the matching
    benchmark retriever and wraps its ScoredDocs into the contract response."""

    def __init__(self, strategies: dict, titles: dict[str, str]) -> None:
        self._strategies = strategies  # internal-name -> retriever (has .search(q, k))
        self._titles = titles

    def _to_results(self, scored) -> list[SearchResult]:
        return [
            SearchResult(
                game_id=doc.doc_id,
                score=float(doc.score),
                rank=rank,
                title=self._titles.get(doc.doc_id, ""),
            )
            for rank, doc in enumerate(scored, start=1)
        ]

    def search(self, query: str, strategy: str, k: int) -> SearchResponse:
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}; expected one of {STRATEGIES}")
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        retriever = self._strategies[_INTERNAL[strategy]]

        scored, timings = retriever.search_timed(query, k)
        results = self._to_results(scored)

        pre_rerank: list[SearchResult] | None = None
        if strategy == "hybrid_rerank":
            # The fused shortlist is the pre-rerank ranking (contract Sec 7), recomputed via
            # the no-rerank pipeline; informational in v1.
            pre_rerank = self._to_results(self._strategies["fused"].search(query, k))

        return SearchResponse(
            results=results,
            strategy_used=strategy,
            stage_timings_ms={key: round(ms, 3) for key, ms in timings.items()},
            degraded=False,
            pre_rerank_results=pre_rerank,
        )


def dense_corpus_hash(doc_ids: list[str]) -> str:
    """Stable hash of the corpus identity (ordered doc_ids) -- binds a saved dense matrix
    to the exact corpus it was built for. Shared by the generator script and the loader."""
    return hashlib.sha256("\n".join(doc_ids).encode("utf-8")).hexdigest()


def _load_dense_matrix(
    directory: Path, *, embedding_model: str, corpus_doc_ids: list[str]
) -> tuple[object, list[str]]:
    """Load a persisted dense matrix (embeddings.npy + doc_ids.json + manifest.json) and
    refuse a stale/mismatched one (wrong embedding model or wrong corpus) -- fail loud."""
    import numpy as np

    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    doc_ids = json.loads((directory / "doc_ids.json").read_text(encoding="utf-8"))
    if manifest.get("embedding_model") != embedding_model:
        raise ValueError(
            f"dense matrix embedding_model {manifest.get('embedding_model')!r} != "
            f"requested {embedding_model!r}"
        )
    if manifest.get("corpus_hash") != dense_corpus_hash(doc_ids):
        raise ValueError("dense matrix manifest corpus_hash does not match its doc_ids (corrupt)")
    if doc_ids != corpus_doc_ids:
        raise ValueError("dense matrix doc_ids do not match the corpus being served (stale/wrong)")
    matrix = np.load(directory / "embeddings.npy")
    return matrix, doc_ids


def build_pipeline(
    corpus: dict[str, str],
    titles: dict[str, str],
    *,
    embedding_model: str | None = None,
    reranker_model: str | None = None,
    shortlist_k: int = 50,
    dense_matrix_path: str | Path | None = None,
) -> RetrievalPipeline:
    """Build a ready-to-serve pipeline over an arbitrary corpus (loads real models).

    Corpus-agnostic so either corpus profile (SciFact / RAWG, contract Sec 0) can be
    served through the same path; titles maps doc_id -> human-readable title.
    """
    from game_retrieval_bench.bench.strategies import (
        DEFAULT_EMBEDDING,
        DEFAULT_RERANKER,
        build_strategies,
    )

    emb = embedding_model or DEFAULT_EMBEDDING
    precomputed_dense = None
    if dense_matrix_path is not None:
        precomputed_dense = _load_dense_matrix(
            Path(dense_matrix_path), embedding_model=emb, corpus_doc_ids=list(corpus.keys())
        )
    strategies = build_strategies(
        corpus,
        embedding_model=emb,
        reranker_model=reranker_model or DEFAULT_RERANKER,
        shortlist_k=shortlist_k,
        precomputed_dense=precomputed_dense,
    )
    return _Pipeline(strategies, dict(titles))


def load_pipeline(
    corpus_path: str | Path | None = None,
    *,
    device: str = "cpu",
    embedding_model: str | None = None,
    reranker_model: str | None = None,
    shortlist_k: int = 50,
) -> RetrievalPipeline:
    """Load the pinned RAWG game corpus and build the pipeline in process (contract Sec 4).

    Expensive: embeds the whole corpus once. CPU-only -- fails loud on a non-CPU device.
    For the SciFact profile, call build_pipeline with SciFact docs/titles instead.
    """
    if device != "cpu":
        raise ValueError(f"pipeline is CPU-only; device={device!r} not supported")

    from game_retrieval_bench.bench.corpus import load_game_records, render_corpus
    from game_retrieval_bench.config import CORPUS_CACHE_PATH

    records = load_game_records(corpus_path or CORPUS_CACHE_PATH)
    corpus = render_corpus(records)
    titles = {doc_id: rec.title for doc_id, rec in records.items()}
    return build_pipeline(
        corpus,
        titles,
        embedding_model=embedding_model,
        reranker_model=reranker_model,
        shortlist_k=shortlist_k,
    )


def load_scifact_pipeline(
    *,
    device: str = "cpu",
    embedding_model: str | None = None,
    reranker_model: str | None = None,
    shortlist_k: int = 50,
    dense_matrix_path: str | Path | None = None,
) -> RetrievalPipeline:
    """Build the pipeline over BEIR SciFact -- the default public, keyless, redistributable
    serving profile (contract Sec 0). Corpus text is identical to the eval corpus
    (load_scifact), so served rankings match eval; title is the display-only field.

    Pass dense_matrix_path to a directory of (embeddings.npy + doc_ids.json + manifest.json)
    to skip the corpus embed for a seconds-fast cold start (the query embedder still loads).
    """
    if device != "cpu":
        raise ValueError(f"pipeline is CPU-only; device={device!r} not supported")

    import ir_datasets

    from game_retrieval_bench.eval.datasets import load_scifact

    corpus, _, _ = load_scifact()  # {doc_id: "title. text"} -- same text the eval indexes
    # Clean display titles straight from the dataset (corpus text stays authoritative).
    dataset = ir_datasets.load("beir/scifact/test")
    titles = {doc.doc_id: (doc.title or "") for doc in dataset.docs_iter()}
    return build_pipeline(
        corpus,
        titles,
        embedding_model=embedding_model,
        reranker_model=reranker_model,
        shortlist_k=shortlist_k,
        dense_matrix_path=dense_matrix_path,
    )
