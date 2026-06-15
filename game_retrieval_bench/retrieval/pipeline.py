from __future__ import annotations

from time import perf_counter

from game_retrieval_bench.retrieval.fusion import reciprocal_rank_fusion
from game_retrieval_bench.retrieval.types import ScoredDoc


class TwoStagePipeline:
    """BM25 + dense, fused by RRF to a shortlist, then optionally cross-encoder reranked."""

    def __init__(self, bm25, dense, corpus, reranker=None, shortlist_k=50):
        self.bm25 = bm25
        self.dense = dense
        self.corpus = corpus
        self.reranker = reranker
        self.shortlist_k = shortlist_k

    def search(self, query: str, k: int) -> list[ScoredDoc]:
        bm25_ids = [d.doc_id for d in self.bm25.search(query, self.shortlist_k)]
        dense_ids = [d.doc_id for d in self.dense.search(query, self.shortlist_k)]
        shortlist = reciprocal_rank_fusion([bm25_ids, dense_ids])[: self.shortlist_k]
        if self.reranker is not None and shortlist:
            scores = self.reranker.score(query, [self.corpus[i] for i in shortlist])
            ranked = sorted(
                zip(shortlist, scores, strict=True), key=lambda t: (-t[1], t[0])
            )
            return [ScoredDoc(doc_id, float(score)) for doc_id, score in ranked][:k]
        # Fusion-only: synthesize a descending positional score (order is what matters).
        return [
            ScoredDoc(doc_id, float(len(shortlist) - pos))
            for pos, doc_id in enumerate(shortlist)
        ][:k]

    def search_timed(self, query: str, k: int) -> tuple[list[ScoredDoc], dict[str, float]]:
        """Same ranking as search(), with per-stage timings composed from the leaf
        retrievers plus fuse (and rerank when present) -- contract Sec 6 schema:
        {bm25, dense_embed, dense_search, fuse[, rerank]}."""
        bm25_results, t_bm25 = self.bm25.search_timed(query, self.shortlist_k)
        dense_results, t_dense = self.dense.search_timed(query, self.shortlist_k)
        bm25_ids = [d.doc_id for d in bm25_results]
        dense_ids = [d.doc_id for d in dense_results]
        f0 = perf_counter()
        shortlist = reciprocal_rank_fusion([bm25_ids, dense_ids])[: self.shortlist_k]
        timings = {**t_bm25, **t_dense, "fuse": (perf_counter() - f0) * 1000.0}
        if self.reranker is not None and shortlist:
            r0 = perf_counter()
            scores = self.reranker.score(query, [self.corpus[i] for i in shortlist])
            ranked = sorted(zip(shortlist, scores, strict=True), key=lambda t: (-t[1], t[0]))
            results = [ScoredDoc(doc_id, float(score)) for doc_id, score in ranked][:k]
            timings["rerank"] = (perf_counter() - r0) * 1000.0
            return results, timings
        results = [
            ScoredDoc(doc_id, float(len(shortlist) - pos))
            for pos, doc_id in enumerate(shortlist)
        ][:k]
        return results, timings
