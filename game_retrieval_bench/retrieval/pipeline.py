from __future__ import annotations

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
