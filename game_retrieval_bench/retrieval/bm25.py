from __future__ import annotations

from time import perf_counter

import bm25s

from game_retrieval_bench.retrieval.types import ScoredDoc


class BM25Retriever:
    def __init__(self, corpus: dict[str, str]) -> None:
        self.doc_ids = list(corpus.keys())
        self._bm25 = bm25s.BM25()
        if self.doc_ids:
            texts = [corpus[d] for d in self.doc_ids]
            self._bm25.index(bm25s.tokenize(texts, show_progress=False), show_progress=False)

    def search(self, query: str, k: int) -> list[ScoredDoc]:
        if not self.doc_ids:
            return []
        k_eff = min(k, len(self.doc_ids))
        query_tokens = bm25s.tokenize(query, show_progress=False)
        results, scores = self._bm25.retrieve(query_tokens, k=k_eff, show_progress=False)
        return [
            ScoredDoc(self.doc_ids[int(idx)], float(score))
            for idx, score in zip(results[0], scores[0], strict=True)
        ]

    def search_timed(self, query: str, k: int) -> tuple[list[ScoredDoc], dict[str, float]]:
        """Same as search(), plus a {"bm25": ms} per-stage timing (contract Sec 6)."""
        start = perf_counter()
        results = self.search(query, k)
        return results, {"bm25": (perf_counter() - start) * 1000.0}
