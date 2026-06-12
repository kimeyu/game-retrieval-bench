from __future__ import annotations


def reciprocal_rank_fusion(rank_lists: list[list[str]], k: int = 60) -> list[str]:
    """Fuse ranked id lists by summing 1/(k + rank) across lists (rank is 1-based).

    Uses ranks, not scores -- scores are incomparable across retrievers, ranks are
    not. Returns doc_ids sorted by fused score descending, tie-broken by doc_id.
    """
    scores: dict[str, float] = {}
    for ranking in rank_lists:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))
