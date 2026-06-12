from __future__ import annotations

from game_retrieval_bench.bench.queryset import Query
from game_retrieval_bench.eval.harness import ranked_ids


def generate_pools(strategies: dict, queryset: list[Query], k: int = 20) -> dict[str, list[str]]:
    """Per query, the de-duped union of every strategy's top-k -- the judging pool.

    Everything outside the pool is treated as grade 0 (TREC-style pooling). The
    pool is sorted by doc_id for a deterministic stored order; the judging step
    re-shuffles for blindness.
    """
    pools: dict[str, list[str]] = {}
    for query in queryset:
        union: set[str] = set()
        for retriever in strategies.values():
            union.update(ranked_ids(retriever, query.text, k))
        pools[query.query_id] = sorted(union)
    return pools
