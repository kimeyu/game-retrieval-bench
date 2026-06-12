from __future__ import annotations

import math


def recall_at_k(ranked_ids: list[str], qrels: dict[str, int], k: int) -> float:
    relevant = {doc_id for doc_id, rel in qrels.items() if rel > 0}
    if not relevant:
        return 0.0
    hits = sum(1 for doc_id in ranked_ids[:k] if doc_id in relevant)
    return hits / len(relevant)


def mrr(ranked_ids: list[str], qrels: dict[str, int]) -> float:
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if qrels.get(doc_id, 0) > 0:
            return 1.0 / rank
    return 0.0


def _dcg(gains: list[int]) -> float:
    # position i (0-based) -> rank i+1 -> discount log2(rank + 1) = log2(i + 2)
    return sum((2**gain - 1) / math.log2(i + 2) for i, gain in enumerate(gains))


def ndcg_at_k(ranked_ids: list[str], qrels: dict[str, int], k: int) -> float:
    gains = [qrels.get(doc_id, 0) for doc_id in ranked_ids[:k]]
    dcg = _dcg(gains)
    ideal_gains = sorted(qrels.values(), reverse=True)[:k]
    idcg = _dcg(ideal_gains)
    return dcg / idcg if idcg > 0 else 0.0
