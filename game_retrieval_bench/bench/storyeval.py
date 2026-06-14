from __future__ import annotations

from collections import defaultdict

from game_retrieval_bench.bench.queryset import Query
from game_retrieval_bench.eval.harness import ranked_ids
from game_retrieval_bench.eval.metrics import mrr, ndcg_at_k, recall_at_k


def _aggregate(rankings, qrels, query_ids, ks, ndcg_k) -> dict:
    if not query_ids:
        return {"n": 0}
    out: dict[str, float] = {}
    for k in ks:
        out[f"recall@{k}"] = (
            sum(recall_at_k(rankings[q], qrels[q], k) for q in query_ids) / len(query_ids)
        )
    out["mrr"] = sum(mrr(rankings[q], qrels[q]) for q in query_ids) / len(query_ids)
    out[f"ndcg@{ndcg_k}"] = (
        sum(ndcg_at_k(rankings[q], qrels[q], ndcg_k) for q in query_ids) / len(query_ids)
    )
    out["n"] = len(query_ids)
    return out


def _recall_by_era(rankings, qrels, corpus_eras, k) -> dict[str, float]:
    """For each era, recall@k of the relevant (grade>0) docs in that era, pooled across queries."""
    relevant: dict[str, int] = defaultdict(int)
    hit: dict[str, int] = defaultdict(int)
    for query_id, judged in qrels.items():
        topk = set(rankings[query_id][:k])
        for doc_id, grade in judged.items():
            if grade > 0:
                era = corpus_eras.get(doc_id, "unknown")
                relevant[era] += 1
                if doc_id in topk:
                    hit[era] += 1
    return {era: hit[era] / n for era, n in relevant.items()}


def evaluate_story(
    strategies: dict,
    queryset: list[Query],
    qrels: dict[str, dict[str, int]],
    corpus_eras: dict[str, str],
    ks: tuple[int, ...] = (5, 10, 20),
    ndcg_k: int = 10,
    recall_era_k: int = 10,
) -> dict:
    """Per strategy: overall + per-bucket metrics, plus recall-by-era (stratum view)."""
    judged = set(qrels)
    queries = [q for q in queryset if q.query_id in judged]
    by_bucket: dict[str, list[str]] = defaultdict(list)
    for query in queries:
        by_bucket[query.bucket].append(query.query_id)
    depth = max(*ks, ndcg_k, recall_era_k)
    results: dict = {}
    for name, retriever in strategies.items():
        rankings = {q.query_id: ranked_ids(retriever, q.text, depth) for q in queries}
        results[name] = {
            "overall": _aggregate(rankings, qrels, [q.query_id for q in queries], ks, ndcg_k),
            "by_bucket": {
                bucket: _aggregate(rankings, qrels, qids, ks, ndcg_k)
                for bucket, qids in by_bucket.items()
            },
            f"recall@{recall_era_k}_by_era": _recall_by_era(
                rankings, qrels, corpus_eras, recall_era_k
            ),
        }
    return results
