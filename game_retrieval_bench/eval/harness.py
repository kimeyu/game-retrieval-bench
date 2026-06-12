from __future__ import annotations

import json
from pathlib import Path

from game_retrieval_bench.eval.metrics import mrr, ndcg_at_k, recall_at_k


def ranked_ids(retriever, query: str, k: int) -> list[str]:
    """Ranked doc_ids from any retriever, whether it returns ScoredDoc objects or ids."""
    results = retriever.search(query, k)
    return [r.doc_id if hasattr(r, "doc_id") else r for r in results]


def _cache_path(cache_dir, run_name) -> Path | None:
    if cache_dir is None or run_name is None:
        return None
    return Path(cache_dir) / f"rankings_{run_name}.json"


def evaluate(
    retriever,
    queries: dict[str, str],
    qrels: dict[str, dict[str, int]],
    ks: tuple[int, ...] = (5, 10, 20),
    ndcg_k: int = 10,
    run_name: str | None = None,
    cache_dir=None,
) -> dict[str, float]:
    """Run the retriever over queries and average metrics over judged queries.

    Queries with no positive judgment are skipped (never silently scored 0).
    Per-query rankings are cached on disk by run_name so re-scoring is cheap.
    """
    depth = max(max(ks), ndcg_k)
    path = _cache_path(cache_dir, run_name)
    if path is not None and path.exists():
        rankings = json.loads(path.read_text(encoding="utf-8"))
    else:
        rankings = {qid: ranked_ids(retriever, text, depth) for qid, text in queries.items()}
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(rankings, ensure_ascii=True), encoding="utf-8")

    judged = [
        qid
        for qid, j in qrels.items()
        if qid in rankings and any(rel > 0 for rel in j.values())
    ]
    if not judged:
        return {"n_queries": 0.0}

    metrics: dict[str, float] = {}
    for k in ks:
        recall_sum = sum(recall_at_k(rankings[q], qrels[q], k) for q in judged)
        metrics[f"recall@{k}"] = recall_sum / len(judged)
    metrics["mrr"] = sum(mrr(rankings[q], qrels[q]) for q in judged) / len(judged)
    ndcg_sum = sum(ndcg_at_k(rankings[q], qrels[q], ndcg_k) for q in judged)
    metrics[f"ndcg@{ndcg_k}"] = ndcg_sum / len(judged)
    metrics["n_queries"] = float(len(judged))
    return metrics
