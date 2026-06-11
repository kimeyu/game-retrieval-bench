from __future__ import annotations

import time
from collections.abc import Callable


def select_best(rows: list[dict], metric: str = "ndcg@10") -> str:
    """Return the model name of the row with the highest metric value."""
    if not rows:
        raise ValueError("no bake-off rows to select from")
    return max(rows, key=lambda row: row[metric])["model"]


def format_table(rows: list[dict], columns: tuple[str, ...] | None = None) -> str:
    """Render bake-off rows as a plain-ASCII fixed-width table."""
    if not rows:
        return ""
    cols = columns or tuple(rows[0].keys())
    header = " | ".join(cols)
    lines = [header, "-" * len(header)]
    for row in rows:
        cells = [
            f"{row[c]:.4f}" if isinstance(row[c], float) else str(row[c]) for c in cols
        ]
        lines.append(" | ".join(cells))
    return "\n".join(lines)


def run_embedding_bakeoff(
    model_names: list[str],
    dataset_loader: Callable | None = None,
    ndcg_k: int = 10,
) -> list[dict]:
    """Evaluate each embedding model on SciFact: nDCG@10 + corpus encode time (CPU)."""
    from game_retrieval_bench.eval.datasets import load_scifact
    from game_retrieval_bench.eval.harness import evaluate
    from game_retrieval_bench.retrieval.dense import DenseRetriever, SentenceTransformerEmbedder

    corpus, queries, qrels = (dataset_loader or load_scifact)()
    rows = []
    for name in model_names:
        start = time.monotonic()
        retriever = DenseRetriever(corpus, SentenceTransformerEmbedder(name))
        encode_seconds = time.monotonic() - start
        metrics = evaluate(retriever, queries, qrels, ndcg_k=ndcg_k)
        rows.append(
            {
                "model": name,
                "ndcg@10": metrics[f"ndcg@{ndcg_k}"],
                "recall@10": metrics.get("recall@10", float("nan")),
                "encode_seconds": encode_seconds,
            }
        )
    return rows


def run_reranker_bakeoff(
    reranker_names: list[str],
    embedding_model_name: str,
    ndcg_k: int = 10,
    shortlist_k: int = 50,
) -> list[dict]:
    """Evaluate each reranker over a fixed BM25+dense fused shortlist on SciFact."""
    from game_retrieval_bench.eval.datasets import load_scifact
    from game_retrieval_bench.eval.harness import evaluate
    from game_retrieval_bench.retrieval.bm25 import BM25Retriever
    from game_retrieval_bench.retrieval.dense import DenseRetriever, SentenceTransformerEmbedder
    from game_retrieval_bench.retrieval.pipeline import TwoStagePipeline
    from game_retrieval_bench.retrieval.rerank import CrossEncoderReranker

    corpus, queries, qrels = load_scifact()
    bm25 = BM25Retriever(corpus)
    dense = DenseRetriever(corpus, SentenceTransformerEmbedder(embedding_model_name))
    rows = []
    for name in reranker_names:
        pipeline = TwoStagePipeline(
            bm25, dense, corpus, reranker=CrossEncoderReranker(name), shortlist_k=shortlist_k
        )
        start = time.monotonic()
        metrics = evaluate(pipeline, queries, qrels, ndcg_k=ndcg_k)
        rerank_seconds = time.monotonic() - start
        rows.append(
            {
                "model": name,
                "ndcg@10": metrics[f"ndcg@{ndcg_k}"],
                "recall@10": metrics.get("recall@10", float("nan")),
                "rerank_seconds": rerank_seconds,
            }
        )
    return rows
