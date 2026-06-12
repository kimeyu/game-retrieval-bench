from __future__ import annotations


def assert_in_band(value: float, low: float, high: float, label: str) -> None:
    """Fail loud if a correctness metric is outside its published band.

    Per design Sec 4.1, numbers far from published baselines mean an implementation
    bug, not a finding -- block conclusions until resolved.
    """
    if not low <= value <= high:
        raise AssertionError(
            f"{label}={value:.4f} is outside the published band [{low}, {high}] -- "
            f"treat as an implementation bug and block conclusions (design Sec 4.1)."
        )


def run_bm25_scifact() -> dict[str, float]:
    """Evaluate BM25 on SciFact (downloads/loads via ir_datasets)."""
    from game_retrieval_bench.eval.datasets import load_scifact
    from game_retrieval_bench.eval.harness import evaluate
    from game_retrieval_bench.retrieval.bm25 import BM25Retriever

    corpus, queries, qrels = load_scifact()
    return evaluate(BM25Retriever(corpus), queries, qrels, ks=(5, 10, 20), ndcg_k=10)


def run_dense_scifact(model_name: str) -> dict[str, float]:
    """Evaluate a dense retriever on SciFact using a real CPU embedding model."""
    from game_retrieval_bench.eval.datasets import load_scifact
    from game_retrieval_bench.eval.harness import evaluate
    from game_retrieval_bench.retrieval.dense import DenseRetriever, SentenceTransformerEmbedder

    corpus, queries, qrels = load_scifact()
    retriever = DenseRetriever(corpus, SentenceTransformerEmbedder(model_name))
    return evaluate(retriever, queries, qrels, ks=(5, 10, 20), ndcg_k=10)
