from __future__ import annotations

from game_retrieval_bench.retrieval.bm25 import BM25Retriever
from game_retrieval_bench.retrieval.dense import DenseRetriever, SentenceTransformerEmbedder
from game_retrieval_bench.retrieval.pipeline import TwoStagePipeline
from game_retrieval_bench.retrieval.rerank import CrossEncoderReranker

DEFAULT_EMBEDDING = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def build_strategies(
    corpus: dict[str, str],
    embedding_model: str = DEFAULT_EMBEDDING,
    reranker_model: str = DEFAULT_RERANKER,
    shortlist_k: int = 50,
    precomputed_dense: tuple | None = None,
) -> dict:
    """Build the four named retrieval strategies over the corpus (loads real models).

    bm25 (lexical), dense (bge-small), fused (BM25+dense RRF), reranked
    (fused shortlist + cross-encoder). Not called in unit tests -- it loads models.

    precomputed_dense: optional (matrix, doc_ids) handed to the dense retriever to skip
    the corpus embed (fast start). The one dense instance is shared across
    dense/fused/reranked, so it is built once either way.
    """
    bm25 = BM25Retriever(corpus)
    dense = DenseRetriever(
        corpus, SentenceTransformerEmbedder(embedding_model), precomputed=precomputed_dense
    )
    fused = TwoStagePipeline(bm25, dense, corpus, reranker=None, shortlist_k=shortlist_k)
    reranked = TwoStagePipeline(
        bm25, dense, corpus, reranker=CrossEncoderReranker(reranker_model), shortlist_k=shortlist_k
    )
    return {"bm25": bm25, "dense": dense, "fused": fused, "reranked": reranked}
