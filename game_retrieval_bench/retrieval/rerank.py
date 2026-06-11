from __future__ import annotations

from game_retrieval_bench.retrieval.device import assert_cpu, cpu_device


class CrossEncoderReranker:
    """Reranker backed by a CPU sentence-transformers CrossEncoder (lazy import)."""

    def __init__(self, model_name: str) -> None:
        assert_cpu()
        from sentence_transformers import CrossEncoder

        self.name = model_name
        self._model = CrossEncoder(model_name, device=cpu_device())

    def score(self, query: str, docs: list[str]) -> list[float]:
        if not docs:
            return []
        pairs = [(query, doc) for doc in docs]
        return [float(s) for s in self._model.predict(pairs, show_progress_bar=False)]


def rerank(
    query: str,
    candidate_ids: list[str],
    corpus: dict[str, str],
    reranker,
    top_k: int | None = None,
) -> list[str]:
    """Reorder a candidate shortlist by reranker score (best first), deterministic tie-break."""
    if not candidate_ids:
        return []
    scores = reranker.score(query, [corpus[cid] for cid in candidate_ids])
    order = sorted(
        range(len(candidate_ids)),
        key=lambda i: (-scores[i], candidate_ids[i]),
    )
    reordered = [candidate_ids[i] for i in order]
    return reordered[:top_k] if top_k is not None else reordered
