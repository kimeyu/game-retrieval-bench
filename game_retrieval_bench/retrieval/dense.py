from __future__ import annotations

import numpy as np

from game_retrieval_bench.retrieval.device import assert_cpu, cpu_device
from game_retrieval_bench.retrieval.types import ScoredDoc


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class SentenceTransformerEmbedder:
    """EmbeddingModel backed by a CPU sentence-transformers model (lazy import)."""

    def __init__(self, model_name: str) -> None:
        assert_cpu()
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self._model = SentenceTransformer(model_name, device=cpu_device())

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32)


class DenseRetriever:
    """Brute-force cosine retrieval: embed the corpus once, score queries by dot product."""

    def __init__(
        self,
        corpus: dict[str, str],
        embedder,
        *,
        precomputed: tuple[np.ndarray, list[str]] | None = None,
    ) -> None:
        self.doc_ids = list(corpus.keys())
        self._embedder = embedder  # still needed to encode QUERIES at search time
        if precomputed is not None:
            # Skip the expensive corpus encode: reuse a saved matrix. Row order must align
            # with the corpus key order -- fail loud rather than serve misaligned vectors.
            matrix, doc_ids = precomputed
            if list(doc_ids) != self.doc_ids:
                raise ValueError("precomputed dense matrix doc_ids do not match corpus order")
            self._matrix = _l2_normalize(np.asarray(matrix, dtype=np.float32))
        elif self.doc_ids:
            matrix = np.asarray(
                embedder.encode([corpus[d] for d in self.doc_ids]), dtype=np.float32
            )
            self._matrix = _l2_normalize(matrix)
        else:
            self._matrix = None

    def search(self, query: str, k: int) -> list[ScoredDoc]:
        if not self.doc_ids:
            return []
        query_vec = _l2_normalize(np.asarray(self._embedder.encode([query]), dtype=np.float32))[0]
        sims = self._matrix @ query_vec
        k_eff = min(k, len(self.doc_ids))
        order = sorted(
            range(len(self.doc_ids)),
            key=lambda i: (-float(sims[i]), self.doc_ids[i]),
        )[:k_eff]
        return [ScoredDoc(self.doc_ids[i], float(sims[i])) for i in order]
