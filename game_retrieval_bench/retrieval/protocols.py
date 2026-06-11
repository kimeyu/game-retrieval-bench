from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from game_retrieval_bench.retrieval.types import ScoredDoc

if TYPE_CHECKING:
    import numpy as np


@runtime_checkable
class EmbeddingModel(Protocol):
    name: str

    def encode(self, texts: list[str]) -> np.ndarray: ...


@runtime_checkable
class Reranker(Protocol):
    name: str

    def score(self, query: str, docs: list[str]) -> list[float]: ...


@runtime_checkable
class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[ScoredDoc]: ...
