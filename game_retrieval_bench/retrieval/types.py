from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ScoredDoc:
    doc_id: str
    score: float


def top_k(scored: list[ScoredDoc], k: int) -> list[ScoredDoc]:
    """Sort by score descending with a deterministic tie-break by doc_id, then truncate to k."""
    ordered = sorted(scored, key=lambda s: (-s.score, s.doc_id))
    return ordered[:k]
