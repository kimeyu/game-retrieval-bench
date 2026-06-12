"""Bucketed query set for the story track.

Author queries INTENT-FIRST and commit them BEFORE running retrieval (grading
methodology Sec 3). Buckets (methodology Sec 1/4):
- exact_term  : specific titles / studios / jargon. Usually single_target.
- paraphrase  : reworded intent, no shared rare terms. Often multi_graded.
- conceptual  : "games like X but Y" / vibe. Author as multi_graded (several
                grade-2s + several grade-1 near-misses) so nDCG carries signal.
relevant_set_shape records that intent: "single_target" or "multi_graded".
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

BUCKETS = ("exact_term", "paraphrase", "conceptual")
SHAPES = ("single_target", "multi_graded")


@dataclass(frozen=True)
class Query:
    query_id: str
    bucket: str
    text: str
    relevant_set_shape: str


def load_queryset(path: Path | str) -> list[Query]:
    entries = json.loads(Path(path).read_text(encoding="utf-8"))
    queries: list[Query] = []
    seen: set[str] = set()
    for entry in entries:
        query = Query(
            entry["query_id"], entry["bucket"], entry["text"],
            entry.get("relevant_set_shape", "single_target"),
        )
        if query.bucket not in BUCKETS:
            raise ValueError(
                f"query {query.query_id}: unknown bucket {query.bucket!r} (expected {BUCKETS})"
            )
        if query.relevant_set_shape not in SHAPES:
            raise ValueError(
                f"query {query.query_id}: unknown relevant_set_shape {query.relevant_set_shape!r}"
            )
        if query.query_id in seen:
            raise ValueError(f"duplicate query_id {query.query_id!r}")
        seen.add(query.query_id)
        queries.append(query)
    return queries


def bucket_counts(queries: list[Query]) -> dict[str, int]:
    return dict(Counter(q.bucket for q in queries))
