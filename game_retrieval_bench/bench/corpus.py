from __future__ import annotations

import json
from pathlib import Path

from game_retrieval_bench.config import CORPUS_CACHE_PATH, era_for_year, released_year
from game_retrieval_bench.rawg.models import GameRecord, record_from_dict
from game_retrieval_bench.renderer import render_document


def load_game_records(path: Path | str = CORPUS_CACHE_PATH) -> dict[str, GameRecord]:
    """Load the pinned game corpus (Phase 1 cache) as {doc_id: GameRecord}.

    Hard-fails if the gitignored cache is absent (a fresh clone must re-fetch).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Corpus cache not found at {path}. Run "
            f"`python -m game_retrieval_bench.fetch_corpus` (needs a free RAWG key) "
            f"to materialize it from the committed corpus_ids.json."
        )
    records: dict[str, GameRecord] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                record = record_from_dict(json.loads(line))
                records[str(record.id)] = record
    return records


def render_corpus(records: dict[str, GameRecord]) -> dict[str, str]:
    """{doc_id: indexed text} via the Phase 1 renderer -- the exact text the retrievers
    index and the annotator grades against."""
    return {doc_id: render_document(record) for doc_id, record in records.items()}


def corpus_eras(records: dict[str, GameRecord]) -> dict[str, str]:
    """{doc_id: era stratum label} for per-stratum metrics; 'unknown' when no year."""
    return {
        doc_id: (era_for_year(released_year(record.released)) or "unknown")
        for doc_id, record in records.items()
    }
