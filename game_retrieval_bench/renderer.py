from __future__ import annotations

from game_retrieval_bench.rawg.models import GameRecord


def render_document(record: GameRecord) -> str:
    """Render a GameRecord into deterministic indexed text. Pure function."""
    lines = [
        record.title.strip(),
        "",
        record.description_raw.strip(),
        "",
        f"Genres: {', '.join(record.genres)}",
        f"Tags: {', '.join(record.tags)}",
        f"Developers: {', '.join(record.developers)}",
        f"Platforms: {', '.join(record.platforms)}",
        f"Released: {record.released or 'unknown'}",
    ]
    return "\n".join(lines) + "\n"
