from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from game_retrieval_bench.rawg.models import GameRecord, record_from_dict, record_to_dict


class DetailCache:
    """On-disk cache of raw RAWG detail responses, one JSON file per game id."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, game_id: int) -> Path:
        return self.root / f"{game_id}.json"

    def get(self, game_id: int) -> dict[str, Any] | None:
        path = self._path(game_id)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def put(self, game_id: int, data: dict[str, Any]) -> None:
        self._path(game_id).write_text(
            json.dumps(data, ensure_ascii=True), encoding="utf-8"
        )


def write_corpus_cache(path: Path | str, records: list[GameRecord]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(
                json.dumps(record_to_dict(record), ensure_ascii=True, sort_keys=True) + "\n"
            )


def read_corpus_cache(path: Path | str) -> list[GameRecord]:
    records: list[GameRecord] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(record_from_dict(json.loads(line)))
    return records


def write_corpus_ids(path: Path | str, ids: list[int]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sorted(ids), indent=2) + "\n", encoding="utf-8")


def read_corpus_ids(path: Path | str) -> list[int]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
