from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GameRecord:
    id: int
    title: str
    description_raw: str
    genres: tuple[str, ...]
    tags: tuple[str, ...]
    developers: tuple[str, ...]
    platforms: tuple[str, ...]
    released: str | None
    ratings_count: int


def _names(items: list[dict] | None, key: str = "name") -> tuple[str, ...]:
    return tuple(i[key] for i in (items or []) if i.get(key))


def parse_game(detail: dict[str, Any]) -> GameRecord:
    platforms = tuple(
        p["platform"]["name"]
        for p in (detail.get("platforms") or [])
        if isinstance(p.get("platform"), dict) and p["platform"].get("name")
    )
    return GameRecord(
        id=int(detail["id"]),
        title=detail.get("name") or "",
        description_raw=detail.get("description_raw") or "",
        genres=_names(detail.get("genres")),
        tags=_names(detail.get("tags")),
        developers=_names(detail.get("developers")),
        platforms=platforms,
        released=detail.get("released") or None,
        ratings_count=int(detail.get("ratings_count") or 0),
    )


def record_to_dict(rec: GameRecord) -> dict[str, Any]:
    return {
        "id": rec.id,
        "title": rec.title,
        "description_raw": rec.description_raw,
        "genres": list(rec.genres),
        "tags": list(rec.tags),
        "developers": list(rec.developers),
        "platforms": list(rec.platforms),
        "released": rec.released,
        "ratings_count": rec.ratings_count,
    }


def record_from_dict(data: dict[str, Any]) -> GameRecord:
    return GameRecord(
        id=int(data["id"]),
        title=data["title"],
        description_raw=data["description_raw"],
        genres=tuple(data["genres"]),
        tags=tuple(data["tags"]),
        developers=tuple(data["developers"]),
        platforms=tuple(data["platforms"]),
        released=data.get("released"),
        ratings_count=int(data["ratings_count"]),
    )
