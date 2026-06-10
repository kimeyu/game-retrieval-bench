from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
CORPUS_IDS_PATH = DATA_DIR / "corpus_ids.json"
MANIFEST_PATH = DATA_DIR / "manifest.json"
CORPUS_CACHE_PATH = CACHE_DIR / "corpus.jsonl"
RAWG_DETAIL_CACHE_DIR = CACHE_DIR / "rawg"

# (label, min_year_inclusive_or_None, max_year_inclusive_or_None), ordered oldest -> newest.
ERA_BUCKETS: list[tuple[str, int | None, int | None]] = [
    ("pre-2000", None, 1999),
    ("2000-2004", 2000, 2004),
    ("2005-2009", 2005, 2009),
    ("2010-2014", 2010, 2014),
    ("2015-2019", 2015, 2019),
    ("2020+", 2020, None),
]


@dataclass(frozen=True)
class QualityFloors:
    min_description_words: int = 20
    min_ratings_count: int = 5
    language: str = "en"
    min_language_confidence: float = 0.90


@dataclass(frozen=True)
class StrataConfig:
    per_stratum_quota: int = 500
    seed: int = 0
    max_pages_per_era: int = 25
    candidate_buffer: float = 1.5  # gather quota * buffer candidates before sampling


def released_year(released: str | None) -> int | None:
    if not released:
        return None
    head = released[:4]
    if len(head) == 4 and head.isdigit():
        return int(head)
    return None


def era_for_year(year: int | None) -> str | None:
    if year is None:
        return None
    for label, lo, hi in ERA_BUCKETS:
        if (lo is None or year >= lo) and (hi is None or year <= hi):
            return label
    return None


def era_date_range(label: str, lo: int | None, hi: int | None) -> str:
    start_year = lo if lo is not None else 1900
    end_year = hi if hi is not None else date.today().year
    return f"{start_year:04d}-01-01,{end_year:04d}-12-31"
