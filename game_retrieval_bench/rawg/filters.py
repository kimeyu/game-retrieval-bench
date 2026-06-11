from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from game_retrieval_bench.config import QualityFloors
from game_retrieval_bench.rawg.models import GameRecord

EXCLUSION_REASONS = ("empty_description", "too_short", "low_ratings", "non_english")

LanguageDetector = Callable[[str], tuple[str, float]]


@dataclass(frozen=True)
class FloorResult:
    passed: bool
    reason: str | None


def detect_language(text: str) -> tuple[str, float]:
    """Default detector: (lang_code, confidence). Deterministic via fixed seed."""
    from langdetect import DetectorFactory, detect_langs

    DetectorFactory.seed = 0
    try:
        ranked = detect_langs(text)
    except Exception:
        return ("unknown", 0.0)
    if not ranked:
        return ("unknown", 0.0)
    top = ranked[0]
    return (top.lang, float(top.prob))


def evaluate_floors(
    record: GameRecord,
    floors: QualityFloors,
    detect_language: LanguageDetector = detect_language,
) -> FloorResult:
    """Apply quality floors in cheap-to-expensive order; report the first failing reason."""
    desc = record.description_raw.strip()
    if not desc:
        return FloorResult(False, "empty_description")
    if len(desc.split()) < floors.min_description_words:
        return FloorResult(False, "too_short")
    if record.ratings_count < floors.min_ratings_count:
        return FloorResult(False, "low_ratings")
    lang, confidence = detect_language(desc)
    if lang != floors.language or confidence < floors.min_language_confidence:
        return FloorResult(False, "non_english")
    return FloorResult(True, None)
