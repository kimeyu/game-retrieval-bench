from game_retrieval_bench.config import QualityFloors
from game_retrieval_bench.rawg.filters import EXCLUSION_REASONS, evaluate_floors
from game_retrieval_bench.rawg.models import GameRecord


def make_record(desc="word " * 50, ratings=100):
    return GameRecord(1, "T", desc.strip(), (), (), (), (), "2010-01-01", ratings)


def english(_text):
    return ("en", 0.99)


def not_english(_text):
    return ("de", 0.99)


FLOORS = QualityFloors(min_description_words=20, min_ratings_count=5, min_language_confidence=0.90)


def test_passes_when_all_floors_met():
    res = evaluate_floors(make_record(), FLOORS, detect_language=english)
    assert res.passed is True
    assert res.reason is None


def test_empty_description_excluded():
    res = evaluate_floors(make_record(desc="   "), FLOORS, detect_language=english)
    assert res.passed is False
    assert res.reason == "empty_description"


def test_too_short_excluded():
    res = evaluate_floors(make_record(desc="only three words"), FLOORS, detect_language=english)
    assert res.passed is False
    assert res.reason == "too_short"


def test_low_ratings_excluded():
    res = evaluate_floors(make_record(ratings=2), FLOORS, detect_language=english)
    assert res.passed is False
    assert res.reason == "low_ratings"


def test_non_english_excluded():
    res = evaluate_floors(make_record(), FLOORS, detect_language=not_english)
    assert res.passed is False
    assert res.reason == "non_english"


def test_low_confidence_excluded():
    res = evaluate_floors(make_record(), FLOORS, detect_language=lambda _t: ("en", 0.50))
    assert res.passed is False
    assert res.reason == "non_english"


def test_all_reasons_are_known():
    expected = {"empty_description", "too_short", "low_ratings", "non_english"}
    assert expected == set(EXCLUSION_REASONS)
