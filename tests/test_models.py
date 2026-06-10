from game_retrieval_bench.rawg.models import (
    GameRecord,
    parse_game,
    record_from_dict,
    record_to_dict,
)

SAMPLE_DETAIL = {
    "id": 3498,
    "name": "Grand Theft Auto V",
    "description_raw": "An open-world action game.",
    "released": "2013-09-17",
    "ratings_count": 6500,
    "genres": [{"name": "Action"}, {"name": "Adventure"}],
    "tags": [{"name": "Singleplayer"}, {"name": "Open World"}],
    "developers": [{"name": "Rockstar North"}],
    "platforms": [
        {"platform": {"name": "PC"}},
        {"platform": {"name": "PlayStation 4"}},
    ],
}


def test_parse_game_extracts_nested_names():
    rec = parse_game(SAMPLE_DETAIL)
    assert rec.id == 3498
    assert rec.title == "Grand Theft Auto V"
    assert rec.description_raw == "An open-world action game."
    assert rec.genres == ("Action", "Adventure")
    assert rec.tags == ("Singleplayer", "Open World")
    assert rec.developers == ("Rockstar North",)
    assert rec.platforms == ("PC", "PlayStation 4")
    assert rec.released == "2013-09-17"
    assert rec.ratings_count == 6500


def test_parse_game_tolerates_missing_fields():
    rec = parse_game({"id": 1})
    assert rec.id == 1
    assert rec.title == ""
    assert rec.description_raw == ""
    assert rec.genres == ()
    assert rec.platforms == ()
    assert rec.released is None
    assert rec.ratings_count == 0


def test_record_roundtrips_through_dict():
    rec = parse_game(SAMPLE_DETAIL)
    restored = record_from_dict(record_to_dict(rec))
    assert restored == rec
    assert isinstance(restored, GameRecord)
