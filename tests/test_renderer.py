from game_retrieval_bench.rawg.models import GameRecord
from game_retrieval_bench.renderer import render_document

REC = GameRecord(
    id=1,
    title="Chrono Trigger",
    description_raw="A time-travel JRPG.",
    genres=("RPG",),
    tags=("JRPG", "Time Travel"),
    developers=("Square",),
    platforms=("SNES",),
    released="1995-03-11",
    ratings_count=1200,
)


def test_render_is_deterministic_and_exact():
    expected = (
        "Chrono Trigger\n"
        "\n"
        "A time-travel JRPG.\n"
        "\n"
        "Genres: RPG\n"
        "Tags: JRPG, Time Travel\n"
        "Developers: Square\n"
        "Platforms: SNES\n"
        "Released: 1995-03-11\n"
    )
    assert render_document(REC) == expected


def test_render_same_input_same_output():
    assert render_document(REC) == render_document(REC)


def test_render_handles_empty_lists_and_missing_date():
    rec = GameRecord(2, "X", "desc", (), (), (), (), None, 0)
    out = render_document(rec)
    assert "Genres: \n" in out
    assert "Released: unknown\n" in out
