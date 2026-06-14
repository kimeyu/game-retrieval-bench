import json

from game_retrieval_bench.bench.browse import (
    build_browser_html,
    filter_games,
    matches,
    record_era,
    summarize,
    write_browser_html,
)
from game_retrieval_bench.rawg.models import GameRecord


def _records():
    return {
        "1": GameRecord(1, "Chrono Trigger", "A time-travel JRPG with party combat.",
                        ("RPG",), ("turn-based", "story-rich"), ("Square",), ("SNES",),
                        "1995-03-11", 1200),
        "2": GameRecord(2, "Hades", "A roguelike hack-and-slash about escaping the underworld.",
                        ("Action", "Indie"), ("roguelike", "story-rich"), ("Supergiant",),
                        ("PC",), "2020-09-17", 5000),
        "3": GameRecord(3, "Slay the Spire", "A roguelike deckbuilder.",
                        ("Indie", "Strategy"), ("roguelike", "deckbuilder"), ("MegaCrit",),
                        ("PC",), "2019-01-23", 3960),
        "4": GameRecord(4, "Mystery Game", "No release date here.",
                        ("Action",), (), ("Nobody",), ("PC",), None, 7),
    }


def test_record_era_handles_missing_year():
    recs = _records()
    assert record_era(recs["1"]) == "pre-2000"
    assert record_era(recs["2"]) == "2020+"
    assert record_era(recs["4"]) == "unknown"


def test_matches_text_searches_multiple_fields():
    recs = _records()
    assert matches(recs["2"], text="roguelike")        # description
    assert matches(recs["1"], text="square")           # developer, case-insensitive
    assert matches(recs["3"], text="DECKBUILDER")       # tag, case-insensitive
    assert not matches(recs["1"], text="roguelike")


def test_matches_genre_tag_era_filters():
    recs = _records()
    assert matches(recs["3"], genre="strategy")         # case-insensitive
    assert not matches(recs["2"], genre="strategy")
    assert matches(recs["2"], tag="roguelike")
    assert not matches(recs["1"], tag="roguelike")
    assert matches(recs["2"], era="2020+")
    assert not matches(recs["2"], era="pre-2000")


def test_filter_games_combines_filters_and_sorts_by_year():
    hits = filter_games(_records(), tag="roguelike")
    assert [doc_id for doc_id, _ in hits] == ["3", "2"]  # 2019 before 2020


def test_filter_games_limit():
    hits = filter_games(_records(), limit=2)
    assert len(hits) == 2


def test_summarize_counts_by_genre_and_era():
    summary = summarize(filter_games(_records()))
    assert summary["count"] == 4
    assert summary["by_genre"]["Action"] == 2
    assert summary["by_era"]["pre-2000"] == 1
    assert summary["by_era"]["unknown"] == 1
    # eras reported in chronological order, unknown last
    eras = list(summary["by_era"].keys())
    assert eras.index("pre-2000") < eras.index("2020+") < eras.index("unknown")


def test_build_browser_html_is_self_contained_and_embeds_corpus():
    html = build_browser_html(_records())
    assert html.startswith("<!DOCTYPE html>")
    assert "__CORPUS_DATA__" not in html and "__CORPUS_SIZE__" not in html
    assert ">4 games." in html or "4 games" in html
    # corpus embedded as parseable JSON, sorted oldest-first
    start = html.index('id="corpus-data">') + len('id="corpus-data">')
    end = html.index("</script>", start)
    payload = json.loads(html[start:end])
    titles = [g["title"] for g in payload["games"]]
    assert payload["games"][-1]["title"] == "Hades"  # 2020, newest -> last
    assert titles.index("Chrono Trigger") < titles.index("Slay the Spire")  # 1995 < 2019
    assert "unknown" in payload["eras"]


def test_build_browser_html_escapes_angle_brackets_in_text():
    recs = {
        "9": GameRecord(9, "Exploit", "Contains </script> and <b>markup</b>.",
                        ("Action",), (), ("Dev",), ("PC",), "2020-01-01", 10),
    }
    html = build_browser_html(recs)
    # the literal closing-script sequence must not appear inside the data block
    start = html.index('id="corpus-data">') + len('id="corpus-data">')
    end = html.index("</script>", start)
    block = html[start:end]
    assert "</script>" not in block
    payload = json.loads(block)
    assert "</script>" in payload["games"][0]["doc"]  # decodes back correctly


def test_write_browser_html_creates_file(tmp_path):
    out = tmp_path / "nested" / "corpus_browser.html"
    returned = write_browser_html(_records(), out)
    assert returned == out and out.exists()
    assert out.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
