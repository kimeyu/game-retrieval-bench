import pytest

from game_retrieval_bench.bench.corpus import corpus_eras, load_game_records, render_corpus
from game_retrieval_bench.corpus.store import write_corpus_cache
from game_retrieval_bench.rawg.models import GameRecord


def _records():
    return [
        GameRecord(1, "Chrono Trigger", "A time-travel JRPG.", ("RPG",), (), ("Square",),
                   ("SNES",), "1995-03-11", 1200),
        GameRecord(2, "Hades", "A roguelike.", ("Action",), (), ("Supergiant",),
                   ("PC",), "2020-09-17", 5000),
    ]


def test_load_game_records_roundtrips(tmp_path):
    path = tmp_path / "corpus.jsonl"
    write_corpus_cache(path, _records())
    records = load_game_records(path)
    assert set(records) == {"1", "2"}
    assert records["1"].title == "Chrono Trigger"


def test_render_corpus_contains_title_and_text(tmp_path):
    path = tmp_path / "corpus.jsonl"
    write_corpus_cache(path, _records())
    texts = render_corpus(load_game_records(path))
    assert "Chrono Trigger" in texts["1"]
    assert "time-travel" in texts["1"]


def test_corpus_eras_maps_release_year_to_stratum(tmp_path):
    path = tmp_path / "corpus.jsonl"
    write_corpus_cache(path, _records())
    eras = corpus_eras(load_game_records(path))
    assert eras["1"] == "pre-2000"
    assert eras["2"] == "2020+"


def test_missing_cache_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="fetch_corpus"):
        load_game_records(tmp_path / "nope.jsonl")
