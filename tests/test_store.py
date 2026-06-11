from game_retrieval_bench.corpus.store import (
    DetailCache,
    read_corpus_cache,
    read_corpus_ids,
    write_corpus_cache,
    write_corpus_ids,
)
from game_retrieval_bench.rawg.models import GameRecord


def recs():
    return [
        GameRecord(2, "B", "desc two", (), (), (), (), "2001-01-01", 9),
        GameRecord(1, "A", "desc one", ("RPG",), (), (), ("PC",), "1999-01-01", 7),
    ]


def test_corpus_cache_roundtrip(tmp_path):
    path = tmp_path / "cache" / "corpus.jsonl"
    write_corpus_cache(path, recs())
    loaded = read_corpus_cache(path)
    assert loaded == recs()


def test_corpus_cache_is_ascii(tmp_path):
    path = tmp_path / "corpus.jsonl"
    rec = GameRecord(1, "Pokemon Rouge", "desc with accent: caf\u00e9", (), (), (), (), None, 5)
    write_corpus_cache(path, [rec])
    raw = path.read_bytes()
    assert all(b < 128 for b in raw)  # non-ASCII escaped to \uXXXX
    assert read_corpus_cache(path)[0] == rec


def test_corpus_ids_written_sorted(tmp_path):
    path = tmp_path / "corpus_ids.json"
    write_corpus_ids(path, [3498, 1, 200])
    assert read_corpus_ids(path) == [1, 200, 3498]


def test_detail_cache_get_put(tmp_path):
    cache = DetailCache(tmp_path / "rawg")
    assert cache.get(5) is None
    cache.put(5, {"id": 5, "name": "Q"})
    assert cache.get(5) == {"id": 5, "name": "Q"}
