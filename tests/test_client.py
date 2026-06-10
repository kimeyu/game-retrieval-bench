import pytest

from game_retrieval_bench.rawg.client import RawgClient


class FakeGetter:
    def __init__(self, pages, details):
        self.pages = pages          # list of response dicts, one per page
        self.details = details      # game_id -> detail dict
        self.calls = []

    def __call__(self, url, params):
        self.calls.append((url, dict(params)))
        if url.endswith("/games"):
            page = params.get("page", 1)
            return self.pages[page - 1]
        game_id = int(url.rsplit("/", 1)[-1])
        return self.details[game_id]


def test_requires_api_key():
    with pytest.raises(ValueError):
        RawgClient(api_key="")


def test_list_games_paginates_until_no_next():
    pages = [
        {"results": [{"id": 1}, {"id": 2}], "next": "p2"},
        {"results": [{"id": 3}], "next": None},
    ]
    getter = FakeGetter(pages, details={})
    client = RawgClient(api_key="k", getter=getter)
    ids = [item["id"] for item in client.list_games(dates="2000-01-01,2004-12-31")]
    assert ids == [1, 2, 3]
    # key is always passed
    assert all(call[1].get("key") == "k" for call in getter.calls)


def test_list_games_respects_max_pages():
    pages = [{"results": [{"id": i}], "next": "more"} for i in range(10)]
    getter = FakeGetter(pages, details={})
    client = RawgClient(api_key="k", getter=getter)
    ids = [item["id"] for item in client.list_games(dates="x", max_pages=3)]
    assert ids == [0, 1, 2]


def test_get_game_uses_cache_when_present():
    calls = {"n": 0}

    class CountingGetter(FakeGetter):
        def __call__(self, url, params):
            calls["n"] += 1
            return super().__call__(url, params)

    class MemCache:
        def __init__(self):
            self.store = {}

        def get(self, gid):
            return self.store.get(gid)

        def put(self, gid, data):
            self.store[gid] = data

    getter = CountingGetter(pages=[], details={42: {"id": 42, "name": "Z"}})
    client = RawgClient(api_key="k", getter=getter, cache=MemCache())
    first = client.get_game(42)
    second = client.get_game(42)
    assert first == second == {"id": 42, "name": "Z"}
    assert calls["n"] == 1  # second call served from cache
