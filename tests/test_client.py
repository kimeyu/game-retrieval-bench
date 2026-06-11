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


def test_count_games_reads_the_count_field():
    pages = [{"count": 1234, "results": [{"id": 1}], "next": "p2"}]
    client = RawgClient(api_key="k", getter=FakeGetter(pages, details={}))
    assert client.count_games(dates="d") == 1234


def test_get_list_page_returns_results_for_the_requested_page():
    pages = [
        {"count": 80, "results": [{"id": 1}, {"id": 2}], "next": "p2"},
        {"count": 80, "results": [{"id": 3}], "next": None},
    ]
    client = RawgClient(api_key="k", getter=FakeGetter(pages, details={}))
    assert [g["id"] for g in client.get_list_page(dates="d", page=2)] == [3]


def test_list_page_is_cached_and_not_refetched():
    pages = [{"count": 5, "results": [{"id": 1}], "next": None}]
    getter = FakeGetter(pages, details={})
    client = RawgClient(api_key="k", getter=getter)
    client.count_games(dates="d")           # fetches page 1
    client.get_list_page(dates="d", page=1)  # should reuse the cached page 1
    list_calls = [c for c in getter.calls if c[0].endswith("/games")]
    assert len(list_calls) == 1


def test_get_list_page_tolerates_404_for_pages_past_the_cap():
    import httpx

    def raising_getter(url, params):
        request = httpx.Request("GET", url)
        response = httpx.Response(404, request=request)
        raise httpx.HTTPStatusError("404", request=request, response=response)

    client = RawgClient(api_key="k", getter=raising_getter)
    assert client.get_list_page(dates="d", page=999) == []


def test_get_list_page_reraises_unexpected_4xx():
    # 4xx other than 404 (e.g. 403 auth) is a real error that retry/skip won't fix.
    import httpx

    def raising_getter(url, params):
        request = httpx.Request("GET", url)
        response = httpx.Response(403, request=request)
        raise httpx.HTTPStatusError("403", request=request, response=response)

    client = RawgClient(api_key="k", getter=raising_getter)
    with pytest.raises(httpx.HTTPStatusError):
        client.get_list_page(dates="d", page=2)


def _status_error(url, status):
    import httpx

    request = httpx.Request("GET", url)
    response = httpx.Response(status, request=request)
    return httpx.HTTPStatusError(str(status), request=request, response=response)


def test_with_retry_retries_5xx_then_succeeds():
    from game_retrieval_bench.rawg.client import with_retry

    calls = {"n": 0}

    def flaky(url, params):
        calls["n"] += 1
        if calls["n"] < 3:
            raise _status_error(url, 502)
        return {"ok": True}

    getter = with_retry(flaky, max_retries=4, backoff_base=0, sleep=lambda _s: None)
    assert getter("u", {}) == {"ok": True}
    assert calls["n"] == 3  # failed twice (502), succeeded on the third try


def test_with_retry_gives_up_after_max_retries():
    import httpx

    from game_retrieval_bench.rawg.client import with_retry

    def always_502(url, params):
        raise _status_error(url, 502)

    getter = with_retry(always_502, max_retries=3, backoff_base=0, sleep=lambda _s: None)
    with pytest.raises(httpx.HTTPStatusError):
        getter("u", {})


def test_with_retry_does_not_retry_4xx():
    import httpx

    from game_retrieval_bench.rawg.client import with_retry

    calls = {"n": 0}

    def not_found(url, params):
        calls["n"] += 1
        raise _status_error(url, 404)

    getter = with_retry(not_found, max_retries=4, backoff_base=0, sleep=lambda _s: None)
    with pytest.raises(httpx.HTTPStatusError):
        getter("u", {})
    assert calls["n"] == 1  # 4xx is not retried


def test_with_retry_announces_each_retry():
    from game_retrieval_bench.rawg.client import with_retry

    msgs = []
    calls = {"n": 0}

    def flaky(url, params):
        calls["n"] += 1
        if calls["n"] < 3:
            raise _status_error(url, 502)
        return {"ok": True}

    getter = with_retry(
        flaky, max_retries=4, backoff_base=0, sleep=lambda _s: None, on_retry=msgs.append
    )
    getter("u", {})
    assert len(msgs) == 2                   # one message per retry (two failures)
    assert all("HTTP 502" in m for m in msgs)


def test_get_list_page_skips_persistent_5xx():
    def always_502(url, params):
        raise _status_error(url, 502)

    client = RawgClient(api_key="k", getter=always_502)
    assert client.get_list_page(dates="d", page=147) == []


def test_get_list_page_caches_skipped_page_to_avoid_refetch():
    calls = {"n": 0}

    def flaky(url, params):
        calls["n"] += 1
        raise _status_error(url, 502)

    client = RawgClient(api_key="k", getter=flaky)
    client.get_list_page(dates="d", page=5)
    client.get_list_page(dates="d", page=5)
    assert calls["n"] == 1  # second draw to the same page served from cached-empty
