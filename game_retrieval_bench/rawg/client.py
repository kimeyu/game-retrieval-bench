from __future__ import annotations

import sys
import time
from collections.abc import Callable, Iterator, Mapping
from typing import Any, Protocol

DEFAULT_BASE_URL = "https://api.rawg.io/api"

HttpGetter = Callable[[str, Mapping[str, Any]], dict[str, Any]]


class DetailCacheProtocol(Protocol):
    def get(self, game_id: int) -> dict[str, Any] | None: ...
    def put(self, game_id: int, data: dict[str, Any]) -> None: ...


def _is_retryable(exc: Exception) -> bool:
    import httpx

    if isinstance(exc, httpx.TransportError):
        return True  # timeouts, connection errors
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code >= 500  # transient server errors (502/503/504...)
    return False


def with_retry(
    getter: HttpGetter,
    *,
    max_retries: int = 4,
    backoff_base: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
    on_retry: Callable[[str], None] | None = None,
) -> HttpGetter:
    """Wrap a getter to retry transient failures (5xx, transport errors) with backoff.

    4xx (including RAWG's 404 for pages past its pagination cap) is not retried.
    ``on_retry`` is called with a short message each time a retry is scheduled.
    """

    def get(url: str, params: Mapping[str, Any]) -> dict[str, Any]:
        for attempt in range(max_retries):
            try:
                return getter(url, params)
            except Exception as exc:
                if attempt == max_retries - 1 or not _is_retryable(exc):
                    raise
                delay = backoff_base * (2**attempt)
                if on_retry is not None:
                    status = getattr(getattr(exc, "response", None), "status_code", None)
                    reason = f"HTTP {status}" if status else type(exc).__name__
                    on_retry(f"{reason}; retry {attempt + 1}/{max_retries - 1} in {delay:.1f}s")
                sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover

    return get


def httpx_getter(timeout: float = 20.0) -> HttpGetter:
    import httpx

    client = httpx.Client(timeout=timeout)

    def get(url: str, params: Mapping[str, Any]) -> dict[str, Any]:
        response = client.get(url, params=dict(params))
        response.raise_for_status()
        return response.json()

    def announce(message: str) -> None:
        print(f"  [retry] {message}", file=sys.stderr, flush=True)

    return with_retry(get, max_retries=5, on_retry=announce)


class RawgClient:
    def __init__(
        self,
        api_key: str,
        getter: HttpGetter | None = None,
        base_url: str = DEFAULT_BASE_URL,
        cache: DetailCacheProtocol | None = None,
    ) -> None:
        if not api_key:
            raise ValueError(
                "RAWG_API_KEY is required. Copy .env.example to .env and add a free "
                "key from https://rawg.io/apidocs"
            )
        self.api_key = api_key
        self.getter = getter or httpx_getter()
        self.base_url = base_url.rstrip("/")
        self.cache = cache
        # In-memory cache of list-page responses, so multiple ranks hitting the same
        # page (and count_games + get_list_page on page 1) fetch it only once per run.
        self._page_cache: dict[tuple[str, str, int, int], dict[str, Any]] = {}

    def _list_page(
        self, dates: str, page: int, ordering: str = "-added", page_size: int = 40
    ) -> dict[str, Any]:
        cache_key = (dates, ordering, page_size, page)
        cached = self._page_cache.get(cache_key)
        if cached is not None:
            return cached
        params = {
            "key": self.api_key,
            "dates": dates,
            "ordering": ordering,
            "page_size": page_size,
            "page": page,
        }
        data = self.getter(f"{self.base_url}/games", params)
        self._page_cache[cache_key] = data
        return data

    def count_games(self, *, dates: str, ordering: str = "-added", page_size: int = 40) -> int:
        return int(self._list_page(dates, 1, ordering, page_size).get("count", 0))

    def get_list_page(
        self, *, dates: str, page: int, ordering: str = "-added", page_size: int = 40
    ) -> list[dict[str, Any]]:
        try:
            data = self._list_page(dates, page, ordering, page_size)
        except Exception as exc:
            import httpx

            if isinstance(exc, httpx.HTTPStatusError):
                status = exc.response.status_code
                # 404: page past RAWG's pagination cap. 5xx: a transient outage or a
                # deep-page server timeout that survived retries. Either way, skip this
                # page (the band under-fills) instead of crashing the whole fetch.
                if status == 404 or status >= 500:
                    if status >= 500:
                        print(
                            f"  [skip] list page {page}: HTTP {status} after retries",
                            file=sys.stderr,
                            flush=True,
                        )
                    self._page_cache[(dates, ordering, page_size, page)] = {"results": []}
                    return []
            raise
        return data.get("results", [])

    def list_games(
        self,
        *,
        dates: str,
        ordering: str = "-added",
        page_size: int = 40,
        max_pages: int = 25,
    ) -> Iterator[dict[str, Any]]:
        page = 1
        while page <= max_pages:
            data = self._list_page(dates, page, ordering, page_size)
            yield from data.get("results", [])
            if not data.get("next"):
                break
            page += 1

    def get_game(self, game_id: int) -> dict[str, Any]:
        if self.cache is not None:
            cached = self.cache.get(game_id)
            if cached is not None:
                return cached
        data = self.getter(f"{self.base_url}/games/{game_id}", {"key": self.api_key})
        if self.cache is not None:
            self.cache.put(game_id, data)
        return data
