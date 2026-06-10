from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import Any, Protocol

DEFAULT_BASE_URL = "https://api.rawg.io/api"

HttpGetter = Callable[[str, Mapping[str, Any]], dict[str, Any]]


class DetailCacheProtocol(Protocol):
    def get(self, game_id: int) -> dict[str, Any] | None: ...
    def put(self, game_id: int, data: dict[str, Any]) -> None: ...


def httpx_getter(timeout: float = 20.0) -> HttpGetter:
    import httpx

    client = httpx.Client(timeout=timeout)

    def get(url: str, params: Mapping[str, Any]) -> dict[str, Any]:
        response = client.get(url, params=dict(params))
        response.raise_for_status()
        return response.json()

    return get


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
            params = {
                "key": self.api_key,
                "dates": dates,
                "ordering": ordering,
                "page_size": page_size,
                "page": page,
            }
            data = self.getter(f"{self.base_url}/games", params)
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
