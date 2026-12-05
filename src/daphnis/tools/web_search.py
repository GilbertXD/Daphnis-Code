"""Bounded public web searches through Tavily or a provider backend."""

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from ..web_access import source_url
from .approval import ToolError

MAX_QUERY = 128
MAX_RESULTS = 10
TIME_RANGES = ("day", "week", "month", "year")
TOPICS = ("general", "news")
_MAX_RESPONSE_BYTES = 256 * 1024
_TAVILY_URL = "https://api.tavily.com/search"
Search = Callable[..., Awaitable[list[dict[str, str]]]]


def results(items: list[Any], limit: int, *, link: str, excerpt: str) -> list[dict[str, str]]:
    found = {}
    for item in items:
        if not isinstance(item, dict) or not (url := source_url(item.get(link))) or url in found:
            continue
        title, snippet = item.get("title"), item.get(excerpt)
        entry = {
            "url": url,
            "title": title[:300] if isinstance(title, str) and title else url[:300],
            "snippet": snippet[:1200] if isinstance(snippet, str) else "",
        }
        if isinstance(published := item.get("published_date"), str) and published.strip():
            entry["published_date"] = published.strip()[:64]
        found[url] = entry
        if len(found) == limit:
            break
    return list(found.values())


class TavilySearch:
    """Reusable HTTP client for the Tavily Search API."""

    def __init__(
        self,
        api_key: str,
        *,
        url: str = _TAVILY_URL,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        key = api_key.strip() if isinstance(api_key, str) else ""
        if not key:
            raise ValueError("Tavily API key must be a non-empty string.")
        self._api_key = key
        self._url = url
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._slots = asyncio.Semaphore(3)

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=10.0, transport=self._transport)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            client, self._client = self._client, None
            await client.aclose()

    async def __call__(
        self,
        query: str,
        limit: int,
        *,
        time_range: str | None = None,
        topic: str | None = None,
    ) -> list[dict[str, str]]:
        payload: dict[str, Any] = {"query": query, "max_results": limit, "search_depth": "basic"}
        if time_range is not None:
            payload["time_range"] = time_range
        if topic is not None:
            payload["topic"] = topic
        try:
            async with (
                asyncio.timeout(15),
                self._slots,
                self._http().stream(
                    "POST",
                    self._url,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json=payload,
                ) as response,
            ):
                    if response.status_code in (401, 403):
                        raise ToolError("search_auth", "The Tavily API key was rejected.")
                    if response.status_code == 429:
                        raise ToolError("search_rate_limit", "Tavily is rate limiting search requests.")
                    if response.status_code != 200:
                        raise ToolError("search_failed", f"Tavily returned HTTP {response.status_code}.")
                    data = bytearray()
                    async for chunk in response.aiter_bytes():
                        if len(data) + len(chunk) > _MAX_RESPONSE_BYTES:
                            raise ToolError("search_response_too_large", "Tavily response exceeds 256 KiB.")
                        data.extend(chunk)
        except (TimeoutError, httpx.TimeoutException):
            raise ToolError("search_timeout", "Tavily search timed out.") from None
        except httpx.HTTPError:
            raise ToolError("search_unavailable", "Tavily search is unavailable.") from None
        try:
            value = json.loads(data)
        except (ValueError, RecursionError):
            value = None
        if not isinstance(value, dict) or not isinstance(items := value.get("results"), list):
            raise ToolError("search_bad_response", "Tavily returned an invalid results list.")
        return results(items, limit, link="url", excerpt="content")
