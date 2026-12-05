"""Bounded public web searches through DDGS or a selected provider."""

import asyncio
import os
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import urlsplit
from urllib.request import getproxies

from ddgs import DDGS
from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException

from ..web_access import source_url
from .approval import ToolError

MAX_QUERY = 128
MAX_RESULTS = 10
Search = Callable[[str, int], Awaitable[list[dict[str, str]]]]


def results(items: list[Any], limit: int, *, link: str, excerpt: str) -> list[dict[str, str]]:
    found = {}
    for item in items:
        if not isinstance(item, dict) or not (url := source_url(item.get(link))) or url in found:
            continue
        title, snippet = item.get("title"), item.get(excerpt)
        found[url] = {
            "url": url,
            "title": title[:300] if isinstance(title, str) else url[:300],
            "snippet": snippet[:1200] if isinstance(snippet, str) else "",
        }
        if len(found) == limit:
            break
    return list(found.values())


def thread_finished(slots: asyncio.Semaphore, task: asyncio.Task) -> None:
    slots.release()
    if not task.cancelled():
        task.exception()


class GenericSearch:
    def __init__(self) -> None:
        self._slots = asyncio.Semaphore(3)

    async def __call__(self, query: str, limit: int) -> list[dict[str, str]]:
        try:
            async with asyncio.timeout(15):
                await self._slots.acquire()
                work = asyncio.create_task(asyncio.to_thread(self._search, query, limit))
                work.add_done_callback(lambda done: thread_finished(self._slots, done))
                return await asyncio.shield(work)
        except TimeoutError:
            raise ToolError("search_timeout", "Search timed out; any late result is discarded.") from None

    @staticmethod
    def _search(query: str, limit: int) -> list[dict[str, str]]:
        proxy = os.getenv("DAPHNIS_SEARCH_PROXY") or os.getenv("DDGS_PROXY") or getproxies().get("https")
        if proxy:
            try:
                address = urlsplit(proxy)
                if address.scheme not in {"http", "https", "socks5", "socks5h"} or not address.hostname:
                    raise ValueError()
                if address.port == 0:
                    raise ValueError()
            except ValueError:
                raise ToolError("search_proxy", "The configured search proxy URL is invalid.") from None
        try:
            items = DDGS(proxy=proxy, timeout=5).text(query, max_results=limit, backend="duckduckgo,brave,mojeek")
        except RatelimitException:
            raise ToolError("search_rate_limit", "The search engine is rate limiting requests.") from None
        except TimeoutException:
            raise ToolError("search_timeout", "The search engine timed out.") from None
        except (DDGSException, OSError, ValueError) as exc:
            detail = str(exc).lower()
            if "proxy" in detail:
                raise ToolError("search_proxy", "The configured search proxy could not be used.") from None
            if "no results" in detail:
                return []
            if "429" in detail or "ratelimit" in detail:
                raise ToolError("search_rate_limit", "The search engine is rate limiting requests.") from None
            if "timeout" in detail or "timed out" in detail:
                raise ToolError("search_timeout", "The search engine timed out.") from None
            raise ToolError("search_unavailable", "The search engine is unavailable.") from None
        return results(items, limit, link="href", excerpt="body")
