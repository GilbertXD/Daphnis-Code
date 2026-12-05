"""DeepSeek's independent search API, scoped to its own configured connection."""

import asyncio
import json
from collections.abc import Mapping
from functools import partial
from typing import Any

import httpx

from ..tools.approval import ToolError
from ..tools.web_search import Search, results

_URL = "https://api.deepseek.com/v1/tools/search"


def search_backend(connection: Mapping[str, Any]) -> Search | None:
    key = connection.get("api_key")
    if not isinstance(key, str) or not key.strip() or connection.get("web_provider") is not True:
        return None
    return partial(search, key, asyncio.Semaphore(3))


async def search(key: str, slots: asyncio.Semaphore, query: str, limit: int) -> list[dict[str, str]]:
    try:
        async with (
            asyncio.timeout(15), slots, httpx.AsyncClient(timeout=10) as client,
            client.stream("POST", _URL, headers={"Authorization": f"Bearer {key}"},
                          json={"query": query, "count": limit}) as response,
        ):
            if response.status_code == 429:
                raise ToolError("search_rate_limit", "The provider is rate limiting search requests.")
            if response.status_code != 200:
                raise ToolError("search_failed", f"The search provider returned HTTP {response.status_code}.")
            data = bytearray()
            async for chunk in response.aiter_bytes():
                if len(data) + len(chunk) > 256 * 1024:
                    raise ToolError("search_response_too_large", "The provider response exceeds 256 KiB.")
                data.extend(chunk)
    except (TimeoutError, httpx.TimeoutException):
        raise ToolError("search_timeout", "The search provider timed out.") from None
    except httpx.HTTPError:
        raise ToolError("search_unavailable", "The search provider is unavailable.") from None
    try:
        value = json.loads(data)
    except (ValueError, RecursionError):
        value = None
    if not isinstance(value, dict) or not isinstance(items := value.get("results"), list):
        raise ToolError("search_bad_response", "The search provider returned an invalid results list.")
    return results(items, limit, link="url", excerpt="snippet")
