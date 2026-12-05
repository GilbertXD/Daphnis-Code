"""Read bounded public HTTP responses with per-hop DNS and address pinning."""

import asyncio
import socket
import zlib
from pathlib import PurePosixPath

import httpx
from lxml.etree import LxmlError

from ..mcp.public_http import is_public_ip
from ..web_access import source_url
from .approval import ToolError

_MAX_BYTES = 2 * 1024 * 1024
_MAX_CHARS = 20_000
_REDIRECTS = {301, 302, 303, 307, 308}
_TEXT_MEDIA = {"text/plain", "text/markdown", "text/x-markdown", "application/json"}
_ALLOWED_MEDIA = _TEXT_MEDIA | {"text/html", "application/xhtml+xml"}
_USER_AGENT = "Mozilla/5.0 (compatible; Daphnis/0.1; +https://github.com/GilbertXD/Daphnis-Code)"


def _thread_finished(slots: asyncio.Semaphore, task: asyncio.Task) -> None:
    slots.release()
    if not task.cancelled():
        task.exception()


class PinnedHTTP(httpx.AsyncHTTPTransport):
    def __init__(self, address: str):
        super().__init__(trust_env=False)
        self.address = address

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await super().handle_async_request(httpx.Request(
            request.method, request.url.copy_with(host=self.address), headers=request.headers, stream=request.stream,
            extensions={**request.extensions, "sni_hostname": request.url.raw_host.decode("ascii")},
        ))


async def _resolve(url: httpx.URL) -> str:
    host = url.host.rstrip(".").lower()
    port = 443 if url.scheme == "https" else 80
    if (
        not source_url(str(url)) or url.userinfo or url.port not in (None, port)
        or host == "localhost" or host.endswith((".localhost", ".local", ".internal", ".home.arpa"))
    ):
        raise ToolError("unsafe_url", "Use a public HTTP(S) URL on its default port, without credentials.")
    try:
        async with asyncio.timeout(5):
            records = await asyncio.get_running_loop().getaddrinfo(
                url.raw_host.decode("ascii"), port, type=socket.SOCK_STREAM,
            )
    except (OSError, TimeoutError):
        raise ToolError("fetch_dns", "The website hostname could not be resolved.") from None
    addresses = [record[4][0] for record in records]
    if not addresses or not all(map(is_public_ip, addresses)):
        raise ToolError("unsafe_url", "The website resolves to a non-public address.")
    return next((address for address in addresses if ":" not in address), addresses[0])


def _html(body: bytes, url: str) -> tuple[str, str]:
    from trafilatura import extract, load_html

    tree = load_html(body)
    if tree is None:
        return "", ""
    title = " ".join((tree.findtext(".//title") or "").split())
    body = extract(tree, url=url, output_format="markdown", include_links=True,
                   include_tables=True, include_comments=False, favor_recall=True)
    return title, body or ""


async def _read_bounded_body(response: httpx.Response, encoding: str) -> bytes:
    if encoding in ("", "identity"):
        data = bytearray()
        async for chunk in response.aiter_raw():
            if len(data) + len(chunk) > _MAX_BYTES:
                raise ToolError("fetch_too_large", "The webpage exceeds the 2 MiB request limit.")
            data.extend(chunk)
        return bytes(data)

    wbits = 16 + zlib.MAX_WBITS if encoding == "gzip" else zlib.MAX_WBITS
    decompressor = zlib.decompressobj(wbits)
    raw_size = 0
    data = bytearray()
    try:
        async for chunk in response.aiter_raw():
            raw_size += len(chunk)
            if raw_size > _MAX_BYTES:
                raise ToolError("fetch_too_large", "The webpage exceeds the 2 MiB request limit.")
            if not chunk:
                continue
            remaining = _MAX_BYTES - len(data)
            piece = decompressor.decompress(chunk, remaining + 1)
            if len(data) + len(piece) > _MAX_BYTES or decompressor.unconsumed_tail:
                raise ToolError("fetch_too_large", "The webpage exceeds the 2 MiB request limit.")
            data.extend(piece)
        tail = decompressor.flush(_MAX_BYTES - len(data) + 1)
        if len(data) + len(tail) > _MAX_BYTES:
            raise ToolError("fetch_too_large", "The webpage exceeds the 2 MiB request limit.")
        data.extend(tail)
    except zlib.error:
        raise ToolError("fetch_failed", "The compressed webpage could not be decoded.") from None
    return bytes(data)


class WebFetch:
    def __init__(self) -> None:
        self._slots = asyncio.Semaphore(4)
        self._parsers = asyncio.Semaphore(2)

    async def __call__(self, raw_url: str, offset: int) -> dict:
        if not source_url(raw_url):
            raise ToolError("unsafe_url", "Use an absolute public HTTP(S) URL without credentials.")
        try:
            async with asyncio.timeout(20):
                async with self._slots:
                    final, response, data = await self._read(raw_url)
                media = response.headers.get("content-type", "").partition(";")[0].strip().lower()
                if media in _TEXT_MEDIA:
                    title = PurePosixPath(final.path).name or final.host
                    try:
                        markdown = data.decode(response.encoding or "utf-8", errors="replace")
                    except LookupError:
                        markdown = data.decode("utf-8", errors="replace")
                else:
                    await self._parsers.acquire()
                    task = asyncio.create_task(asyncio.to_thread(_html, data, str(final)))
                    task.add_done_callback(lambda done: _thread_finished(self._parsers, done))
                    title, markdown = await asyncio.shield(task)
        except (httpx.TimeoutException, TimeoutError):
            raise ToolError("fetch_timeout", "The webpage request timed out.") from None
        except (httpx.HTTPError, httpx.InvalidURL):
            raise ToolError("fetch_failed", "The webpage request failed.") from None
        except (LxmlError, ValueError, RecursionError):
            raise ToolError("fetch_extract_failed", "The webpage could not be converted to Markdown.") from None
        if not markdown.strip():
            raise ToolError("no_readable_content", "No readable text was found. The page may require JavaScript or sign-in.")
        if offset >= len(markdown):
            raise ToolError("invalid_offset", "The requested offset is outside the extracted text.")
        end = min(offset + _MAX_CHARS, len(markdown))
        return {
            "url": raw_url, "final_url": str(final), "title": (title or final.host)[:300],
            "markdown": markdown[offset:end], "offset": offset, "total_chars": len(markdown),
            "truncated": end < len(markdown), "next_offset": end if end < len(markdown) else None,
        }

    @staticmethod
    async def _read(raw_url: str) -> tuple[httpx.URL, httpx.Response, bytes]:
        url = httpx.URL(raw_url).copy_with(fragment=None)
        headers = {
            "Accept": "text/html, text/markdown, text/plain, application/json",
            "Accept-Encoding": "gzip, deflate",
            "User-Agent": _USER_AGENT,
        }
        for _ in range(5):
            address = await _resolve(url)
            async with (
                httpx.AsyncClient(transport=PinnedHTTP(address), trust_env=False,
                                  follow_redirects=False, timeout=8) as client,
                client.stream("GET", url, headers=headers) as response,
            ):
                if response.status_code in _REDIRECTS:
                    if not (location := response.headers.get("location")):
                        raise ToolError("fetch_redirect", "The redirect did not provide a destination.")
                    url = url.join(location).copy_with(fragment=None)
                    continue
                if response.status_code != 200:
                    raise ToolError("fetch_http", f"The webpage returned HTTP {response.status_code}.")
                media = response.headers.get("content-type", "").partition(";")[0].strip().lower()
                if media not in _ALLOWED_MEDIA:
                    raise ToolError("fetch_content_type", "Only HTML, Markdown, plain text, and JSON pages can be read.")
                encoding = response.headers.get("content-encoding", "").strip().lower()
                if encoding not in ("", "identity", "gzip", "deflate"):
                    raise ToolError("fetch_content_encoding", "The server returned an unsupported content encoding.")
                data = await _read_bounded_body(response, encoding)
                return url, response, data
        raise ToolError("fetch_redirect", "The webpage exceeded the redirect limit.")
