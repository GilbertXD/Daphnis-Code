import asyncio
import gzip
import json
import socket
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

from daphnis import History, Operations, Session, TurnStatus
from daphnis.app import Application
from daphnis.events import Event
from daphnis.tool_state import stage_tool_group
from daphnis.tools.approval import ToolError
from daphnis.tools.history import _VISIBLE_TOOL_RESULTS
from daphnis.tools.web_fetch import WebFetch, _resolve
from daphnis.tools.web_search import TavilySearch
from daphnis.usage import UsageTotals, UsageTracker
from daphnis.web_access import (
    NativeWeb,
    WebCapability,
    WebMode,
    choose_web,
)


def sse(*chunks):
    return httpx.Response(200, headers={"content-type": "text/event-stream"},
                          text="".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n")


def delta(message, finish=None, **fields):
    return {"choices": [{"index": 0, "delta": message, "finish_reason": finish, **fields}]}


def complete(message, finish="stop"):
    return httpx.Response(200, json={"choices": [{"index": 0, "message": message, "finish_reason": finish}]})


class PolicyTests(unittest.TestCase):
    def test_native_and_tavily_tracks_stay_strictly_independent(self):
        native_cap = WebCapability(native_search=True, native_fetch=False, native_paid=True)
        tavily_cap = WebCapability()

        native = choose_web(True, native_cap, supports_tools=True, native_available=True,
                            tavily_available=True, allow_paid=True)
        self.assertEqual(native.mode, WebMode.NATIVE)
        self.assertEqual(native.native, NativeWeb(search=True))
        self.assertTrue(native.local_fetch)
        self.assertFalse(native.local_search)

        # Native models never fall back to Tavily when unavailable or unpaid.
        self.assertEqual(choose_web(True, native_cap, supports_tools=True, native_available=False,
                                    tavily_available=True, allow_paid=True).mode, WebMode.DISABLED)
        self.assertEqual(choose_web(True, native_cap, supports_tools=True, native_available=True,
                                    tavily_available=True, allow_paid=False).mode, WebMode.DISABLED)
        self.assertFalse(choose_web(True, native_cap, supports_tools=False, native_available=True,
                                    tavily_available=True, allow_paid=True).local_fetch)

        # Non-native models use Tavily only when configured and tool calling is supported.
        tavily = choose_web(True, tavily_cap, supports_tools=True, native_available=True,
                            tavily_available=True, allow_paid=False)
        self.assertEqual(tavily.mode, WebMode.TAVILY)
        self.assertTrue(tavily.local_search)
        self.assertTrue(tavily.local_fetch)
        self.assertEqual(choose_web(True, tavily_cap, supports_tools=True, native_available=True,
                                    tavily_available=False, allow_paid=False).mode, WebMode.DISABLED)
        self.assertEqual(choose_web(True, tavily_cap, supports_tools=False, native_available=True,
                                    tavily_available=True, allow_paid=False).mode, WebMode.DISABLED)
        self.assertEqual(choose_web(False, tavily_cap, supports_tools=True, native_available=True,
                                    tavily_available=True, allow_paid=True).mode, WebMode.DISABLED)


class ProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def setup_ops(self, provider, model, endpoints, handler, *, tavily_api_key="unit-tavily"):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root / "pyproject.toml").write_text("[project]\nname = 'fixture'\n")
        history = History(root / "sessions")
        app = Application(
            workspace=root, provider=provider, model_id=model, history=history, interactive=True,
            tavily_api_key=tavily_api_key,
            connections={name: {**fields, "transport": httpx.MockTransport(handler)}
                         for name, fields in endpoints.items()},
        )
        ops = Operations(app)
        self.addAsyncCleanup(ops.close)
        sid = ops.initial_session_id
        await ops.rename_session(sid, "web test")
        await ops.set_tools(["read_file"], session_id=sid)
        return app, ops, sid, history

    async def test_deepseek_native_thinking_bounds_and_cross_model_replay(self):
        requests = []
        calls = [{"index": 0, "reasoning_content": "previous search reasoning ", "calls": [{
            "id": "read-1", "type": "deepseek_read_url", "kind": "read_link", "status": "completed",
            "action": {"type": "read_link", "url": "https://example.com/notes"},
            "page": {"url": "https://example.com/notes", "title": "Notes"},
            "signature": "opaque-fixture",
        }]}]
        citation = {"url": "https://example.com/citation", "title": "Cited notes"}
        sources = [{"type": "url_citation", "url_citation": citation}]

        def local(step):
            return {"index": 0, "id": f"local-{step}", "type": "function", "function": {
                "name": "workspace_search", "arguments": json.dumps({"query": "fixture", "mode": "content"}),
            }}

        def handler(request):
            body = json.loads(request.content)
            requests.append(body)
            if len(requests) == 1:
                return sse(
                    delta({"role": "assistant", "reasoning_content": "previous search "},
                          server_tool_event={"type": "call_started", "call": calls[0]["calls"][0]}),
                    delta({"reasoning_content": "reasoning "}),
                    delta({"reasoning_content": "Check the project", "tool_calls": [local(1)],
                           "server_tool_calls": calls, "annotations": sources}, "tool_calls"),
                    {"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 2,
                                               "server_tool_use": {"tool_search": 7, "tool_fetch": 1}}},
                )
            if len(requests) in (2, 3):
                return sse(delta({"role": "assistant", "tool_calls": [local(len(requests))]}, "tool_calls"))
            if body.get("stream"):
                return sse(delta({"role": "assistant", "content": "Done"}, "stop"))
            return complete({"role": "assistant", "content": "Done"})

        app, ops, sid, history = await self.setup_ops("deepseek", "deepseek-flash", {
            "deepseek": {"base_url": "https://api.deepseek.com", "api_key": "unit-deepseek"},
        }, handler)
        events = []
        ops.subscribe("web.activity", events.append)
        await ops.set_tools(["read_file", "workspace_search"], session_id=sid)
        await ops.set_web(True, False, session_id=sid)

        # DeepSeek native with local tools blocks off/low without falling back to Tavily.
        for blocked_mode in ("off", "low"):
            await ops.set_thinking(blocked_mode, session_id=sid)
            blocked = ops.web_settings(sid)
            self.assertEqual(blocked["mode"], "disabled")
            self.assertFalse(blocked["has_paid_option"])
            self.assertIn("on、high 或 max", blocked["reason"] or "")

        await ops.set_thinking("on", session_id=sid)
        ready = ops.web_settings(sid)
        self.assertEqual(ready["mode"], "native")
        self.assertFalse(ready["has_paid_option"])
        self.assertIsNone(ready["reason"])
        ops.set_approval_mode("full", session_id=sid)
        result = await ops.send("Find the notes and check the project", session_id=sid)
        self.assertEqual(result.status, TurnStatus.COMPLETED, result.error)
        self.assertEqual(len(requests), 4)
        for body in requests:
            self.assertEqual([tool["type"] for tool in body["tools"]],
                             ["function", "function", "deepseek_web_search", "deepseek_read_url"])
            self.assertIn("互联网搜索由模型服务端", body["messages"][0]["content"])
        matches = json.loads(requests[1]["messages"][-1]["content"])["matches"]
        self.assertEqual(matches[0]["path"], "pyproject.toml")
        self.assertEqual(requests[1]["messages"][-2]["server_tool_calls"], calls)
        self.assertEqual(requests[1]["messages"][-2]["reasoning_content"], "Check the project")
        self.assertIn(citation["url"], requests[1]["messages"][-2]["content"])
        saved = history.load(sid).messages.snapshot()
        record = next(message for message in saved if "web_context" in message)
        self.assertEqual(record["web_sources"], [citation])
        self.assertEqual(record["web_context"]["value"], calls)
        self.assertEqual(events[0].data["activity"]["action"], "fetch")
        self.assertEqual((ops.turn_usage(sid).web_searches, ops.turn_usage(sid).web_fetches), (7, 1))

        # Switching to a non-native model uses Tavily and strips DeepSeek server_tool_calls.
        app._drop_runtime(sid)
        ops.restore_session(sid)
        await ops.set_model("deepseek", "deepseek-v4-pro", session_id=sid)
        self.assertEqual(ops.web_settings(sid)["mode"], "tavily")
        result = await ops.send("Continue", stream=False, session_id=sid)
        self.assertEqual(result.status, TurnStatus.COMPLETED, result.error)
        self.assertEqual({tool["function"]["name"] for tool in requests[-1]["tools"]},
                         {"read_file", "workspace_search", "web_search", "web_fetch"})
        self.assertIn("当前日期：", requests[-1]["messages"][0]["content"])
        previous = next(message for message in requests[-1]["messages"] if message.get("tool_calls"))
        self.assertIn(citation["url"], previous["content"])
        self.assertNotIn("互联网搜索由模型服务端", requests[-1]["messages"][0]["content"])
        for message in requests[-1]["messages"]:
            self.assertTrue({"web_context", "web_sources", "server_tool_calls"}.isdisjoint(message))

    async def test_web_search_runs_without_approval_while_web_fetch_still_asks(self):
        approvals = []

        def handler(request):
            body = json.loads(request.content)
            last = body["messages"][-1]
            if last["role"] == "tool":
                return complete({"role": "assistant", "content": "Done"})
            if "fetch" in last["content"]:
                return complete({"role": "assistant", "tool_calls": [{
                    "id": "fetch-1", "type": "function", "function": {
                        "name": "web_fetch", "arguments": '{"url":"https://example.com/page"}',
                    },
                }]}, "tool_calls")
            return complete({"role": "assistant", "tool_calls": [{
                "id": "search-1", "type": "function", "function": {
                    "name": "web_search", "arguments": '{"query":"docs"}',
                },
            }]}, "tool_calls")

        app, ops, sid, _ = await self.setup_ops("deepseek", "deepseek-v4-pro", {
            "deepseek": {"base_url": "https://api.deepseek.com", "api_key": "unit-deepseek"},
        }, handler)
        app._tavily_search = AsyncMock(return_value=[
            {"title": "Docs", "url": "https://example.com/docs", "snippet": "Guide"},
        ])

        async def on_approval(event):
            approvals.append(event.data["request"]["tool_name"])
            await asyncio.sleep(0)
            ops.resolve_approval(event.data["request_id"], "deny", session_id=sid)

        ops.subscribe("tool.approval_requested", on_approval)
        ops.set_approval_mode("ask", session_id=sid)
        await ops.set_web(True, False, session_id=sid)

        search_turn = await ops.send("search docs", stream=False, session_id=sid)
        self.assertEqual(search_turn.status, TurnStatus.COMPLETED, search_turn.error)
        self.assertEqual(approvals, [])
        app._tavily_search.assert_awaited_once_with("docs", 5)

        fetch_turn = await ops.send("fetch page", stream=False, session_id=sid)
        self.assertEqual(fetch_turn.status, TurnStatus.COMPLETED, fetch_turn.error)
        self.assertEqual(approvals, ["web_fetch"])

    async def test_disabled_without_tavily_key_explains_reason_and_hides_paid_option(self):
        _, ops, sid, _ = await self.setup_ops("deepseek", "deepseek-v4-pro", {
            "deepseek": {"base_url": "https://api.deepseek.com", "api_key": "unit-deepseek"},
        }, lambda _: complete({"role": "assistant", "content": "ok"}), tavily_api_key=None)
        await ops.set_web(True, False, session_id=sid)
        settings = ops.web_settings(sid)
        self.assertEqual(settings["mode"], "disabled")
        self.assertFalse(settings["has_paid_option"])
        self.assertIn("TAVILY_API_KEY", settings["reason"] or "")

    async def test_legacy_session_restores_workspace_calls_and_deepseek_history(self):
        requests = []

        def handler(request):
            requests.append(json.loads(request.content))
            return complete({"role": "assistant", "content": "Restored"})

        _, ops, initial, history = await self.setup_ops("deepseek", "deepseek-flash", {
            "deepseek": {"base_url": "https://api.deepseek.com", "api_key": "unit-deepseek"},
        }, handler)
        session = Session(ops.session(initial).workspace, "deepseek", "deepseek-flash", thinking="on", title="Legacy")
        history.save(session)
        sid = session.id
        path = history.directory / f"{sid}.json"
        stored = json.loads(path.read_text())
        raw = [{"reasoning_content": "Search step. ", "calls": [{"signature": "opaque-fixture"}]}]
        call_ids = ["previous-name", "previous-alias"]
        stored.update(web_preference="generic", enabled_tools=["search"])
        stored["messages"] = [
            {"role": "user", "content": "Find this in the workspace"},
            {"role": "assistant", "reasoning_content": "Search step. Follow up.",
             "web_context": {"protocol": "deepseek/chat-completions", "value": raw},
             "tool_calls": [{"id": id_, "type": "function", "function": {"name": name, "arguments": "{}"}}
                            for id_, name in zip(call_ids, ("search", "daphnis_workspace_search"), strict=True)]},
            *({"role": "tool", "tool_call_id": id_, "content": "Found"} for id_ in call_ids),
            {"role": "assistant", "content": "Found in the workspace"},
        ]
        path.write_text(json.dumps(stored))
        ops.restore_session(sid)
        self.assertTrue(ops.web_settings(sid)["enabled"])
        self.assertEqual(ops.web_settings(sid)["mode"], "native")

        result = await ops.send("Continue", stream=False, session_id=sid)
        self.assertEqual(result.status, TurnStatus.COMPLETED, result.error)
        replay = next(message for message in requests[0]["messages"] if "tool_calls" in message)
        self.assertEqual([item["function"]["name"] for item in replay["tool_calls"]], ["workspace_search"] * 2)
        self.assertEqual([item["tool_call_id"] for item in requests[0]["messages"] if item["role"] == "tool"], call_ids)
        self.assertEqual(replay["server_tool_calls"], raw)
        self.assertEqual(replay["reasoning_content"], "Follow up.")
        self.assertIn({"type": "deepseek_web_search"}, requests[0]["tools"])

    async def test_mimo_requires_activation_and_paid_auth_without_falling_back(self):
        requests = []
        source = {"type": "url_citation", "title": "MiMo", "url": "https://mimo.mi.com/docs/"}

        def handler(request):
            requests.append(json.loads(request.content))
            return sse(delta({"role": "assistant", "annotations": [source]}),
                       delta({"content": "MiMo reference", "annotations": None}, "stop"),
                       {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2,
                                                  "web_search_usage": {"tool_usage": 2, "page_usage": 3}}})

        _, ops, sid, _ = await self.setup_ops("mimo", "mimo-v2.6-flash", {
            "mimo": {"base_url": "https://api.xiaomimimo.com/v1", "api_key": "unit-mimo", "web_native": True},
            "deepseek": {"base_url": "https://api.deepseek.com", "api_key": "unit-deepseek"},
        }, handler)
        await ops.set_web(True, False, session_id=sid)
        ops.set_approval_mode("full", session_id=sid)
        # Unpaid MiMo stays disabled (does not fall back to Tavily) and explains why.
        unpaid = ops.web_settings(sid)
        self.assertEqual(unpaid["mode"], "disabled")
        self.assertTrue(unpaid["has_paid_option"])
        self.assertIn("付费授权", unpaid["reason"] or "")

        await ops.set_web(True, True, session_id=sid)
        self.assertEqual(ops.web_settings(sid)["mode"], "native")
        result = await ops.send("Find MiMo's docs", session_id=sid)
        self.assertEqual(result.status, TurnStatus.COMPLETED, result.error)
        self.assertEqual([tool["function"]["name"] for tool in requests[0]["tools"] if tool["type"] == "function"],
                         ["read_file", "web_fetch"])
        self.assertIn({"type": "web_search", "max_keyword": 3}, requests[0]["tools"])
        self.assertEqual(ops.message_snapshot(sid)[-1]["web_sources"][0]["url"], source["url"])
        self.assertTrue(ops.turn_usage(sid).web_fee_unknown)

        # Switching provider and back preserves MiMo's paid authorization.
        await ops.set_model("deepseek", "deepseek-v4-pro", session_id=sid)
        self.assertEqual(ops.web_settings(sid)["mode"], "tavily")
        await ops.set_model("mimo", "mimo-v2.6-flash", session_id=sid)
        self.assertTrue(ops.web_settings(sid)["paid"])
        self.assertEqual(ops.web_settings(sid)["mode"], "native")

    async def test_mimo_without_activation_hides_paid_checkbox_and_shows_hint(self):
        _, ops, sid, _ = await self.setup_ops("mimo", "mimo-v2.6-flash", {
            "mimo": {"base_url": "https://api.xiaomimimo.com/v1", "api_key": "unit-mimo"},
        }, lambda _: complete({"role": "assistant", "content": "ok"}))
        await ops.set_web(True, False, session_id=sid)
        settings = ops.web_settings(sid)
        self.assertEqual(settings["mode"], "disabled")
        self.assertFalse(settings["has_paid_option"])
        self.assertIn("MIMO_NATIVE_WEB_SEARCH=1", settings["reason"] or "")

    async def test_resume_never_sends_a_saved_query_to_a_different_scope(self):
        async def unexpected_search(query, limit):
            self.fail(f"A saved search escaped its route: {query}")

        def handler(request):
            last = json.loads(request.content)["messages"][-1]
            self.assertEqual(json.loads(last["content"])["error"]["code"], "tool_route_changed")
            return complete({"role": "assistant", "content": "The selected search route changed."})

        app, ops, initial, history = await self.setup_ops("deepseek", "deepseek-v4-pro", {
            "deepseek": {"base_url": "https://api.deepseek.com", "api_key": "unit-model"},
        }, handler)
        app._tavily_search = unexpected_search
        session = Session(ops.session(initial).workspace, "deepseek", "deepseek-v4-pro", web_enabled=True)
        session.messages.add_user("Resume saved search")
        session.messages = stage_tool_group(session.messages, {
            "role": "assistant", "tool_calls": [{
                "id": "saved", "type": "function", "function": {
                    "name": "web_search", "arguments": '{"query":"public documentation"}',
                },
            }],
        }, scopes={"saved": "web:other"})
        history.save(session)
        ops.restore_session(session.id)
        ops.set_approval_mode("full", session_id=session.id)
        self.assertEqual(ops.web_settings(session.id)["mode"], "tavily")
        recovery = ops.recovery(session.id)
        result = await ops.continue_interrupted_turn(recovery.key, stream=False, session_id=session.id)
        self.assertEqual(result.status, TurnStatus.COMPLETED, result.error)

    async def test_two_sessions_run_tavily_searches_without_sharing_turn_scope(self):
        entered, release = set(), asyncio.Event()

        async def search(query, limit):
            entered.add(query)
            if len(entered) == 2:
                release.set()
            await asyncio.wait_for(release.wait(), 2)
            return [{"title": query, "url": "https://example.com/source", "snippet": ""}]

        def handler(request):
            body = json.loads(request.content)
            last = body["messages"][-1]
            if last["role"] == "tool":
                titles = [item["title"] for item in json.loads(last["content"])["results"]]
                return complete({"role": "assistant", "content": titles[0]})
            return complete({"role": "assistant", "tool_calls": [{
                "id": "same-call-id", "type": "function", "function": {
                    "name": "web_search", "arguments": json.dumps({"query": last["content"]}),
                },
            }]}, "tool_calls")

        app, ops, first, _ = await self.setup_ops("deepseek", "deepseek-v4-pro", {
            "deepseek": {"base_url": "https://api.deepseek.com", "api_key": "unit-deepseek"},
        }, handler)
        second = (await ops.new_session(session_id=first)).id
        await ops.rename_session(second, "Other search")
        app._tavily_search = search
        for session in (first, second):
            await ops.set_web(True, False, session_id=session)
            ops.set_approval_mode("full", session_id=session)
        turns = await asyncio.gather(
            ops.send("First query", stream=False, session_id=first),
            ops.send("Second query", stream=False, session_id=second),
        )
        self.assertTrue(all(turn.status is TurnStatus.COMPLETED for turn in turns))
        self.assertEqual(ops.message_snapshot(first)[-1]["content"], "First query")
        self.assertEqual(ops.message_snapshot(second)[-1]["content"], "Second query")
        self.assertEqual([ops.turn_usage(session).web_searches for session in (first, second)], [1, 1])


class LocalWebTests(unittest.IsolatedAsyncioTestCase):
    async def test_dns_and_redirect_validation_and_chunked_pages(self):
        fetch = WebFetch()
        sock = asyncio.get_running_loop()
        public = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        private = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))]
        with (patch.object(sock, "getaddrinfo", AsyncMock(return_value=public + private)),
              self.assertRaisesRegex(ToolError, "non-public")):
            await _resolve(httpx.URL("https://example.com"))
        recorded = []

        def redirect(request):
            recorded.append(request)
            return httpx.Response(302, headers={"Location": "http://localhost/"})

        with (patch.object(sock, "getaddrinfo", AsyncMock(return_value=public)),
              patch("daphnis.tools.web_fetch.PinnedHTTP", return_value=httpx.MockTransport(redirect)),
              self.assertRaisesRegex(ToolError, "public HTTP")):
            await fetch("https://example.com", 0)
        self.assertEqual(len(recorded), 1)
        self.assertNotIn("Authorization", recorded[0].headers)
        self.assertIn("Daphnis/", recorded[0].headers["User-Agent"])

        def long_page(request):
            return httpx.Response(200, headers={"content-type": "text/plain"},
                                  stream=httpx.ByteStream(b"a" * 21_000))

        with (patch.object(sock, "getaddrinfo", AsyncMock(return_value=public)),
              patch("daphnis.tools.web_fetch.PinnedHTTP", side_effect=lambda _: httpx.MockTransport(long_page))):
            first = await fetch("https://example.com/doc.txt", 0)
            second = await fetch("https://example.com/doc.txt", first["next_offset"])
        self.assertTrue(first["truncated"])
        self.assertFalse(second["truncated"])
        self.assertEqual(len(first["markdown"] + second["markdown"]), 21_000)

    async def test_web_fetch_supports_gzip_deflate_json_and_blocks_zip_bombs(self):
        fetch = WebFetch()
        sock = asyncio.get_running_loop()
        public = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]

        gzip_body = gzip.compress(b'{"hello": "world"}')
        deflate_body = zlib.compress(b"# Heading\n\nBody text")
        bomb_body = gzip.compress(b"x" * (2 * 1024 * 1024 + 1024))

        with (patch.object(sock, "getaddrinfo", AsyncMock(return_value=public)),
              patch("daphnis.tools.web_fetch.PinnedHTTP", return_value=httpx.MockTransport(
                  lambda _: httpx.Response(
                      200,
                      headers={"content-type": "application/json", "content-encoding": "gzip"},
                      stream=httpx.ByteStream(gzip_body),
                  )
              ))):
            page = await fetch("https://example.com/api.json", 0)
        self.assertEqual(page["markdown"], '{"hello": "world"}')

        with (patch.object(sock, "getaddrinfo", AsyncMock(return_value=public)),
              patch("daphnis.tools.web_fetch.PinnedHTTP", return_value=httpx.MockTransport(
                  lambda _: httpx.Response(
                      200,
                      headers={"content-type": "text/markdown", "content-encoding": "deflate"},
                      stream=httpx.ByteStream(deflate_body),
                  )
              ))):
            page = await fetch("https://example.com/readme.md", 0)
        self.assertIn("# Heading", page["markdown"])

        with (patch.object(sock, "getaddrinfo", AsyncMock(return_value=public)),
              patch("daphnis.tools.web_fetch.PinnedHTTP", return_value=httpx.MockTransport(
                  lambda _: httpx.Response(
                      200,
                      headers={"content-type": "text/plain", "content-encoding": "gzip"},
                      stream=httpx.ByteStream(bomb_body),
                  )
              )),
              self.assertRaises(ToolError) as raised):
            await fetch("https://example.com/bomb.txt", 0)
        self.assertEqual(raised.exception.code, "fetch_too_large")

    async def test_body_limits_and_network_failures_are_reported(self):
        fetch = WebFetch()
        sock = asyncio.get_running_loop()
        public = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        fixtures = (
            ("fetch_http", httpx.Response(404)),
            ("fetch_content_type", httpx.Response(200, headers={"content-type": "application/pdf"})),
            ("fetch_content_encoding", httpx.Response(200, headers={"content-type": "text/plain", "content-encoding": "br"})),
            ("fetch_too_large", httpx.Response(200, headers={"content-type": "text/plain"},
                                               stream=httpx.ByteStream(b"a" * (2 * 1024 * 1024 + 1)))),
            ("no_readable_content", httpx.Response(200, headers={"content-type": "text/html"},
                                                   stream=httpx.ByteStream(b"<script>start()</script>"))),
        )
        for code, response in fixtures:
            with (self.subTest(code=code), patch.object(sock, "getaddrinfo", AsyncMock(return_value=public)),
                  patch("daphnis.tools.web_fetch.PinnedHTTP", return_value=httpx.MockTransport(lambda _, item=response: item)),
                  self.assertRaises(ToolError) as raised):
                await fetch("https://example.com/notes", 0)
            self.assertEqual(raised.exception.code, code)

    async def test_tavily_search_request_and_error_handling(self):
        seen = []

        def handler(request):
            seen.append(request)
            query = json.loads(request.content)["query"]
            if query == "auth":
                return httpx.Response(401)
            if query == "limit":
                return httpx.Response(429)
            if query == "huge":
                return httpx.Response(200, stream=httpx.ByteStream(b"{" + b" " * (256 * 1024) + b"}"))
            return httpx.Response(200, json={"results": [
                {"title": "Doc", "url": "https://example.com/doc", "content": "Summary", "published_date": "2026-12-03"},
                {"title": "Duplicate", "url": "https://example.com/doc", "content": "Ignored"},
            ]})

        search = TavilySearch("tvly-secret", transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(search.aclose)

        items = await search("python", 3, time_range="month", topic="news")
        self.assertEqual(items, [{
            "url": "https://example.com/doc", "title": "Doc", "snippet": "Summary", "published_date": "2026-12-03",
        }])
        self.assertEqual(seen[0].headers["Authorization"], "Bearer tvly-secret")
        self.assertEqual(json.loads(seen[0].content), {
            "query": "python", "max_results": 3, "search_depth": "basic",
            "time_range": "month", "topic": "news",
        })

        for query, code in (("auth", "search_auth"), ("limit", "search_rate_limit"), ("huge", "search_response_too_large")):
            with self.subTest(query=query), self.assertRaises(ToolError) as raised:
                await search(query, 2)
            self.assertEqual(raised.exception.code, code)

    def test_history_lookup_and_usage_tracker_web_semantics(self):
        self.assertIn("web_search", _VISIBLE_TOOL_RESULTS)
        self.assertIn("web_fetch", _VISIBLE_TOOL_RESULTS)

        tracker = UsageTracker("s1", UsageTotals())
        tracker.observe(Event(name="turn.started", session_id="s1", turn_id="t1", data={}))
        tracker.observe(Event(name="model.started", session_id="s1", turn_id="t1", data={"request_number": 1}))
        tracker.observe(Event(name="web.activity", session_id="s1", turn_id="t1", data={"request_number": 1}))
        self.assertFalse(tracker.session.web_usage_unknown)
        tracker.observe(Event(name="model.finished", session_id="s1", turn_id="t1",
                              data={"request_number": 1, "response": {"choices": []}}))
        self.assertTrue(tracker.session.web_usage_unknown)
