import asyncio
import json
import socket
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
from ddgs.exceptions import DDGSException, RatelimitException

from daphnis import History, Operations, Session, TurnStatus
from daphnis.app import Application
from daphnis.tool_state import stage_tool_group
from daphnis.tools.approval import ToolError
from daphnis.tools.web_fetch import WebFetch, _resolve
from daphnis.tools.web_search import GenericSearch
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
    def test_configured_priority_and_independent_reading(self):
        cap = WebCapability(native_search=True, native_fetch=False, provider_search=True,
                            native_paid=True, provider_paid=True)
        switches = {"supports_tools": True, "native_available": True, "provider_available": True,
                    "allow_paid": True}

        def plan(enabled=True, **overrides):
            return choose_web(enabled, cap, **(switches | overrides))

        native = plan()
        self.assertEqual(native.mode, WebMode.NATIVE)
        self.assertEqual(native.native, NativeWeb(search=True))
        self.assertTrue(native.local_fetch)
        self.assertFalse(native.local_search)
        self.assertEqual(plan(native_available=False).mode, WebMode.PROVIDER)
        self.assertEqual(plan(allow_paid=False).mode, WebMode.GENERIC)
        self.assertEqual(plan(False).mode, WebMode.DISABLED)
        self.assertEqual(plan(supports_tools=False).mode, WebMode.NATIVE)
        self.assertFalse(plan(supports_tools=False).local_fetch)
        self.assertEqual(plan(native_available=False, supports_tools=False).mode, WebMode.DISABLED)


class ProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def setup_ops(self, provider, model, endpoints, handler):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root / "pyproject.toml").write_text("[project]\nname = 'fixture'\n")
        history = History(root / "sessions")
        app = Application(
            workspace=root, provider=provider, model_id=model, history=history, interactive=True,
            connections={name: {**fields, "transport": httpx.MockTransport(handler)}
                         for name, fields in endpoints.items()},
        )
        ops = Operations(app)
        self.addAsyncCleanup(ops.close)
        sid = ops.initial_session_id
        await ops.rename_session(sid, "web test")
        await ops.set_tools(["read_file"], session_id=sid)
        return app, ops, sid, history

    async def test_deepseek_native_mixes_local_calls_and_replays_only_on_own_protocol(self):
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
            if (any(tool["type"] == "deepseek_web_search" for tool in body["tools"])
                and any(tool.get("function", {}).get("name") == "search" for tool in body["tools"])
            ):
                return httpx.Response(400, json={"error": {"message": "The name search is reserved."}})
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
            "mimo": {"base_url": "http://localhost:8010"},
        }, handler)
        events = []
        ops.subscribe("web.activity", events.append)
        await ops.set_tools(["read_file", "workspace_search"], session_id=sid)
        await ops.set_web(True, False, session_id=sid)
        await ops.set_thinking("off", session_id=sid)
        self.assertEqual(ops.web_settings(sid)["mode"], "generic")
        await ops.set_thinking("on", session_id=sid)
        self.assertEqual(ops.web_settings(sid)["mode"], "native")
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
        self.assertEqual(requests[1]["messages"][-2]["tool_calls"][0]["function"]["name"],
                         "workspace_search")
        self.assertEqual(requests[1]["messages"][-2]["server_tool_calls"], calls)
        self.assertEqual(requests[1]["messages"][-2]["reasoning_content"], "Check the project")
        self.assertIn(citation["url"], requests[1]["messages"][-2]["content"])
        saved = history.load(sid).messages.snapshot()
        record = next(message for message in saved if "web_context" in message)
        self.assertEqual(record["tool_calls"][0]["function"]["name"], "workspace_search")
        self.assertEqual(record["web_sources"], [citation])
        self.assertEqual(record["web_context"]["value"], calls)
        self.assertEqual(record["reasoning_content"], "Check the project")
        self.assertNotIn(citation["url"], record.get("content") or "")
        self.assertEqual(events[0].data["activity"]["action"], "fetch")
        self.assertEqual((ops.turn_usage(sid).web_searches, ops.turn_usage(sid).web_fetches), (7, 1))

        app._drop_runtime(sid)
        ops.restore_session(sid)
        await ops.set_model("mimo", "mimo-v2.6-flash", session_id=sid)
        result = await ops.send("Continue", stream=False, session_id=sid)
        self.assertEqual(result.status, TurnStatus.COMPLETED, result.error)
        self.assertEqual({tool["function"]["name"] for tool in requests[-1]["tools"]},
                         {"read_file", "workspace_search", "web_search", "web_fetch"})
        previous = next(message for message in requests[-1]["messages"] if message.get("tool_calls"))
        self.assertEqual(previous["tool_calls"][0]["function"]["name"], "workspace_search")
        self.assertIn(citation["url"], previous["content"])
        self.assertNotIn("互联网搜索由模型服务端", requests[-1]["messages"][0]["content"])
        for message in requests[-1]["messages"]:
            self.assertTrue({"web_context", "web_sources", "server_tool_calls"}.isdisjoint(message))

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

    async def test_mimo_opt_in_sources_first_and_local_fetch(self):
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
        }, handler)
        await ops.set_web(True, False, session_id=sid)
        ops.set_approval_mode("full", session_id=sid)
        self.assertEqual(ops.web_settings(sid)["mode"], "generic")
        await ops.set_web(True, True, session_id=sid)
        result = await ops.send("Find MiMo's docs", session_id=sid)
        self.assertEqual(result.status, TurnStatus.COMPLETED, result.error)
        self.assertEqual([tool["function"]["name"] for tool in requests[0]["tools"] if tool["type"] == "function"],
                         ["read_file", "web_fetch"])
        self.assertIn({"type": "web_search", "max_keyword": 3}, requests[0]["tools"])
        self.assertEqual(ops.message_snapshot(sid)[-1]["web_sources"][0]["url"], source["url"])
        self.assertTrue(ops.turn_usage(sid).web_fee_unknown)

    async def test_provider_error_does_not_switch_and_policy_confines_account(self):
        requests, replies = [], []
        foreign = AsyncMock(return_value=[])

        def handler(request):
            body = json.loads(request.content)
            requests.append(body)
            if body["messages"][-1]["role"] == "tool":
                replies.append(json.loads(body["messages"][-1]["content"]))
                return complete({"role": "assistant", "content": "Received the search result."})
            return complete({"role": "assistant", "tool_calls": [{
                "id": "search", "type": "function", "function": {
                    "name": "web_search", "arguments": '{"query":"public docs","limit":2}',
                },
            }]}, "tool_calls")

        app, ops, sid, _ = await self.setup_ops("deepseek", "deepseek-v4-pro", {
            "deepseek": {"base_url": "https://api.deepseek.com", "api_key": "unit-model", "web_provider": True},
            "mimo": {"base_url": "http://localhost:8010"},
        }, handler)
        app._generic_search = foreign
        await ops.set_web(True, False, session_id=sid)
        self.assertEqual(ops.web_settings(sid)["mode"], "generic")
        await ops.set_web(True, True, session_id=sid)
        ops.set_approval_mode("full", session_id=sid)
        self.assertEqual(ops.web_settings(sid)["mode"], "provider")
        sent = []
        source = {"title": "Reference", "url": "https://example.com/reference", "snippet": "Details"}

        def provider(request):
            sent.append(request)
            return httpx.Response(429) if len(sent) == 1 else httpx.Response(200, json={"results": [source]})

        clients = [httpx.AsyncClient(transport=httpx.MockTransport(provider)) for _ in range(2)]
        with patch("daphnis.models.deepseek_search.httpx.AsyncClient", side_effect=clients):
            result = await ops.send("Search", stream=False, session_id=sid)
            self.assertEqual(result.status, TurnStatus.COMPLETED, result.error)
            self.assertEqual(replies[-1]["error"]["code"], "search_rate_limit")
            foreign.assert_not_awaited()
            result = await ops.send("Try again", stream=False, session_id=sid)
            self.assertEqual(result.status, TurnStatus.COMPLETED, result.error)
        self.assertEqual(json.loads(sent[0].content), {"query": "public docs", "count": 2})
        self.assertEqual(replies[-1]["results"], [source])
        self.assertEqual(ops.turn_usage(sid).web_searches, 1)
        self.assertTrue(ops.turn_usage(sid).web_fee_unknown)
        foreign.assert_not_awaited()

        await ops.set_model("mimo", "mimo-v2.6-flash", session_id=sid)
        self.assertEqual(ops.web_settings(sid)["mode"], "generic")
        self.assertFalse(ops.web_settings(sid)["paid"])
        result = await ops.send("Search", stream=False, session_id=sid)
        self.assertEqual(result.status, TurnStatus.COMPLETED, result.error)
        foreign.assert_awaited_once_with("public docs", 2)
        await ops.set_web(False, False, session_id=sid)
        result = await ops.send("No network", stream=False, session_id=sid)
        self.assertEqual(result.status, TurnStatus.COMPLETED, result.error)
        self.assertEqual([tool["function"]["name"] for tool in requests[-1]["tools"]], ["read_file"])
        self.assertEqual(replies[-1]["error"]["code"], "unknown_tool")


    async def test_resume_never_sends_a_saved_query_to_a_different_backend(self):
        async def unexpected_search(query, limit):
            self.fail(f"A saved search escaped its route: {query}")

        def handler(request):
            last = json.loads(request.content)["messages"][-1]
            self.assertEqual(json.loads(last["content"])["error"]["code"], "tool_route_changed")
            return complete({"role": "assistant", "content": "The selected search route changed."})

        app, ops, initial, history = await self.setup_ops("deepseek", "deepseek-v4-pro", {
            "deepseek": {"base_url": "https://api.deepseek.com", "api_key": "unit-model", "web_provider": True},
        }, handler)
        app._provider_search["deepseek"] = unexpected_search
        session = Session(ops.session(initial).workspace, "deepseek", "deepseek-v4-pro",
                          web_enabled=True, web_paid_provider="deepseek")
        session.messages.add_user("Resume saved search")
        session.messages = stage_tool_group(session.messages, {
            "role": "assistant", "tool_calls": [{
                "id": "saved", "type": "function", "function": {
                    "name": "web_search", "arguments": '{"query":"public documentation"}',
                },
            }],
        }, scopes={"saved": "web:generic"})
        history.save(session)
        ops.restore_session(session.id)
        ops.set_approval_mode("full", session_id=session.id)
        self.assertEqual(ops.web_settings(session.id)["mode"], "provider")
        recovery = ops.recovery(session.id)
        result = await ops.continue_interrupted_turn(recovery.key, stream=False, session_id=session.id)
        self.assertEqual(result.status, TurnStatus.COMPLETED, result.error)

    async def test_two_sessions_run_generic_searches_without_sharing_turn_scope(self):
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

        app, ops, first, _ = await self.setup_ops("mimo", "mimo-v2.6-flash", {
            "mimo": {"base_url": "http://localhost:8010"},
        }, handler)
        second = (await ops.new_session(session_id=first)).id
        await ops.rename_session(second, "Other search")
        app._generic_search = search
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

    async def test_body_limits_and_network_failures_are_reported(self):
        fetch = WebFetch()
        sock = asyncio.get_running_loop()
        public = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        fixtures = (
            ("fetch_http", httpx.Response(404)),
            ("fetch_content_type", httpx.Response(200, headers={"content-type": "application/pdf"})),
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

    async def test_ddgs_errors_and_cancellation_discard_late_results(self):
        search = GenericSearch()
        with patch("daphnis.tools.web_search.DDGS") as ddgs:
            ddgs.return_value.text.side_effect = DDGSException("No results found.")
            self.assertEqual(await search("lookup", 2), [])
            ddgs.return_value.text.side_effect = RatelimitException()
            with self.assertRaisesRegex(ToolError, "rate limiting"):
                await search("lookup", 2)

        entered, finish = threading.Event(), threading.Event()

        def work(query, limit):
            entered.set()
            finish.wait(3)
            return [{"title": "Discarded"}]

        with patch.object(search, "_search", side_effect=work):
            task = asyncio.create_task(search("late", 1))
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                self.assertEqual(search._slots._value, 2)
            finally:
                finish.set()
            async with asyncio.timeout(2):
                while search._slots._value != 3:
                    await asyncio.sleep(0)
