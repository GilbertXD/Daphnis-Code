import asyncio
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from base64 import b64encode
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlencode

import httpx
from PIL import Image
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from test_document_attachments import document
from test_document_models import FileService

from daphnis import History, Operations, Session
from daphnis.agent import TITLE_PROMPT
from daphnis.app import Application
from daphnis.attachments import MAX_IMAGE_BYTES, TextResourceInput
from daphnis.history import SessionLease
from daphnis.tool_state import PENDING, TOOL_STATE
from daphnis.turn_state import LOADED_SKILLS
from daphnis.web.bridge import Bridge
from daphnis.web.redaction import Redactor
from daphnis.web.server import create_app

ORIGIN = "http://127.0.0.1:8765"
API_KEY = "test-model-key-with-distinct-fragments"


def chunk(delta, finish=None, usage=None):
    return (
        "data: " + json.dumps({
            "id": "stream-test",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            **({"usage": usage} if usage else {}),
        }) + "\n\n"
    ).encode()


def image_bytes(fmt, color="red"):
    output = BytesIO()
    with Image.new("RGB", (16, 24), color) as image:
        image.save(output, fmt)
    return output.getvalue()


class PausedReply(httpx.AsyncByteStream):
    def __init__(self, partial, resume, remainder):
        self.partial, self.resume, self.remainder = partial, resume, remainder

    async def __aiter__(self):
        yield self.partial
        await self.resume.wait()
        yield self.remainder


class WebTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.workspace = root / "work"
        self.workspace.mkdir()
        self.history = History(root / "sessions")
        self.requests = []
        self.title_requests = []
        self.titles_at_reply = []
        self.selected_session = ""
        self.parallel_gates = {}
        self.resume = None
        self.overflowed = False
        self.resource_failed = False
        self.summary_mode = ""
        self.summary_started = threading.Event()
        self.summary_stopped = threading.Event()
        self.files = FileService()

        async def provider(request):
            if request.url.path == "/files":
                return await self.files(request)
            body = json.loads(request.content)
            if body["messages"][0]["content"] == TITLE_PROMPT:
                self.title_requests.append(body)
                source = body["messages"][-1]["content"]
                if source.startswith("User: [REDACTED]"):
                    return httpx.Response(200, json={
                        "choices": [{
                            "index": 0, "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "本会话的标题是：“整理首条消息”"},
                        }],
                        "usage": {"prompt_tokens": 8, "completion_tokens": 4},
                    })
                return httpx.Response(503, json={"error": {"message": "Title unavailable"}})
            self.requests.append(body)
            if len(self.bridge.runs) == 1:
                self.titles_at_reply.append(self.history.load(next(iter(self.bridge.runs))).title)
            last = body["messages"][-1]
            if "Summarize the conversation" in body["messages"][0]["content"]:
                if self.summary_mode == "hold":
                    self.summary_started.set()
                    try:
                        await asyncio.Future()
                    finally:
                        self.summary_stopped.set()
                summary = json.dumps({
                    "goals": "continue", "progress": "recorded old state",
                    "files": "", "next_steps": "reply",
                })
                return httpx.Response(200, json={"choices": [{
                    "index": 0, "message": {
                        "role": "assistant", "content": "invalid summary" if self.summary_mode == "fail" else summary,
                    }, "finish_reason": "stop",
                }]})
            if last.get("content") == "overflow" and not self.overflowed:
                self.overflowed = True
                return httpx.Response(400, json={"error": {"code": "context_window_exceeded"}})
            content = last.get("content")
            if content in ("parallel A", "parallel B"):
                side = content[-1]
                gate = self.parallel_gates[side] = asyncio.Event()
                call = chunk({"tool_calls": [{
                    "index": 0, "id": "parallel-call", "type": "function", "function": {
                        "name": "apply_patch", "arguments": json.dumps({
                            "patch": f"--- /dev/null\n+++ b/{side}.txt\n@@ -0,0 +1 @@\n+{side}\n",
                        }),
                    },
                }]}, "tool_calls")
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=PausedReply(
                    chunk({"role": "assistant", "content": f"{side} streaming"}), gate, call + b"data: [DONE]\n\n",
                ))
            if last["role"] == "tool" and body["messages"][1]["content"] in ("parallel A", "parallel B"):
                side = body["messages"][1]["content"][-1]
                data = chunk({"role": "assistant", "content": f"{side} complete"}, "stop", {
                    "prompt_tokens": 6 if side == "A" else 16, "completion_tokens": 1,
                })
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=data + b"data: [DONE]\n\n")
            if content == "pause" or (isinstance(content, list) and content[0]["text"].startswith("pause-images")):
                self.resume = asyncio.Event()
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=PausedReply(
                    chunk({"role": "assistant", "content": "prefix " + API_KEY[:17]}),
                    self.resume,
                    chunk({"content": API_KEY[17:]}, "stop") + b"data: [DONE]\n\n",
                ))
            if last.get("content") == "resource-retry" and not self.resource_failed:
                self.resource_failed = True
                return httpx.Response(400, json={"error": {"message": "Fixture first resource turn fails.", "echo": body}})
            if last.get("content") == "force-error":
                return httpx.Response(429, json={"error": {"api_key": API_KEY, "message": "Rate limit"}})
            if content == "exercise user questions":
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=chunk({
                    "role": "assistant", "tool_calls": [{
                        "index": 0, "id": "ask-fixture", "type": "function", "function": {
                            "name": "ask_user", "arguments": json.dumps({"questions": [
                                {"id": "scope", "type": "single_select", "question": "Which scope?", "options": ["A", "B"]},
                                {"id": "checks", "type": "multi_select", "question": "Which checks?", "options": ["C", "D"]},
                                {"id": "note", "type": "text", "question": "Any note?"},
                            ]}),
                        },
                    }],
                }, "tool_calls") + b"data: [DONE]\n\n")
            if content == "exercise skill loading":
                self.resume = asyncio.Event()
                calls = [
                    ("fixed", {"skill_id": "global:fixed-review"}),
                    ("manifest", {"skill_id": "project:code-review"}),
                    ("repeat", {"skill_id": "project:code-review", "path": "SKILL.md"}),
                    ("reference", {"skill_id": "project:code-review", "path": "references/notes.md"}),
                    ("failed", {"skill_id": "project:unread", "start_line": 999}),
                ]
                response = chunk({"tool_calls": [
                    {"index": index, "id": call_id, "type": "function", "function": {
                        "name": "read_skill", "arguments": json.dumps(arguments),
                    }} for index, (call_id, arguments) in enumerate(calls)
                ]}, "tool_calls")
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=PausedReply(
                    chunk({"role": "assistant", "reasoning_content": "Choose Skills"}),
                    self.resume, response + b"data: [DONE]\n\n",
                ))
            if last.get("content") == "read saved attachment":
                attachment = next(
                    json.loads(line)
                    for message in body["messages"] if message["role"] == "user"
                    for line in message["content"].splitlines() if line.startswith('{"name": "notes.txt"')
                )
                payload = chunk({"role": "assistant", "tool_calls": [{
                    "index": 0, "id": "attachment-call", "type": "function", "function": {
                        "name": "read_attachment", "arguments": json.dumps({"id": attachment["id"]}),
                    },
                }]}, "tool_calls")
            elif last.get("content") == "test mcp":
                payload = chunk({"role": "assistant", "tool_calls": [{
                    "index": 0, "id": "mcp-call", "type": "function", "function": {
                        "name": "mcp__demo__add", "arguments": '{"a":2,"b":3}',
                    },
                }]}, "tool_calls")
            elif last.get("content") == "test patch":
                payload = chunk({"role": "assistant", "tool_calls": [{
                    "index": 0, "id": "call", "type": "function", "function": {
                        "name": "apply_patch", "arguments": json.dumps({
                            "patch": "--- /dev/null\n+++ b/new.txt\n@@ -0,0 +1 @@\n+approved\n",
                        }),
                    },
                }]}, "tool_calls")
            else:
                payload = chunk(
                    {"role": "assistant", "content": "done", "reasoning_content": "check"},
                    "stop", {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
                )
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"},
                content=payload + b"data: [DONE]\n\n",
            )

        async def open_bridge():
            connections = {
                name: {"base_url": "https://model.test/v1", "api_key": API_KEY,
                       "transport": httpx.MockTransport(provider)}
                for name in ("deepseek", "mimo")
            }
            ops = Operations(Application(
                workspace=self.workspace, provider="deepseek", model_id="deepseek-flash",
                history=self.history, connections=connections, interactive=True,
                tavily_api_key="test-tavily-key",
            ))
            self.bridge = Bridge(ops, Redactor((API_KEY,)))
            return self.bridge

        (root / "index.html").write_text("<h1>Daphnis</h1>", encoding="utf-8")
        self.client = self.enterContext(TestClient(
            create_app(open_bridge, port=8765, assets=root),
            base_url=ORIGIN,
        ))
        self.headers = {"Origin": ORIGIN, "Sec-Fetch-Site": "same-origin"}

    def command(self, action, session_id, expected=200, **args):
        response = self.client.post("/api/command", headers=self.headers, json={
            "action": action, "session_id": session_id, **args,
        })
        self.assertEqual(response.status_code, expected, response.text)
        data = response.json()
        if "session_id" in data:
            self.selected_session = data["session_id"]
        return data

    def socket(self, session_id=""):
        url = ORIGIN.replace("http:", "ws:") + "/api/events"
        if session_id:
            url += "?" + urlencode({"session_id": session_id})
        return self.client.websocket_connect(url, headers={"Origin": ORIGIN})

    def snapshot(self, session_id=None):
        with self.socket(self.selected_session if session_id is None else session_id) as socket:
            return socket.receive_json()

    def wait_for(self, condition, session_id=None):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            frame = self.snapshot(session_id)
            if condition(frame):
                return frame
            time.sleep(0.01)
        self.fail("Expected Web state did not appear")

    def assert_no_http_observation(self, frame):
        names = {event["name"] for event in frame["events"]}
        self.assertNotIn("model.request", names)
        self.assertNotIn("model.response_error", names)

    def test_questions_survive_reconnect_and_only_accept_current_batch_answers(self):
        session = self.snapshot()["session_id"]
        self.command("set_approval_mode", session, mode="ask")
        self.command("send", session, 202, prompt="exercise user questions")
        frame = self.wait_for(lambda item: item["status"]["question"], session)
        question = frame["status"]["question"]
        self.assertEqual([item["type"] for item in question["questions"]], ["single_select", "multi_select", "text"])
        self.assertIsNone(frame["status"]["approval"])
        self.assertIn("tool.question_requested", {event["name"] for event in frame["events"]})
        self.assertEqual(self.snapshot(session)["status"]["question"], question)

        other = self.command("new", session)["session_id"]
        self.assertIsNone(self.snapshot(other)["status"]["question"])
        self.command("send", other, 202, prompt="Independent turn")
        self.wait_for(lambda item: item["events"] and item["events"][-1]["name"] == "web.send_finished", other)
        self.assertEqual(self.snapshot(session)["status"]["question"], question)
        answers = {"scope": "Other scope", "checks": ["C", "D", "Other check"], "note": "不回答"}
        fields = {"request_id": question["request_id"], "turn_id": question["turn_id"], "answers": answers}
        self.command("answer_question", other, 409, **fields)
        self.command("answer_question", session, 409, **{**fields, "answers": {"scope": "A"}})
        self.command("answer_question", session, **fields)
        self.command("answer_question", session, 409, **fields)
        done = self.wait_for(lambda item: item["run"] is None, session)
        self.assertIsNone(done["status"]["question"])
        self.assertEqual(done["events"][-1]["data"]["status"], "COMPLETED")
        tool = next(message for message in done["state"]["messages"] if message["role"] == "tool")
        self.assertEqual(json.loads(tool["content"]), {"ok": True, "answers": answers})

    def test_stopping_a_question_turn_invalidates_its_web_request(self):
        session = self.snapshot()["session_id"]
        self.command("send", session, 202, prompt="exercise user questions")
        frame = self.wait_for(lambda item: item["status"]["question"], session)
        question = frame["status"]["question"]
        self.command("cancel", session, run_id=frame["run"]["id"])
        stopped = self.wait_for(lambda item: item["run"] is None, session)
        self.assertIsNone(stopped["status"]["question"])
        self.assertEqual(stopped["state"]["recovery"]["kind"], "INTERRUPTED_TURN")
        self.command("answer_question", session, 409, request_id=question["request_id"],
                     turn_id=question["turn_id"], answers={})

    def test_skills_management_shares_global_and_scopes_project_state(self):
        session = self.snapshot()["session_id"]
        source = self.workspace / "review"
        source.mkdir()
        (source / "SKILL.md").write_text("---\nname: review\ndescription: Review changes\n---\nPRIVATE BODY\n")
        other = self.workspace.parent / "other"
        other.mkdir()
        self.command("project_create", session, name="Other workspace", workspace=str(other))
        project = self.snapshot(session)["state"]["projects"][0]["id"]
        other_session = self.command("project_open", session, project_id=project)["session_id"]

        with self.socket(other_session) as socket:
            self.assertEqual(socket.receive_json()["state"]["skills"], [])
            self.command("skill_import", session, source="review", scope="global")
            update = socket.receive_json()
            skills = (update.get("state") or update["shared"])["skills"]
            self.assertEqual(skills, [{
                "id": "global:review", "name": "review", "description": "Review changes",
                "scope": "global", "state": "disabled", "error": None,
            }])

        self.command("skill_import", session, source="review", scope="project")
        self.command("skill_import", session, source="review", scope="project", expected=409)
        self.command("skill_set_state", session, skill_id="project:review", state="always")
        self.command("skill_set_state", session, skill_id="global:review", state="on_demand")
        self.assertEqual(
            [(item["id"], item["state"]) for item in self.snapshot(session)["state"]["skills"]],
            [("global:review", "on_demand"), ("project:review", "always")],
        )
        self.assertEqual([item["id"] for item in self.snapshot(other_session)["state"]["skills"]], ["global:review"])
        self.command("skill_remove", session, skill_id="project:review")
        self.assertEqual([item["id"] for item in self.snapshot(session)["state"]["skills"]], ["global:review"])
        self.assertTrue((source / "SKILL.md").is_file())

    def install_skill(self, session, name, scope, state):
        source = self.workspace / name
        (source / "references").mkdir(parents=True)
        (source / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Review changes\n---\nBody of {name}\n")
        (source / "references" / "notes.md").write_text("Reference notes")
        self.command("skill_import", session, source=name, scope=scope)
        self.command("skill_set_state", session, skill_id=f"{scope}:{name}", state=state)

    def test_skill_load_notices_stream_and_restore_from_saved_messages(self):
        session = self.snapshot()["session_id"]
        self.install_skill(session, "fixed-review", "global", "always")
        self.install_skill(session, "code-review", "project", "on_demand")
        self.install_skill(session, "unread", "project", "on_demand")
        fixed = {"id": "global:fixed-review", "name": "fixed-review"}
        on_demand = {"id": "project:code-review", "name": "code-review"}

        self.command("send", session, 202, prompt="exercise skill loading")
        live = self.wait_for(lambda frame: frame["live"].get("1", {}).get("reasoning"))
        try:
            [started] = [event for event in live["events"] if event["name"] == "model.started"]
            self.assertEqual(started["data"]["loaded_skills"], [fixed])
            self.assertNotIn("Body of fixed-review", json.dumps(started))
            self.assertEqual(live["state"]["messages"][0][LOADED_SKILLS], [fixed])
        finally:
            self.client.portal.call(self.resume.set)

        done = self.wait_for(lambda frame: frame["run"] is None)
        self.assertEqual(done["events"][-1]["data"]["status"], "COMPLETED")
        self.assertEqual([event["data"]["loaded_skills"] for event in done["events"]
                          if event["name"] == "model.started" and "loaded_skills" in event["data"]], [[fixed]])
        finished = {event["data"]["tool_call_id"]: event["data"] for event in done["events"]
                    if event["name"] == "tool.finished"}
        self.assertEqual(finished["fixed"]["loaded_skill"], fixed)
        self.assertEqual(finished["manifest"]["loaded_skill"], on_demand)
        self.assertEqual(finished["repeat"]["loaded_skill"], on_demand)
        self.assertNotIn("loaded_skill", finished["reference"])
        self.assertNotIn("loaded_skill", finished["failed"])
        self.assertEqual(finished["failed"]["status"], "ERROR")
        self.assertIn("Body of code-review", finished["manifest"]["content"])
        self.assertTrue(all(LOADED_SKILLS not in json.dumps(request) for request in [*self.requests, *self.title_requests]))

        other = self.command("new", session)["session_id"]
        self.assertEqual(self.snapshot(other)["state"]["messages"], [])
        self.client.portal.call(self.bridge.forget, session)
        self.client.portal.call(self.bridge.ops._app._drop_runtime, session)
        self.command("restore", other, id=session)
        restored = self.snapshot()
        self.assertFalse(restored["events"])
        self.assertEqual(restored["state"]["messages"][0][LOADED_SKILLS], [fixed])
        saved_read = next(message for message in restored["state"]["messages"] if message.get("tool_call_id") == "manifest")
        self.assertEqual(json.loads(saved_read["content"])["path"], "SKILL.md")

    def test_failed_fixed_skill_does_not_record_a_load_notice(self):
        session = self.snapshot()["session_id"]
        self.install_skill(session, "fixed-review", "global", "always")
        (self.history.directory.parent / "skills" / "fixed-review" / "SKILL.md").unlink()
        self.command("send", session, 202, prompt="Cannot load a missing Skill")
        frame = self.wait_for(lambda frame: frame["run"] is None)
        self.assertEqual(frame["events"][-1]["data"]["status"], "FAILED")
        self.assertNotIn(LOADED_SKILLS, json.dumps(frame))
        self.assertEqual(self.requests, [])

    def test_websocket_preserves_http_observation_event_payloads(self):
        session = self.snapshot()["session_id"]
        turn = "test-http-events"
        fields = {"request_number": 1, "http_status": 429}
        request_body = {"model": "deepseek-flash", "messages": [{"role": "user", "content": "hello"}]}

        async def publish():
            events = self.bridge.ops._app.events
            await events.emit("model.request", session_id=session, turn_id=turn, **fields, body=request_body)
            await events.emit(
                "model.response_error", session_id=session, turn_id=turn, **fields,
                body={"error": {"api_key": API_KEY, "message": "Rate limit"}},
            )

        self.client.portal.call(publish)
        records = self.snapshot(session)["events"]
        self.assertEqual([(event["name"], event["turn_id"], event["data"]) for event in records], [
            ("model.request", turn, {**fields, "body": request_body}),
            ("model.response_error", turn, {**fields, "body": {
                "error": {"api_key": "[REDACTED]", "message": "Rate limit"},
            }}),
        ])

    def manual_compaction_outcome(self, expected, count=1):
        frame = self.wait_for(lambda frame: not frame["status"]["running"])
        self.assertFalse(frame["status"]["compacting"])
        self.assertIsNone(frame["run"])
        finished = [event for event in frame["events"] if event["name"] == "compaction.finished"
                    and event["data"].get("trigger") == "manual"]
        self.assertEqual(len(finished), count)
        self.assertEqual(finished[-1]["data"]["status"], expected)
        return frame, finished[-1]

    def test_manual_compaction_skips_an_empty_session(self):
        sid = self.snapshot()["session_id"]
        self.command("compact", sid, 202)
        frame, _ = self.manual_compaction_outcome("skipped")
        self.assertEqual(frame["state"]["messages"], [])
        self.assertEqual(frame["status"]["compacted_through"], 0)
        self.assertEqual(self.history.list_sessions(), ())
        self.assertEqual(self.requests, [])

    def test_manual_compaction_persists_and_advances_existing_checkpoint(self):
        sid = self.snapshot()["session_id"]
        app = self.bridge.ops._app
        app._compaction_settings = replace(app._compaction_settings, recent_tokens=256)
        old = "first historical task " * 350
        for text in (old, "Recent task"):
            self.command("send", sid, 202, prompt=text)
            self.wait_for(lambda frame: not frame["status"]["running"])
        before = self.history.load(sid).messages.snapshot()

        self.command("compact", sid, 202)
        frame, outcome = self.manual_compaction_outcome("committed")
        self.assertEqual(frame["state"]["messages"], before)
        first = self.history.load(sid).compaction
        self.assertIsNotNone(first)
        self.assertEqual(frame["status"]["compacted_through"], first.through)
        self.assertEqual(outcome["data"]["through"], first.through)
        summary = next(event for event in frame["events"] if event["name"] == "model.started"
                       and event["data"].get("purpose") == "compaction")
        self.assertEqual(summary["turn_id"], outcome["turn_id"])
        self.assertIn("Summarize the conversation", self.requests[-1]["messages"][0]["content"])
        self.assertEqual(self.history.load(sid).messages.snapshot(), before)

        for text in ("additional historical details " * 350, "Continue the saved task"):
            self.command("send", sid, 202, prompt=text)
            self.wait_for(lambda frame: not frame["status"]["running"])
            context = self.requests[-1]["messages"]
            self.assertIn("recorded old state", context[1]["content"])
            self.assertNotIn(old, [message["content"] for message in context])
        raw = self.history.load(sid).messages.snapshot()

        self.summary_mode = "fail"
        self.command("compact", sid, 202)
        failed, error = self.manual_compaction_outcome("failed", count=2)
        self.assertEqual(error["data"]["reason"], "summary_json")
        self.assertEqual(failed["status"]["compacted_through"], first.through)
        self.assertEqual(self.history.load(sid).compaction, first)
        self.assertEqual(self.history.load(sid).messages.snapshot(), raw)

        self.summary_mode = ""
        request_count = len(self.requests)
        self.command("compact", sid, 202)
        advanced, _ = self.manual_compaction_outcome("committed", count=3)
        saved = self.history.load(sid)
        self.assertGreater(saved.compaction.through, first.through)
        self.assertEqual(advanced["status"]["compacted_through"], saved.compaction.through)
        self.assertEqual(saved.messages.snapshot(), raw)
        self.assertIn("recorded old state", self.requests[request_count]["messages"][-1]["content"])

    def test_manual_compaction_reconnects_and_waits_for_cancellation(self):
        sid = self.snapshot()["session_id"]
        for text in ("old task details " * 350, "Recent task"):
            self.command("send", sid, 202, prompt=text)
            self.wait_for(lambda frame: not frame["status"]["running"])
        before = self.history.load(sid).messages.snapshot()

        self.summary_mode = "hold"
        self.command("compact", sid, 202)
        self.assertTrue(self.summary_started.wait(2))
        # Each snapshot opens a new WebSocket connection.
        running = self.snapshot()
        self.assertTrue(running["status"]["running"])
        self.assertTrue(running["status"]["compacting"])
        run = running["run"]
        self.assertEqual(run["kind"], "compaction")
        started = next(event for event in running["events"] if event["name"] == "compaction.started")
        self.assertEqual(run["turn_id"], started["turn_id"])
        self.command("compact", sid, 409)
        self.command("send", sid, 409, prompt="Wait for compaction")
        self.command("model", sid, 409, provider="mimo", model_id="mimo-v2.6-pro")
        self.command("cancel", sid, 409, run_id="stale")
        self.command("cancel", sid, run_id=run["id"])
        self.assertTrue(self.summary_stopped.is_set())

        frame, _ = self.manual_compaction_outcome("cancelled")
        self.assertFalse(self.bridge.ops.running(sid))
        self.assertEqual(frame["state"]["messages"], before)
        self.assertIsNone(self.history.load(sid).compaction)
        self.command("send", sid, 202, prompt="Continue without a checkpoint")
        self.wait_for(lambda frame: not frame["status"]["running"])
        self.assertNotIn("Daphnis history summary", self.requests[-1]["messages"][1]["content"])

    def test_manual_compaction_late_cancel_preserves_the_committed_checkpoint(self):
        sid = self.snapshot()["session_id"]
        for text in ("old task details " * 350, "Recent task"):
            self.command("send", sid, 202, prompt=text)
            self.wait_for(lambda frame: not frame["status"]["running"])
        before = self.history.load(sid).messages.snapshot()
        entered = threading.Event()
        cancelling = threading.Event()
        original_save = self.history.save_async

        async def hold_save(candidate, **options):
            self.finish_checkpoint_save = asyncio.Event()
            entered.set()
            await self.finish_checkpoint_save.wait()
            await original_save(candidate, **options)

        async def cancel():
            cancelling.set()
            await self.bridge.cancel(sid, self.bridge.runs[sid].data["id"])

        with patch.object(self.history, "save_async", side_effect=hold_save):
            self.command("compact", sid, 202)
            self.assertTrue(entered.wait(2))
            stopped = self.client.portal.start_task_soon(cancel)
            try:
                self.assertTrue(cancelling.wait(2))
                self.assertTrue(self.snapshot()["status"]["compacting"])
                self.assertFalse(stopped.done())
                self.assertIsNone(self.history.load(sid).compaction)
            finally:
                self.client.portal.call(self.finish_checkpoint_save.set)
            stopped.result(timeout=2)

        frame, _ = self.manual_compaction_outcome("committed")
        saved = self.history.load(sid)
        self.assertIsNotNone(saved.compaction)
        self.assertEqual(frame["status"]["compacted_through"], saved.compaction.through)
        self.assertEqual(saved.messages.snapshot(), before)

    def test_context_status_and_diagnostics_preserve_the_full_transcript(self):
        initial = self.snapshot()
        sid = initial["session_id"]
        old_prompt = "long historical text " * 140
        self.command("send", sid, 202, prompt=old_prompt)
        self.wait_for(lambda frame: not frame["status"]["running"] and len(frame["state"]["messages"]) == 2)
        self.command("send", sid, 202, prompt="overflow")
        frame = self.wait_for(
            lambda frame: not frame["status"]["running"] and frame["status"]["compacted_through"] == 2
        )
        self.assertEqual(frame["state"]["messages"][0]["content"], old_prompt)
        self.assertEqual(len(frame["state"]["messages"]), 4)
        self.assertGreater(frame["status"]["context_budget"]["input_tokens"], 0)
        budget = frame["status"]["context_budget"]
        self.assertEqual(budget["hard_limit"], budget["context_window"] * 95 // 100)
        self.assertTrue(budget["auto_enabled"])
        self.assertFalse(frame["status"]["compacting"])
        names = [event["name"] for event in frame["events"]]
        self.assertIn("context.overflow", names)
        self.assertIn("compaction.committed", names)
        summary_requests = [
            event for event in frame["events"]
            if event["name"] == "model.started" and event["data"].get("purpose") == "compaction"
        ]
        self.assertEqual(len(summary_requests), 1)
        self.assertEqual(sum("Summarize the conversation" in body["messages"][0]["content"]
                             for body in self.requests), 1)
        self.assertIn("history summary", self.requests[-1]["messages"][1]["content"])

    def test_web_settings_are_session_scoped(self):
        initial = self.snapshot()
        sid = initial["session_id"]
        self.command("model", sid, provider="deepseek", model_id="deepseek-v4-pro")
        self.assertEqual(self.snapshot(sid)["state"]["web"]["mode"], "disabled")
        self.command("web_settings", sid, enabled=True, paid=False)
        configured = self.snapshot(sid)["state"]["web"]
        self.assertEqual((configured["enabled"], configured["mode"], configured["paid"]),
                         (True, "tavily", False))
        other = self.command("new", sid)["session_id"]
        self.assertEqual(self.snapshot(other)["state"]["web"]["mode"], "disabled")
        self.assertEqual(self.snapshot(sid)["state"]["web"]["mode"], "tavily")

    def test_static_host_and_security_headers(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("<h1>Daphnis</h1>", response.text)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(response.headers["x-content-type-options"], "nosniff")
        self.assertIn("connect-src 'self' ws://127.0.0.1:8765", response.headers["content-security-policy"])
        for path in ("/", "/does-not-exist.js"):
            rejected = self.client.get(path, headers={"Host": "other.test"})
            self.assertEqual(rejected.status_code, 403)
            self.assertIn("frame-ancestors 'none'", rejected.headers["content-security-policy"])
        missing = self.client.get("/does-not-exist.js")
        self.assertEqual(missing.status_code, 404)
        self.assertIn("frame-ancestors 'none'", missing.headers["content-security-policy"])

    def test_access_session_and_configuration(self):
        with self.assertRaisesRegex(ValueError, "loopback"):
            create_app(None, host="0.0.0.0", port=8765, assets=self.workspace)
        url = ORIGIN.replace("http:", "ws:") + "/api/events"
        for headers in (
            {},
            {"Origin": "https://other.test"},
            {"Origin": ORIGIN, "Host": "other.test"},
            {"Origin": ORIGIN, "Sec-Fetch-Site": "cross-site"},
        ):
            with (
                self.subTest(headers=headers),
                self.assertRaises(WebSocketDisconnect),
                self.client.websocket_connect(url, headers=headers),
            ):
                self.fail("Invalid WebSocket was accepted.")
        with self.socket() as socket:
            self.assertTrue(socket.receive_json()["session_id"])
            self.assertIn(b"frame-ancestors 'none'", dict(socket.extra_headers)[b"content-security-policy"])
        frame = self.snapshot()
        first = frame["session_id"]
        self.assertIn("write_file", frame["state"]["all_tools"])
        self.assertIn("write_file", frame["state"]["enabled_tools"])
        command = {"action": "new", "session_id": first}
        for path in ("/api/command", "/api/attachments/send"):
            for headers in (
                {},
                {**self.headers, "Origin": "https://other.test"},
                {**self.headers, "Host": "other.test"},
                {**self.headers, "Sec-Fetch-Site": "cross-site"},
            ):
                with self.subTest(path=path, headers=headers):
                    response = self.client.post(path, headers=headers, json=command)
                    self.assertEqual(response.status_code, 403)
                    self.assertIn("frame-ancestors 'none'", response.headers["content-security-policy"])
        self.assertEqual(self.client.post("/api/command", headers={"Origin": ORIGIN}, json={
            "action": "set_approval_mode", "session_id": first, "mode": "auto",
        }).status_code, 200)
        self.assertEqual(frame["state"]["approval_mode"], "auto")
        with self.client.websocket_connect(ORIGIN.replace("http:", "ws:") + "/api/events", headers={"Origin": ORIGIN}) as socket:
            socket.receive_json()
            for mode in ("ask", "auto"):
                self.command("set_approval_mode", first, mode=mode)
                self.assertEqual(socket.receive_json()["state"]["approval_mode"], mode)
        self.command("set_approval_mode", first, 400, mode="invalid")
        self.command("set_approval_mode", first, 400, mode="full")
        self.assertEqual(self.snapshot()["state"]["approval_mode"], "auto")
        self.command("confirm_full", first)
        self.assertEqual(self.snapshot()["state"]["approval_mode"], "full")
        self.command("tools", first, 400, names=[{}])
        self.command("send", first, 202, prompt="Save this session")
        self.wait_for(lambda frame: not frame["status"]["running"])
        self.command("rename", first, id=first, title="Original")
        self.command("new", first)
        frame = self.snapshot()
        second = frame["session_id"]
        self.assertNotEqual(first, second)
        self.assertEqual(frame["state"]["approval_mode"], "auto")
        self.assertEqual({row["id"] for row in frame["state"]["sessions"]}, {first})
        self.assertEqual(frame["state"]["history_issues"], [])
        self.command("rename", second, id=first, title="Inactive")
        self.command("restore", second, id=first)
        self.assertEqual(self.snapshot()["state"]["session"]["title"], "Inactive")
        self.command("model", first, provider="mimo", model_id="mimo-v2.6-pro")
        self.command("thinking", first, mode="on")
        self.command("tools", first, names=[])
        state = self.snapshot()["state"]
        self.assertEqual(state["model"]["thinking_modes"], ["off", "on"])
        model_fields = {
            "id", "provider", "context_window", "supports_tools", "thinking_modes",
            "max_output_tokens", "default_output_tokens", "supports_image", "supports_document",
        }
        self.assertEqual(set(state["model"]), model_fields)
        for model in state["models"]:
            self.assertEqual(set(model), model_fields | {"configured"})
        self.assertEqual(state["thinking"], "on")
        self.assertEqual(state["enabled_tools"], [])
        self.command("confirm_full", first)
        with SessionLease(self.history.directory / f"{first}.json"):
            self.command("delete", first, 409, id=first)
            self.assertEqual(self.snapshot()["session_id"], first)
        self.command("delete", first, id=first)
        state = self.snapshot()["state"]
        self.assertNotEqual(state["session"]["id"], first)
        self.assertEqual(state["approval_mode"], "auto")
        self.assertEqual(state["sessions"], [])
        with self.assertRaises(FileNotFoundError):
            self.history.load(first)

    def test_project_sidebar_commands_keep_session_scope_and_workspace(self):
        first = self.snapshot()["session_id"]
        project_root = self.workspace / "other work"
        project_root.mkdir()
        self.command("project_create", first, 409, name="Missing", workspace="missing")
        self.command("project_open", first, 404, project_id="0" * 32)
        self.command("project_create", first, name="Other work", workspace="other work")
        frame = self.snapshot()
        self.assertEqual(frame["session_id"], first)
        self.assertIsNone(frame["state"]["session"]["project_id"])
        [project] = frame["state"]["projects"]
        self.assertEqual(project["name"], "Other work")
        self.assertEqual(Path(project["workspace"]), project_root.resolve())

        self.command("confirm_full", first)
        self.command("project_open", first, project_id=project["id"])
        state = self.snapshot()["state"]
        opened = state["session"]
        self.assertNotEqual(opened["id"], first)
        self.assertEqual(opened["project_id"], project["id"])
        self.assertEqual(Path(opened["workspace"]), project_root.resolve())
        self.assertEqual(state["approval_mode"], "auto")
        self.assertEqual(state["sessions"], [])
        self.assertEqual(state["messages"], [])
        self.assertIsNone(opened["title"])
        self.command("new", opened["id"])
        fresh = self.snapshot()["state"]["session"]
        self.assertEqual(fresh["project_id"], project["id"])

        self.command("project_open", fresh["id"], project_id=None)
        unscoped = self.snapshot()["state"]["session"]
        self.assertIsNone(unscoped["project_id"])
        self.assertEqual(unscoped["workspace"], opened["workspace"])
        self.assertEqual(self.snapshot()["state"]["sessions"], [])
        self.command("project_open", unscoped["id"], project_id=project["id"])
        session_id = self.snapshot()["session_id"]
        self.command("send", session_id, 202, prompt="First project message")
        done = self.wait_for(lambda frame: not frame["status"]["running"])
        self.assertEqual({row["id"]: row["project_id"] for row in done["state"]["sessions"]}, {
            session_id: project["id"],
        })
        self.assertEqual(self.history.load(session_id).workspace, project_root.resolve())
        self.command("delete", session_id, id=session_id)
        self.assertEqual(self.snapshot()["state"]["session"]["project_id"], project["id"])

    def test_remove_project_keeps_active_and_saved_sessions(self):
        first = self.snapshot()["session_id"]
        project_root = self.workspace / "project"
        project_root.mkdir()
        file = project_root / "keep.txt"
        file.write_text("keep")
        self.command("project_create", first, name="Project", workspace="project")
        [project] = self.snapshot()["state"]["projects"]
        project_id = project["id"]
        self.command("project_open", first, project_id=project_id)
        saved_id = self.snapshot()["session_id"]
        self.command("send", saved_id, 202, prompt="Keep this conversation")
        done = self.wait_for(lambda frame: not frame["status"]["running"])
        messages = done["state"]["messages"]
        self.command("new", saved_id)
        active_id = self.snapshot()["session_id"]

        self.command("project_remove", active_id, project_id=project_id)
        state = self.snapshot()["state"]
        self.assertEqual(state["projects"], [])
        self.assertEqual(state["session"]["id"], active_id)
        self.assertIsNone(state["session"]["project_id"])
        self.assertTrue(all(row["project_id"] is None for row in state["sessions"]))
        self.assertEqual(file.read_text(), "keep")
        self.command("project_remove", active_id, 404, project_id=project_id)

        self.command("restore", active_id, id=saved_id)
        state = self.snapshot()["state"]
        self.assertEqual(state["messages"], messages)
        self.assertIsNone(state["session"]["project_id"])
        self.assertEqual(Path(state["session"]["workspace"]), project_root.resolve())

    def test_move_session_updates_workspace_and_preserves_history(self):
        session_id = self.snapshot()["session_id"]
        other = self.workspace / "other project"
        other.mkdir()
        self.command("project_create", session_id, name="Local", workspace=None)
        self.command("project_create", session_id, name="Other", workspace=other.name)
        local, target = self.snapshot()["state"]["projects"]

        self.command("move", session_id, id=session_id, project_id=local["id"], workspace=local["workspace"])
        state = self.snapshot()["state"]
        self.assertEqual(state["session"]["project_id"], local["id"])
        self.assertEqual(state["sessions"], [])
        self.command("send", session_id, 202, prompt="Keep this conversation")
        done = self.wait_for(lambda frame: not frame["status"]["running"])
        saved = self.history.load(session_id)

        self.command("move", session_id, 409, id=session_id, project_id=target["id"], workspace=local["workspace"])
        self.assertEqual(self.history.load(session_id).project_id, local["id"])
        self.command("new", session_id)
        current_id = self.snapshot()["session_id"]
        with SessionLease(self.history.directory / f"{session_id}.json"):
            self.command("move", current_id, 409, id=session_id, project_id=target["id"], workspace=target["workspace"])
        self.command("move", current_id, id=session_id, project_id=target["id"], workspace=target["workspace"])
        self.assertEqual(self.snapshot()["session_id"], current_id)
        self.command("restore", current_id, id=session_id)
        frame = self.snapshot()
        self.assertEqual(frame["state"]["session"]["project_id"], target["id"])
        self.assertEqual(Path(frame["state"]["session"]["workspace"]), other.resolve())
        self.assertEqual(frame["state"]["messages"], done["state"]["messages"])

        self.command("move", session_id, id=session_id, project_id=None, workspace=None)
        moved = self.history.load(session_id)
        self.assertIsNone(moved.project_id)
        self.assertEqual(moved.workspace, other.resolve())
        self.assertEqual(moved.title, saved.title)
        self.assertEqual(moved.messages.snapshot(), saved.messages.snapshot())
        self.assertEqual(moved.usage, saved.usage)

    def test_project_metadata_does_not_block_session_restore(self):
        first = self.snapshot()["session_id"]
        project_root = self.workspace / "project"
        project_root.mkdir()
        self.command("project_create", first, name="Project", workspace="project")
        [project] = self.snapshot()["state"]["projects"]
        self.command("project_open", first, project_id=project["id"])
        saved_id = self.snapshot()["session_id"]
        self.command("send", saved_id, 202, prompt="Keep this conversation")
        done = self.wait_for(lambda frame: not frame["status"]["running"])
        messages = done["state"]["messages"]
        path = self.history.directory / "projects" / f"{project['id']}.json"

        for metadata in ("{", json.dumps({**project, "workspace": str(self.workspace)})):
            with self.subTest(metadata=metadata):
                path.write_text(metadata)
                state = self.snapshot()["state"]
                self.assertIsNone(state["session"]["project_id"])
                self.assertIsNone(state["sessions"][0]["project_id"])
                self.command("project_open", saved_id, project_id=None)
                self.command("restore", self.snapshot()["session_id"], id=saved_id)
                state = self.snapshot()["state"]
                self.assertEqual(state["messages"], messages)
                self.assertIsNone(state["session"]["project_id"])
                self.assertEqual(Path(state["session"]["workspace"]), project_root.resolve())

    def test_history_lists_and_restores_valid_sessions_alongside_invalid_files(self):
        self.history.directory.mkdir()
        invalid_files = {
            "legacy.json": b'{"version": 1, "messages": ["private legacy content"]}',
            "legacy-unversioned.json": b"{}",
        }
        for name, content in invalid_files.items():
            (self.history.directory / name).write_bytes(content)

        frame = self.snapshot()
        first = frame["session_id"]
        self.assertEqual(frame["state"]["sessions"], [])
        self.assertEqual(len(frame["state"]["history_issues"]), 2)
        self.assertIsNone(frame["state"]["history_error"])
        self.assertEqual(self.history.list_sessions(), ())

        invalid_files["broken.json"] = b'{"messages": ["private broken content"'
        (self.history.directory / "broken.json").write_bytes(invalid_files["broken.json"])
        archived_workspace = self.workspace.parent / "archived-workspace"
        archived_workspace.mkdir()
        archived = Session(archived_workspace, "deepseek", "deepseek-flash")
        archived.messages.add_user("archived prompt")
        archived.messages.add_assistant("archived reply")
        self.history.save(archived)
        archived_path = self.history.directory / f"{archived.id}.json"
        os.utime(archived_path, (1, 1))
        invalid_files["bad-message.json"] = json.dumps({
            **json.loads(archived_path.read_bytes()),
            "id": "bad-message",
            "messages": [None],
        }).encode()
        (self.history.directory / "bad-message.json").write_bytes(invalid_files["bad-message.json"])

        self.command("send", first, 202, prompt="current prompt")
        frame = self.wait_for(lambda frame: not frame["status"]["running"] and frame["state"]["messages"])
        state = frame["state"]
        self.assertEqual([row["id"] for row in state["sessions"]], [first, archived.id])
        self.assertEqual([row.id for row in self.history.list_sessions()], [first, archived.id])
        self.assertEqual(
            {issue["filename"]: issue["error"] for issue in state["history_issues"]},
            {
                "legacy.json": "UnsupportedSessionVersionError",
                "legacy-unversioned.json": "UnsupportedSessionVersionError",
                "broken.json": "JSONDecodeError",
                "bad-message.json": "ValidationError",
            },
        )
        self.assertIsNone(state["history_error"])
        encoded_state = json.dumps(state)
        self.assertNotIn("private legacy content", encoded_state)
        self.assertNotIn("private broken content", encoded_state)
        self.assertNotIn("archived prompt", encoded_state)

        self.command("new", first)
        frame = self.snapshot()
        fresh = frame["session_id"]
        self.assertNotEqual(fresh, first)
        self.assertEqual({row["id"] for row in frame["state"]["sessions"]}, {first, archived.id})
        self.command("restore", fresh, 409, id="legacy")
        self.assertEqual(self.snapshot()["session_id"], fresh)
        self.command("restore", fresh, id=first)
        frame = self.snapshot()
        self.assertEqual(frame["session_id"], first)
        self.assertEqual(frame["state"]["messages"], state["messages"])
        self.command("restore", first, id=archived.id)
        frame = self.snapshot()
        self.assertEqual(frame["session_id"], archived.id)
        self.assertEqual(frame["state"]["messages"], archived.messages.snapshot())
        self.assertEqual(frame["state"]["session"]["workspace"], str(archived_workspace.resolve()))
        for name, content in invalid_files.items():
            self.assertEqual((self.history.directory / name).read_bytes(), content)

    def test_history_directory_error_is_reported_separately(self):
        self.history.directory.touch()
        with self.assertRaises(NotADirectoryError):
            self.history.list_sessions()
        state = self.snapshot()["state"]
        self.assertEqual(state["sessions"], [])
        self.assertEqual(state["history_issues"], [])
        self.assertIn("NotADirectoryError", state["history_error"])

    def test_approval_reconnect_and_exact_model_json(self):
        session_id = self.snapshot()["session_id"]
        self.command("thinking", session_id, mode="high")
        self.command("send", session_id, 202, prompt="test patch")
        waiting = self.wait_for(lambda frame: frame["status"]["approval"])
        approval = waiting["status"]["approval"]
        self.command("compact", session_id, 409)
        self.command("confirm_full", session_id, 409)
        self.assertEqual(self.snapshot()["state"]["approval_mode"], "auto")
        self.assertFalse((self.workspace / "new.txt").exists())
        self.assertEqual(self.snapshot()["status"]["approval"]["request_id"], approval["request_id"])
        self.command("approve", session_id, 409, request_id="stale", decision="allow_once")
        self.command("approve", session_id, request_id=approval["request_id"], decision="allow_once")
        done = self.wait_for(lambda frame: not frame["status"]["running"])
        self.assertEqual((self.workspace / "new.txt").read_text(), "approved\n")
        self.assertEqual(done["state"]["messages"][-1]["content"], "done")
        self.assertEqual(done["status"]["session_usage"]["total_tokens"], 5)
        events = done["events"]
        self.assertEqual([e["id"] for e in events], sorted({e["id"] for e in events}))
        starts = [e["data"] for e in events if e["name"] == "model.started" and e["data"].get("purpose") != "title"]
        self.assertEqual([data["request_number"] for data in starts], [1, 2])
        first, second = self.requests
        self.assertEqual([data["model_id"] for data in starts], [first["model"], second["model"]])
        self.assertEqual(first["messages"][-1], {"role": "user", "content": "test patch"})
        self.assertEqual(second["messages"], [*first["messages"], *done["state"]["messages"][1:-1]])
        self.assertEqual(first["reasoning_effort"], "high")
        self.assert_no_http_observation(done)
        self.assertTrue(any(e["name"] == "tool.finished" for e in events))
        self.command("new", session_id)
        next_frame = self.snapshot()
        self.assertEqual(next_frame["events"], [])
        self.command("restore", next_frame["session_id"], id=session_id)
        self.assertEqual(self.snapshot()["events"], events)
        self.command("confirm_full", next_frame["session_id"])
        self.assertEqual(self.snapshot()["state"]["approval_mode"], "auto")
        self.command("confirm_full", session_id)
        (self.workspace / "new.txt").unlink()
        self.command("send", session_id, 202, prompt="test patch")
        done = self.wait_for(lambda frame: not frame["status"]["running"])
        self.assertEqual((self.workspace / "new.txt").read_text(), "approved\n")
        self.assertIsNone(done["status"]["approval"])
        self.assertEqual(sum(e["name"] == "tool.approval_requested" for e in done["events"]), 1)

    def test_parallel_sessions_keep_streams_and_approvals_in_the_selected_tab(self):
        a = self.snapshot()["session_id"]
        self.command("model", a, provider="mimo", model_id="mimo-v2.6-flash")
        self.command("send", a, 202, prompt="parallel A")
        active_a = self.wait_for(lambda frame: bool(frame["live"]), a)
        run_a = active_a["run"]["id"]
        self.assertEqual(active_a["live"]["1"]["content"], "A streaming")

        with self.socket(a) as tab_a, self.socket(a) as tab_b:
            for tab in (tab_a, tab_b):
                self.assertEqual(tab.receive_json()["session_id"], a)
            b = self.command("new", a)["session_id"]
            tab_b.send_json({"session_id": b})
            second = tab_b.receive_json()
            self.assertEqual(second["session_id"], b)
            self.assertEqual(second["state"]["messages"], [])
            self.command("model", b, provider="deepseek", model_id="deepseek-flash")
            self.command("send", b, 202, prompt="parallel B")
            background = tab_a.receive_json()
            self.assertEqual(background["session_id"], a)
            self.assertEqual(background["run"]["id"], run_a)
            self.assertNotIn("state", background)
            self.assertFalse(background["events"])

            active_b = self.wait_for(lambda frame: bool(frame["live"]), b)
            self.assertEqual(active_b["live"]["1"]["content"], "B streaming")
            self.assertEqual(active_b["state"]["model"]["provider"], "deepseek")
            self.assertEqual(self.snapshot(a)["live"]["1"]["content"], "A streaming")
            self.command("cancel", b, 409, run_id=run_a)
            for gate in self.parallel_gates.values():
                self.client.portal.call(gate.set)

            approvals = {
                sid: self.wait_for(lambda frame: frame["status"]["approval"], sid)["status"]["approval"]
                for sid in (a, b)
            }
            self.assertEqual(approvals[a]["tool_call_id"], approvals[b]["tool_call_id"])
            self.command("approve", b, 409, request_id=approvals[a]["request_id"], decision="allow_once")
            self.command("approve", b, request_id=approvals[b]["request_id"], decision="allow_once")
            done_b = self.wait_for(lambda frame: not frame["status"]["running"], b)
            self.assertEqual(done_b["state"]["messages"][-1]["content"], "B complete")
            self.assertEqual(done_b["status"]["session_usage"]["total_tokens"], 17)
            self.assertEqual(self.snapshot(a)["status"]["approval"], approvals[a])

            self.command("restore", b, id=a)
            tab_b.send_json({"session_id": a})
            while (restored := tab_b.receive_json()).get("selected_for") != a:
                self.assertEqual(restored["session_id"], b)
            self.assertEqual(restored["run"]["id"], run_a)
            self.assertEqual(restored["status"]["approval"], approvals[a])
            self.command("approve", a, request_id=approvals[a]["request_id"], decision="allow_once")

        done_a = self.wait_for(lambda frame: not frame["status"]["running"], a)
        self.assertEqual(done_a["state"]["messages"][-1]["content"], "A complete")
        self.assertEqual(done_a["status"]["session_usage"]["total_tokens"], 7)
        for sid, side in ((a, "A"), (b, "B")):
            saved = self.history.load(sid)
            self.assertEqual(saved.messages.get(0)["content"], f"parallel {side}")
            self.assertEqual(saved.messages.get(-1)["content"], f"{side} complete")
            self.assertEqual((self.workspace / f"{side}.txt").read_text(), f"{side}\n")

    def test_mcp_management_updates_tools_and_preserves_approval(self):
        sid = self.snapshot()["session_id"]
        options = {
            "transport": "stdio", "command": sys.executable, "cwd": str(self.workspace),
            "args": [str(Path(__file__).with_name("mcp_demo_server.py").resolve()), "."],
            "env": {"DEMO_TOKEN": "PATH"},
        }
        self.command("mcp_save", sid, 409, name="demo", state="disabled", scope="global", description="", create=True,
                     options={"transport": "streamable_http", "url": f"https://mcp.example/{API_KEY}"})
        self.command("mcp_save", sid, name="demo", state="disabled", scope="global", description="", options=options, create=True)
        (server,) = self.snapshot()["state"]["mcp_servers"]
        self.assertEqual(server["loading"], "disabled")
        self.assertEqual(server["options"]["env"], options["env"])
        self.assertEqual(server["state"], "Disconnected")
        self.command("mcp_set_state", sid, name="global:demo", state="always")
        state = self.snapshot()["state"]
        self.assertEqual(state["mcp_servers"][0]["tool_count"], 2)
        self.assertIn("mcp__demo__add", state["all_tools"])
        self.command("tools", sid, names=["mcp__demo__add"])
        self.command("send", sid, 202, prompt="test mcp")
        approval = self.wait_for(lambda frame: frame["status"]["approval"])["status"]["approval"]
        self.command("mcp_set_state", sid, 409, name="global:demo", state="disabled")
        self.command("approve", sid, request_id=approval["request_id"], decision="allow_once")
        self.wait_for(lambda frame: not frame["status"]["running"])
        self.assertEqual((self.workspace / "calls").read_text(), "add 2 3\n")
        self.command("mcp_restart", sid, name="demo")
        self.command("mcp_set_state", sid, name="global:demo", state="disabled")
        state = self.snapshot()["state"]
        self.assertIn("mcp__demo__add", state["enabled_tools"])
        self.assertNotIn("mcp__demo__add", state["all_tools"])
        self.command("mcp_save", sid, name="demo", state="disabled", scope="global", description="", create=False,
                     options={"transport": "streamable_http", "url": "https://mcp.example/mcp"})
        self.assertEqual(self.snapshot()["state"]["mcp_servers"][0]["options"]["transport"], "streamable_http")
        self.command("mcp_delete", sid, name="demo")
        self.assertEqual(self.snapshot()["state"]["mcp_servers"], [])

    def test_mcp_restart_clears_reported_model_retry_block(self):
        sid = self.snapshot()["session_id"]
        options = {
            "transport": "stdio", "command": sys.executable, "cwd": str(self.workspace),
            "args": [str(Path(__file__).with_name("mcp_demo_server.py").resolve()), "."],
        }
        failure = self.workspace / "stderr-exit"
        failure.touch()
        self.command("mcp_save", sid, name="demo", state="always", scope="global",
                     description="", options=options, create=True)
        (server,) = self.snapshot()["state"]["mcp_servers"]
        self.assertEqual(server["state"], "Error")
        self.assertTrue(server["error"])
        self.assertIsNone(server["retry_block"])

        from daphnis.mcp_store import MCPStore

        store = MCPStore(self.history.directory.parent / "mcp.json")
        for _ in range(10):
            self.assertTrue(store.reserve_attempt("demo", sid, 10))
        (server,) = self.snapshot()["state"]["mcp_servers"]
        self.assertEqual(server["retry_block"], "session_limit")
        failure.unlink()
        self.command("mcp_restart", sid, name="global:demo")
        (server,) = self.snapshot()["state"]["mcp_servers"]
        self.assertEqual((server["state"], server["error"], server["retry_block"]), ("Connected", None, None))
        self.assertEqual(store.attempts("demo"), {})

    def test_mcp_project_management_keeps_loading_and_connection_state_separate(self):
        sid = self.snapshot()["session_id"]
        sibling = self.workspace / "sibling"
        sibling.mkdir()
        options = {"transport": "stdio", "command": sys.executable, "cwd": str(self.workspace),
                   "args": [str(Path(__file__).with_name("mcp_demo_server.py").resolve()), "."]}
        self.command("mcp_save", sid, name="demo", state="on_demand", scope="project",
                     description="Local demo", create=True, options=options)
        self.command("mcp_save", sid, name="demo", state="disabled", scope="global",
                     description="Global demo", create=True, options=options)
        by_id = {item["id"]: item for item in self.snapshot()["state"]["mcp_servers"]}
        project = by_id["project:demo"]
        self.assertEqual((project["loading"], project["state"]), ("on_demand", "Disconnected"))
        self.assertEqual(project["workspace"], str(self.workspace.resolve()))
        self.assertNotEqual(project["tool_prefix"], by_id["global:demo"]["tool_prefix"])
        self.assertFalse((self.workspace / "pid").exists())
        self.command("project_create", sid, name="Other", workspace=str(sibling))
        other = next(item["id"] for item in self.snapshot()["state"]["projects"] if item["name"] == "Other")
        opened = self.command("project_open", sid, project_id=other)["session_id"]
        self.assertEqual([item["id"] for item in self.snapshot(opened)["state"]["mcp_servers"]], ["global:demo"])
        self.command("mcp_restart", opened, 409, name="project:demo")
        self.command("mcp_list_prompts", opened, 409, server="project:demo")
        catalog = self.command("mcp_list_resources", opened, server="project:demo")["mcp_resource_catalog"]
        self.assertEqual(catalog["entries"], [])
        self.assertTrue(all("当前工作区" in error for error in catalog["errors"]))
        self.assertTrue(catalog["errors"])
        self.command("mcp_read_resource", opened, 409, server="project:demo", uri="demo://only", arguments=None)

    def test_mcp_prompt_preview_preserves_message_order_without_changing_session(self):
        sid = self.snapshot()["session_id"]
        (self.workspace / "prompts").touch()
        self.command("mcp_save", sid, name="demo", state="always", scope="global", description="", create=True, options={
            "transport": "stdio", "command": sys.executable, "cwd": str(self.workspace),
            "args": [str(Path(__file__).with_name("mcp_demo_server.py").resolve()), "."],
        })
        before = self.snapshot()
        self.assertEqual(before["state"]["mcp_prompt_servers"], ["demo"])
        prompts = self.command("mcp_list_prompts", sid, server="demo")["mcp_prompts"]
        self.assertEqual(prompts[0]["name"], "greet")
        self.assertTrue(prompts[0]["arguments"][0]["required"])
        result = self.command("mcp_get_prompt", sid, server="demo", name="greet",
                              arguments={"who": API_KEY})["mcp_prompt_result"]
        self.assertTrue(result["redacted"])
        self.assertEqual(result["messages"], [
            {"role": "user", "content": {"type": "text", "text": "Hello, [REDACTED]! (neutral)"}},
        ])
        bundle = self.command("mcp_get_prompt", sid, server="demo", name="bundle",
                              arguments={})["mcp_prompt_result"]
        self.assertEqual(bundle["messages"], [
            {"role": "user", "content": {"type": "text", "text": "first"}},
            {"role": "assistant", "content": {"type": "image"}},
        ])
        self.assertIsNone(bundle["preview_id"])
        self.command("mcp_run_prompt", sid, 409, preview_id="a" * 32, texts=["first"])
        self.command("mcp_get_prompt", sid, 409, server="demo", name="greet", arguments={"who": 7})
        after = self.snapshot()
        self.assertEqual(after["state"]["messages"], before["state"]["messages"])
        self.assertEqual(after["state"]["enabled_tools"], before["state"]["enabled_tools"])
        self.assertEqual(self.requests, [])
        self.command("mcp_run_prompt", sid, 400, preview_id=result["preview_id"], texts=[API_KEY])
        visible_text = result["messages"][0]["content"]["text"]
        self.command("mcp_run_prompt", sid, 202, preview_id=result["preview_id"], texts=[visible_text])
        self.wait_for(lambda frame: not frame["status"]["running"])
        self.assertEqual(self.requests[0]["messages"][1:], [{"role": "user", "content": visible_text}])

        dialogue = self.command("mcp_get_prompt", sid, server="demo", name="dialogue",
                                arguments={})["mcp_prompt_result"]
        preview_id = dialogue["preview_id"]
        texts = ["Review this code.", "I will look for regressions.", "Begin."]
        self.command("mcp_run_prompt", sid, 400, preview_id=preview_id, texts=texts[:2])
        self.command("mcp_run_prompt", sid, 202, preview_id=preview_id, texts=texts)
        saved = self.history.load(sid)
        group = saved.prompt_groups[-1]
        self.assertEqual((group.server, group.prompt, group.edited), ("demo", "dialogue", True))
        expected = [{"role": role, "content": text} for role, text in zip(("user", "assistant", "user"), texts)]
        self.assertEqual(saved.messages.snapshot()[group.start:group.end], expected)
        self.command("mcp_run_prompt", sid, 202, preview_id=preview_id, texts=texts)
        self.command("mcp_run_prompt", sid, 409, preview_id=preview_id, texts=[*texts[:2], "Different."])
        reconnected = self.wait_for(lambda frame: not frame["status"]["running"])
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(self.requests[-1]["messages"][-3:], expected)
        self.assertEqual(reconnected["state"]["prompt_groups"][-1]["id"], preview_id)

        old_preview = self.command("mcp_get_prompt", sid, server="demo", name="dialogue",
                                    arguments={})["mcp_prompt_result"]["preview_id"]
        self.command("new", sid)
        self.assertTrue(self.command("mcp_list_prompts", sid, server="demo")["mcp_prompts"])
        self.command("mcp_run_prompt", self.snapshot()["session_id"], 409, preview_id=old_preview, texts=texts)

    def test_embedded_text_resource_keeps_role_and_uses_snapshot_on_retry(self):
        sid = self.snapshot()["session_id"]
        for name in ("prompts", "resources"):
            (self.workspace / name).touch()
        text = self.workspace / "resource-text"
        text.write_text("original material " + API_KEY)
        self.command("mcp_save", sid, name="demo", state="always", scope="global", description="", create=True, options={
            "transport": "stdio", "command": sys.executable, "cwd": str(self.workspace),
            "args": [str(Path(__file__).with_name("mcp_demo_server.py").resolve()), "."],
        })
        preview = self.command("mcp_get_prompt", sid, server="demo", name="embedded",
                               arguments={})["mcp_prompt_result"]
        self.assertTrue(preview["redacted"])
        expected = "original material [REDACTED]"
        self.assertEqual(preview["messages"][1]["content"]["resource"]["text"], expected)
        fields = {"preview_id": preview["preview_id"], "texts": ["Review this resource.", "", "resource-retry"]}
        self.command("mcp_run_prompt", sid, 400, **{**fields, "texts": ["Review", "forged", "resource-retry"]})
        self.command("mcp_run_prompt", sid, 202, **fields)
        failed = self.wait_for(lambda frame: not frame["status"]["running"])
        self.assertTrue(self.resource_failed)
        failure = next(event["data"] for event in failed["events"] if event["name"] == "turn.finished")
        self.assertEqual((failure["status"], failure["error"]), ("FAILED", "模型请求失败。"))
        self.assert_no_http_observation(failed)
        self.assertNotIn("original material", json.dumps(failed["events"]))
        saved = self.history.load(sid)
        item, = saved.attachment_refs[1].files
        self.assertEqual((item.source, item.server, item.uri), ("embedded", "demo", "notes://embedded-source"))
        self.assertEqual(self.history.attachments.read(sid, item), expected)
        self.assertEqual([m["role"] for m in saved.messages.snapshot()], ["user", "assistant", "user"])
        projected = self.requests[0]["messages"][-2]
        self.assertEqual(projected["role"], "assistant")
        self.assertIn(expected, projected["content"])
        self.assertNotIn(item.uri, projected["content"])
        text.write_text("new remote material")
        self.command("new", sid)
        self.command("restore", self.snapshot()["session_id"], id=sid)
        self.command("retry", sid, 202, key=failed["state"]["recovery"]["key"])
        self.wait_for(lambda frame: not frame["status"]["running"])
        self.assertEqual(self.requests[-1]["messages"], self.requests[0]["messages"])
        self.assertFalse((self.workspace / "resource-reads").exists())
        self.command("mcp_run_prompt", sid, 202, **fields)
        self.assertEqual(len(self.requests), 2)

    def test_standalone_resource_draft_is_session_scoped_and_replay_safe(self):
        sid = self.snapshot()["session_id"]
        (self.workspace / "resources").touch()
        remote = self.workspace / "resource-text"
        remote.write_text("standalone material")
        self.command("mcp_save", sid, name="demo", state="always", scope="global", description="", create=True, options={
            "transport": "stdio", "command": sys.executable, "cwd": str(self.workspace),
            "args": [str(Path(__file__).with_name("mcp_demo_server.py").resolve()), "."],
        })
        self.assertEqual(self.snapshot()["state"]["mcp_resource_servers"], ["demo"])
        catalog = self.command("mcp_list_resources", sid, server="demo")["mcp_resource_catalog"]
        template = next(entry for entry in catalog["entries"] if entry["variables"])
        self.assertEqual(template["variables"], ["name"])
        reads = self.workspace / "resource-reads"
        self.assertFalse(reads.exists())
        preview, = self.command(
            "mcp_read_resource", sid, server="demo", uri=template["uri"], arguments={"name": "Review/二"},
        )["mcp_resource_preview"]
        self.assertEqual(preview["text"], "standalone material")
        self.assertEqual(preview["uri"], "notes://pages/Review%2F%E4%BA%8C")
        self.command("mcp_read_resource", sid, 409, server="demo", uri="notes://blob", arguments=None)
        preview_reads = reads.read_text()
        self.assertEqual(self.snapshot()["state"]["messages"], [])
        self.command("send", sid, 202, prompt="Start.")
        self.wait_for(lambda frame: not frame["status"]["running"])
        payload = {
            "action": "send_attachments", "session_id": sid, "submission_id": "b" * 32, "prompt": "Read these.",
            "attachments": [{"resource_id": preview["id"]}, {"name": "local.txt", "text": "uploaded material"}],
        }
        self.command("new", sid)
        other = self.snapshot()["session_id"]
        path = "/api/attachments/send"
        response = self.client.post(path, headers=self.headers, json={**payload, "session_id": other})
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(self.snapshot()["state"]["messages"], [])
        self.command("restore", other, id=sid)
        remote.write_text("changed remote content")
        response = self.client.post(path, headers=self.headers, json=payload)
        self.assertEqual(response.status_code, 202, response.text)
        saved = self.history.load(sid)
        (index, batch), = saved.attachment_refs.items()
        self.assertEqual(saved.messages.get(index)["content"], "Read these.")
        item, uploaded = batch.files
        self.assertEqual((item.source, item.uri), ("standalone", preview["uri"]))
        self.assertEqual(self.history.attachments.read(sid, item), "standalone material")
        self.assertEqual(self.history.attachments.read(sid, uploaded), "uploaded material")
        frame = self.wait_for(lambda frame: not frame["status"]["running"])
        self.assert_no_http_observation(frame)
        self.assertNotIn("standalone material", json.dumps(frame["events"]))
        content = self.requests[-1]["messages"][-1]["content"]
        self.assertIn("standalone material", content)
        self.assertNotIn(item.uri, content)
        self.bridge.resource_drafts.clear()
        repeated = self.client.post(path, headers=self.headers, json=payload)
        self.assertEqual(repeated.status_code, 202, repeated.text)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(reads.read_text(), preview_reads)

    def test_attachment_send_is_committed_before_ack_and_deduplicated(self):
        sid = self.snapshot()["session_id"]
        path = "/api/attachments/send"
        marker = "upload-private-observation-marker"
        payload = {
            "action": "send_attachments", "session_id": sid, "submission_id": "a" * 32,
            "prompt": "", "attachments": [{"name": "notes.txt", "text": marker}],
        }
        invalid = {**payload, "attachments": [{"name": "../notes.txt", "text": marker}]}
        rejected = self.client.post(path, headers=self.headers, json=invalid)
        self.assertEqual(rejected.status_code, 409, rejected.text)
        self.assertEqual(self.snapshot()["state"]["messages"], [])
        wrong_route = self.client.post("/api/command", headers=self.headers, json=payload)
        self.assertEqual(wrong_route.status_code, 400)
        response = self.client.post(path, headers=self.headers, json=payload)
        self.assertEqual(response.status_code, 202, response.text)
        saved = self.history.load(sid)
        item = saved.attachment_refs[0].files[0]
        self.assertEqual(self.history.attachments.read(sid, item), marker)
        repeated = self.client.post(path, headers=self.headers, json=payload)
        self.assertEqual(repeated.status_code, 202, repeated.text)
        conflict = self.client.post(path, headers=self.headers, json={**payload, "prompt": "different"})
        self.assertEqual(conflict.status_code, 409, conflict.text)
        frame = self.wait_for(lambda item: item["run"] is None)
        self.assertEqual(len(frame["state"]["messages"]), 2)
        self.assertEqual(len(self.requests), 1)
        self.assertIn(marker, self.requests[0]["messages"][-1]["content"])
        self.assertEqual(frame["state"]["attachment_refs"], {
            "0": [{"id": item.id, "name": "notes.txt", "type": "text", "mime_type": "text/plain"}],
        })
        self.assertNotIn(marker, json.dumps(frame))

        oversized_command = self.client.post("/api/command", headers=self.headers, json={
            "action": "send", "session_id": sid, "prompt": "x" * (256 * 1024),
        })
        self.assertEqual(oversized_command.status_code, 413)
        large = {**payload, "submission_id": "b" * 32, "attachments": [
            {"name": "one.txt", "text": "A" * (128 * 1024)},
            {"name": "two.txt", "text": "B" * (128 * 1024)},
        ]}
        uploaded = self.client.post(path, headers=self.headers, json=large)
        self.assertEqual(uploaded.status_code, 202, uploaded.text)
        self.wait_for(lambda item: item["run"] is None)
        self.assertEqual(len(self.history.load(sid).attachment_refs[2].files), 2)
        self.assertNotIn("A" * 1024, json.dumps(self.requests[-1]))

        self.command("send", sid, 202, prompt="read saved attachment")
        frame = self.wait_for(lambda item: item["run"] is None)
        self.assertEqual(self.requests[-1]["messages"][-1]["role"], "tool")
        self.assertIn(marker, self.requests[-1]["messages"][-1]["content"])
        self.assert_no_http_observation(frame)
        self.assertNotIn(marker, json.dumps(frame["events"]))

    def test_multipart_images_commit_in_order_and_history_reads_are_scoped(self):
        session = self.snapshot()["session_id"]
        resource = TextResourceInput("Remote notes", "resource body", "demo", "notes://test",
                                     "text/plain", "standalone")
        resource_id = self.client.portal.call(self.bridge.cache_resource_draft, session, resource)
        data = {
            "session_id": session, "submission_id": "b" * 32, "prompt": "pause-images",
            "manifest": json.dumps([
                {"kind": "image", "name": "red.png", "field": "image_0"},
                {"kind": "text", "name": "note.txt", "text": "text body"},
                {"kind": "resource", "resource_id": resource_id},
                {"kind": "image", "name": "blue.jpg", "field": "image_3"},
                {"kind": "image", "name": "green.webp", "field": "image_4"},
            ]),
        }
        images = [
            ("red.png", image_bytes("PNG"), "image/png"),
            ("blue.jpg", image_bytes("JPEG", "blue"), "image/jpeg"),
            ("green.webp", image_bytes("WEBP", "green"), "image/webp"),
        ]
        files = dict(zip(("image_0", "image_3", "image_4"), images, strict=True))
        send_path = "/api/attachments/send"
        response = self.client.post(send_path, headers=self.headers, data=data, files=files)
        self.assertEqual(response.status_code, 202, response.text)
        saved = self.history.load(session)
        self.assertEqual(saved.messages.get(0), {"role": "user", "content": "pause-images"})
        items = saved.attachment_refs[0].files
        self.assertEqual([item.name for item in items], ["red.png", "note.txt", "Remote notes", "blue.jpg", "green.webp"])
        self.assertEqual(self.history.attachments.read(session, items[2]), "resource body")
        self.assertEqual(self.client.post(send_path, headers=self.headers, data=data, files=files).status_code, 202)
        different = {**files, "image_0": ("red.png", image_bytes("PNG", "white"), "image/png")}
        self.assertEqual(self.client.post(send_path, headers=self.headers, data=data, files=different).status_code, 409)
        self.assertEqual(self.client.post(
            send_path, headers=self.headers, data={**data, "submission_id": "c" * 32}, files=files,
        ).status_code, 409)

        running = self.wait_for(lambda frame: frame["status"]["running"] and self.resume is not None)
        self.assert_no_http_observation(running)
        self.assertTrue(running["state"]["model"]["supports_image"])
        self.assertEqual([item["type"] for item in running["state"]["attachment_refs"]["0"]],
                         ["image", "text", "text", "image", "image"])
        self.assertEqual(running["state"]["attachment_refs"]["0"][0],
                         {"id": items[0].id, "name": "red.png", "type": "image",
                          "mime_type": "image/png", "width": 16, "height": 24})
        last = self.requests[-1]["messages"][-1]["content"]
        self.assertIn("text body", last[0]["text"])
        self.assertIn("resource body", last[0]["text"])
        for part, (_, raw, mime) in zip(last[1:], images, strict=True):
            encoded = b64encode(raw).decode()
            self.assertEqual(part, {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}})
            self.assertNotIn(encoded, json.dumps(running))
            self.assertNotIn(encoded, (self.history.directory / f"{session}.json").read_text())
        self.client.portal.call(self.resume.set)
        frame = self.wait_for(lambda frame: frame["run"] is None)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(len(frame["state"]["messages"]), 2)
        self.assertNotIn("data:image/", json.dumps(frame))

        path = "/api/attachments/image"
        query = {"session_id": session, "message_index": 0, "attachment_id": items[0].id}
        same_origin = {"Sec-Fetch-Site": "same-origin"}
        self.assertEqual(self.client.get(path, params=query).status_code, 403)
        self.assertEqual(self.client.get(path, params=query, headers={**same_origin, "Host": "other.test"}).status_code, 403)
        self.assertEqual(self.client.get(path, params=query, headers={**same_origin, "Origin": "https://other.test"}).status_code, 403)
        self.assertEqual(self.client.get(path, params=query, headers={**same_origin, "Sec-Fetch-Site": "cross-site"}).status_code, 403)
        for item, (_, raw, mime) in zip((items[0], *items[3:]), images, strict=True):
            response = self.client.get(path, params={**query, "attachment_id": item.id}, headers=same_origin)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.content, raw)
            self.assertEqual(response.headers["content-type"], mime)
            self.assertEqual(response.headers["cache-control"], "no-store")
            self.assertEqual(response.headers["x-content-type-options"], "nosniff")
            self.assertIn("img-src 'self' blob:", response.headers["content-security-policy"])
        for changes, status in (
            ({"attachment_id": "../.env"}, 400), ({"attachment_id": "a" * 32}, 404),
            ({"attachment_id": items[1].id}, 404), ({"message_index": 1}, 404),
        ):
            self.assertEqual(self.client.get(path, params={**query, **changes}, headers=same_origin).status_code, status)

        self.command("new", session)
        other = self.snapshot()["session_id"]
        self.assertEqual(self.client.get(path, params={**query, "session_id": other}, headers=same_origin).status_code, 404)
        self.assertEqual(self.client.get(path, params=query, headers=same_origin).status_code, 200)
        self.command("restore", other, id=session)
        self.assertEqual(self.client.get(path, params=query, headers=same_origin).status_code, 200)
        snapshot = self.history.attachments.directory / session / (items[0].id + ".png")
        snapshot.chmod(0o600)
        raw = images[0][1]
        snapshot.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        snapshot.chmod(0o400)
        self.assertEqual(self.client.get(path, params=query, headers=same_origin).status_code, 404)
        snapshot.unlink()
        self.assertEqual(self.client.get(path, params=query, headers=same_origin).status_code, 404)
        self.command("delete", session, id=session)
        self.assertEqual(self.client.get(path, params=query, headers=same_origin).status_code, 404)

    def test_multipart_limits_and_invalid_uploads(self):
        session = self.snapshot()["session_id"]
        path = "/api/attachments/send"
        data = {
            "session_id": session, "submission_id": "b" * 32, "prompt": "Image",
            "manifest": json.dumps([{"kind": "image", "name": "file.png", "field": "image_0"}]),
        }
        png = image_bytes("PNG")
        for raw, mime, expected in (
            (png, "image/jpeg", 409),
            (png[:-10], "image/png", 409),
            (b"x" * (MAX_IMAGE_BYTES + 1), "image/png", 413),
        ):
            result = self.client.post(path, headers=self.headers, data=data, files={"image_0": ("file.png", raw, mime)})
            self.assertEqual(result.status_code, expected, result.text)
        self.assertEqual(self.snapshot()["state"]["messages"], [])

        def oversized_body():
            yield b'--length-test\r\nContent-Disposition: form-data; name="image_0"; filename="img.png"\r\n\r\n'
            for _ in range(33):
                yield b"x" * (1024 * 1024)
            yield b"\r\n--length-test--\r\n"

        result = self.client.post(path, headers={
            **self.headers, "Content-Type": "multipart/form-data; boundary=length-test",
        }, content=oversized_body())
        self.assertNotIn("Content-Length", result.request.headers)
        self.assertEqual(result.status_code, 413, result.text)
        self.assertEqual(self.requests, [])
        self.command("model", session, provider="deepseek", model_id="deepseek-v4-pro")
        files = {"image_0": ("file.png", png, "image/png")}
        result = self.client.post(path, headers=self.headers, data=data, files=files)
        self.assertEqual(result.status_code, 409, result.text)
        self.assertEqual(self.snapshot()["state"]["messages"], [])

        self.command("model", session, provider="deepseek", model_id="deepseek-flash")
        self.command("send", session, 202, prompt="test patch")
        waiting = self.wait_for(lambda frame: frame["status"]["approval"])
        self.command("cancel", session, run_id=waiting["run"]["id"])
        self.wait_for(lambda frame: (frame["state"]["recovery"] or {}).get("kind") == "INTERRUPTED_TURN")
        result = self.client.post(path, headers=self.headers, data=data, files=files)
        self.assertEqual(result.status_code, 409, result.text)
        self.assertEqual(self.history.load(session).attachment_refs, {})

    def test_switch_keeps_unsent_draft_session_restorable_without_saving_attachments(self):
        session = self.snapshot()["session_id"]
        self.assertFalse((self.history.directory / f"{session}.json").exists())
        self.command("project_open", session, project_id=None, keep_draft_session=True)
        other = self.snapshot()["session_id"]
        self.assertNotEqual(other, session)
        saved = self.history.load(session)
        self.assertEqual(saved.messages.snapshot(), [])
        self.assertEqual(saved.attachment_refs, {})
        self.command("restore", other, id=session)
        self.assertEqual(self.snapshot()["session_id"], session)

    def test_document_multipart_download_replay_and_privacy(self):
        session = self.snapshot()["session_id"]
        upload = document(mode="visual", name="报告")
        png = image_bytes("PNG")
        manifest = [
            {"kind": "text", "name": "notes.txt", "text": "a text note"},
            {"kind": "document", "name": upload.name, "field": "document_1", "reading_mode": "visual"},
            {"kind": "image", "name": "image.png", "field": "image_2"},
        ]
        data = {"session_id": session, "submission_id": "d" * 32, "prompt": "Review",
                "manifest": json.dumps(manifest)}
        files = {"document_1": (upload.name, upload.data, upload.mime_type),
                 "image_2": ("image.png", png, "image/png")}
        path = "/api/attachments/send"
        bad_files = {**files, "document_1": (upload.name, b"bad", upload.mime_type)}
        self.assertEqual(self.client.post(path, headers=self.headers, data=data, files=bad_files).status_code, 409)
        oversize = {**files, "document_1": (upload.name, b"x" * (10 * 1024 * 1024 + 1), upload.mime_type)}
        self.assertEqual(self.client.post(path, headers=self.headers, data=data, files=oversize).status_code, 413)
        twice = [*manifest, {**manifest[1], "field": "document_3"}]
        repeated = self.client.post(path, headers=self.headers, data={**data, "manifest": json.dumps(twice)},
                                    files={**files, "document_3": files["document_1"]})
        self.assertEqual(repeated.status_code, 400)
        self.command("model", session, provider="mimo", model_id="mimo-v2.6-flash")
        self.assertFalse(self.snapshot()["state"]["model"]["supports_document"])
        self.assertEqual(self.client.post(path, headers=self.headers, data=data, files=files).status_code, 409)
        self.assertFalse(self.snapshot()["state"]["messages"])
        self.command("model", session, provider="deepseek", model_id="deepseek-flash")
        result = self.client.post(path, headers=self.headers, data=data, files=files)
        self.assertEqual(result.status_code, 202, result.text)
        self.assertEqual(self.client.post(path, headers=self.headers, data=data, files=files).status_code, 202)
        conflict = [manifest[0], {**manifest[1], "reading_mode": "text"}, manifest[2]]
        response = self.client.post(path, headers=self.headers, data={**data, "manifest": json.dumps(conflict)}, files=files)
        self.assertEqual(response.status_code, 409)
        frame = self.wait_for(lambda item: item["run"] is None)
        self.assertEqual(self.files.uploads, [("rich_layout_recognition", upload.data)])
        self.assertEqual(len(self.requests), 1)
        parts = self.requests[0]["messages"][-1]["content"]
        self.assertTrue(any(p["type"] == "image_url" for p in parts))
        self.assertTrue(any(p["type"] == "file" for p in parts))
        self.assertTrue(frame["state"]["model"]["supports_document"])
        text, doc, image = frame["state"]["attachment_refs"]["0"]
        self.assertEqual([text["type"], doc["type"], image["type"]], ["text", "document", "image"])
        self.assertEqual(doc["reading_mode"], "visual")
        self.assertEqual(doc["size_bytes"], len(upload.data))
        self.assertNotIn("file-api-", json.dumps(frame))
        self.assertNotIn("synthetic test snapshot", json.dumps(frame))
        self.assertNotIn("file-api-", (self.history.directory / f"{session}.json").read_text())

        query = {"session_id": session, "message_index": 0, "attachment_id": doc["id"]}
        endpoint = "/api/attachments/document"
        self.assertEqual(self.client.get(endpoint, params=query).status_code, 403)
        self.assertEqual(self.client.get(endpoint, params=query, headers={**self.headers, "Origin": "https://other.test"}).status_code, 403)
        response = self.client.get(endpoint, params=query, headers=self.headers)
        self.assertEqual(response.content, upload.data)
        self.assertEqual(response.headers["content-type"], upload.mime_type)
        self.assertIn("filename*=UTF-8''%E6%8A%A5%E5%91%8A.pdf", response.headers["content-disposition"])
        self.assertEqual(response.headers["cache-control"], "no-store")
        for entry in (text, image):
            self.assertEqual(self.client.get(endpoint, params={**query, "attachment_id": entry["id"]},
                                             headers=self.headers).status_code, 404)
        other = self.command("new", session)["session_id"]
        self.assertEqual(self.client.get(endpoint, params={**query, "session_id": other}, headers=self.headers).status_code, 404)
        self.assertEqual(self.client.get(endpoint, params=query, headers=self.headers).status_code, 200)

    def test_budget_pause_and_continue_use_saved_history(self):
        self.bridge.ops._app._request_limits.update(max_primary_requests=5, max_total_requests=1)
        session_id = self.snapshot()["session_id"]
        project_root = self.workspace / "different workspace"
        project_root.mkdir()
        self.command("project_create", session_id, name="Other", workspace=project_root.name)
        [project] = self.snapshot()["state"]["projects"]
        move = {"id": session_id, "project_id": project["id"], "workspace": project["workspace"]}
        self.command("send", session_id, 202, prompt="test patch")
        waiting = self.wait_for(lambda frame: frame["status"]["approval"])
        self.assertEqual(waiting["run"]["base_count"], 0)
        waiting_messages = waiting["state"]["messages"]
        self.assertEqual(waiting_messages[0], {"role": "user", "content": "test patch"})
        self.assertEqual(waiting_messages[-1][TOOL_STATE], PENDING)
        self.command("approve", session_id, request_id=waiting["status"]["approval"]["request_id"], decision="allow_once")
        paused = self.wait_for(lambda frame: not frame["status"]["running"])
        outcome = paused["events"][-1]["data"]
        self.assertEqual(outcome["status"], "PAUSED_LIMIT")
        self.assertIn("总请求上限（1/1）", outcome["notice"])
        self.assertIsNone(outcome["error"])
        self.assertEqual(len(self.requests), 1)
        self.assertIn("tools", self.requests[0])
        messages = paused["state"]["messages"]
        self.assertEqual(messages, self.history.load(session_id).messages.snapshot())
        self.assertEqual([message["role"] for message in messages], ["user", "assistant", "tool"])
        self.assertTrue(json.loads(messages[-1]["content"])["ok"])
        self.assertEqual(paused["state"]["sessions"][0]["recovery_kind"], "INTERRUPTED_TURN")
        self.command("compact", session_id, 409)
        self.command("move", session_id, 409, **move)

        self.command("new", session_id)
        fresh = self.snapshot()["session_id"]
        self.command("move", fresh, 409, **move)
        self.assertEqual(self.history.load(session_id).workspace, self.workspace.resolve())
        self.command("restore", fresh, id=session_id)
        recovery = self.snapshot()["state"]["recovery"]
        self.assertEqual(recovery["kind"], "INTERRUPTED_TURN")
        self.command("send", session_id, 409, prompt="继续")
        self.command("continue", session_id, 202, key=recovery["key"])
        done = self.wait_for(lambda frame: not frame["status"]["running"])
        self.assertEqual(done["events"][-1]["data"]["status"], "COMPLETED")
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(self.requests[-1]["messages"][1:], messages)
        self.assertIn("tools", self.requests[-1])
        self.command("terminate", session_id, 409, key=recovery["key"])
        self.command("move", session_id, **move)
        self.assertEqual(self.history.load(session_id).workspace, project_root.resolve())

    def test_failed_user_retry_and_terminate_actions_use_the_current_recovery_key(self):
        session_id = self.snapshot()["session_id"]
        self.command("send", session_id, 202, prompt="force-error")
        failed = self.wait_for(lambda frame: frame["state"]["recovery"] and not frame["status"]["running"])
        recovery = failed["state"]["recovery"]
        self.assertEqual(failed["state"]["session"]["title"], "force-error")
        self.assertEqual((recovery["kind"], recovery["message_index"]), ("FAILED_USER", 0))
        self.command("retry", session_id, 202, key=recovery["key"])
        retry = self.wait_for(lambda frame: not frame["status"]["running"])
        self.assertEqual(len(retry["state"]["messages"]), 1)
        self.assertEqual(retry["state"]["session"]["title"], "force-error")
        self.assertEqual(self.requests[0]["messages"], self.requests[1]["messages"])
        self.command("retry", session_id, 409, key=recovery["key"])

        self.command("send", session_id, 202, prompt="test patch")
        waiting = self.wait_for(lambda frame: frame["status"]["approval"])
        self.command("cancel", session_id, run_id=waiting["run"]["id"])
        paused = self.wait_for(lambda frame: not frame["status"]["running"])
        recovery = paused["state"]["recovery"]
        self.command("terminate", session_id, 202, key=recovery["key"])
        terminated = self.wait_for(lambda frame: not frame["status"]["running"])
        self.assertIsNone(terminated["state"]["recovery"])
        self.assertEqual(terminated["events"][-1]["data"]["status"], "TERMINATED")
        self.assertEqual(len(self.requests), 3)
        result = json.loads(terminated["state"]["messages"][-1]["content"])
        self.assertEqual(result["error"]["code"], "execution_skipped")

    def test_session_title_uses_input_and_preserves_manual_names(self):
        session_id = self.snapshot()["session_id"]
        prompt = f"  {API_KEY}\n\t{'一' * 80}"
        self.command("thinking", session_id, mode="high")
        self.command("send", session_id, 202, prompt=prompt)
        done = self.wait_for(lambda frame: not frame["status"]["running"])
        expected = "整理首条消息"
        self.assertEqual(done["state"]["session"]["title"], expected)
        self.assertEqual(done["state"]["sessions"][0]["title"], expected)
        self.assertEqual(self.history.load(session_id).title, expected)
        self.assertEqual(
            [message["content"] for message in done["state"]["messages"]],
            [prompt.replace(API_KEY, "[REDACTED]"), "done"],
        )
        [title_request] = self.title_requests
        self.assertEqual(title_request["reasoning_effort"], "none")
        self.assertNotIn("tools", title_request)
        self.assertEqual(title_request["messages"][1]["content"], "User: [REDACTED] " + "一" * 80)
        self.assertEqual(self.requests[0]["reasoning_effort"], "high")
        self.assertEqual(self.titles_at_reply, ["[REDACTED] " + "一" * 28 + "…"])
        self.assertNotIn(expected, json.dumps(self.requests[0], ensure_ascii=False))
        started = [e for e in done["events"] if e["name"] == "model.started"]
        self.assertEqual([e["data"].get("purpose") for e in started], [None, "title"])
        finished = next(e for e in done["events"] if e["name"] == "turn.finished")
        self.assertLess(finished["id"], started[1]["id"])
        reply_finished, title_finished = [e["data"] for e in done["events"] if e["name"] == "model.finished"]
        self.assertGreater(reply_finished["chunks"], 0)
        self.assertNotIn("chunks", title_finished)
        self.assertEqual(done["status"]["turn_usage"]["total_tokens"], 5)
        self.assertEqual(done["status"]["session_usage"]["total_tokens"], 17)

        self.command("new", session_id)
        fresh = self.snapshot()["session_id"]
        self.command("rename", fresh, id=fresh, title="手动命名")
        self.command("send", fresh, 202, prompt="首条消息")
        done = self.wait_for(lambda frame: not frame["status"]["running"])
        self.assertEqual(done["state"]["session"]["title"], "手动命名")
        self.assertEqual(self.history.load(fresh).title, "手动命名")
        self.assertEqual(len(self.title_requests), 1)

    def test_resource_prompt_title_uses_committed_group_and_a_separate_budget(self):
        sid = self.snapshot()["session_id"]
        (self.workspace / "prompts").touch()
        (self.workspace / "resource-text").write_text("small private resource excerpt")
        self.command("mcp_save", sid, name="demo", state="always", scope="global", description="", create=True, options={
            "transport": "stdio", "command": sys.executable, "cwd": str(self.workspace),
            "args": [str(Path(__file__).with_name("mcp_demo_server.py").resolve()), "."],
        })
        for name, resource_text, include_text in (
            ("embedded", "small private resource excerpt", True),
            ("embedded-large", "X" * 70_000, False),
        ):
            with self.subTest(name=name):
                result = self.command("mcp_get_prompt", sid, server="demo", name=name,
                                      arguments={})["mcp_prompt_result"]
                self.command("mcp_run_prompt", sid, 202, preview_id=result["preview_id"],
                             texts=["Review this resource.", "", "Summarize architecture upgrades."])
                done = self.wait_for(lambda frame: not frame["status"]["running"])
                source = self.title_requests[-1]["messages"][-1]["content"]
                self.assertIn("User: Review this resource.", source)
                self.assertIn("Assistant: 附件: notes://embedded-source (text/markdown,", source)
                self.assertIn("User: Summarize architecture upgrades.", source)
                self.assertEqual(resource_text in source, include_text)
                self.assertNotIn("X" * 32, source)
                self.assertNotIn("embedded-large", source)
                self.assertNotIn("done", source)
                self.assertLessEqual(len(source), 3000)
                title_event = next(event for event in done["events"] if event["name"] == "model.started"
                                   and event["data"].get("purpose") == "title")
                self.assertTrue(title_event["data"]["attachment_sensitive"])
                self.assert_no_http_observation(done)
                self.assertNotIn("small private resource excerpt", json.dumps(done["events"]))
                self.assertEqual(self.history.load(sid).title, "Review this resource.")
                self.command("new", sid)
                sid = self.snapshot()["session_id"]
        self.assertEqual(len(self.title_requests), 2)

    def test_failed_title_request_keeps_truncated_first_prompt(self):
        session_id = self.snapshot()["session_id"]
        self.command("send", session_id, 202, prompt="  修复\n\t" + "字" * 60)
        done = self.wait_for(lambda frame: not frame["status"]["running"])
        expected = "修复 " + "字" * 36 + "…"
        self.assertEqual(done["state"]["session"]["title"], expected)
        self.assertEqual(self.titles_at_reply, [expected])
        self.assertEqual(done["state"]["messages"][-1]["content"], "done")

    def test_new_session_settings_are_saved_with_first_message(self):
        initial = self.snapshot()
        session_id = initial["session_id"]
        default = initial["state"]["system_prompt"]
        custom = "First line\nSecond line"
        self.command("model", session_id, provider="mimo", model_id="mimo-v2.6-pro")
        self.command("thinking", session_id, mode="on")
        self.command("tools", session_id, names=["read_file"])
        self.command("system", session_id, prompt=custom)
        state = self.snapshot()["state"]
        self.assertEqual(state["system_prompt"], custom)
        self.assertEqual(state["sessions"], [])
        self.assertEqual(self.history.list_sessions(), ())
        self.command("send", session_id, 202, prompt="First message")
        self.wait_for(lambda frame: not frame["status"]["running"])
        saved = self.history.load(session_id)
        self.assertEqual((saved.provider, saved.model_id), ("mimo", "mimo-v2.6-pro"))
        self.assertEqual(saved.thinking, "on")
        self.assertEqual(saved.enabled_tools, ("read_file",))
        self.assertEqual(saved.system_prompt, custom)
        self.assertEqual(saved.messages.snapshot()[0]["content"], "First message")
        self.command("system", session_id, 409, prompt=" ")
        self.command("system", session_id, prompt=None)
        self.assertEqual(self.snapshot()["state"]["system_prompt"], default)
        self.assertIsNone(self.history.load(session_id).system_prompt)

    def test_stream_redaction_stop_and_provider_error(self):
        session_id = self.snapshot()["session_id"]
        self.command("send", session_id, 202, prompt="pause")
        partial = self.wait_for(lambda frame: frame["live"])
        self.assertEqual(partial["live"]["1"]["content"], "prefix ")
        self.assertEqual(partial["state"]["session"]["title"], "pause")
        self.command("cancel", session_id, 409, run_id="old")
        self.command("cancel", session_id, run_id=partial["run"]["id"])
        stopped = self.snapshot()
        self.assertEqual(stopped["state"]["messages"], [{"role": "user", "content": "pause"}])
        self.assertEqual(stopped["events"][-1]["data"]["status"], "CANCELLED")
        self.assertEqual(self.title_requests, [])

        self.command("send", session_id, 202, prompt="pause")
        self.wait_for(lambda frame: frame["live"])
        self.client.portal.call(self.resume.set)
        done = self.wait_for(lambda frame: not frame["status"]["running"])
        self.assertEqual(done["state"]["messages"][-1]["content"], "prefix [REDACTED]")
        self.assertNotIn(API_KEY, json.dumps(done))

        self.command("send", session_id, 202, prompt="force-error")
        failed = self.wait_for(lambda frame: not frame["status"]["running"])
        failure = next(e["data"] for e in reversed(failed["events"]) if e["name"] == "turn.finished")
        self.assertEqual(failure["status"], "FAILED")
        self.assertEqual(failure["error"], "APIError: The server returned HTTP 429.")
        self.assert_no_http_observation(failed)
        self.assertNotIn(API_KEY, json.dumps(failed))
        self.assertEqual(failed["state"]["messages"], [
            *done["state"]["messages"], {"role": "user", "content": "force-error"},
        ])

    def test_bridge_redacts_streamed_image_data_url(self):
        raw = image_bytes("PNG", "red")
        payload = b64encode(raw).decode("ascii")
        frames = []

        async def run():
            def handler(request):
                body = json.loads(request.content)
                if body["messages"][0]["content"] == TITLE_PROMPT:
                    return httpx.Response(200, json={"choices": [{
                        "index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Inspect"},
                    }]})
                if not body.get("stream"):
                    return httpx.Response(200, json={"choices": [{
                        "index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Done"},
                    }]})
                pieces = ["Still visible. data:im", "age/png;base64," + payload[:13], payload[13:]]
                stream = b"".join(chunk({"role": "assistant", "content": piece}) for piece in pieces)
                stream += chunk({}, "stop") + b"data: [DONE]\n\n"
                return httpx.Response(200, content=stream, headers={"Content-Type": "text/event-stream"})

            app = Application(
                workspace=self.workspace,
                provider="mimo",
                model_id="mimo-v2.6-flash",
                history=self.history,
                connections={"mimo": {"base_url": "https://model.test/v1", "transport": httpx.MockTransport(handler)}},
            )
            ops = Operations(app)
            try:
                from daphnis.attachments import ImageAttachmentInput

                sid = ops.initial_session_id
                await ops.send(
                    "", attachments=[ImageAttachmentInput("screen.png", raw, "image/png")],
                    stream=False, session_id=sid,
                )
                bridge = Bridge(ops, Redactor(()))
                ops.subscribe("model.delta", lambda _: frames.append(bridge.frame(sid)))
                bridge.start(sid, "Describe the previous image")
                await bridge.runs[sid].task
                visible = json.dumps([bridge.frame(sid), *frames])
                self.assertTrue(frames)
                self.assertIn("Still visible.", visible)
                self.assertNotIn("base64", visible)
                self.assertNotIn(payload, visible)
            finally:
                await ops.close()

        asyncio.run(run())
