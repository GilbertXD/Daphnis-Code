import asyncio
import errno
import json
import os
import select
import signal
import subprocess
import sys
import tempfile
import tomllib
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import httpx

from daphnis import History, Operations
from daphnis.agent import TITLE_PROMPT
from daphnis.app import Application
from daphnis.cli import Protocol, main
from daphnis.config import environment_connections
from daphnis.events import Event
from daphnis.history import SessionConflictError, SessionLease
from daphnis.mcp_store import MCPServerConfig, MCPStore
from daphnis.messages import Messages
from daphnis.skills import SkillScope, SkillState, SkillStore
from daphnis.turn_state import RecoveryKind

API_KEY = "fixture-api-credential-with-distinct-fragments"
TOKENS = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}


def chunk(delta, finish=None, usage=None):
    value = {"id": "test", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    if usage is not None:
        value["usage"] = usage
    return ("data: " + json.dumps(value) + "\n\n").encode()


def answer(text="done"):
    return chunk({"role": "assistant", "content": text}, "stop", TOKENS)


def tool_call(name, arguments, index=0):
    return {
        "index": index, "id": f"call-{index}", "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def tool_reply(*calls):
    return chunk({"role": "assistant", "tool_calls": calls}, "tool_calls", TOKENS)


class HeldStream(httpx.AsyncByteStream):
    def __init__(self, closed, *, signal_on_close=False):
        self.closed = closed
        self.signal_on_close = signal_on_close

    async def __aiter__(self):
        yield chunk({"role": "assistant", "content": "partial"}, usage=TOKENS)
        await asyncio.Future()

    async def aclose(self):
        if self.signal_on_close:
            os.kill(os.getpid(), signal.SIGTERM)
            await asyncio.sleep(0.02)
        if self.closed is not None:
            self.closed()


def model_response(payload):
    if isinstance(payload, httpx.AsyncByteStream):
        return httpx.Response(200, stream=payload, headers={"Content-Type": "text/event-stream"})
    return httpx.Response(200, content=payload + b"data: [DONE]\n\n", headers={"Content-Type": "text/event-stream"})


def fixture_process(argv):
    home = Path(os.environ["DAPHNIS_HOME"])

    def model(request):
        return model_response(HeldStream(
            lambda: (home / "stream-closed").touch(),
            signal_on_close=os.getenv("DAPHNIS_TEST_SIGNAL_ON_CLOSE") == "1",
        ))

    async def close(app):
        await close_application(app)
        (home / "app-closed").touch()

    close_application = Application.close
    with (
        patch("daphnis.runtime.environment_connections", with_transport(environment_connections, model)),
        patch.object(Application, "close", close),
    ):
        return main(argv)


def with_transport(connect, model):
    def configure(**kwargs):
        provider, model_id, connections = connect(**kwargs)
        for options in connections.values():
            options["transport"] = httpx.MockTransport(model)
        return provider, model_id, connections

    return configure


class CLITests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.home = self.root / "data"
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self.env = {
            "DAPHNIS_HOME": str(self.home),
            "LLM_PROVIDER": "mimo",
            "LLM_MODEL": "mimo-v2.6-flash",
            "MIMO_BASE_URL": "https://model.test/v1",
            "MIMO_API_KEY": API_KEY,
            "DEEPSEEK_BASE_URL": "https://deepseek.test/v1",
            "PATH": os.environ["PATH"],
        }
        self.enterContext(patch.dict(os.environ, self.env, clear=True))
        self.requests = []
        self.responses = []
        self.closed = []
        self.enterContext(patch(
            "daphnis.runtime.environment_connections", with_transport(environment_connections, self.model),
        ))
        close_application = Application.close

        async def close(app):
            await close_application(app)
            self.closed.append(app)

        self.enterContext(patch.object(Application, "close", close))
        self.history = History()

    def model(self, request):
        self.requests.append(json.loads(request.content))
        if self.responses:
            reply = self.responses.pop(0)
            if isinstance(reply, httpx.Response):
                return reply
            return model_response(reply)
        return model_response(answer())

    def invoke(self, *args, stdin="", stdout=None):
        stdout = StringIO() if stdout is None else stdout
        with redirect_stdout(stdout), redirect_stderr(StringIO()) as stderr, patch("sys.stdin", StringIO(stdin)):
            code = main(list(args))
        return code, stdout.getvalue(), stderr.getvalue()

    def result(self, call, code=0, status="COMPLETED"):
        actual, output, stderr = call
        self.assertEqual(actual, code, (output, stderr))
        records = [json.loads(line) for line in output.splitlines()]
        self.assertEqual([event["type"] for event in records].count("cli.result"), 1, records)
        envelope = records[-1]
        self.assertEqual(envelope["type"], "cli.result")
        self.assertEqual(envelope["data"]["exit_code"], actual)
        self.assertEqual(envelope["data"]["status"], status)
        self.assertEqual(envelope["data"]["protocol_version"], "1")
        self.assertTrue(envelope["data"]["daphnis_version"])
        self.assertTrue({
            "output_text", "error", "notice", "usage", "recovery", "model_requests", "primary_requests",
            "maintenance_requests", "tool_calls", "external_side_effects_possible",
        }.issubset(envelope["data"]))
        for event in records:
            self.assertEqual(set(event), {"type", "ts", "session_id", "turn_id", "data"})
            self.assertEqual(datetime.fromisoformat(event["ts"]).utcoffset(), timedelta(0))
        return records, envelope["data"]

    def run_cli(self, *args, **kwargs):
        return self.invoke("run", "--workspace", str(self.workspace), *args, **kwargs)

    def test_help_and_version_output_plain_text(self):
        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        expected_version = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
        for flag in ("--version", "-V"):
            with self.subTest(flag=flag):
                code, output, stderr = self.invoke(flag)
                self.assertEqual((code, output, stderr), (0, f"daphnis {expected_version}\n", ""))
        for argv, needle in (
            (("--help",), "usage: daphnis"),
            (("run", "--help"), "usage: daphnis run"),
            (("sessions", "--help"), "usage: daphnis sessions"),
            (("skills", "--help"), "usage: daphnis skills"),
            (("mcp", "--help"), "usage: daphnis mcp"),
        ):
            with self.subTest(argv=argv):
                code, output, stderr = self.invoke(*argv)
                self.assertEqual((code, stderr), (0, ""))
                self.assertTrue(output.startswith(needle), output)
                self.assertFalse(output.lstrip().startswith("{"))

    def test_missing_configuration_reports_data_dir_env_path(self):
        with patch.dict(os.environ, {"DAPHNIS_HOME": str(self.home), "PATH": os.environ["PATH"]}, clear=True):
            _, data = self.result(self.run_cli("prompt"), 2, "FAILED")
        self.assertIn(str(self.home / ".env"), data["error"])
        self.assertIn("LLM_PROVIDER", data["error"])

    def test_argument_validation_and_error_output(self):
        invalid = (
            (), ("--continue",), ("--retry",), ("--terminate",),
            ("--session", "x", "--continue", "--retry"),
            ("--session", "x", "--retry", "--terminate"),
            ("--session", "x", "--continue", "prompt"),
            ("--session", "x", "--continue", "-"),
            ("--recovery-key", "x", "prompt"),
            ("--session", "x", "--workspace", ".", "prompt"),
            ("--no-deltas", "--output", "json", "prompt"),
            ("--no-deltas", "--output", "text", "prompt"),
            ("--web", "--no-web", "prompt"),
            ("--allow-paid-web", "--no-allow-paid-web", "prompt"),
            ("--no-web", "--allow-paid-web", "prompt"),
            ("--mcp", "--no-mcp", "prompt"),
            ("-o", str(self.workspace), "prompt"),
            *[(f"--timeout={value}", "prompt") for value in (0, -1, "inf", "nan", "typo")],
            ("--option-typo", "prompt"), ("  ",),
        )
        for args in invalid:
            with self.subTest(args=args):
                result = self.invoke("run", *args)
                if "--output" in args and "text" in args:
                    self.assertEqual(result[:2], (2, ""))
                    self.assertIn("--no-deltas", result[2])
                else:
                    events, data = self.result(result, 2, "FAILED")
                    self.assertEqual(len(events), 1)
                    self.assertTrue(data["error"])
        self.result(self.invoke("run", "--session", "x", "--retry", stdin="new prompt"), 2, "FAILED")
        _, data = self.result(self.invoke("run", "--session", "x", "--retry", stdin=" \n"), 2, "FAILED")
        self.assertIn("cannot accept a new prompt", data["error"])
        self.result(self.invoke("run", "--session", "f" * 32, "missing"), 2, "FAILED")
        self.result(self.invoke("run", "--workspace", str(self.root / "missing"), "missing"), 2, "FAILED")
        self.result(self.run_cli("--model", "unregistered", "x"), 2, "FAILED")
        self.result(self.run_cli("--thinking", "unregistered", "x"), 2, "FAILED")
        with patch.dict(os.environ, {"DAPHNIS_HOME": ""}):
            self.result(self.run_cli("x"), 2, "FAILED")
        with patch.dict(os.environ, {"DAPHNIS_CONFIG": str(self.workspace)}):
            self.result(self.run_cli("x"), 2, "FAILED")

    def test_protocol_streaming_redaction_and_stdout_isolation(self):
        def transport(request):
            print("third-party output")
            return self.model(request)

        self.responses.append(
            chunk({"role": "assistant", "reasoning_content": "thinking", "content": "alpha " + API_KEY[:13]})
            + chunk({"content": API_KEY[13:] + " omega"}, "stop", TOKENS)
        )
        with patch("daphnis.runtime.environment_connections", with_transport(environment_connections, transport)):
            result = self.run_cli("Describe the isolated workspace")
        records, data = self.result(result)
        self.assertIn("third-party output", result[2])
        self.assertNotIn("third-party", result[1])
        self.assertNotIn(API_KEY, result[1])
        self.assertNotIn(API_KEY[:13], result[1])
        self.assertNotIn(API_KEY[13:], result[1])
        start = records[0]
        self.assertEqual(start["type"], "cli.started")
        self.assertIsNone(start["turn_id"])
        self.assertEqual(start["data"], {
            "protocol_version": "1", "daphnis_version": data["daphnis_version"],
            "workspace": str(self.workspace), "data_dir": str(self.home),
            "model_id": "mimo-v2.6-flash", "provider": "mimo", "resumed": False,
            "action": "run", "approval_mode": "full", "mcp_enabled": True, "memory_enabled": False,
            "web_enabled": True, "web_mode": "disabled", "web_paid": False,
        })
        kinds = [event["type"] for event in records]
        self.assertEqual(kinds, [
            "cli.started", "turn.started", "model.started", "context.budget", "model.delta", "model.usage",
            "model.delta", "model.finished", "turn.finished", "cli.result",
        ])
        deltas = [event["data"]["chunk"]["choices"][0]["delta"] for event in records if event["type"] == "model.delta"]
        self.assertEqual(deltas[0]["reasoning_content"], "thinking")
        self.assertEqual("".join(delta["content"] for delta in deltas), "alpha [REDACTED] omega")
        self.assertEqual(data["output_text"], "alpha [REDACTED] omega")
        self.assertEqual(data["usage"]["total_tokens"], 5)
        self.assertEqual(data["model_requests"], 1)
        self.assertEqual(len(self.requests), 1)
        self.assertNotEqual(self.requests[0]["messages"][0]["content"], TITLE_PROMPT)
        session = self.history.load(start["session_id"])
        self.assertEqual(session.title, "Describe the isolated workspace")
        self.assertTrue(self.closed[-1]._closed)

    def test_split_json_escaped_secret_in_parallel_tool_deltas_is_redacted(self):
        stdout = StringIO()
        secret = 'credential with a backslash \\ and "quotes"'
        with patch.dict(os.environ, {"MIMO_API_KEY": secret}):
            protocol = Protocol(stdout, "jsonl")
        encoded = json.dumps(secret)
        split = encoded.index("\\") + 1
        arguments_by_chunk = (
            [(0, "{}"), (1, '{"value": ' + encoded[:split])],
            [(1, encoded[split:] + "}")],
        )
        for arguments in arguments_by_chunk:
            protocol.forward(Event("model.delta", "s", "t", {
                "request_number": 1,
                "purpose": "primary",
                "chunk": {"choices": [{"index": 0, "delta": {"tool_calls": [
                    {"index": index, "function": {"arguments": fragment}} for index, fragment in arguments
                ]}}]},
            }))
        protocol.forward(Event("model.finished", "s", "t", {"request_number": 1, "purpose": "primary"}))
        reconstructed = {0: "", 1: ""}
        for line in stdout.getvalue().splitlines():
            record = json.loads(line)
            if record["type"] == "model.delta":
                for call in record["data"]["chunk"]["choices"][0]["delta"]["tool_calls"]:
                    reconstructed[call["index"]] += call["function"]["arguments"]
        self.assertEqual(json.loads(reconstructed[0]), {})
        self.assertEqual(json.loads(reconstructed[1]), {"value": "[REDACTED]"})

    def test_output_modes_and_stdin(self):
        records, _ = self.result(self.run_cli("--no-deltas", "-", stdin="piped input\n"))
        self.assertNotIn("model.delta", [event["type"] for event in records])
        self.assertEqual(self.history.load(records[0]["session_id"]).messages.get(0)["content"], "piped input\n")
        records, data = self.result(self.run_cli("--output", "json", stdin="implicit stdin"))
        self.assertEqual((len(records), data["output_text"]), (1, "done"))
        self.assertEqual(self.run_cli("--output", "text", "prompt"), (0, "done", ""))
        self.assertIn("run requires", self.run_cli("--output", "text")[2])
        self.result(self.invoke("run", "--output=json", "--invalid"), 2, "FAILED")

    def test_private_transport_fields_are_removed_from_events(self):
        stdout = StringIO()
        protocol = Protocol(stdout, "jsonl")
        protocol.forward(Event("model.finished", "s", "t", {
            "response": {"choices": [{"message": {"web_context": {"value": "hidden"}, "content": "visible"}}]},
        }))
        protocol.forward(Event("model.finished", "s", "t", {
            "attachment_sensitive": True, "response": {"payload": "private attachment echo"},
        }))
        protocol.forward(Event("tool.finished", "s", "t", {
            "name": "read_attachment", "arguments": "private argument", "content": "private attachment contents",
        }))
        self.assertIn("visible", stdout.getvalue())
        self.assertNotIn("web_context", stdout.getvalue())
        self.assertNotIn("hidden", stdout.getvalue())
        self.assertNotIn("private", stdout.getvalue())

    def test_session_resume_overrides_and_listing(self):
        records, _ = self.result(self.run_cli("first"))
        sid = records[0]["session_id"]
        records, data = self.result(self.invoke(
            "run", "--session", sid, "--provider", "deepseek", "--model", "deepseek-flash",
            "--system", "overridden instructions", "second",
        ))
        self.assertTrue(records[0]["data"]["resumed"])
        self.assertEqual(records[0]["data"]["provider"], "deepseek")
        self.assertEqual(records[0]["data"]["workspace"], str(self.workspace))
        self.assertEqual(data["usage"]["total_tokens"], 5)
        session = self.history.load(sid)
        self.assertEqual([m["content"] for m in session.messages.snapshot()], ["first", "done", "second", "done"])
        self.assertEqual(session.usage.total_tokens, 10)
        self.assertEqual(session.provider, "deepseek")
        self.assertEqual(self.requests[-1]["messages"][0]["content"], "overridden instructions")
        (self.history.directory / ("a" * 32 + ".json")).write_text("invalid", encoding="utf-8")
        _, listing = self.result(self.invoke("sessions", "--output", "json"))
        self.assertEqual([item["id"] for item in listing["sessions"]], [sid])
        self.assertEqual(listing["issues"][0]["filename"], "a" * 32 + ".json")
        self.assertIn(sid, self.invoke("sessions", "--output", "text")[1])
        with patch.dict(os.environ, {"DAPHNIS_HOME": str(self.root / "another-home")}):
            _, listing = self.result(self.invoke("sessions"))
            self.assertEqual(listing["sessions"], [])

    def test_compaction_persists_with_memory_disabled(self):
        old = "Long historical information for compaction. " * 200
        records, _ = self.result(self.run_cli("--provider", "deepseek", "--model", "deepseek-flash", old))
        sid = records[0]["session_id"]
        summary = '{"goals":"Investigate","progress":"History reviewed","files":"","next_steps":"Continue"}'
        self.responses[:] = [
            httpx.Response(400, json={"error": {"code": "context_window_exceeded"}}),
            httpx.Response(200, json={"choices": [{
                "index": 0, "message": {"role": "assistant", "content": summary}, "finish_reason": "stop",
            }]}),
            answer(),
        ]
        records, data = self.result(self.invoke("run", "--session", sid, "overflow"))
        self.assertEqual(data["maintenance_requests"], 1)
        self.assertIn("compaction.committed", [record["type"] for record in records])
        session = self.history.load(sid)
        self.assertEqual(session.compaction.through, 2)
        self.assertEqual(session.messages.get(0)["content"], old)
        self.result(self.invoke("run", "--session", sid, "after compaction"))
        self.assertEqual(self.history.load(sid).compaction, session.compaction)

    def test_noninteractive_permissions_and_question(self):
        (self.workspace / "input.txt").write_text("workspace input", encoding="utf-8")
        # Default approval mode in v0.2.0 is full.
        self.responses[:] = [tool_reply(tool_call("run_command", {"argv": ["touch", "default-full.txt"]})), answer()]
        events, _ = self.result(self.run_cli("--timeout", "3", "default full"))
        self.assertEqual(events[0]["data"]["approval_mode"], "full")
        tool = next(event["data"] for event in events if event["type"] == "tool.finished")
        self.assertTrue(json.loads(tool["content"])["ok"])

        for mode, name, arguments, error in (
            ("ask", "write_file", {"path": "ask.txt", "content": "deny"}, "permission_denied"),
            ("auto", "read_file", {"path": "input.txt"}, None),
            ("auto", "run_command", {"argv": ["touch", "auto-command.txt"]}, "permission_denied"),
            ("full", "run_command", {"argv": ["touch", "full-command.txt"]}, None),
            ("full", "run_command", {"argv": ["sh", "-c", "touch blocked.txt"]}, "command_blocked"),
            ("auto", "ask_user", {"questions": [{"id": "q", "type": "text", "question": "A question?"}]},
             "question_unavailable"),
        ):
            with self.subTest(mode=mode, name=name, error=error):
                self.responses[:] = [tool_reply(tool_call(name, arguments)), answer()]
                events, _ = self.result(self.run_cli("--approval-mode", mode, "--timeout", "3", "prompt"))
                tool = next(event["data"] for event in events if event["type"] == "tool.finished")
                result = json.loads(tool["content"])
                if error:
                    self.assertEqual(result["error"]["code"], error)
                else:
                    self.assertTrue(result["ok"], result)
                self.assertNotIn("tool.question_requested", [event["type"] for event in events])
        self.assertEqual(
            {path.name for path in self.workspace.iterdir()},
            {"input.txt", "default-full.txt", "full-command.txt"},
        )

    def test_default_features_mcp_toggle_and_corrupt_config_reporting(self):
        missing = self.root / "missing-mcp.json"
        with patch.dict(os.environ, {"DAPHNIS_MCP_CONFIG": str(missing)}):
            # Default MCP is enabled; invalid DAPHNIS_MCP_CONFIG must fail explicitly.
            _, err_data = self.result(self.run_cli("prompt"), 1, "FAILED")
            self.assertIn("DAPHNIS_MCP_CONFIG", err_data["error"])
            # --no-mcp disables MCP and bypasses DAPHNIS_MCP_CONFIG.
            records, _ = self.result(self.run_cli("--no-mcp", "prompt"))
            self.assertEqual(records[0]["data"]["mcp_enabled"], False)
            self.assertEqual(records[0]["data"]["memory_enabled"], False)
        self.assertFalse((self.home / "mcp.json").exists())
        self.assertFalse((self.home / "memory").exists())
        config = self.root / "seed-mcp.json"
        config.write_text('{"servers": {}}', encoding="utf-8")
        with patch.dict(os.environ, {"DAPHNIS_MCP_CONFIG": str(config)}):
            # --mcp remains a compatible no-op; --memory opts into long-term memory.
            records, _ = self.result(self.run_cli("--mcp", "--memory", "prompt"))
        self.assertTrue(records[0]["data"]["mcp_enabled"])
        self.assertTrue(records[0]["data"]["memory_enabled"])
        self.assertTrue((self.home / "mcp.json").is_file())
        (self.home / "mcp.json").write_text("malformed", encoding="utf-8")
        # Corrupted mcp.json must fail explicitly when MCP is enabled (default), not be silently swallowed.
        _, corrupt_data = self.result(self.run_cli("prompt"), 1, "FAILED")
        self.assertIn("MCP configuration", corrupt_data["error"])
        # --no-mcp ignores corrupted mcp.json.
        self.result(self.run_cli("--no-mcp", "prompt"))
        for body in self.requests:
            tools = {tool["function"]["name"] for tool in body["tools"]}
            self.assertNotIn("activate_mcp", tools)
            self.assertTrue({"history_read", "retrieval"}.issubset(tools))

    def test_mcp_startup_degradation_on_demand_and_disabled_preservation(self):
        demo = Path(__file__).with_name("mcp_demo_server.py").resolve()
        config = self.root / "seed-mcp.json"
        config.write_text(json.dumps({"servers": {"demo": {
            "transport": "stdio", "command": sys.executable, "args": [str(demo), "."], "cwd": str(self.workspace),
            "env": {"DEMO_TOKEN": "LOCAL_FIXTURE_VALUE"},
        }}}), encoding="utf-8")
        credential = "mcp credential supplied by an arbitrary variable"
        with patch.dict(os.environ, {"DAPHNIS_MCP_CONFIG": str(config), "LOCAL_FIXTURE_VALUE": credential}):
            # --no-mcp skips MCP startup completely.
            self.result(self.run_cli("--no-mcp", "MCP disabled"))
            self.assertFalse((self.workspace / "pid").exists())
            # Default MCP starts configured 'always' server and redacts its credential env.
            self.responses.append(answer(credential))
            records, data = self.result(self.run_cli("MCP enabled"))
            self.assertEqual(data["output_text"], "[REDACTED]")
            self.assertNotIn(credential, json.dumps(records))
            self.assertEqual([record["type"] for record in records[:3]], [
                "cli.started", "mcp.tools_changed", "turn.started",
            ])
            with self.assertRaises(ProcessLookupError):
                os.kill(int((self.workspace / "pid").read_text()), 0)
            # Connection failure degrades gracefully: emits mcp.error and completes the turn!
            (self.workspace / "stderr-exit").touch()
            records, data = self.result(self.run_cli("MCP failure degrades"), 0, "COMPLETED")
            types = [record["type"] for record in records]
            self.assertEqual(types[:3], ["cli.started", "mcp.error", "turn.started"])
            self.assertEqual(data["output_text"], "done")

        # Verify on_demand does not spawn at startup, exposes activate_mcp, and preserves disabled servers.
        (self.workspace / "stderr-exit").unlink(missing_ok=True)
        (self.workspace / "pid").unlink(missing_ok=True)
        store = MCPStore(self.home / "mcp.json")
        store.write({
            "ondemand": MCPServerConfig("ondemand", "on_demand", {
                "transport": "stdio", "command": sys.executable, "args": [str(demo), "."],
                "cwd": str(self.workspace),
            }, None, "On-demand demo server"),
            "off": MCPServerConfig("off", "disabled", {
                "transport": "stdio", "command": sys.executable, "args": [str(demo), "."],
                "cwd": str(self.workspace),
            }, None, "Disabled server"),
        })
        self.requests.clear()
        self.result(self.run_cli("Do not activate yet"))
        self.assertFalse((self.workspace / "pid").exists())
        first_req = self.requests[0]
        tool_names = {tool["function"]["name"] for tool in first_req["tools"]}
        self.assertIn("activate_mcp", tool_names)
        system_prompt = first_req["messages"][0]["content"]
        self.assertIn("global:ondemand", system_prompt)
        self.assertNotIn("global:off", system_prompt)
        # Explicit disabled state is strictly preserved.
        reloaded = store.read()
        self.assertEqual(reloaded["off"].state, "disabled")
        self.assertEqual(reloaded["ondemand"].state, "on_demand")

        # Model can activate the on_demand MCP server during a turn.
        self.responses[:] = [
            tool_reply(tool_call("activate_mcp", {"server_id": "global:ondemand"})),
            answer("activated"),
        ]
        records, data = self.result(self.run_cli("Activate demo"))
        self.assertEqual(data["output_text"], "activated")
        self.assertIn("mcp.tools_changed", [r["type"] for r in records])
        self.assertTrue((self.workspace / "pid").exists())
        with self.assertRaises(ProcessLookupError):
            os.kill(int((self.workspace / "pid").read_text()), 0)

    def test_web_defaults_paid_authorization_and_session_resume(self):
        # 1. Default web is enabled (Tavily works automatically when TAVILY_API_KEY is configured).
        with patch.dict(os.environ, {"TAVILY_API_KEY": "tvly-test-key"}):
            self.requests.clear()
            records, _ = self.result(self.run_cli(
                "--provider", "deepseek", "--model", "deepseek-v4-pro", "check web default",
            ))
            started = records[0]["data"]
            self.assertEqual((started["web_enabled"], started["web_mode"], started["web_paid"]), (True, "tavily", False))
            tool_names = {tool["function"]["name"] for tool in self.requests[-1]["tools"]}
            self.assertIn("web_search", tool_names)
            self.assertIn("web_fetch", tool_names)
            sid_web_on = records[0]["session_id"]

            # 2. --no-web disables web and persists on session.
            self.requests.clear()
            records, _ = self.result(self.run_cli(
                "--provider", "deepseek", "--model", "deepseek-v4-pro", "--no-web", "disable web",
            ))
            started = records[0]["data"]
            self.assertEqual((started["web_enabled"], started["web_mode"], started["web_paid"]), (False, "disabled", False))
            tool_names = {tool["function"]["name"] for tool in self.requests[-1]["tools"]}
            self.assertNotIn("web_search", tool_names)
            sid_web_off = records[0]["session_id"]

            # 3. Resuming session without web flags preserves saved setting (both OFF and ON).
            records, _ = self.result(self.invoke("run", "--session", sid_web_off, "resume off"))
            self.assertEqual(records[0]["data"]["web_enabled"], False)
            self.assertEqual(records[0]["data"]["web_mode"], "disabled")
            records, _ = self.result(self.invoke("run", "--session", sid_web_on, "resume on"))
            self.assertEqual(records[0]["data"]["web_enabled"], True)
            self.assertEqual(records[0]["data"]["web_mode"], "tavily")

            # 4. Resuming with explicit --web turns it on.
            records, _ = self.result(self.invoke("run", "--session", sid_web_off, "--web", "turn on"))
            self.assertEqual(records[0]["data"]["web_enabled"], True)
            self.assertEqual(records[0]["data"]["web_mode"], "tavily")
            self.assertTrue(self.history.load(sid_web_off).web_enabled)

        # 5. Paid native web (MiMo) is NOT silently granted by default; requires --allow-paid-web.
        paid_env = {
            "MIMO_BASE_URL": "https://api.xiaomimimo.com/v1",
            "MIMO_NATIVE_WEB_SEARCH": "1",
        }
        with patch.dict(os.environ, paid_env):
            self.requests.clear()
            records, _ = self.result(self.run_cli("default unpaid"))
            started = records[0]["data"]
            self.assertEqual((started["web_enabled"], started["web_mode"], started["web_paid"]), (True, "disabled", False))
            self.assertNotIn("web_search", {t.get("type") for t in self.requests[-1].get("tools", [])})

            self.requests.clear()
            records, _ = self.result(self.run_cli("--allow-paid-web", "explicit paid"))
            started = records[0]["data"]
            self.assertEqual((started["web_enabled"], started["web_mode"], started["web_paid"]), (True, "native", True))
            self.assertIn("web_search", {t.get("type") for t in self.requests[-1].get("tools", [])})
            sid_paid = records[0]["session_id"]

            # Resume preserves paid authorization; --no-allow-paid-web revokes it.
            records, _ = self.result(self.invoke("run", "--session", sid_paid, "keep paid"))
            self.assertEqual((records[0]["data"]["web_enabled"], records[0]["data"]["web_paid"]), (True, True))
            records, _ = self.result(self.invoke("run", "--session", sid_paid, "--no-allow-paid-web", "revoke paid"))
            self.assertEqual((records[0]["data"]["web_enabled"], records[0]["data"]["web_paid"]), (True, False))
            self.assertEqual(self.history.load(sid_paid).web_paid_providers, ())

    def test_output_last_message_atomic_redacted_and_skipped_on_failure(self):
        out_path = self.root / "nested" / "reply.txt"
        self.responses.append(answer(f"reply {API_KEY} done"))
        _, data = self.result(self.run_cli("-o", str(out_path), "produce reply"))
        self.assertEqual(data["output_text"], "reply [REDACTED] done")
        self.assertEqual(out_path.read_text(encoding="utf-8"), "reply [REDACTED] done")
        self.assertNotIn(API_KEY, out_path.read_text(encoding="utf-8"))

        # Failed turn must NOT overwrite existing output file.
        self.responses.append(httpx.Response(500, json={"error": {"message": "boom"}}))
        self.result(self.run_cli("--output-last-message", str(out_path), "fail turn"), 1, "FAILED")
        self.assertEqual(out_path.read_text(encoding="utf-8"), "reply [REDACTED] done")

        # Write error reports exit 1 cleanly.
        with patch("daphnis.cli._write_text_atomic", side_effect=OSError("disk full")):
            _, err_data = self.result(self.run_cli("-o", str(out_path), "write error"), 1, "FAILED")
            self.assertIn("disk full", err_data["error"])

        # Nested path under an existing file fails fast with exit 2.
        self.result(self.run_cli("-o", str(out_path / "nested" / "out.txt"), "bad parent"), 2, "FAILED")

    def test_sessions_management_without_api_key(self):
        records, _ = self.result(self.run_cli("session to inspect"))
        sid = records[0]["session_id"]
        # Inject WEB_CONTEXT, attachment tool entries, and .env / MCP secrets into saved session.
        dotenv_secret = "dotenv-only-provider-credential-98765"
        mcp_secret = "custom-mcp-credential-xyz-12345"
        (self.home / ".env").write_text(
            f"MIMO_API_KEY={dotenv_secret}\nCUSTOM_MCP_VAR={mcp_secret}\n",
            encoding="utf-8",
        )
        MCPStore(self.home / "mcp.json").write({
            "demo": MCPServerConfig("demo", "on_demand", {
                "transport": "stdio", "command": "python3", "env": {"CHILD": "CUSTOM_MCP_VAR"},
            }),
        })
        saved = self.history.load(sid)
        saved.messages = Messages([
            *saved.messages.snapshot(),
            {
                "role": "assistant",
                "content": f"token {API_KEY} and {dotenv_secret} and {mcp_secret}",
                "web_context": {"internal": "hidden-web-context"},
                "tool_calls": [{
                    "id": "call-att",
                    "type": "function",
                    "function": {"name": "read_attachment", "arguments": '{"id":"secret-att"}'},
                }],
            },
            {
                "role": "tool",
                "tool_call_id": "call-att",
                "content": "private attachment body",
            },
        ])
        self.history.save(saved)

        no_key_env = {"DAPHNIS_HOME": str(self.home), "PATH": os.environ["PATH"]}
        with patch.dict(os.environ, no_key_env, clear=True):
            # Bare `sessions` and `sessions list` both work without API key.
            _, bare = self.result(self.invoke("sessions", "--output", "json"))
            _, explicit = self.result(self.invoke("sessions", "list", "--output", "json"))
            self.assertEqual([s["id"] for s in bare["sessions"]], [sid])
            self.assertEqual(bare["sessions"], explicit["sessions"])
            code, text_out, _ = self.invoke("sessions", "list", "--output", "text")
            self.assertEqual(code, 0)
            self.assertIn(sid, text_out)

            # `sessions show <id>` works in json and text, sanitizing private fields, .env, and MCP secrets.
            _, shown = self.result(self.invoke("sessions", "show", sid, "--output", "json"))
            detail = shown["session"]
            self.assertEqual(detail["id"], sid)
            self.assertEqual(detail["workspace"], str(self.workspace))
            self.assertEqual(detail["web_enabled"], True)
            raw_json = json.dumps(shown)
            self.assertNotIn("web_context", raw_json)
            self.assertNotIn("hidden-web-context", raw_json)
            self.assertNotIn("private attachment body", raw_json)
            self.assertNotIn("secret-att", raw_json)
            self.assertNotIn(dotenv_secret, raw_json)
            self.assertNotIn(mcp_secret, raw_json)
            code, show_text, _ = self.invoke("sessions", "show", sid, "--output", "text")
            self.assertEqual(code, 0)
            self.assertIn(f"id: {sid}", show_text)

            # `sessions delete <id>` respects POSIX SessionLease (exit 4 when busy).
            with SessionLease(self.history.directory / f"{sid}.json"):
                self.result(self.invoke("sessions", "delete", sid, "--output", "json"), 4, "FAILED")
            # Delete succeeds when unlocked.
            _, deleted = self.result(self.invoke("sessions", "delete", sid, "--output", "json"))
            self.assertEqual(deleted["deleted_session_id"], sid)
            self.assertFalse((self.history.directory / f"{sid}.json").exists())
            # Showing or deleting missing session returns exit 2.
            self.result(self.invoke("sessions", "show", sid), 2, "FAILED")
            self.result(self.invoke("sessions", "delete", sid), 2, "FAILED")

    def test_skills_management_without_api_key_and_preserves_disabled(self):
        def make_skill(parent: Path, name: str, desc: str = "Helpful skill", body: str = "SKILL BODY") -> Path:
            skill_dir = parent / name
            skill_dir.mkdir(parents=True)
            (skill_dir / "SKILL.md").write_text(
                f"---\nname: {name}\ndescription: {desc}\n---\n{body}\n",
                encoding="utf-8",
            )
            return skill_dir

        pkg_root = self.root / "skill-sources"
        s_disabled = make_skill(pkg_root, "web-off", "Disabled by web", "OFF BODY")
        s_global = make_skill(pkg_root, "code-review", "Review code", "REVIEW BODY")
        s_project = make_skill(self.workspace / "local-skills", "repo-lint", "Lint repo", "LINT BODY")

        # Simulate a Web user having imported a skill and left it explicitly disabled.
        store = SkillStore(self.home)
        store.import_skill(s_disabled, SkillScope.GLOBAL, self.workspace)

        no_key_env = {"DAPHNIS_HOME": str(self.home), "PATH": os.environ["PATH"]}
        with patch.dict(os.environ, no_key_env, clear=True):
            # Add global skill -> defaults to on_demand.
            _, added = self.result(self.invoke(
                "skills", "add", str(s_global), "--workspace", str(self.workspace), "--output", "json",
            ))
            self.assertEqual(added["skill"]["id"], "global:code-review")
            self.assertEqual(added["skill"]["state"], "on_demand")

            # Add project skill with explicit state always.
            _, added_proj = self.result(self.invoke(
                "skills", "add", str(s_project), "--scope", "project", "--state", "always",
                "--workspace", str(self.workspace), "--output", "json",
            ))
            self.assertEqual(added_proj["skill"]["id"], "project:repo-lint")
            self.assertEqual(added_proj["skill"]["state"], "always")

            # List skills: web-off stays disabled!
            _, listed = self.result(self.invoke("skills", "list", "--workspace", str(self.workspace), "--output", "json"))
            states = {item["id"]: item["state"] for item in listed["skills"]}
            self.assertEqual(states, {
                "global:web-off": "disabled",
                "global:code-review": "on_demand",
                "project:repo-lint": "always",
            })
            code, text_out, _ = self.invoke("skills", "list", "--workspace", str(self.workspace), "--output", "text")
            self.assertEqual(code, 0)
            self.assertIn("global:code-review\ton_demand", text_out)

            # Set state & verify.
            _, updated = self.result(self.invoke(
                "skills", "set", "project:repo-lint", "on_demand", "--workspace", str(self.workspace), "--output", "json",
            ))
            self.assertEqual(updated["skill"]["state"], "on_demand")

            # Duplicate add fails with exit 2.
            self.result(self.invoke("skills", "add", str(s_global), "--workspace", str(self.workspace)), 2, "FAILED")

            # Remove skill.
            _, removed = self.result(self.invoke(
                "skills", "remove", "project:repo-lint", "--workspace", str(self.workspace), "--output", "json",
            ))
            self.assertEqual(removed["removed_skill_id"], "project:repo-lint")

        # Verify `daphnis run` sees on_demand skill (description only, not body) and skips disabled skill.
        self.requests.clear()
        self.result(self.run_cli("check skills prompt"))
        req = self.requests[-1]
        tool_names = {tool["function"]["name"] for tool in req["tools"]}
        self.assertIn("read_skill", tool_names)
        sys_prompt = req["messages"][0]["content"]
        self.assertIn("global:code-review (on_demand)", sys_prompt)
        self.assertNotIn("REVIEW BODY", sys_prompt)
        self.assertNotIn("web-off", sys_prompt)
        self.assertEqual(
            {item.id: item.state for item in SkillStore(self.home).list(self.workspace)}["global:web-off"],
            SkillState.DISABLED,
        )

    def test_mcp_management_without_api_key_locks_and_preserves_disabled(self):
        demo = Path(__file__).with_name("mcp_demo_server.py").resolve()
        store = MCPStore(self.home / "mcp.json")
        store.write({
            "web-off": MCPServerConfig("web-off", "disabled", {
                "transport": "stdio", "command": sys.executable, "args": [str(demo), "."],
            }),
        })

        no_key_env = {"DAPHNIS_HOME": str(self.home), "PATH": os.environ["PATH"]}
        dotenv_secret = "dotenv-secret-never-in-args-54321"
        (self.home / ".env").write_text(f"SERVICE_API_KEY={dotenv_secret}\n", encoding="utf-8")
        with patch.dict(os.environ, no_key_env, clear=True):
            # Add stdio server with --command/--arg/--env -> defaults to global + on_demand.
            # Env var name mappings like SERVICE_API_KEY=LOCAL_SERVICE_KEY stay intact in JSON output.
            _, added_stdio = self.result(self.invoke(
                "mcp", "add", "demo", "--command", sys.executable, "--arg", str(demo), "--arg", ".",
                "--cwd", ".", "--env", "SERVICE_API_KEY=LOCAL_DEMO_TOKEN", "--description", "Local demo",
                "--workspace", str(self.workspace), "--output", "json",
            ))
            self.assertEqual(added_stdio["server"]["id"], "global:demo")
            self.assertEqual(added_stdio["server"]["state"], "on_demand")
            self.assertEqual(added_stdio["server"]["options"]["env"], {"SERVICE_API_KEY": "LOCAL_DEMO_TOKEN"})

            # Reject pasting a .env secret value directly into MCP args.
            self.result(self.invoke(
                "mcp", "add", "bad-dotenv", "--command", "python", "--arg", dotenv_secret,
            ), 2, "FAILED")

            # Add project stdio server using `-- cmd arg` syntax.
            _, added_proj = self.result(self.invoke(
                "mcp", "add", "projdemo", "--scope", "project", "--workspace", str(self.workspace),
                "--output", "json", "--", sys.executable, str(demo), "--flag",
            ))
            self.assertEqual(added_proj["server"]["id"], "project:projdemo")
            self.assertEqual(added_proj["server"]["state"], "on_demand")
            self.assertEqual(added_proj["server"]["options"]["args"], [str(demo), "--flag"])

            # Add streamable_http server.
            _, added_http = self.result(self.invoke(
                "mcp", "add", "remote", "--url", "https://example.com/mcp", "--auth-env", "REMOTE_TOKEN",
                "--state", "always", "--output", "json",
            ))
            self.assertEqual(added_http["server"]["id"], "global:remote")
            self.assertEqual(added_http["server"]["state"], "always")
            self.assertEqual(added_http["server"]["options"]["auth"], {"type": "bearer", "env": "REMOTE_TOKEN"})

            # Reject hardcoded credentials in args or URL query string.
            self.result(self.invoke(
                "mcp", "add", "bad1", "--url", "https://example.com/mcp?token=abc",
            ), 2, "FAILED")
            self.result(self.invoke(
                "mcp", "add", "bad2", "--command", "python", "--arg=--api-key=secret",
            ), 2, "FAILED")

            # List for current workspace vs another workspace.
            _, listed = self.result(self.invoke("mcp", "list", "--workspace", str(self.workspace), "--output", "json"))
            self.assertEqual(
                {item["id"]: item["state"] for item in listed["servers"]},
                {
                    "global:web-off": "disabled",
                    "global:demo": "on_demand",
                    "global:remote": "always",
                    "project:projdemo": "on_demand",
                },
            )
            other_ws = self.root / "other-ws"
            other_ws.mkdir()
            _, other_listed = self.result(self.invoke("mcp", "list", "--workspace", str(other_ws), "--output", "json"))
            self.assertNotIn("project:projdemo", {item["id"] for item in other_listed["servers"]})

            code, text_out, _ = self.invoke("mcp", "list", "--workspace", str(self.workspace), "--output", "text")
            self.assertEqual(code, 0)
            self.assertIn("global:demo\ton_demand\tstdio", text_out)

            # Set state.
            _, updated = self.result(self.invoke(
                "mcp", "set", "project:projdemo", "always", "--workspace", str(self.workspace), "--output", "json",
            ))
            self.assertEqual(updated["server"]["state"], "always")

            # Import from file defaults to on_demand and preserves existing disabled servers.
            import_file = self.root / "import-mcp.json"
            import_file.write_text(json.dumps({"servers": {
                "imported": {"transport": "streamable_http", "url": "https://imported.example/mcp"},
            }}), encoding="utf-8")
            _, imported = self.result(self.invoke("mcp", "import", str(import_file), "--output", "json"))
            self.assertEqual(len(imported["imported"]), 1)
            self.assertEqual(imported["imported"][0]["id"], "global:imported")
            self.assertEqual(imported["imported"][0]["state"], "on_demand")

            # Importing a duplicate server fails without overwriting web-off's disabled state.
            conflict_file = self.root / "conflict-mcp.json"
            conflict_file.write_text(json.dumps({"servers": {
                "web-off": {"transport": "streamable_http", "url": "https://other.example/mcp"},
            }}), encoding="utf-8")
            self.result(self.invoke("mcp", "import", str(conflict_file)), 2, "FAILED")
            self.assertEqual(store.read()["web-off"].state, "disabled")

            # SessionLease lock contention returns exit 4.
            with SessionLease(store.path):
                self.result(self.invoke("mcp", "set", "global:demo", "disabled"), 4, "FAILED")
                self.result(self.invoke("mcp", "remove", "global:demo"), 4, "FAILED")

            # Remove server.
            _, removed = self.result(self.invoke(
                "mcp", "remove", "project:projdemo", "--workspace", str(self.workspace), "--output", "json",
            ))
            self.assertEqual(removed["removed_server_id"], "project:projdemo")
            self.assertNotIn("project:projdemo", {c.id for c in store.read().values()})
            self.assertEqual(store.read()["web-off"].state, "disabled")

            # Corrupted mcp.json reports explicit error (exit 2).
            store.path.write_text("{invalid json", encoding="utf-8")
            self.result(self.invoke("mcp", "list"), 2, "FAILED")

    def test_open_operations_mcp_strict_backward_compatibility(self):
        from daphnis.runtime import open_operations

        demo = Path(__file__).with_name("mcp_demo_server.py").resolve()
        (self.workspace / "stderr-exit").touch()
        store = MCPStore(self.home / "mcp.json")
        store.write({
            "broken": MCPServerConfig("broken", "always", {
                "transport": "stdio", "command": sys.executable, "args": [str(demo), "."],
                "cwd": str(self.workspace),
            }),
        })

        async def check():
            # Default mcp_strict=None with interactive=False stays strict (backward compatible).
            with self.assertRaisesRegex(RuntimeError, "Could not start MCP server"):
                await open_operations(self.workspace, interactive=False)
            # Explicit mcp_strict=False degrades on startup connection failure.
            ops = await open_operations(self.workspace, interactive=False, mcp_strict=False)
            await ops.close()
            # Corrupted mcp.json still fails even when mcp_strict=False.
            store.path.write_text("malformed", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Could not read saved MCP configuration"):
                await open_operations(self.workspace, interactive=False, mcp_strict=False)

        asyncio.run(check())

    def test_memory_store_flag_and_tool_path_isolation(self):
        from daphnis.runtime import open_operations

        async def check_memory():
            enabled = await open_operations(self.home, mcp_enabled=False)
            try:
                sid = enabled.initial_session_id
                entry = await enabled.save_memory(title="note", content="private memory", scope="global", session_id=sid)
                self.assertEqual(enabled.list_memories(sid)[0].id, entry.id)
            finally:
                await enabled.close()
            disabled = await open_operations(self.home, interactive=False, memory_enabled=False, mcp_enabled=False)
            try:
                sid = disabled.initial_session_id
                self.assertEqual(disabled.list_memories(sid), ())
                with self.assertRaisesRegex(RuntimeError, "disabled"):
                    await disabled.save_memory(title="new", content="ignored", scope="global", session_id=sid)
                with self.assertRaisesRegex(RuntimeError, "disabled"):
                    await disabled.remove_memory(entry.id, "global", session_id=sid)
                self.assertEqual(disabled._app._tools._memory_directory, self.home / "memory")
            finally:
                await disabled.close()

        self.home.mkdir()
        asyncio.run(check_memory())
        self.assertTrue((self.home / "memory" / "global.json").is_file())

    def test_pause_continue_terminate_and_recovery_mismatch(self):
        original = Application.__init__

        def limited(app, **kwargs):
            original(app, max_primary_requests=1, **kwargs)

        for action in ("continue", "terminate"):
            with self.subTest(action=action):
                self.responses[:] = [tool_reply(tool_call("write_file", {
                    "path": f"paused-{action}.txt", "content": action,
                }))]
                with patch.object(Application, "__init__", limited):
                    records, data = self.result(self.run_cli("--approval-mode", "full", "pause"), 3, "PAUSED_LIMIT")
                sid = records[0]["session_id"]
                self.assertEqual(data["recovery"]["kind"], RecoveryKind.INTERRUPTED_TURN)
                self.assertTrue(data["external_side_effects_possible"])
                self.result(self.invoke("run", "--session", sid, "new prompt"), 2, "FAILED")
                self.result(self.invoke("run", "--session", sid, f"--{action}", "--recovery-key", "stale"), 2, "FAILED")
                before = len(self.requests)
                records, result = self.result(
                    self.invoke("run", "--session", sid, f"--{action}", "--recovery-key", data["recovery"]["key"]),
                    status="COMPLETED" if action == "continue" else "TERMINATED",
                )
                self.assertEqual(records[0]["data"]["action"], action)
                self.assertIsNone(result["recovery"])
                self.assertEqual(len(self.requests) - before, 1 if action == "continue" else 0)

    def test_failed_turn_retry_and_session_busy_or_conflict(self):
        self.responses[:] = [httpx.Response(400, json={"error": {"message": API_KEY}})]
        records, data = self.result(self.run_cli("try again"), 1, "FAILED")
        sid = records[0]["session_id"]
        self.assertEqual(data["recovery"]["kind"], RecoveryKind.FAILED_USER)
        self.assertNotIn(API_KEY, json.dumps(records))
        with SessionLease(self.history.directory / f"{sid}.json"):
            self.result(self.invoke("run", "--session", sid, "--retry"), 4, "FAILED")
        with patch.object(Operations, "retry_failed_user", side_effect=SessionConflictError("revision changed")):
            self.result(self.invoke("run", "--session", sid, "--retry"), 4, "FAILED")
        self.result(self.invoke("run", "--session", sid, "--retry"))
        self.assertIsNone(self.history.load(sid).recovery)
        self.assertEqual(self.history.load(sid).messages.get(0)["content"], "try again")

    def test_timeout_persists_usage_and_closes(self):
        closed = []
        self.responses[:] = [HeldStream(lambda: closed.append(True))]
        records, data = self.result(self.run_cli("--timeout", "0.15", "timeout"), 124, "CANCELLED")
        self.assertEqual(data["usage"]["total_tokens"], 5)
        self.assertEqual(data["primary_requests"], 1)
        self.assertEqual(closed, [True])
        self.assertTrue(self.closed[-1]._closed)
        self.assertEqual(self.history.load(records[0]["session_id"]).usage.total_tokens, 5)

    def test_stdout_errors_cancel_and_close(self):
        class FailingOutput(StringIO):
            def __init__(self, error):
                super().__init__()
                self.error = error

            def write(self, text):
                if json.loads(text)["type"] == "model.usage":
                    raise self.error
                return super().write(text)

        for error in (BrokenPipeError(errno.EPIPE, "closed pipe"), OSError(errno.EIO, "write failed")):
            with self.subTest(error=error):
                closed = []
                self.responses[:] = [HeldStream(lambda closed=closed: closed.append(True))]
                code, output, stderr = self.run_cli("--timeout", "3", "write failure", stdout=FailingOutput(error))
                self.assertEqual(code, 1)
                self.assertNotIn("Traceback", stderr)
                self.assertEqual(closed, [True])
                self.assertTrue(self.closed[-1]._closed)
                self.assertNotIn("cli.result", output)
                sid = json.loads(output.splitlines()[0])["session_id"]
                self.assertEqual(self.history.load(sid).usage.total_tokens, 5)

    def test_signals_cancel_real_process_and_release_resources(self):
        for sig, expected in ((signal.SIGINT, 130), (signal.SIGTERM, 143)):
            with self.subTest(signal=sig):
                self.home.mkdir(exist_ok=True)
                for name in ("app-closed", "stream-closed"):
                    (self.home / name).unlink(missing_ok=True)
                with subprocess.Popen(
                    [sys.executable, __file__, "--fixture", "run", "--workspace", str(self.workspace),
                     "--timeout", "2", "signal"],
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    env=self.env, bufsize=0,
                ) as child:
                    prefix = bytearray()
                    try:
                        while True:
                            self.assertTrue(select.select([child.stdout], [], [], 5)[0], "No protocol data")
                            line = child.stdout.readline()
                            if not line:
                                self.fail((prefix + child.stderr.read()).decode())
                            prefix.extend(line)
                            if json.loads(line)["type"] == "model.usage":
                                break
                        child.send_signal(sig)
                        output, stderr = child.communicate(timeout=5)
                    finally:
                        if child.poll() is None:
                            child.kill()
                records, data = self.result(
                    (child.returncode, (prefix + output).decode(), stderr.decode()), expected, "CANCELLED",
                )
                self.assertEqual(data["usage"]["total_tokens"], 5)
                self.assertEqual(data["recovery"]["kind"], RecoveryKind.FAILED_USER)
                self.assertEqual(self.history.load(records[0]["session_id"]).usage.total_tokens, 5)
                self.assertTrue((self.home / "app-closed").exists())
                self.assertTrue((self.home / "stream-closed").exists())

    def test_signal_during_timeout_cleanup_keeps_first_exit_reason(self):
        child = subprocess.run(
            [sys.executable, __file__, "--fixture", "run", "--workspace", str(self.workspace),
             "--timeout", "0.25", "race"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=5,
            env={**self.env, "DAPHNIS_TEST_SIGNAL_ON_CLOSE": "1"},
            check=False,
        )
        _, data = self.result((child.returncode, child.stdout, child.stderr), 124, "CANCELLED")
        self.assertEqual(data["usage"]["total_tokens"], 5)
        self.assertTrue((self.home / "app-closed").exists())
        self.assertTrue((self.home / "stream-closed").exists())


if __name__ == "__main__" and sys.argv[1:2] == ["--fixture"]:
    raise SystemExit(fixture_process(sys.argv[2:]))
