"""End-to-end verification of the built Daphnis CLI wheel in a clean isolated environment."""

from __future__ import annotations

import argparse
import http.server
import json
import os
import select
import signal
import subprocess
import tempfile
import threading
import tomllib
from pathlib import Path
from typing import Any

_TEST_API_KEY = "sk-e2e-secret-token-should-never-leak-123456"


class _MockModelState:
    def __init__(self) -> None:
        self.fail_once = True
        self.slow_started = threading.Event()
        self.release_slow = threading.Event()


def _sse_event(delta: dict[str, Any], finish_reason: str | None = None, usage: dict[str, int] | None = None) -> bytes:
    payload: dict[str, Any] = {
        "id": "e2e-chatcmpl",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if usage is not None:
        payload["usage"] = usage
    return f"data: {json.dumps(payload)}\n\n".encode()


def _make_handler(state: _MockModelState):
    usage = {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_sse(self, chunks: list[bytes]) -> None:
            body = b"".join(chunks) + b"data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = body.get("messages", [])
            last = messages[-1]
            user_texts = [m.get("content", "") for m in messages if m.get("role") == "user"]
            latest_user = user_texts[-1] if user_texts else ""

            if latest_user == "fail-then-retry" and state.fail_once:
                state.fail_once = False
                err = json.dumps({"error": {"message": f"upstream rejected {_TEST_API_KEY}"}}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return

            if latest_user == "slow-turn":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                first = _sse_event({"role": "assistant", "content": "holding "}, usage=usage)
                try:
                    self.wfile.write(first)
                    self.wfile.flush()
                    state.slow_started.set()
                    state.release_slow.wait(timeout=10)
                    self.wfile.write(_sse_event({"content": "done"}, "stop", usage))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
                return

            if latest_user == "inspect-and-write":
                if last.get("role") == "tool":
                    self._send_sse([
                        _sse_event({"role": "assistant", "content": f"Tool workflow completed ({_TEST_API_KEY})."}),
                        _sse_event({}, "stop", usage),
                    ])
                    return
                calls = [
                    {
                        "index": 0,
                        "id": "call-read",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": json.dumps({"path": "seed.txt"})},
                    },
                    {
                        "index": 1,
                        "id": "call-write",
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps({"path": "created.txt", "content": "written by daphnis\n"}),
                        },
                    },
                ]
                self._send_sse([_sse_event({"role": "assistant", "tool_calls": calls}, "tool_calls", usage)])
                return

            if latest_user == "follow-up-from-stdin":
                self._send_sse([
                    _sse_event({"role": "assistant", "content": f"Resumed turn with {len(messages)} messages."}),
                    _sse_event({}, "stop", usage),
                ])
                return

            self._send_sse([
                _sse_event({"role": "assistant", "content": "ok"}),
                _sse_event({}, "stop", usage),
            ])

    return Handler


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _run(cmd: list[str], *, cwd: Path, env: dict[str, str], stdin: str | None = None, timeout: float = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        input=stdin,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def _parse_jsonl(stdout: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records = [json.loads(line) for line in stdout.splitlines() if line.strip()]
    _assert(records, "Expected JSONL output, got empty stdout")
    _assert(records[-1]["type"] == "cli.result", f"Last record is not cli.result: {records[-1]}")
    return records, records[-1]["data"]


def verify_install(wheel: Path, expected_version: str, python_version: str = "3.13") -> None:
    _assert(wheel.is_file(), f"Wheel not found: {wheel}")

    state = _MockModelState()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        with tempfile.TemporaryDirectory(prefix="daphnis-e2e-") as temp:
            root = Path(temp).resolve()
            tool_dir = root / "uv-tools"
            tool_bin = root / "uv-bin"
            home_dir = root / "daphnis-home"
            other_home = root / "other-home"
            workspace = root / "workspace"
            workspace.mkdir()
            (workspace / "seed.txt").write_text("seed content\n", encoding="utf-8")

            real_home = Path.home()
            base_env = {
                "PATH": f"{tool_bin}{os.pathsep}{os.environ.get('PATH', '')}",
                "HOME": str(root / "fake-user-home"),
                "UV_TOOL_DIR": str(tool_dir),
                "UV_TOOL_BIN_DIR": str(tool_bin),
                "UV_PYTHON_INSTALL_DIR": os.environ.get("UV_PYTHON_INSTALL_DIR", str(real_home / ".local/share/uv/python")),
                "DAPHNIS_HOME": str(home_dir),
            }
            if cache_dir := os.environ.get("UV_CACHE_DIR"):
                base_env["UV_CACHE_DIR"] = cache_dir
            else:
                default_cache = real_home / ".cache" / "uv"
                if default_cache.is_dir():
                    base_env["UV_CACHE_DIR"] = str(default_cache)
            (root / "fake-user-home").mkdir()

            install = _run(
                ["uv", "tool", "install", "--force", "--python", python_version, str(wheel)],
                cwd=workspace,
                env=base_env,
                timeout=180,
            )
            _assert(install.returncode == 0, f"uv tool install failed:\n{install.stdout}\n{install.stderr}")

            daphnis_bin = tool_bin / "daphnis"
            _assert(daphnis_bin.is_file(), f"Expected installed CLI binary: {daphnis_bin}")
            _assert(not (tool_bin / "daphnis-web").exists(), "daphnis-web must not be installed by CLI wheel")

            # Verify no web server module, web extra, or web-only dependency exists in the installed tool env.
            venv_python = tool_dir / "daphnis" / "bin" / "python"
            _assert(venv_python.is_file(), f"Expected tool venv python: {venv_python}")
            no_web = _run(
                [
                    str(venv_python),
                    "-c",
                    (
                        "import importlib.metadata, importlib.util, daphnis; "
                        "assert importlib.util.find_spec('daphnis.web') is None; "
                        "assert importlib.util.find_spec('websockets') is None; "
                        "reqs = importlib.metadata.requires('daphnis') or []; "
                        "assert all('extra ==' not in r for r in reqs), reqs; "
                        "print(daphnis.__version__)"
                    ),
                ],
                cwd=workspace,
                env=base_env,
            )
            _assert(no_web.returncode == 0, f"Installed tool env check failed:\n{no_web.stdout}\n{no_web.stderr}")
            _assert(no_web.stdout.strip() == expected_version, f"Unexpected __version__: {no_web.stdout!r}")

            # 1. --help and --version return plain text.
            help_res = _run([str(daphnis_bin), "--help"], cwd=workspace, env=base_env)
            _assert(help_res.returncode == 0, f"--help failed: {help_res.stderr}")
            _assert(help_res.stdout.startswith("usage: daphnis"), f"Unexpected --help output: {help_res.stdout!r}")
            _assert(help_res.stderr == "", f"Unexpected --help stderr: {help_res.stderr!r}")

            ver_res = _run([str(daphnis_bin), "--version"], cwd=workspace, env=base_env)
            _assert(ver_res.returncode == 0, f"--version failed: {ver_res.stderr}")
            _assert(
                ver_res.stdout == f"daphnis {expected_version}\n",
                f"Unexpected --version output: {ver_res.stdout!r}",
            )

            # 2. Offline management commands work BEFORE ~/.daphnis or API key exists.
            empty_sessions = _run([str(daphnis_bin), "sessions", "--output", "json"], cwd=workspace, env=base_env)
            _assert(empty_sessions.returncode == 0, f"sessions failed: {empty_sessions.stderr}")
            _, empty_data = _parse_jsonl(empty_sessions.stdout)
            _assert(empty_data["sessions"] == [], f"Expected empty sessions, got: {empty_data['sessions']}")

            empty_sessions_list = _run([str(daphnis_bin), "sessions", "list", "--output", "json"], cwd=workspace, env=base_env)
            _assert(empty_sessions_list.returncode == 0, f"sessions list failed: {empty_sessions_list.stderr}")

            # Skills CLI management (default scope=global, state=on_demand; preserves disabled).
            skill_src = root / "e2e-skill"
            skill_src.mkdir()
            (skill_src / "SKILL.md").write_text(
                "---\nname: e2e-skill\ndescription: E2E skill check\n---\nSkill body\n",
                encoding="utf-8",
            )
            skill_add = _run(
                [str(daphnis_bin), "skills", "add", str(skill_src), "--workspace", str(workspace), "--output", "json"],
                cwd=root,
                env=base_env,
            )
            _assert(skill_add.returncode == 0, f"skills add failed: {skill_add.stdout}\n{skill_add.stderr}")
            _, skill_add_data = _parse_jsonl(skill_add.stdout)
            _assert(skill_add_data["skill"]["id"] == "global:e2e-skill", f"Unexpected skill: {skill_add_data}")
            _assert(skill_add_data["skill"]["state"] == "on_demand", f"Expected default on_demand: {skill_add_data}")

            skill_set = _run(
                [str(daphnis_bin), "skills", "set", "global:e2e-skill", "disabled", "--workspace", str(workspace), "--output", "json"],
                cwd=root,
                env=base_env,
            )
            _assert(skill_set.returncode == 0, f"skills set failed: {skill_set.stderr}")
            skill_list = _run(
                [str(daphnis_bin), "skills", "list", "--workspace", str(workspace), "--output", "text"],
                cwd=root,
                env=base_env,
            )
            _assert(skill_list.returncode == 0 and "global:e2e-skill\tdisabled" in skill_list.stdout, f"Unexpected skills list: {skill_list.stdout!r}")
            skill_rm = _run(
                [str(daphnis_bin), "skills", "remove", "global:e2e-skill", "--workspace", str(workspace), "--output", "json"],
                cwd=root,
                env=base_env,
            )
            _assert(skill_rm.returncode == 0, f"skills remove failed: {skill_rm.stderr}")

            # MCP CLI management (default scope=global, state=on_demand; import preserves disabled).
            mcp_add = _run(
                [str(daphnis_bin), "mcp", "add", "e2e-http", "--url", "https://example.com/mcp", "--output", "json"],
                cwd=workspace,
                env=base_env,
            )
            _assert(mcp_add.returncode == 0, f"mcp add failed: {mcp_add.stdout}\n{mcp_add.stderr}")
            _, mcp_add_data = _parse_jsonl(mcp_add.stdout)
            _assert(mcp_add_data["server"]["id"] == "global:e2e-http", f"Unexpected mcp add: {mcp_add_data}")
            _assert(mcp_add_data["server"]["state"] == "on_demand", f"Expected default on_demand: {mcp_add_data}")

            mcp_disable = _run(
                [str(daphnis_bin), "mcp", "set", "global:e2e-http", "disabled", "--output", "json"],
                cwd=workspace,
                env=base_env,
            )
            _assert(mcp_disable.returncode == 0, f"mcp set failed: {mcp_disable.stderr}")

            mcp_import_file = root / "mcp-import.json"
            mcp_import_file.write_text(
                json.dumps({"servers": {"e2e-broken": {"transport": "stdio", "command": "/nonexistent/mcp-bin"}}}),
                encoding="utf-8",
            )
            mcp_imp = _run(
                [str(daphnis_bin), "mcp", "import", str(mcp_import_file), "--state", "always", "--output", "json"],
                cwd=workspace,
                env=base_env,
            )
            _assert(mcp_imp.returncode == 0, f"mcp import failed: {mcp_imp.stdout}\n{mcp_imp.stderr}")
            mcp_list = _run([str(daphnis_bin), "mcp", "list", "--output", "json"], cwd=workspace, env=base_env)
            _assert(mcp_list.returncode == 0, f"mcp list failed: {mcp_list.stderr}")
            _, mcp_list_data = _parse_jsonl(mcp_list.stdout)
            mcp_states = {s["id"]: s["state"] for s in mcp_list_data["servers"]}
            _assert(
                mcp_states == {"global:e2e-http": "disabled", "global:e2e-broken": "always"},
                f"Unexpected mcp states: {mcp_states}",
            )

            # 3. Missing config gives clear error pointing to data dir .env with exit code 2.
            missing_cfg = _run([str(daphnis_bin), "run", "hello"], cwd=workspace, env=base_env)
            _assert(missing_cfg.returncode == 2, f"Expected exit code 2, got {missing_cfg.returncode}")
            _, missing_data = _parse_jsonl(missing_cfg.stdout)
            _assert(str(home_dir / ".env") in (missing_data["error"] or ""), f"Missing env path hint: {missing_data}")

            # 4. Configure DAPHNIS_HOME/.env and run with v0.2.0 defaults (approval=full, mcp=on+degrade, web=on unpaid, -o).
            home_dir.mkdir(parents=True, exist_ok=True)
            env_file = home_dir / ".env"
            env_file.write_text(
                "\n".join([
                    "LLM_PROVIDER=mimo",
                    "LLM_MODEL=mimo-v2.6-flash",
                    f"MIMO_BASE_URL=http://127.0.0.1:{port}/v1",
                    f"MIMO_API_KEY={_TEST_API_KEY}",
                    "",
                ]),
                encoding="utf-8",
            )

            last_msg_path = root / "out" / "last-message.txt"
            run_res = _run(
                [str(daphnis_bin), "run", "--workspace", ".", "-o", str(last_msg_path), "inspect-and-write"],
                cwd=workspace,
                env=base_env,
            )
            _assert(run_res.returncode == 0, f"run failed ({run_res.returncode}):\n{run_res.stdout}\n{run_res.stderr}")
            records, run_data = _parse_jsonl(run_res.stdout)
            event_types = [record["type"] for record in records]
            _assert("cli.started" in event_types, f"Missing cli.started: {event_types}")
            _assert("mcp.error" in event_types, f"Expected mcp.error for degraded broken always server: {event_types}")
            _assert("model.delta" in event_types, f"Missing model.delta: {event_types}")
            _assert("tool.finished" in event_types, f"Missing tool.finished: {event_types}")
            started_data = records[0]["data"]
            _assert(started_data["approval_mode"] == "full", f"Expected default approval_mode=full: {started_data}")
            _assert(started_data["mcp_enabled"] is True, f"Expected default mcp_enabled=True: {started_data}")
            _assert(started_data["memory_enabled"] is False, f"Expected default memory_enabled=False: {started_data}")
            _assert(started_data["web_enabled"] is True, f"Expected default web_enabled=True: {started_data}")
            _assert(started_data["web_mode"] == "disabled", f"Expected web_mode=disabled: {started_data}")
            _assert(started_data["web_paid"] is False, f"Expected default web_paid=False: {started_data}")
            _assert(run_data["output_text"] == "Tool workflow completed ([REDACTED]).", f"Unexpected output_text: {run_data}")
            _assert(last_msg_path.read_text(encoding="utf-8") == "Tool workflow completed ([REDACTED]).", "Bad -o content")
            _assert(_TEST_API_KEY not in last_msg_path.read_text(encoding="utf-8"), "API key leaked into -o file")
            _assert(run_data["tool_calls"] == 2, f"Expected 2 tool calls, got {run_data['tool_calls']}")
            _assert((workspace / "created.txt").read_text(encoding="utf-8") == "written by daphnis\n", "File write failed")
            session_id = records[0]["session_id"]
            _assert(bool(session_id), "Expected non-empty session_id")

            # Clean up broken MCP server and verify disabled server was preserved.
            mcp_rm_broken = _run([str(daphnis_bin), "mcp", "remove", "global:e2e-broken", "--output", "json"], cwd=workspace, env=base_env)
            _assert(mcp_rm_broken.returncode == 0, f"mcp remove failed: {mcp_rm_broken.stderr}")
            mcp_rm_http = _run([str(daphnis_bin), "mcp", "remove", "global:e2e-http", "--output", "json"], cwd=workspace, env=base_env)
            _assert(mcp_rm_http.returncode == 0, f"mcp remove failed: {mcp_rm_http.stderr}")

            # 4b. --no-web persists on session and is preserved on resume without web flags.
            no_web_res = _run(
                [str(daphnis_bin), "run", "--workspace", ".", "--no-web", "hello"],
                cwd=workspace,
                env=base_env,
            )
            _assert(no_web_res.returncode == 0, f"--no-web run failed: {no_web_res.stderr}")
            no_web_records, _ = _parse_jsonl(no_web_res.stdout)
            no_web_sid = no_web_records[0]["session_id"]
            _assert(no_web_records[0]["data"]["web_enabled"] is False, f"Expected web_enabled=False: {no_web_records[0]}")

            resume_no_web = _run(
                [str(daphnis_bin), "run", "--session", no_web_sid, "hello again"],
                cwd=root,
                env=base_env,
            )
            _assert(resume_no_web.returncode == 0, f"resume --no-web failed: {resume_no_web.stderr}")
            resume_no_web_records, _ = _parse_jsonl(resume_no_web.stdout)
            _assert(resume_no_web_records[0]["data"]["web_enabled"] is False, "Resumed session did not preserve web_enabled=False")

            # 4c. sessions show and sessions delete work cleanly.
            shown = _run([str(daphnis_bin), "sessions", "show", no_web_sid, "--output", "json"], cwd=root, env=base_env)
            _assert(shown.returncode == 0, f"sessions show failed: {shown.stderr}")
            _, shown_data = _parse_jsonl(shown.stdout)
            _assert(shown_data["session"]["id"] == no_web_sid, f"Unexpected sessions show: {shown_data}")
            _assert(shown_data["session"]["web_enabled"] is False, f"Unexpected web_enabled in show: {shown_data}")

            deleted = _run([str(daphnis_bin), "sessions", "delete", no_web_sid, "--output", "json"], cwd=root, env=base_env)
            _assert(deleted.returncode == 0, f"sessions delete failed: {deleted.stderr}")
            _assert(not (home_dir / "sessions" / f"{no_web_sid}.json").exists(), "Deleted session still exists")

            # 4d. Corrupted mcp.json fails explicitly when MCP is enabled, succeeds with --no-mcp.
            mcp_json = home_dir / "mcp.json"
            saved_mcp_bytes = mcp_json.read_bytes()
            mcp_json.write_text("{corrupt", encoding="utf-8")
            corrupt_run = _run([str(daphnis_bin), "run", "--workspace", ".", "hello"], cwd=workspace, env=base_env)
            _assert(corrupt_run.returncode == 1, f"Expected exit 1 on corrupt mcp.json, got {corrupt_run.returncode}")
            no_mcp_run = _run([str(daphnis_bin), "run", "--workspace", ".", "--no-mcp", "hello"], cwd=workspace, env=base_env)
            _assert(no_mcp_run.returncode == 0, f"Expected --no-mcp to bypass corrupt mcp.json: {no_mcp_run.stderr}")
            no_mcp_sid = _parse_jsonl(no_mcp_run.stdout)[0][0]["session_id"]
            _run([str(daphnis_bin), "sessions", "delete", no_mcp_sid], cwd=root, env=base_env)
            mcp_json.write_bytes(saved_mcp_bytes)

            # 5. Resume session from stdin with --output text.
            resume_res = _run(
                [str(daphnis_bin), "run", "--session", session_id, "--output", "text"],
                cwd=root,
                env=base_env,
                stdin="follow-up-from-stdin",
            )
            _assert(resume_res.returncode == 0, f"resume failed: {resume_res.stderr}")
            _assert("Resumed turn" in resume_res.stdout, f"Unexpected resumed text: {resume_res.stdout!r}")

            # 6. Sessions listing & DAPHNIS_HOME isolation.
            listed = _run([str(daphnis_bin), "sessions", "--output", "json"], cwd=root, env=base_env)
            _assert(listed.returncode == 0, f"sessions list failed: {listed.stderr}")
            _, listed_data = _parse_jsonl(listed.stdout)
            _assert([item["id"] for item in listed_data["sessions"]] == [session_id], f"Unexpected sessions: {listed_data}")

            isolated_env = {**base_env, "DAPHNIS_HOME": str(other_home)}
            isolated = _run([str(daphnis_bin), "sessions", "--output", "json"], cwd=root, env=isolated_env)
            _assert(isolated.returncode == 0, f"isolated sessions failed: {isolated.stderr}")
            _, isolated_data = _parse_jsonl(isolated.stdout)
            _assert(isolated_data["sessions"] == [], f"DAPHNIS_HOME isolation failed: {isolated_data}")

            # 7. Failure redaction + retry recovery.
            failed = _run([str(daphnis_bin), "run", "--workspace", str(workspace), "fail-then-retry"], cwd=root, env=base_env)
            _assert(failed.returncode == 1, f"Expected exit code 1 on model error, got {failed.returncode}")
            _assert(_TEST_API_KEY not in failed.stdout and _TEST_API_KEY not in failed.stderr, "API key leaked in failure output")
            fail_records, fail_data = _parse_jsonl(failed.stdout)
            failed_sid = fail_records[0]["session_id"]
            _assert(fail_data["recovery"] is not None, f"Expected recovery metadata: {fail_data}")

            retried = _run([str(daphnis_bin), "run", "--session", failed_sid, "--retry"], cwd=root, env=base_env)
            _assert(retried.returncode == 0, f"retry failed ({retried.returncode}):\n{retried.stdout}\n{retried.stderr}")

            # 8. Timeout returns 124.
            state.slow_started.clear()
            state.release_slow.clear()
            timed_out = _run(
                [str(daphnis_bin), "run", "--workspace", str(workspace), "--timeout", "0.4", "slow-turn"],
                cwd=root,
                env=base_env,
                timeout=15,
            )
            _assert(timed_out.returncode == 124, f"Expected exit code 124, got {timed_out.returncode}:\n{timed_out.stdout}")
            _, timeout_data = _parse_jsonl(timed_out.stdout)
            _assert(timeout_data["status"] == "CANCELLED", f"Unexpected timeout status: {timeout_data}")

            # 9. Multi-process session lock (exit 4) and SIGTERM handling (exit 143).
            state.slow_started.clear()
            state.release_slow.clear()
            with subprocess.Popen(
                [str(daphnis_bin), "run", "--session", session_id, "--timeout", "10", "slow-turn"],
                cwd=root,
                env=base_env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            ) as holder:
                prefix = bytearray()
                try:
                    _assert(state.slow_started.wait(timeout=5), "Holder process did not reach streaming phase")
                    while True:
                        ready = select.select([holder.stdout], [], [], 5)[0]
                        _assert(bool(ready), "Timed out reading holder stdout")
                        line = holder.stdout.readline()
                        _assert(bool(line), "Holder stdout closed early")
                        prefix.extend(line)
                        if json.loads(line)["type"] == "model.delta":
                            break

                    contender = _run(
                        [str(daphnis_bin), "run", "--session", session_id, "contend"],
                        cwd=root,
                        env=base_env,
                        timeout=10,
                    )
                    _assert(contender.returncode == 4, f"Expected exit code 4 for busy session, got {contender.returncode}")

                    holder.send_signal(signal.SIGTERM)
                    rest_out, holder_err = holder.communicate(timeout=10)
                finally:
                    state.release_slow.set()
                    if holder.poll() is None:
                        holder.kill()

            _assert(holder.returncode == 143, f"Expected SIGTERM exit code 143, got {holder.returncode}:\n{holder_err.decode()}")
            _, sig_data = _parse_jsonl((prefix + rest_out).decode("utf-8"))
            _assert(sig_data["status"] == "CANCELLED", f"Unexpected SIGTERM status: {sig_data}")

            # 10. Upgrade (reinstall) and uninstall preserve user data.
            saved_env_text = env_file.read_text(encoding="utf-8")
            saved_session_file = home_dir / "sessions" / f"{session_id}.json"
            saved_session_bytes = saved_session_file.read_bytes()

            reinstall = _run(
                ["uv", "tool", "install", "--force", "--reinstall", "--python", python_version, str(wheel)],
                cwd=workspace,
                env=base_env,
                timeout=180,
            )
            _assert(reinstall.returncode == 0, f"upgrade/reinstall failed:\n{reinstall.stdout}\n{reinstall.stderr}")
            after_upgrade = _run([str(daphnis_bin), "sessions", "--output", "json"], cwd=root, env=base_env)
            _assert(after_upgrade.returncode == 0, f"sessions after upgrade failed: {after_upgrade.stderr}")
            _, upgraded_data = _parse_jsonl(after_upgrade.stdout)
            _assert(session_id in {item["id"] for item in upgraded_data["sessions"]}, "Session lost after upgrade")

            uninstall = _run(["uv", "tool", "uninstall", "daphnis"], cwd=workspace, env=base_env, timeout=60)
            _assert(uninstall.returncode == 0, f"uv tool uninstall failed:\n{uninstall.stdout}\n{uninstall.stderr}")
            _assert(not daphnis_bin.exists(), "daphnis binary still exists after uninstall")
            _assert(env_file.read_text(encoding="utf-8") == saved_env_text, ".env altered or removed by uninstall")
            _assert(saved_session_file.read_bytes() == saved_session_bytes, "Session data altered or removed by uninstall")
    finally:
        server.shutdown()
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[1]
    version = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    parser = argparse.ArgumentParser(description="Verify Daphnis CLI wheel installation end to end.")
    parser.add_argument("--wheel", type=Path, default=repo_root / "dist" / f"daphnis-{version}-py3-none-any.whl")
    parser.add_argument("--expected-version", default=version)
    parser.add_argument("--python", default="3.13")
    args = parser.parse_args(argv)

    verify_install(args.wheel.resolve(), args.expected_version, args.python)
    print("Isolated CLI wheel E2E verification passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
