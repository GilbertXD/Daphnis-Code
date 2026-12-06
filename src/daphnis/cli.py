"""On-demand Daphnis process client and JSONL protocol."""

import argparse
import asyncio
import json
import logging
import math
import os
import re
import signal
import stat
import sys
from collections.abc import Callable, Coroutine
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from . import __version__
from .agent import TurnStatus, assistant_text
from .attachments import ATTACHMENT_TOOLS
from .errors import ValidationError
from .events import Event
from .history import History, SessionBusyError, SessionConflictError
from .models.web_compatibility import WEB_CONTEXT
from .operations import Operations
from .redaction import Redactor
from .runtime import open_operations
from .tools import ApprovalMode
from .turn_state import RecoveryAction, RecoveryKind

PROTOCOL_VERSION = "1"
DAPHNIS_VERSION = __version__

_FORMATS = ("jsonl", "json", "text")
_EVENT_NAMES = (
    "turn.started", "turn.finished", "model.started", "model.request", "model.delta", "model.usage",
    "model.finished", "model.response_error", "tool.started", "tool.approval_requested",
    "tool.question_requested", "tool.blocked", "tool.executing", "tool.finished",
    "context.budget", "context.overflow", "compaction.candidate", "compaction.started",
    "compaction.finished", "compaction.committed", "compaction.discarded", "mcp.error",
    "mcp.tools_changed", "web.activity", "attachments.committed", "prompt.committed",
)
_COUNTERS = ("model_requests", "primary_requests", "maintenance_requests", "tool_calls")
_SENSITIVE_ENV = re.compile(
    r"API_?KEY|ACCESS_?KEY|TOKEN|SECRET|PASSWORD|AUTHORIZATION|CREDENTIAL|PRIVATE_KEY|COOKIE",
    re.IGNORECASE,
)
_PUBLIC_FIELDS = {"protocol_version", "daphnis_version", "status", "provider", "model_id", "action", "approval_mode"}
_T = TypeVar("_T")


class PlainTextRequested(Exception):
    """Carry human-readable help or version text directly to stdout."""


class _VersionAction(argparse.Action):
    def __init__(self, option_strings, dest=argparse.SUPPRESS, default=argparse.SUPPRESS, help=None):
        super().__init__(option_strings=option_strings, dest=dest, default=default, nargs=0, help=help)

    def __call__(self, parser, namespace, values, option_string=None):
        raise PlainTextRequested(f"{parser.prog} {DAPHNIS_VERSION}\n")


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)

    def print_help(self, file=None):
        raise PlainTextRequested(self.format_help())


def _parser() -> Parser:
    parser = Parser(prog="daphnis", description="Run the local Daphnis agent on demand.", allow_abbrev=False)
    parser.add_argument("-V", "--version", action=_VersionAction, help="Show the Daphnis version and exit.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run or recover one turn.", allow_abbrev=False)
    run.add_argument("prompt", nargs="?", help="Prompt text or - to read standard input.")
    location = run.add_mutually_exclusive_group()
    location.add_argument("--workspace", type=Path)
    location.add_argument("--session")
    recovery = run.add_mutually_exclusive_group()
    for action in RecoveryAction:
        recovery.add_argument(f"--{action.value}", dest="action", action="store_const", const=action)
    run.add_argument("--recovery-key")
    run.add_argument("--provider")
    run.add_argument("--model")
    run.add_argument("--thinking")
    run.add_argument("--system")
    run.add_argument("--approval-mode", choices=[mode.value for mode in ApprovalMode], default="auto")
    run.add_argument("--timeout", type=float, metavar="SECONDS")
    run.add_argument("--mcp", action="store_true")
    run.add_argument("--memory", action="store_true")
    run.add_argument("--no-deltas", action="store_true")
    sessions = commands.add_parser("sessions", help="List saved sessions and scan issues.", allow_abbrev=False)
    for command in (run, sessions):
        command.add_argument("--output", choices=_FORMATS, default="jsonl")
    return parser


def _requested_output(argv: list[str]) -> str:
    """Find the output format even when the rest of the arguments are invalid."""
    output = "jsonl"
    for index, arg in enumerate(argv):
        if arg == "--":
            break
        if arg == "--output":
            value = argv[index + 1] if index + 1 < len(argv) else ""
        elif arg.startswith("--output="):
            value = arg.partition("=")[2]
        else:
            continue
        if value in _FORMATS:
            output = value
    return output


def _validate(args: argparse.Namespace) -> None:
    if args.action and args.session is None:
        raise ValueError("A recovery action requires --session.")
    if args.action and args.prompt not in (None, "-"):
        raise ValueError("A recovery action cannot accept a new prompt.")
    if args.recovery_key is not None and not args.action:
        raise ValueError("--recovery-key requires --continue, --retry, or --terminate.")
    if args.no_deltas and args.output != "jsonl":
        raise ValueError("--no-deltas requires --output jsonl.")
    if args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout <= 0):
        raise ValueError("--timeout must be a positive finite number.")


async def _read_stdin() -> str:
    source = sys.stdin
    try:
        fd = source.fileno()
    except (AttributeError, OSError, ValueError):
        return source.read()
    mode = os.fstat(fd).st_mode
    if stat.S_ISREG(mode) or (stat.S_ISCHR(mode) and not source.isatty()):
        return source.read()

    loop = asyncio.get_running_loop()
    completed = loop.create_future()
    chunks = bytearray()

    def read_ready() -> None:
        try:
            chunk = os.read(fd, 65536)
            if chunk:
                chunks.extend(chunk)
            else:
                loop.remove_reader(fd)
                completed.set_result(None)
        except OSError as exc:
            loop.remove_reader(fd)
            completed.set_exception(exc)

    loop.add_reader(fd, read_ready)
    try:
        await completed
    finally:
        loop.remove_reader(fd)
    return chunks.decode(source.encoding or "utf-8", errors=source.errors or "strict")


async def _prompt(args: argparse.Namespace) -> str | None:
    text = args.prompt
    if text == "-" or (text is None and not sys.stdin.isatty()):
        text = await _read_stdin()
    if args.action:
        if text:
            raise ValueError("A recovery action cannot accept a new prompt.")
        return None
    if not text or not text.strip():
        raise ValueError("run requires a non-empty prompt.")
    return text


class Cancellation:
    def __init__(self) -> None:
        self.requested = asyncio.get_running_loop().create_future()

    def request(self, code: int, message: str) -> None:
        if not self.requested.done():
            self.requested.set_result((code, message))

    async def run(
        self, operation: Coroutine[Any, Any, _T],
        cancel: Callable[[], Coroutine[Any, Any, None]] | None = None,
    ) -> _T:
        task = asyncio.create_task(operation)
        if not self.requested.done():
            await asyncio.wait((task, self.requested), return_when=asyncio.FIRST_COMPLETED)
        if not task.done():
            try:
                if cancel is not None:
                    await cancel()
            finally:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        return await task


def _public(value):
    if isinstance(value, dict):
        return {key: _public(item) for key, item in value.items() if key != WEB_CONTEXT}
    if isinstance(value, (tuple, list)):
        return [_public(item) for item in value]
    return value


class Protocol:
    def __init__(self, stdout, output: str):
        self.stdout = stdout
        self.output = output
        self.write_failed = False
        self.cancellation: Cancellation | None = None
        self.session_id: str | None = None
        self.turn_id: str | None = None
        self.turn_finished: dict = {}
        self.no_deltas = False
        self.started = False
        self.startup_events: list[Event] = []
        self.delta_tails: dict[tuple, str] = {}
        self.secret_env_names: set[str] = set()
        self.redactor = Redactor(())
        self.refresh_secrets()

    def refresh_secrets(self) -> None:
        self.redactor = Redactor(
            value for key, value in os.environ.items() if key in self.secret_env_names or _SENSITIVE_ENV.search(key)
        )
        # Tool arguments arrive as fragments of JSON, with string escapes still in place.
        self.argument_secrets = Redactor(
            value
            for secret in self.redactor.secrets
            for value in (secret, json.dumps(secret)[1:-1], json.dumps(secret, ensure_ascii=False)[1:-1])
        ).secrets

    def redact_mcp_credentials(self, ops: Operations) -> None:
        for config in ops.managed_mcp(ops.initial_session_id):
            if not config.enabled:
                continue
            self.secret_env_names.update(config.options.get("env", {}).values())
            if auth := config.options.get("auth"):
                self.secret_env_names.add(auth["env"])
        self.refresh_secrets()

    def write(self, value: str) -> None:
        if self.write_failed:
            return
        try:
            self.stdout.write(value)
            self.stdout.flush()
        except (OSError, UnicodeError):
            self.write_failed = True
            if self.cancellation is not None:
                self.cancellation.request(1, "Could not write to protocol stdout.")

    def emit(self, kind: str, data: dict, session_id: str | None = None, turn_id: str | None = None) -> None:
        if self.output == "text":
            if kind == "cli.result":
                if data["exit_code"] == 0:
                    self.write(self.redactor.text(data["output_text"]))
                else:
                    print(self.redactor.text(data["error"] or data["notice"] or data["status"]), file=sys.stderr)
            return
        if self.output == "json" and kind != "cli.result":
            return
        if kind.startswith("cli."):
            data = {
                key: value if key in _PUBLIC_FIELDS else self.redactor.json(value)
                for key, value in data.items()
            }
        else:
            data = self.redactor.json(data)
        envelope = {
            "type": kind,
            "ts": datetime.now(UTC).isoformat(),
            "session_id": session_id,
            "turn_id": turn_id,
            "data": data,
        }
        self.write(json.dumps(envelope, ensure_ascii=True, allow_nan=False) + "\n")

    def forward(self, event: Event) -> None:
        if event.name == "turn.started":
            self.turn_id = event.turn_id
        if event.name == "turn.finished":
            self.turn_finished = event.data
        if event.name == "model.delta" and self.no_deltas:
            return
        if self.output != "jsonl" or self.write_failed:
            return
        data = _public(event.data)
        if event.name == "model.delta":
            self.redact_delta(event, data)
        elif event.name in {"model.finished", "turn.finished"}:
            self.flush_deltas(event)
        if event.name == "model.finished" and data.get("attachment_sensitive"):
            data.pop("response", None)
        if event.name.startswith("tool.") and data.get("name") in ATTACHMENT_TOOLS:
            for key in ("arguments", "content", "error"):
                if data.get(key) is not None:
                    data[key] = "[Attachment details redacted]"
        self.emit(event.name, data, event.session_id or None, event.turn_id or None)

    def redact_delta(self, event: Event, data: dict) -> None:
        request = (event.turn_id, data.get("request_number"), data.get("purpose"))

        def redact(container: dict, field: str, path: tuple, secrets: tuple[str, ...]) -> None:
            fragment = container.get(field)
            if not isinstance(fragment, str):
                return
            key = (*request, *path, field)
            text = self.delta_tails.pop(key, "") + fragment
            for secret in secrets:
                text = text.replace(secret, "[REDACTED]")
            held = 0
            for secret in secrets:
                for length in range(min(len(secret) - 1, len(text)), held, -1):
                    if text.endswith(secret[:length]):
                        held = length
                        break
            if held:
                self.delta_tails[key] = text[-held:]
                text = text[:-held]
            container[field] = text

        for choice in data["chunk"]["choices"]:
            index = choice["index"]
            delta = choice.get("delta", {})
            for field in ("content", "reasoning_content", "refusal"):
                redact(delta, field, (index,), self.redactor.secrets)
            for offset, call in enumerate(delta.get("tool_calls") or ()):
                redact(call.get("function", {}), "arguments", (index, call.get("index", offset)), self.argument_secrets)

    def flush_deltas(self, event: Event) -> None:
        for key, tail in tuple(self.delta_tails.items()):
            turn_id, number, purpose, choice, *path, field = key
            if turn_id != event.turn_id:
                continue
            if event.name == "model.finished" and (number, purpose) != (
                event.data.get("request_number"), event.data.get("purpose"),
            ):
                continue
            del self.delta_tails[key]
            value = tail if event.name == "model.finished" else "[REDACTED]"
            delta = {field: value}
            if path:
                delta = {"tool_calls": [{"index": path[0], "function": delta}]}
            self.emit("model.delta", {
                "request_number": number, "purpose": purpose,
                "chunk": {"choices": [{"index": choice, "delta": delta}]},
            }, event.session_id, turn_id)

    def observe(self, event: Event) -> None:
        if self.started:
            self.forward(event)
        elif self.output == "jsonl":
            self.startup_events.append(event)

    def flush_startup(self) -> None:
        for event in self.startup_events:
            self.forward(event)
        self.startup_events.clear()


def _result(status: str = "FAILED", exit_code: int = 1, **data) -> dict:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "daphnis_version": DAPHNIS_VERSION,
        "status": status,
        "exit_code": exit_code,
        "output_text": "",
        "error": None,
        "notice": None,
        "usage": None,
        "recovery": None,
        **dict.fromkeys(_COUNTERS, 0),
        "external_side_effects_possible": False,
        **data,
    }


def _sessions() -> dict:
    scan = History().scan_sessions()
    lines = [
        f"{item.id}\t{item.title or ''}\t{item.provider}/{item.model_id}\t{item.workspace}"
        for item in scan.sessions
    ]
    lines.extend(f"Could not read {issue.filename}: {issue.error}" for issue in scan.issues)
    return _result(
        "COMPLETED", 0, output_text="\n".join(lines) + ("\n" if lines else ""),
        sessions=[asdict(item) for item in scan.sessions], issues=[asdict(issue) for issue in scan.issues],
    )


def _recovery_key(args: argparse.Namespace, ops: Operations, session_id: str) -> str | None:
    pending = ops.recovery(session_id)
    if args.action is None:
        if pending and pending.kind == RecoveryKind.INTERRUPTED_TURN:
            raise ValueError("The previous turn was interrupted. Use --continue or --terminate.")
        return None
    kind = RecoveryKind.FAILED_USER if args.action == RecoveryAction.RETRY else RecoveryKind.INTERRUPTED_TURN
    if pending is None or pending.kind != kind or (
        args.recovery_key is not None and pending.key != args.recovery_key
    ):
        raise ValueError("Session recovery does not match the requested action or key.")
    if args.action == RecoveryAction.RETRY and ops.message_snapshot(session_id)[-1]["role"] != "user":
        raise ValueError("The failed prompt group cannot be retried because it ends with an assistant message.")
    return pending.key


async def _run_turn(args: argparse.Namespace, prompt: str | None, ops: Operations, protocol: Protocol) -> dict:
    sid = ops.initial_session_id
    key = _recovery_key(args, ops, sid)
    ops.set_approval_mode(args.approval_mode, session_id=sid)
    if args.thinking is not None:
        await ops.set_thinking(args.thinking, session_id=sid)
    if args.system is not None:
        await ops.set_system_prompt(args.system, session_id=sid)
    session = ops.session(sid)
    protocol.emit("cli.started", {
        "protocol_version": PROTOCOL_VERSION, "daphnis_version": DAPHNIS_VERSION,
        "workspace": session.workspace, "data_dir": History().directory.parent,
        "provider": session.provider, "model_id": session.model_id,
        "resumed": args.session is not None, "action": args.action or "run",
        "approval_mode": args.approval_mode, "mcp_enabled": args.mcp, "memory_enabled": args.memory,
    }, sid)
    protocol.started = True
    protocol.flush_startup()
    if protocol.write_failed:
        return _result()
    if args.action == RecoveryAction.RETRY:
        result = await ops.retry_failed_user(key, session_id=sid)
    elif args.action == RecoveryAction.CONTINUE:
        result = await ops.continue_interrupted_turn(key, session_id=sid)
    elif args.action == RecoveryAction.TERMINATE:
        result = await ops.terminate_interrupted_turn(key, session_id=sid)
    else:
        result = await ops.send(prompt, session_id=sid)
    protocol.turn_id = result.turn_id or protocol.turn_id
    code = {TurnStatus.COMPLETED: 0, TurnStatus.TERMINATED: 0, TurnStatus.PAUSED_LIMIT: 3}.get(result.status, 1)
    return _result(
        result.status, code,
        output_text=assistant_text(result.message) if result.message else "",
        error=result.error, notice=result.notice,
        **{name: getattr(result, name) for name in _COUNTERS},
        external_side_effects_possible=result.external_side_effects_possible,
    )


async def _run_process(argv: list[str], protocol: Protocol) -> dict:
    loop = asyncio.get_running_loop()
    stop = protocol.cancellation = Cancellation()
    signals = ((signal.SIGINT, 130), (signal.SIGTERM, 143))
    for sig, code in signals:
        loop.add_signal_handler(sig, stop.request, code, f"Received {sig.name}.")
    timer = None
    ops = None
    result = _result()

    def subscribe(current: Operations) -> None:
        protocol.refresh_secrets()
        protocol.session_id = current.initial_session_id
        for name in _EVENT_NAMES:
            current.subscribe(name, protocol.observe)

    async def cancel_turn() -> None:
        if ops.running(ops.initial_session_id):
            await ops.cancel(ops.initial_session_id)

    try:
        args = _parser().parse_args(argv)
        if args.command == "sessions":
            result = _sessions()
            return result
        _validate(args)
        protocol.no_deltas = args.no_deltas
        if args.timeout is not None:
            timer = loop.call_later(args.timeout, stop.request, 124, "Turn timed out.")
        prompt = await stop.run(_prompt(args))
        ops = await stop.run(open_operations(
            args.workspace or Path.cwd(), session_id=args.session, interactive=False,
            provider=args.provider, model_id=args.model, auto_title=False,
            mcp_enabled=args.mcp, memory_enabled=args.memory, on_open=subscribe,
        ))
        protocol.session_id = ops.initial_session_id
        if args.mcp:
            protocol.redact_mcp_credentials(ops)
        result = await stop.run(_run_turn(args, prompt, ops, protocol), cancel_turn)
    except PlainTextRequested:
        raise
    except (SessionBusyError, SessionConflictError) as exc:
        result = _result(exit_code=4, error=str(exc))
    except (OSError, KeyError, TypeError, ValueError, ValidationError) as exc:
        result = _result(exit_code=1 if protocol.started else 2, error=str(exc))
    except asyncio.CancelledError:
        result = _result("CANCELLED", error="Turn cancelled.")
    except Exception as exc:  # noqa: BLE001 - Convert unexpected runtime failures to protocol results.
        result = _result(error=f"{type(exc).__name__}: {exc}")
    finally:
        if timer is not None:
            timer.cancel()
        try:
            try:
                protocol.flush_startup()
                if ops is not None:
                    usage = ops.turn_usage(ops.initial_session_id) if protocol.turn_id else None
                    pending = ops.recovery(ops.initial_session_id)
                    result["usage"] = asdict(usage) if usage else None
                    result["recovery"] = asdict(pending) if pending else None
            finally:
                if ops is not None:
                    await ops.close()
        except Exception as exc:  # noqa: BLE001 - Preserve the original error when cleanup also fails.
            if not result.get("error"):
                result.update(status="FAILED", exit_code=1, error=f"{type(exc).__name__}: {exc}")
        finally:
            for sig, _ in signals:
                loop.remove_signal_handler(sig)
    if stop.requested.done():
        code, message = stop.requested.result()
        result.update(
            {name: protocol.turn_finished[name] for name in (*_COUNTERS, "external_side_effects_possible")
             if name in protocol.turn_finished},
            status="FAILED" if code == 1 else "CANCELLED", exit_code=code, error=message,
        )
    return result


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    stdout = sys.stdout
    sys.stdout = sys.stderr
    try:
        logging.basicConfig(stream=sys.stderr, force=True)
        protocol = Protocol(stdout, _requested_output(argv))
        try:
            result = asyncio.run(_run_process(argv, protocol))
        except PlainTextRequested as exc:
            protocol.write(str(exc))
            if protocol.write_failed:
                if stdout is sys.__stdout__:
                    try:
                        with open(os.devnull, "wb") as sink:
                            os.dup2(sink.fileno(), stdout.fileno())
                    except OSError:
                        pass
                return 1
            return 0
        protocol.refresh_secrets()
        protocol.emit("cli.result", result, protocol.session_id, protocol.turn_id)
        if protocol.write_failed:
            # Prevent an interpreter-shutdown flush from retrying a broken pipe.
            if stdout is sys.__stdout__:
                try:
                    with open(os.devnull, "wb") as sink:
                        os.dup2(sink.fileno(), stdout.fileno())
                except OSError:
                    pass
            return 1
        return result["exit_code"]
    finally:
        sys.stdout = stdout


if __name__ == "__main__":
    raise SystemExit(main())
