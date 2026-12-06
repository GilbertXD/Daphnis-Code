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
from tempfile import NamedTemporaryFile
from typing import Any, TypeVar

from dotenv import dotenv_values

from . import __version__
from .agent import TurnStatus, assistant_text
from .attachments import ATTACHMENT_TOOLS
from .config import daphnis_home, load_mcp_config
from .errors import ValidationError
from .events import Event
from .history import (
    History,
    SessionBusyError,
    SessionConflictError,
    SessionLease,
    finish_io,
)
from .mcp_store import MCPServerConfig, MCPStore
from .models.web_compatibility import WEB_CONTEXT
from .operations import Operations
from .redaction import Redactor
from .runtime import open_operations
from .skills import SkillInfo, SkillScope, SkillState, SkillStore
from .tools import ApprovalMode
from .turn_state import RecoveryAction, RecoveryKind

PROTOCOL_VERSION = "1"
DAPHNIS_VERSION = __version__

_FORMATS = ("jsonl", "json", "text")
_SCOPES = ("global", "project")
_STATES = ("on_demand", "always", "disabled")
_TRANSPORTS = ("stdio", "streamable_http")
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
_PUBLIC_FIELDS = {
    "protocol_version", "daphnis_version", "status", "provider", "model_id", "action", "approval_mode", "web_mode",
}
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


def _add_output_option(parser: argparse.ArgumentParser, *, default: Any = argparse.SUPPRESS) -> None:
    parser.add_argument("--output", choices=_FORMATS, default=default, help="Output format (default: jsonl).")


def _add_workspace_option(parser: argparse.ArgumentParser, *, default: Any = argparse.SUPPRESS) -> None:
    parser.add_argument("--workspace", type=Path, default=default, help="Target workspace directory (default: cwd).")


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
    run.add_argument(
        "--approval-mode",
        choices=[mode.value for mode in ApprovalMode],
        default=ApprovalMode.FULL.value,
        help="Tool approval mode (default: full; not a security sandbox).",
    )
    run.add_argument("--timeout", type=float, metavar="SECONDS")
    web = run.add_mutually_exclusive_group()
    web.add_argument("--web", dest="web", action="store_const", const=True, help="Enable web access.")
    web.add_argument("--no-web", dest="web", action="store_const", const=False, help="Disable web access.")
    paid_web = run.add_mutually_exclusive_group()
    paid_web.add_argument(
        "--allow-paid-web", dest="allow_paid_web", action="store_const", const=True,
        help="Explicitly authorize paid native web search for the current provider.",
    )
    paid_web.add_argument(
        "--no-allow-paid-web", dest="allow_paid_web", action="store_const", const=False,
        help="Revoke paid native web search authorization for the current provider.",
    )
    mcp_toggle = run.add_mutually_exclusive_group()
    mcp_toggle.add_argument("--mcp", dest="mcp", action="store_const", const=True, help="Enable MCP discovery (default).")
    mcp_toggle.add_argument("--no-mcp", dest="mcp", action="store_const", const=False, help="Disable MCP completely.")
    run.set_defaults(web=None, allow_paid_web=None, mcp=True)
    run.add_argument("--memory", action="store_true", help="Enable long-term memory (default: off).")
    run.add_argument(
        "-o", "--output-last-message", type=Path, metavar="PATH",
        help="Atomically write the redacted final assistant reply to PATH on success.",
    )
    run.add_argument("--no-deltas", action="store_true")
    _add_output_option(run, default="jsonl")

    sessions = commands.add_parser("sessions", help="Manage saved sessions.", allow_abbrev=False)
    _add_output_option(sessions)
    sessions_sub = sessions.add_subparsers(dest="sessions_command", required=False)
    sessions_list = sessions_sub.add_parser("list", help="List saved sessions and scan issues.", allow_abbrev=False)
    _add_output_option(sessions_list)
    sessions_show = sessions_sub.add_parser("show", help="Show a saved session.", allow_abbrev=False)
    sessions_show.add_argument("session_id", help="Session ID to inspect.")
    _add_output_option(sessions_show)
    sessions_delete = sessions_sub.add_parser("delete", help="Delete a saved session.", allow_abbrev=False)
    sessions_delete.add_argument("session_id", help="Session ID to delete.")
    _add_output_option(sessions_delete)

    skills = commands.add_parser("skills", help="Manage local Skills.", allow_abbrev=False)
    _add_workspace_option(skills)
    _add_output_option(skills)
    skills_sub = skills.add_subparsers(dest="skills_command", required=True)
    skills_list = skills_sub.add_parser("list", help="List global and workspace Skills.", allow_abbrev=False)
    _add_workspace_option(skills_list)
    _add_output_option(skills_list)
    skills_add = skills_sub.add_parser("add", help="Import a local Skill package.", allow_abbrev=False)
    skills_add.add_argument("path", type=Path, help="Path to the Skill directory containing SKILL.md.")
    skills_add.add_argument("--scope", choices=_SCOPES, default="global", help="Install scope (default: global).")
    skills_add.add_argument(
        "--state", choices=_STATES, default=SkillState.ON_DEMAND.value,
        help="Initial Skill state (default: on_demand).",
    )
    _add_workspace_option(skills_add)
    _add_output_option(skills_add)
    skills_set = skills_sub.add_parser("set", help="Set a Skill's loading state.", allow_abbrev=False)
    skills_set.add_argument("skill_id", help="Skill ID (global:<name> or project:<name>).")
    skills_set.add_argument("state", choices=_STATES, help="Target state.")
    _add_workspace_option(skills_set)
    _add_output_option(skills_set)
    skills_remove = skills_sub.add_parser("remove", help="Remove a managed Skill.", allow_abbrev=False)
    skills_remove.add_argument("skill_id", help="Skill ID (global:<name> or project:<name>).")
    _add_workspace_option(skills_remove)
    _add_output_option(skills_remove)

    mcp = commands.add_parser("mcp", help="Manage MCP server configurations.", allow_abbrev=False)
    _add_workspace_option(mcp)
    _add_output_option(mcp)
    mcp_sub = mcp.add_subparsers(dest="mcp_command", required=True)
    mcp_list = mcp_sub.add_parser("list", help="List configured MCP servers.", allow_abbrev=False)
    mcp_list.add_argument("--all", action="store_true", help="Include project servers from all workspaces.")
    _add_workspace_option(mcp_list)
    _add_output_option(mcp_list)
    mcp_add = mcp_sub.add_parser("add", help="Add a managed MCP server.", allow_abbrev=False)
    mcp_add.add_argument("name", help="Server name (1-20 ASCII letters, digits, or hyphens).")
    mcp_add.add_argument("--transport", choices=_TRANSPORTS, default=None, help="Transport type.")
    mcp_add.add_argument("--command", dest="stdio_command", default=None, help="Executable for stdio transport.")
    mcp_add.add_argument("--arg", dest="args", action="append", default=[], help="Argument for stdio command (repeatable).")
    mcp_add.add_argument("--cwd", type=Path, default=None, help="Working directory for stdio command.")
    mcp_add.add_argument(
        "--env", dest="env", action="append", default=[],
        help="Environment mapping CHILD_VAR=LOCAL_ENV_VAR (or VAR for same name; repeatable).",
    )
    mcp_add.add_argument("--url", default=None, help="Endpoint URL for streamable_http transport.")
    mcp_add.add_argument("--auth-env", default=None, help="Local env var holding Bearer token for streamable_http.")
    mcp_add.add_argument("--scope", choices=_SCOPES, default="global", help="Config scope (default: global).")
    mcp_add.add_argument(
        "--state", choices=_STATES, default="on_demand",
        help="Initial loading state (default: on_demand).",
    )
    mcp_add.add_argument("--description", default="", help="Optional description (max 500 chars).")
    mcp_add.add_argument("command_args", nargs="*", help="Optional stdio command and arguments after --.")
    _add_workspace_option(mcp_add)
    _add_output_option(mcp_add)
    mcp_set = mcp_sub.add_parser("set", help="Set an MCP server's loading state.", allow_abbrev=False)
    mcp_set.add_argument("server_id", help="Server ID (global:<name>, project:<name>, key, or unique name).")
    mcp_set.add_argument("state", choices=_STATES, help="Target loading state.")
    _add_workspace_option(mcp_set)
    _add_output_option(mcp_set)
    mcp_remove = mcp_sub.add_parser("remove", help="Remove an MCP server configuration.", allow_abbrev=False)
    mcp_remove.add_argument("server_id", help="Server ID (global:<name>, project:<name>, key, or unique name).")
    _add_workspace_option(mcp_remove)
    _add_output_option(mcp_remove)
    mcp_import = mcp_sub.add_parser("import", help="Import MCP server configurations from a JSON file.", allow_abbrev=False)
    mcp_import.add_argument("path", type=Path, help="Path to MCP servers JSON file.")
    mcp_import.add_argument("--scope", choices=_SCOPES, default="global", help="Target scope (default: global).")
    mcp_import.add_argument(
        "--state", choices=_STATES, default="on_demand",
        help="Initial loading state for imported servers (default: on_demand).",
    )
    _add_workspace_option(mcp_import)
    _add_output_option(mcp_import)

    return parser


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = _parser()
    if "--" in argv:
        split = argv.index("--")
        head, tail = argv[:split], argv[split + 1:]
        try:
            args = parser.parse_args(head)
        except ValueError:
            return parser.parse_args(argv)
        if args.command == "mcp" and args.mcp_command == "add":
            if args.command_args:
                raise ValueError("Specify command arguments either positionally or after --, not both.")
            args.command_args = tail
            return args
    return parser.parse_args(argv)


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


def _validate_run(args: argparse.Namespace) -> None:
    if args.action and args.session is None:
        raise ValueError("A recovery action requires --session.")
    if args.action and args.prompt not in (None, "-"):
        raise ValueError("A recovery action cannot accept a new prompt.")
    if args.recovery_key is not None and not args.action:
        raise ValueError("--recovery-key requires --continue, --retry, or --terminate.")
    if args.web is False and args.allow_paid_web is True:
        raise ValueError("--allow-paid-web cannot be combined with --no-web.")
    if args.no_deltas and args.output != "jsonl":
        raise ValueError("--no-deltas requires --output jsonl.")
    if args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout <= 0):
        raise ValueError("--timeout must be a positive finite number.")
    if args.output_last_message is not None:
        raw = str(args.output_last_message)
        if not raw.strip() or "\0" in raw:
            raise ValueError("--output-last-message must be a valid file path.")
        target = args.output_last_message.expanduser()
        if target.exists() and target.is_dir():
            raise ValueError("--output-last-message must be a file path, not a directory.")
        for ancestor in target.parents:
            if ancestor.exists():
                if not ancestor.is_dir():
                    raise ValueError("--output-last-message parent path is not a directory.")
                break


def _resolve_workspace(args: argparse.Namespace) -> Path:
    raw = getattr(args, "workspace", None)
    workspace = (Path.cwd() if raw is None else Path(raw)).expanduser().resolve()
    if not workspace.is_dir():
        raise ValueError("Workspace must be an existing directory.")
    return workspace


def _write_text_atomic(destination: Path, content: str) -> None:
    target = destination.expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as output:
            temporary = Path(output.name)
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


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


def _public_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned = _public(messages)
    private_tool_ids: set[str] = set()
    for index, message in enumerate(cleaned):
        if message.get("role") != "tool":
            tool_calls = message.get("tool_calls") or []
            private_tool_ids = set()
            if tool_calls:
                sanitized_calls = []
                for call in tool_calls:
                    fn = call.get("function") if isinstance(call, dict) else None
                    if isinstance(fn, dict) and fn.get("name") in ATTACHMENT_TOOLS:
                        if call.get("id"):
                            private_tool_ids.add(call["id"])
                        call = {**call, "function": {**fn, "arguments": "[Attachment details redacted]"}}
                    sanitized_calls.append(call)
                cleaned[index] = {**message, "tool_calls": sanitized_calls}
        elif message.get("tool_call_id") in private_tool_ids and "content" in message:
            cleaned[index] = {**message, "content": "[Attachment details redacted]"}
    return cleaned


def _dotenv_environment() -> dict[str, str]:
    """Read .env values for offline redaction without mutating os.environ."""
    try:
        home = daphnis_home()
    except ValueError:
        return {}
    isolated = "DAPHNIS_HOME" in os.environ
    paths = [home / ".env"]
    if not isolated:
        paths.append(Path.cwd() / ".env")
    values: dict[str, str] = {}
    for path in paths:
        try:
            if not path.is_file():
                continue
            loaded = dotenv_values(path)
        except OSError:
            continue
        for key, value in loaded.items():
            if not isolated and key == "DAPHNIS_HOME":
                continue
            if value and key not in values:
                values[key] = value
    return values


def _redact_cli_field(redactor: Redactor, key: str, value: Any) -> Any:
    if key in _PUBLIC_FIELDS:
        return value
    redacted = redactor.json(value)
    # MCP server `options.env` stores variable-name mappings, not resolved secret values.
    if key == "server" and isinstance(value, dict) and isinstance(redacted, dict):
        if isinstance(raw_opts := value.get("options"), dict) and "env" in raw_opts and isinstance(redacted.get("options"), dict):
            redacted["options"]["env"] = dict(raw_opts["env"])
    elif key in {"servers", "imported"} and isinstance(value, list) and isinstance(redacted, list):
        for raw_item, red_item in zip(value, redacted, strict=True):
            if (
                isinstance(raw_item, dict)
                and isinstance(red_item, dict)
                and isinstance(raw_opts := raw_item.get("options"), dict)
                and "env" in raw_opts
                and isinstance(red_item.get("options"), dict)
            ):
                red_item["options"]["env"] = dict(raw_opts["env"])
    return redacted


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
        self.extra_secrets: set[str] = set()
        self.redactor = Redactor(())
        self.refresh_secrets()

    def refresh_secrets(self) -> None:
        env_secrets = (
            value for key, value in os.environ.items() if key in self.secret_env_names or _SENSITIVE_ENV.search(key)
        )
        self.redactor = Redactor((*env_secrets, *self.extra_secrets))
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

    def redact_offline_credentials(self) -> None:
        """Load secret names/values from mcp.json and .env for offline commands without mutating os.environ."""
        try:
            configs = MCPStore(daphnis_home() / "mcp.json").read()
        except (OSError, TypeError, ValueError):
            configs = {}
        for config in configs.values():
            self.secret_env_names.update(config.options.get("env", {}).values())
            if auth := config.options.get("auth"):
                self.secret_env_names.add(auth["env"])
        for key, value in _dotenv_environment().items():
            if key in self.secret_env_names or _SENSITIVE_ENV.search(key):
                self.extra_secrets.add(value)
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
                key: _redact_cli_field(self.redactor, key, value)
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


def _sessions_list() -> dict:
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


def _sessions_show(session_id: str) -> dict:
    session = History().load(session_id)
    pending = session.recovery
    messages = _public_messages(session.messages.snapshot())
    detail = {
        "id": session.id,
        "title": session.title,
        "workspace": str(session.workspace),
        "provider": session.provider,
        "model_id": session.model_id,
        "thinking": session.thinking,
        "project_id": session.project_id,
        "web_enabled": session.web_enabled,
        "web_paid_providers": list(session.web_paid_providers),
        "enabled_tools": list(session.enabled_tools),
        "disabled_mcp_tools": list(session.disabled_mcp_tools),
        "message_count": len(messages),
        "compaction": asdict(session.compaction) if session.compaction else None,
        "usage": asdict(session.usage),
        "recovery": asdict(pending) if pending else None,
        "messages": messages,
    }
    lines = [
        f"id: {session.id}",
        f"title: {session.title or ''}",
        f"workspace: {session.workspace}",
        f"model: {session.provider}/{session.model_id}",
        f"thinking: {session.thinking or ''}",
        f"web_enabled: {session.web_enabled}",
        f"web_paid_providers: {', '.join(session.web_paid_providers)}",
        f"messages: {len(messages)}",
        f"tokens: {session.usage.total_tokens}",
    ]
    if pending is not None:
        lines.append(f"recovery: {pending.kind} ({pending.key})")
    return _result(
        "COMPLETED", 0, output_text="\n".join(lines) + "\n",
        usage=asdict(session.usage), recovery=asdict(pending) if pending else None,
        session=detail,
    )


async def _sessions_delete(session_id: str) -> dict:
    history = History()
    session = await finish_io(asyncio.to_thread(history.load, session_id))
    await history.delete(session)
    return _result(
        "COMPLETED", 0, output_text=f"Deleted session {session.id}\n",
        deleted_session_id=session.id,
    )


async def _run_sessions(args: argparse.Namespace) -> dict:
    subcommand = args.sessions_command or "list"
    if subcommand == "list":
        return await finish_io(asyncio.to_thread(_sessions_list))
    if subcommand == "show":
        return await finish_io(asyncio.to_thread(_sessions_show, args.session_id))
    return await _sessions_delete(args.session_id)


def _skill_dict(info: SkillInfo) -> dict[str, Any]:
    return {
        "id": info.id,
        "scope": info.scope.value,
        "name": info.name,
        "description": info.description,
        "state": info.state.value,
        "error": info.error,
    }


def _skill_line(info: SkillInfo) -> str:
    detail = f"ERROR: {info.error}" if info.error else info.description
    return f"{info.id}\t{info.state.value}\t{detail}"


def _skills_command(args: argparse.Namespace) -> dict:
    workspace = _resolve_workspace(args)
    store = SkillStore(daphnis_home())
    if args.skills_command == "list":
        items = store.list(workspace)
        lines = [_skill_line(item) for item in items]
        return _result(
            "COMPLETED", 0, output_text="\n".join(lines) + ("\n" if lines else ""),
            workspace=str(workspace), skills=[_skill_dict(item) for item in items],
        )
    if args.skills_command == "add":
        scope = SkillScope(args.scope)
        target_state = SkillState(args.state)
        info = store.import_skill(args.path, scope, workspace)
        if target_state is not SkillState.DISABLED:
            try:
                info = store.set_state(info.id, target_state, workspace)
            except Exception:
                try:
                    store.remove(info.id, workspace)
                except Exception:  # noqa: BLE001 - Preserve original set_state failure.
                    logging.getLogger(__name__).warning("Could not roll back imported Skill %s.", info.id)
                raise
        return _result(
            "COMPLETED", 0, output_text=_skill_line(info) + "\n",
            workspace=str(workspace), skill=_skill_dict(info),
        )
    if args.skills_command == "set":
        info = store.set_state(args.skill_id, SkillState(args.state), workspace)
        return _result(
            "COMPLETED", 0, output_text=_skill_line(info) + "\n",
            workspace=str(workspace), skill=_skill_dict(info),
        )
    store.remove(args.skill_id, workspace)
    return _result(
        "COMPLETED", 0, output_text=f"Removed skill {args.skill_id}\n",
        workspace=str(workspace), removed_skill_id=args.skill_id,
    )


def _mcp_dict(config: MCPServerConfig) -> dict[str, Any]:
    return {
        "id": config.id,
        "key": config.key,
        "name": config.name,
        "scope": config.scope,
        "state": config.state,
        "workspace": str(config.workspace) if config.workspace is not None else None,
        "description": config.description,
        "options": config.options,
    }


def _mcp_line(config: MCPServerConfig) -> str:
    transport = config.options.get("transport", "stdio")
    target = config.options.get("url") if transport == "streamable_http" else config.options.get("command", "")
    parts = [config.id, config.state, transport, str(target)]
    if config.description:
        parts.append(config.description)
    return "\t".join(parts)


def _parse_env_mappings(items: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for item in items:
        if "=" in item:
            child, local = item.split("=", 1)
        else:
            child = local = item
        if not child or not local:
            raise ValueError("MCP --env must be VAR or CHILD_VAR=LOCAL_ENV_VAR.")
        if child in mapping:
            raise ValueError(f"Duplicate MCP --env variable: {child}")
        mapping[child] = local
    return mapping


def _build_mcp_options(args: argparse.Namespace, workspace: Path) -> dict[str, Any]:
    has_stdio = (
        args.stdio_command is not None or bool(args.args) or args.cwd is not None
        or bool(args.env) or bool(args.command_args)
    )
    has_http = args.url is not None or args.auth_env is not None
    transport = args.transport
    if transport is None:
        if has_stdio and has_http:
            raise ValueError("Cannot combine stdio options with Streamable HTTP options.")
        if has_http:
            transport = "streamable_http"
        elif has_stdio:
            transport = "stdio"
        else:
            raise ValueError("Specify --command (or command after --) for stdio, or --url for streamable_http.")
    if transport == "stdio":
        if has_http:
            raise ValueError("stdio MCP server does not accept --url or --auth-env.")
        if (args.stdio_command is not None or args.args) and args.command_args:
            raise ValueError("Specify either --command/--arg or positional command arguments after --, not both.")
        if args.command_args:
            command = args.command_args[0]
            cmd_args = list(args.command_args[1:])
        else:
            command = args.stdio_command
            cmd_args = list(args.args)
        if not command:
            raise ValueError("stdio MCP server requires --command or positional command after --.")
        options: dict[str, Any] = {"transport": "stdio", "command": command}
        if cmd_args:
            options["args"] = cmd_args
        if args.cwd is not None:
            cwd = args.cwd.expanduser()
            options["cwd"] = str(cwd.resolve() if cwd.is_absolute() else (workspace / cwd).resolve())
        if args.env:
            options["env"] = _parse_env_mappings(args.env)
        return options
    if has_stdio:
        raise ValueError("streamable_http MCP server does not accept stdio options.")
    if not args.url:
        raise ValueError("streamable_http MCP server requires --url.")
    options = {"transport": "streamable_http", "url": args.url}
    if args.auth_env is not None:
        options["auth"] = {"type": "bearer", "env": args.auth_env}
    return options


def _resolve_mcp_key(configs: dict[str, MCPServerConfig], target: str, workspace: Path) -> str:
    applicable = [config for config in configs.values() if config.applies_to(workspace)]
    for config in applicable:
        if target in (config.id, config.key):
            return config.key
    by_name = [config for config in applicable if config.name == target]
    if len(by_name) == 1:
        return by_name[0].key
    raise ValueError(f"MCP server {target!r} is not configured for this workspace.")


def _mcp_command(args: argparse.Namespace, redactor: Redactor) -> dict:
    workspace = _resolve_workspace(args)
    store = MCPStore(daphnis_home() / "mcp.json")
    if args.mcp_command == "list":
        configs = store.read()
        items = sorted(
            (config for config in configs.values() if args.all or config.applies_to(workspace)),
            key=lambda item: (0 if item.scope == "global" else 1, str(item.workspace or ""), item.name),
        )
        lines = [_mcp_line(item) for item in items]
        return _result(
            "COMPLETED", 0, output_text="\n".join(lines) + ("\n" if lines else ""),
            workspace=str(workspace), servers=[_mcp_dict(item) for item in items],
        )
    if args.mcp_command == "add":
        options = _build_mcp_options(args, workspace)
        target_workspace = workspace if args.scope == "project" else None
        config = MCPServerConfig(args.name, args.state, options, target_workspace, args.description)
        config.connection(redactor)
        with SessionLease(store.path):
            configs = store.read()
            if config.key in configs:
                raise ValueError(f"MCP server {config.id} already exists.")
            configs[config.key] = config
            store.write(configs)
        return _result(
            "COMPLETED", 0, output_text=_mcp_line(config) + "\n",
            workspace=str(workspace), server=_mcp_dict(config),
        )
    if args.mcp_command == "set":
        with SessionLease(store.path):
            configs = store.read()
            key = _resolve_mcp_key(configs, args.server_id, workspace)
            current = configs[key]
            updated = MCPServerConfig(current.name, args.state, current.options, current.workspace, current.description)
            updated.connection(redactor)
            if updated != current:
                configs[key] = updated
                store.write(configs)
        return _result(
            "COMPLETED", 0, output_text=_mcp_line(updated) + "\n",
            workspace=str(workspace), server=_mcp_dict(updated),
        )
    if args.mcp_command == "remove":
        with SessionLease(store.path):
            configs = store.read()
            key = _resolve_mcp_key(configs, args.server_id, workspace)
            removed = configs.pop(key)
            store.write(configs)
        return _result(
            "COMPLETED", 0, output_text=f"Removed MCP server {removed.id}\n",
            workspace=str(workspace), removed_server_id=removed.id,
        )
    target_workspace = workspace if args.scope == "project" else None
    loaded = load_mcp_config(args.path.expanduser())
    staged: list[MCPServerConfig] = []
    for name, options in loaded.items():
        if isinstance(options.get("cwd"), Path):
            options["cwd"] = str(options["cwd"])
        config = MCPServerConfig(name, args.state, options, target_workspace)
        config.connection(redactor)
        staged.append(config)
    with SessionLease(store.path):
        configs = store.read()
        for config in staged:
            if config.key in configs:
                raise ValueError(f"MCP server {config.id} already exists.")
        for config in staged:
            configs[config.key] = config
        store.write(configs)
    lines = [_mcp_line(config) for config in staged]
    return _result(
        "COMPLETED", 0, output_text="\n".join(lines) + ("\n" if lines else ""),
        workspace=str(workspace), imported=[_mcp_dict(config) for config in staged],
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
    current_web = ops.web_settings(sid)
    if args.session is None:
        target_web_enabled = True if args.web is None else args.web
        target_web_paid = False if args.allow_paid_web is None else args.allow_paid_web
        if (target_web_enabled, target_web_paid) != (current_web["enabled"], current_web["paid"]):
            await ops.set_web(target_web_enabled, target_web_paid, session_id=sid)
    elif args.web is not None or args.allow_paid_web is not None:
        target_web_enabled = current_web["enabled"] if args.web is None else args.web
        target_web_paid = current_web["paid"] if args.allow_paid_web is None else args.allow_paid_web
        if (target_web_enabled, target_web_paid) != (current_web["enabled"], current_web["paid"]):
            await ops.set_web(target_web_enabled, target_web_paid, session_id=sid)
    session = ops.session(sid)
    web = ops.web_settings(sid)
    protocol.emit("cli.started", {
        "protocol_version": PROTOCOL_VERSION, "daphnis_version": DAPHNIS_VERSION,
        "workspace": session.workspace, "data_dir": History().directory.parent,
        "provider": session.provider, "model_id": session.model_id,
        "resumed": args.session is not None, "action": args.action or "run",
        "approval_mode": args.approval_mode, "mcp_enabled": args.mcp, "memory_enabled": args.memory,
        "web_enabled": web["enabled"], "web_mode": web["mode"], "web_paid": web["paid"],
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
    output_last_message: Path | None = None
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
        args = _parse_args(argv)
        if args.command == "sessions":
            await finish_io(asyncio.to_thread(protocol.redact_offline_credentials))
            result = await _run_sessions(args)
            return result
        if args.command == "skills":
            await finish_io(asyncio.to_thread(protocol.redact_offline_credentials))
            result = await finish_io(asyncio.to_thread(_skills_command, args))
            return result
        if args.command == "mcp":
            await finish_io(asyncio.to_thread(protocol.redact_offline_credentials))
            result = await finish_io(asyncio.to_thread(_mcp_command, args, protocol.redactor))
            return result
        _validate_run(args)
        output_last_message = args.output_last_message
        protocol.no_deltas = args.no_deltas
        if args.timeout is not None:
            timer = loop.call_later(args.timeout, stop.request, 124, "Turn timed out.")
        prompt = await stop.run(_prompt(args))
        ops = await stop.run(open_operations(
            args.workspace or Path.cwd(), session_id=args.session, interactive=False,
            provider=args.provider, model_id=args.model, auto_title=False,
            mcp_enabled=args.mcp, memory_enabled=args.memory, on_open=subscribe,
            mcp_strict=False,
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
    if output_last_message is not None and result["exit_code"] == 0:
        protocol.refresh_secrets()
        try:
            _write_text_atomic(output_last_message, protocol.redactor.text(result["output_text"]))
        except OSError as exc:
            result.update(status="FAILED", exit_code=1, error=f"Could not write --output-last-message: {exc}")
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
