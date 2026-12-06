"""Explicit, versioned, atomic local Session persistence."""

import asyncio
import json
import logging
import os
from collections.abc import AsyncIterator, Awaitable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Self, TypeVar

from .attachments import AttachmentBatch, AttachmentStore
from .compaction import CompactionCheckpoint
from .config import daphnis_home
from .errors import ValidationError
from .messages import Messages
from .project import Project, validate_project_id
from .prompt_groups import PromptGroup
from .session import Session
from .tool_state import canonical_tool_name, interrupted_tool_group, restore_tool_names
from .turn_state import RecoveryKind
from .usage import UsageTotals

if os.name == "posix":
    import fcntl

logger = logging.getLogger(__name__)


class SessionConflictError(RuntimeError):
    """A different writer changed the persisted Session."""


class SessionBusyError(RuntimeError):
    """Another operation holds the Session lease."""


class UnsupportedSessionVersionError(ValueError):
    """The saved Session uses an unsupported file version."""


class SessionLease:
    """Own the stable sidecar lock until the operation and its I/O finish."""

    def __init__(self, destination: Path) -> None:
        self.destination = destination
        self.fd: int | None = None

    def __enter__(self) -> Self:
        if self.fd is not None:
            raise RuntimeError("The Session lease is already held.")
        if os.name != "posix":
            raise OSError("Session writes require POSIX file locking.")
        self.destination.parent.mkdir(parents=True, exist_ok=True)
        path = self.destination.with_suffix(".lock")
        fd = os.open(path, os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(fd)
            raise SessionBusyError(f"Session is busy: {self.destination.stem}") from exc
        except BaseException:
            os.close(fd)
            raise
        self.fd = fd
        return self

    def __exit__(self, *exc: object) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


_T = TypeVar("_T")


async def finish_io(operation: Awaitable[_T]) -> _T:
    """Finish started I/O before propagating cancellation to the lease owner."""
    task = asyncio.ensure_future(operation)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.wait((task,))
            except asyncio.CancelledError:
                continue
        if not task.cancelled():
            task.exception()
        raise


@dataclass(frozen=True)
class SessionInfo:
    id: str
    workspace: Path
    provider: str
    model_id: str
    message_count: int
    updated_at: float
    title: str | None = None
    project_id: str | None = None
    recovery_kind: RecoveryKind | None = None


@dataclass(frozen=True)
class SessionIssue:
    filename: str
    error: str


@dataclass(frozen=True)
class SessionScan:
    sessions: tuple[SessionInfo, ...]
    issues: tuple[SessionIssue, ...]


class History:
    def __init__(self, directory: str | Path | None = None) -> None:
        location = (
            daphnis_home() / "sessions"
            if directory is None
            else Path(directory)
        )
        self.directory = location.expanduser().resolve()
        self.attachments = AttachmentStore(self.directory)

    def list_sessions(self) -> tuple[SessionInfo, ...]:
        """List valid saved Sessions, newest first."""
        return self.scan_sessions().sessions

    def scan_sessions(self) -> SessionScan:
        """Scan saved Sessions and report per-file errors without exposing file contents."""
        try:
            paths = list(self.directory.iterdir())
        except FileNotFoundError:
            return SessionScan((), ())
        items = []
        issues = []
        for path in paths:
            if not path.name.endswith(".json"):
                continue
            try:
                session = self.load(path.name.removesuffix(".json"))
                items.append(
                    SessionInfo(
                        session.id,
                        Path(session.workspace),
                        session.provider,
                        session.model_id,
                        len(session.messages),
                        path.stat().st_mtime,
                        session.title,
                        session.project_id,
                        recovery.kind if (recovery := session.recovery) else None,
                    )
                )
            except (OSError, RuntimeError, TypeError, ValueError, ValidationError) as exc:
                issues.append(SessionIssue(path.name, type(exc).__name__))
        items.sort(key=lambda item: item.updated_at, reverse=True)
        return SessionScan(tuple(items), tuple(issues))

    def _project_path(self, project_id: str) -> Path:
        validate_project_id(project_id)
        return self.directory / "projects" / f"{project_id}.json"

    def resolve_project_id(self, project_id: str | None, workspace: Path) -> str | None:
        if project_id is None:
            return None
        try:
            project = self.load_project(project_id)
        except (OSError, ValueError):
            return None
        return project.id if project.workspace == workspace else None

    def load_project(self, project_id: str) -> Project:
        data = json.loads(self._project_path(project_id).read_bytes())
        if (
            not isinstance(data, dict)
            or data.keys() != {"id", "name", "workspace"}
            or data["id"] != project_id
            or not isinstance(data["workspace"], str)
            or not Path(data["workspace"]).is_absolute()
        ):
            raise ValueError("项目记录无效。")
        return Project(data["name"], Path(data["workspace"]), project_id)

    def list_projects(self) -> tuple[Project, ...]:
        try:
            paths = list((self.directory / "projects").iterdir())
        except FileNotFoundError:
            return ()
        projects = []
        for path in paths:
            if path.suffix != ".json":
                continue
            try:
                projects.append(self.load_project(path.stem))
            except (OSError, ValueError):
                continue
        return tuple(sorted(projects, key=lambda project: (project.name.casefold(), project.id)))

    def create_project(self, name: str, workspace: Path) -> Project:
        project = Project(name, workspace.resolve())
        if not project.workspace.is_dir():
            raise ValueError("项目工作区必须是现有目录。")
        destination = self._project_path(project.id)
        destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        data = {"id": project.id, "name": project.name, "workspace": str(project.workspace)}
        self._replace(destination, (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode())
        return project

    def remove_project(self, project_id: str) -> None:
        self._project_path(project_id).unlink()

    def _path(self, session_id: str) -> Path:
        if (
            not isinstance(session_id, str)
            or not session_id.strip()
            or session_id in (".", "..")
            or any(character in session_id for character in ("/", "\\", "\0"))
        ):
            raise ValueError("session_id must be a non-empty filename component.")
        return self.directory / f"{session_id}.json"

    @staticmethod
    def _check_revision(session: Session, destination: Path) -> None:
        try:
            revision = (session.id, sha256(destination.read_bytes()).hexdigest())
        except FileNotFoundError:
            revision = None
        expected = session._saved_revision
        if expected is not None and expected[0] != session.id:
            expected = None
        if revision != expected:
            raise SessionConflictError(
                f"Session write conflict for {session.id}; reload before saving."
            )

    @asynccontextmanager
    async def lease(self, session: Session) -> AsyncIterator[SessionLease]:
        lease = SessionLease(self._path(session.id))

        def acquire() -> None:
            lease.__enter__()
            self._check_revision(session, lease.destination)

        try:
            await finish_io(asyncio.to_thread(acquire))
            yield lease
        finally:
            lease.__exit__()

    async def save_async(self, session: Session, *, lease: SessionLease | None = None) -> None:
        await finish_io(asyncio.to_thread(self.save, session, lease=lease))

    async def rename(self, session_id: str, title: str) -> None:
        def update() -> None:
            self.save(replace(self.load(session_id), title=title))

        await finish_io(asyncio.to_thread(update))

    async def delete(self, session: Session) -> None:
        def remove(lease: SessionLease) -> None:
            lease.destination.unlink(missing_ok=True)
            try:
                self.attachments.delete(session.id)
            except OSError:
                logger.warning("无法清理已删除会话的附件快照。")

        async with self.lease(session) as lease:
            # Keep the stable lock file so concurrent processes lock the same inode.
            await finish_io(asyncio.to_thread(remove, lease))

    def save(self, session: Session, *, lease: SessionLease | None = None) -> None:
        destination = self._path(session.id)
        if lease is None:
            with SessionLease(destination) as acquired:
                self.save(session, lease=acquired)
            return
        if lease.destination != destination or lease.fd is None:
            raise ValueError("An active lease for the same Session is required.")
        self._check_revision(session, destination)
        validated = Session(
            id=session.id,
            workspace=session.workspace,
            provider=session.provider,
            model_id=session.model_id,
            messages=Messages(session.messages.snapshot()),
            usage=session.usage,
            thinking=session.thinking,
            enabled_tools=session.enabled_tools,
            disabled_mcp_tools=session.disabled_mcp_tools,
            web_enabled=session.web_enabled,
            web_paid_providers=session.web_paid_providers,
            title=session.title,
            compaction=session.compaction,
            system_prompt=session.system_prompt,
            project_id=session.project_id,
            attachment_refs=session.attachment_refs,
            prompt_groups=session.prompt_groups,
        )
        data = {
            "version": 2,
            "id": validated.id,
            "workspace": str(validated.workspace),
            "provider": validated.provider,
            "model_id": validated.model_id,
            "thinking": validated.thinking,
            "enabled_tools": list(validated.enabled_tools),
            "messages": validated.messages.snapshot(),
            "usage": asdict(validated.usage),
        }
        interrupted_tool_group(data["messages"])
        if validated.web_enabled:
            data["web_enabled"] = True
        if validated.web_paid_providers:
            data["web_paid_providers"] = list(validated.web_paid_providers)
        if validated.disabled_mcp_tools:
            data["disabled_mcp_tools"] = list(validated.disabled_mcp_tools)
        if validated.title is not None:
            data["title"] = validated.title
        if validated.compaction is not None:
            data["compaction"] = asdict(validated.compaction)
        if validated.system_prompt is not None:
            data["system_prompt"] = validated.system_prompt
        if validated.project_id is not None:
            data["project_id"] = validated.project_id
        if validated.prompt_groups:
            data["prompt_groups"] = [asdict(group) for group in validated.prompt_groups]
        if validated.attachment_refs:
            data["attachment_refs"] = {str(index): batch.to_json() for index, batch in validated.attachment_refs.items()}
        serialized = (json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
        self._replace(destination, serialized)
        session._saved_revision = (session.id, sha256(serialized).hexdigest())

    def _replace(self, destination: Path, serialized: bytes) -> None:
        temporary: Path | None = None
        try:
            with NamedTemporaryFile(
                mode="wb",
                dir=destination.parent,
                prefix=f".{destination.stem}.",
                suffix=".tmp",
                delete=False,
            ) as output:
                temporary = Path(output.name)
                output.write(serialized)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def load(self, session_id: str) -> Session:
        path = self._path(session_id)
        # Missing files remain FileNotFoundError; invalid data never creates a session.
        raw = path.read_bytes()
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("Session data must be a JSON object.")  # noqa: TRY004 - Malformed history file.
        version = data.get("version")
        if type(version) is not int or version != 2:
            raise UnsupportedSessionVersionError("Unsupported session file version.")
        required = {
            "id",
            "workspace",
            "provider",
            "model_id",
            "thinking",
            "enabled_tools",
            "messages",
            "usage",
        }
        if not required.issubset(data) or data["id"] != session_id:
            raise ValueError("Session data is missing fields or has a mismatched id.")
        if not isinstance(data["messages"], list):
            raise ValueError("Session messages must be a JSON array.")  # noqa: TRY004 - Malformed history file.
        enabled_tools = data["enabled_tools"]
        if not isinstance(enabled_tools, list):
            raise TypeError("Session enabled_tools must be a JSON array.")
        disabled_mcp_tools = data.get("disabled_mcp_tools", [])
        if not isinstance(disabled_mcp_tools, list):
            raise TypeError("Session disabled_mcp_tools must be a JSON array.")
        web_paid_providers = data.get("web_paid_providers", [])
        if not isinstance(web_paid_providers, list):
            raise TypeError("Session web_paid_providers must be a JSON array.")
        checkpoint = data.get("compaction")
        if checkpoint is not None:
            if not isinstance(checkpoint, dict) or checkpoint.keys() != {"through", "summary"}:
                raise ValueError("Invalid session compaction checkpoint.")
            checkpoint = CompactionCheckpoint(**checkpoint)
        restore_tool_names(data["messages"])
        messages = Messages(data["messages"])
        groups = data.get("prompt_groups", [])
        if not isinstance(groups, list) or any(not isinstance(item, dict) for item in groups):
            raise ValueError("History prompt_groups must be an array of objects.")
        refs = data.get("attachment_refs", {})
        if not isinstance(refs, dict) or not all(
            index.isascii() and index.isdigit() and index == str(int(index)) for index in refs
        ):
            raise ValueError("Invalid Session attachment indices.")
        interrupted_tool_group(data["messages"])
        session = Session(
            id=data["id"],
            workspace=data["workspace"],
            provider=data["provider"],
            model_id=data["model_id"],
            thinking=data["thinking"],
            enabled_tools=tuple(canonical_tool_name(name) for name in enabled_tools),
            disabled_mcp_tools=tuple(disabled_mcp_tools),
            web_enabled=data.get("web_enabled", data.get("web_preference") in ("auto", "generic")),
            web_paid_providers=tuple(web_paid_providers),
            messages=messages,
            usage=UsageTotals.from_dict(data["usage"]),
            _saved_revision=(session_id, sha256(raw).hexdigest()),
            title=data.get("title"),
            compaction=checkpoint,
            system_prompt=data.get("system_prompt"),
            prompt_groups=tuple(PromptGroup(**group) for group in groups),
            attachment_refs={int(index): AttachmentBatch.from_json(batch) for index, batch in refs.items()},
        )
        session.project_id = self.resolve_project_id(data.get("project_id"), Path(session.workspace))
        return session
