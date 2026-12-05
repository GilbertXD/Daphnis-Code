"""Persistent global and project memory entries managed through Web."""

import asyncio
import json
import math
import os
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Literal
from uuid import uuid4

from .history import SessionLease, finish_io
from .redaction import Redactor

MemoryScope = Literal["global", "project"]

MAX_TITLE_CHARS = 120
MAX_CONTENT_CHARS = 4000
MAX_TAG_CHARS = 40
MAX_TAGS = 10
MAX_ENTRIES_PER_SCOPE = 500

_MEMORY_ID = re.compile(r"[0-9a-f]{12}")


class MemoryNotFoundError(KeyError):
    """No memory entry matches the requested ID and scope."""


class MemoryLimitError(ValueError):
    """The target memory scope reached its entry capacity."""


@dataclass(frozen=True)
class MemoryEntry:
    id: str
    scope: MemoryScope
    title: str
    content: str
    tags: tuple[str, ...]
    updated_at: float

    def redacted(self, redactor: Redactor) -> "MemoryEntry":
        return MemoryEntry(
            id=self.id,
            scope=self.scope,
            title=redactor.text(self.title),
            content=redactor.text(self.content),
            tags=tuple(redactor.text(tag) for tag in self.tags),
            updated_at=self.updated_at,
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "content": self.content,
            "tags": list(self.tags),
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_json(cls, scope: MemoryScope, value: Any) -> "MemoryEntry":
        if not isinstance(value, dict) or value.keys() != {"id", "title", "content", "tags", "updated_at"}:
            raise ValueError("记忆条目结构无效。")
        entry_id = value["id"]
        title = value["title"]
        content = value["content"]
        tags = value["tags"]
        updated_at = value["updated_at"]
        if not isinstance(entry_id, str) or not _MEMORY_ID.fullmatch(entry_id):
            raise ValueError("记忆 ID 格式无效。")
        if not isinstance(title, str) or not 1 <= len(title) <= MAX_TITLE_CHARS:
            raise ValueError("记忆标题长度无效。")
        if not isinstance(content, str) or not 1 <= len(content) <= MAX_CONTENT_CHARS:
            raise ValueError("记忆正文长度无效。")
        if (
            not isinstance(tags, list)
            or len(tags) > MAX_TAGS
            or any(not isinstance(tag, str) or not 1 <= len(tag) <= MAX_TAG_CHARS for tag in tags)
        ):
            raise ValueError("记忆标签无效。")
        if type(updated_at) not in (int, float) or not math.isfinite(updated_at):
            raise ValueError("记忆时间戳无效。")
        return cls(
            id=entry_id,
            scope=scope,
            title=title,
            content=content,
            tags=tuple(tags),
            updated_at=float(updated_at),
        )


def _clean_text(value: str, label: str, limit: int, redactor: Redactor) -> str:
    if not isinstance(value, str) or "\0" in value:
        raise ValueError(f"{label}必须是有效文本。")
    cleaned = redactor.json(value.strip())
    if not isinstance(cleaned, str) or not cleaned.strip():
        raise ValueError(f"{label}不能为空。")
    cleaned = cleaned.strip()
    if len(cleaned) > limit:
        raise ValueError(f"{label}长度不能超过 {limit} 个字符。")
    return cleaned


def _clean_tags(tags: Sequence[str], redactor: Redactor) -> tuple[str, ...]:
    if len(tags) > MAX_TAGS:
        raise ValueError(f"标签数量不能超过 {MAX_TAGS} 个。")
    cleaned: list[str] = []
    for raw in tags:
        tag = _clean_text(raw, "标签", MAX_TAG_CHARS, redactor)
        if tag not in cleaned:
            cleaned.append(tag)
    return tuple(cleaned)


class MemoryStore:
    """File-backed global and per-workspace memory store."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory.expanduser().resolve()

    def _scope_path(self, scope: MemoryScope, workspace: Path) -> Path:
        if scope == "global":
            return self.directory / "global.json"
        if scope != "project":
            raise ValueError(f"Unsupported memory scope: {scope!r}")
        normalized = Path(workspace).expanduser().resolve()
        key = sha256(os.fsencode(normalized)).hexdigest()[:24]
        return self.directory / "projects" / f"{key}.json"

    @staticmethod
    def _replace(destination: Path, serialized: bytes) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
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

    @staticmethod
    def _load_scope_file(path: Path, scope: MemoryScope) -> list[MemoryEntry]:
        try:
            data = json.loads(path.read_bytes())
        except FileNotFoundError:
            return []
        if (
            not isinstance(data, dict)
            or data.get("version") != 1
            or not isinstance(items := data.get("entries"), list)
        ):
            raise ValueError("记忆存储文件格式无效。")
        seen: set[str] = set()
        entries: list[MemoryEntry] = []
        for item in items:
            entry = MemoryEntry.from_json(scope, item)
            if entry.id in seen:
                raise ValueError("记忆存储包含重复 ID。")
            seen.add(entry.id)
            entries.append(entry)
        return entries

    def _save_scope_file(self, path: Path, workspace: Path | None, entries: Sequence[MemoryEntry]) -> None:
        payload: dict[str, Any] = {
            "version": 1,
            "entries": [entry.to_json() for entry in entries],
        }
        if workspace is not None:
            payload["workspace"] = str(Path(workspace).expanduser().resolve())
        serialized = (json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")
        self._replace(path, serialized)

    async def write_entry(
        self,
        workspace: Path,
        *,
        scope: MemoryScope,
        title: str,
        content: str,
        tags: Sequence[str] = (),
        entry_id: str | None = None,
        redactor: Redactor,
    ) -> MemoryEntry:
        if entry_id is not None and (not isinstance(entry_id, str) or not _MEMORY_ID.fullmatch(entry_id)):
            raise ValueError("记忆 ID 必须是 12 位小写十六进制字符串。")
        clean_title = _clean_text(title, "标题", MAX_TITLE_CHARS, redactor)
        clean_content = _clean_text(content, "内容", MAX_CONTENT_CHARS, redactor)
        clean_tags = _clean_tags(tags, redactor)
        path = self._scope_path(scope, workspace)

        def persist() -> MemoryEntry:
            with SessionLease(path):
                entries = self._load_scope_file(path, scope)
                now = round(time.time(), 3)
                if entry_id is None:
                    if len(entries) >= MAX_ENTRIES_PER_SCOPE:
                        raise MemoryLimitError(
                            f"{scope} 记忆已达上限（{MAX_ENTRIES_PER_SCOPE} 条），请先合并更新或删除旧记忆。"
                        )
                    existing_ids = {item.id for item in entries}
                    new_id = uuid4().hex[:12]
                    while new_id in existing_ids:
                        new_id = uuid4().hex[:12]
                    saved = MemoryEntry(new_id, scope, clean_title, clean_content, clean_tags, now)
                    entries.append(saved)
                else:
                    for index, existing in enumerate(entries):
                        if existing.id == entry_id:
                            saved = MemoryEntry(entry_id, scope, clean_title, clean_content, clean_tags, now)
                            entries[index] = saved
                            break
                    else:
                        raise MemoryNotFoundError(f"在 {scope} 中未找到 ID 为 {entry_id} 的记忆。")
                self._save_scope_file(path, workspace if scope == "project" else None, entries)
                return saved

        return await finish_io(asyncio.to_thread(persist))

    async def delete_entry(self, workspace: Path, *, scope: MemoryScope, entry_id: str) -> MemoryEntry:
        if not isinstance(entry_id, str) or not _MEMORY_ID.fullmatch(entry_id):
            raise ValueError("记忆 ID 必须是 12 位小写十六进制字符串。")
        path = self._scope_path(scope, workspace)

        def remove() -> MemoryEntry:
            with SessionLease(path):
                entries = self._load_scope_file(path, scope)
                for index, existing in enumerate(entries):
                    if existing.id == entry_id:
                        removed = entries.pop(index)
                        break
                else:
                    raise MemoryNotFoundError(f"在 {scope} 中未找到 ID 为 {entry_id} 的记忆。")
                self._save_scope_file(path, workspace if scope == "project" else None, entries)
                return removed

        return await finish_io(asyncio.to_thread(remove))

    def list_all(self, workspace: Path, *, redactor: Redactor) -> tuple[MemoryEntry, ...]:
        items: list[MemoryEntry] = []
        for item_scope in ("project", "global"):
            path = self._scope_path(item_scope, workspace)
            items.extend(entry.redacted(redactor) for entry in self._load_scope_file(path, item_scope))
        items.sort(key=lambda entry: (-entry.updated_at, 0 if entry.scope == "project" else 1, entry.id))
        return tuple(items)
