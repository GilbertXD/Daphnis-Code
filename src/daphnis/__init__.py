"""Daphnis single-Agent execution and local session state."""

import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .agent import Agent, FatalToolError, TurnResult, TurnStatus
from .compaction_settings import CompactionSettings
from .context import Context
from .events import Event, EventBus
from .history import History
from .operations import Operations
from .session import Session


def _package_version() -> str:
    try:
        return version("daphnis")
    except PackageNotFoundError:
        pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
        if pyproject.is_file():
            with pyproject.open("rb") as source:
                return str(tomllib.load(source)["project"]["version"])
        return "0.0.0"


__version__ = _package_version()

__all__ = [
    "Agent",
    "CompactionSettings",
    "Context",
    "Event",
    "EventBus",
    "FatalToolError",
    "History",
    "Operations",
    "Session",
    "TurnResult",
    "TurnStatus",
    "__version__",
]
