"""Public composition entry point for clients using Operations."""

import logging
import os
from collections.abc import Callable
from pathlib import Path

from dotenv import load_dotenv

from .app import Application
from .config import (
    daphnis_home,
    environment_connections,
    environment_context_options,
)
from .history import History
from .operations import Operations

logger = logging.getLogger(__name__)


def _load_environment() -> None:
    isolated = "DAPHNIS_HOME" in os.environ
    paths = [daphnis_home() / ".env"]
    if not isolated:
        paths.append(Path.cwd() / ".env")
    for path in paths:
        load_dotenv(path, override=False)
        if not isolated:
            # The environment at launch selects the data directory.
            os.environ.pop("DAPHNIS_HOME", None)


async def open_operations(
    workspace: Path,
    *,
    session_id: str | None = None,
    observe_model_io: bool = False,
    interactive: bool = True,
    provider: str | None = None,
    model_id: str | None = None,
    auto_title: bool = True,
    mcp_enabled: bool = True,
    memory_enabled: bool = True,
    on_open: Callable[[Operations], None] | None = None,
    mcp_strict: bool | None = None,
) -> Operations:
    """Start a runtime from environment configuration and optional client overrides."""
    _load_environment()
    history = History() if session_id is not None else None
    saved = history.load(session_id) if history is not None else None
    override_model = provider is not None or model_id is not None
    provider, model_id, connections = environment_connections(
        provider=provider if provider is not None or saved is None else saved.provider,
        model_id=model_id if model_id is not None or saved is None else saved.model_id,
    )
    app = Application(
        workspace=saved.workspace if saved is not None else workspace,
        provider=provider,
        model_id=model_id,
        connections=connections,
        history=history,
        tavily_api_key=(os.getenv("TAVILY_API_KEY") or "").strip() or None,
        **environment_context_options(),
        interactive=interactive,
        auto_title=auto_title,
        mcp_enabled=mcp_enabled,
        memory_enabled=memory_enabled,
        observe_model_io=observe_model_io,
    )
    try:
        ops = Operations(app, initial_session_id=session_id)
        if saved is not None and override_model and (saved.provider, saved.model_id) != (provider, model_id):
            await ops.set_model(provider, model_id, session_id=ops.initial_session_id)
        if on_open is not None:
            on_open(ops)
        if mcp_enabled:
            strict = (not interactive) if mcp_strict is None else mcp_strict
            if config := os.getenv("DAPHNIS_MCP_CONFIG"):
                try:
                    ops.import_mcp(Path(config).expanduser())
                except (OSError, RuntimeError, TypeError, ValueError):
                    if not interactive:
                        raise RuntimeError("Could not import DAPHNIS_MCP_CONFIG.") from None
                    logger.warning("无法导入 DAPHNIS_MCP_CONFIG，请检查路径及 MCP JSON 配置格式。")
            if not interactive and app._mcp_config_error:
                raise RuntimeError("Could not read saved MCP configuration.")
            await ops.start_mcp(session_id=ops.initial_session_id, strict=strict)
    except BaseException:
        await app.close()
        raise
    return ops
