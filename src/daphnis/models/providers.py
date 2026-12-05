"""Default request mappings for provider connections."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from . import deepseek, mimo
from .compatibility import Compatibility
from .deepseek_search import search_backend as deepseek_search
from .documents import DocumentAdapter

_ADAPTERS = {
    "deepseek": deepseek.COMPATIBILITY,
    "mimo": mimo.COMPATIBILITY,
}
PROVIDERS = tuple(_ADAPTERS)
_WEB_SEARCH = {"deepseek": deepseek_search}
_DOCUMENT_ADAPTERS = {"deepseek": deepseek.document_adapter}


def provider_compatibility(
    provider: str, *, override: Compatibility | None = None
) -> Compatibility:
    """Select the compatibility rules for a provider's ChatClient."""
    if provider not in _ADAPTERS:
        raise ValueError(f"Unknown provider: {provider!r}.")
    return _ADAPTERS[provider] if override is None else override


def provider_documents(provider: str, connection: Mapping[str, Any], cache_directory: Path) -> DocumentAdapter | None:
    adapter = _DOCUMENT_ADAPTERS.get(provider)
    return adapter(connection, cache_directory) if adapter else None


def provider_web_search(provider: str, connection: Mapping[str, Any]):
    backend = _WEB_SEARCH.get(provider)
    compatibility = provider_compatibility(provider)
    if backend and compatibility.web and compatibility.web.accepts(
        connection.get("base_url"), connection.get("endpoint_path", "chat/completions"),
    ):
        return backend(connection)
    return None
