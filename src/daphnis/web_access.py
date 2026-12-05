"""State and policy shared by chat requests and local web tools."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any
from urllib.parse import urlsplit


class WebMode(StrEnum):
    DISABLED = "disabled"
    NATIVE = "native"
    PROVIDER = "provider"
    GENERIC = "generic"


@dataclass(frozen=True)
class WebCapability:
    native_search: bool = False
    native_fetch: bool = False
    provider_search: bool = False
    native_paid: bool = False
    provider_paid: bool = False


@dataclass(frozen=True)
class NativeWeb:
    search: bool = False
    fetch: bool = False


@dataclass(frozen=True)
class WebPlan:
    mode: WebMode = WebMode.DISABLED
    native: NativeWeb = NativeWeb()
    local_fetch: bool = False

    @property
    def local_search(self) -> bool:
        return self.mode in (WebMode.PROVIDER, WebMode.GENERIC)


def choose_web(
    enabled: bool, capability: WebCapability, *, supports_tools: bool,
    native_available: bool, provider_available: bool, allow_paid: bool,
) -> WebPlan:
    if not enabled:
        return WebPlan()
    if capability.native_search and native_available and (allow_paid or not capability.native_paid):
        return WebPlan(WebMode.NATIVE, NativeWeb(search=True, fetch=capability.native_fetch),
                       local_fetch=supports_tools and not capability.native_fetch)
    if not supports_tools:
        return WebPlan()
    if capability.provider_search and provider_available and (allow_paid or not capability.provider_paid):
        return WebPlan(WebMode.PROVIDER, local_fetch=True)
    return WebPlan(WebMode.GENERIC, local_fetch=True)


def source_url(value: Any) -> str | None:
    if not isinstance(value, str) or not 0 < len(value) <= 8192 or any(ord(ch) < 32 for ch in value):
        return None
    try:
        url = urlsplit(value)
        if url.scheme in ("http", "https") and url.hostname and url.username is None and url.password is None:
            return value
    except ValueError:
        pass
    return None
