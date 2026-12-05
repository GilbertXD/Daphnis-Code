"""Normalize vendor web extensions at the Chat Completions boundary."""

import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from ..web_access import NativeWeb, source_url

logger = logging.getLogger(__name__)
WEB_CONTEXT = "web_context"
WEB_MESSAGE_FIELDS = ("web_sources", "web_activity", WEB_CONTEXT)
REASONING_PREFIX = "reasoning_prefix"
_MAX_WEB_CONTEXT_BYTES = 256 * 1024


def clear_client_fields(data: dict, key: str) -> None:
    choices = data.get("choices")
    if not isinstance(choices, list):
        return
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        choice.pop("web_event", None)
        choice.pop(REASONING_PREFIX, None)
        message = choice.get(key)
        if isinstance(message, dict):
            for field in WEB_MESSAGE_FIELDS:
                message.pop(field, None)
    if isinstance(usage := data.get("usage"), dict):
        usage.pop("web", None)


def citations(items: Any) -> list[dict[str, str]]:
    if not isinstance(items, list):
        return []
    links = {}
    for item in items[:30]:
        if isinstance(item, dict) and (url := source_url(item.get("url"))):
            title = item.get("title")
            links[url] = {"url": url, "title": title[:300] if isinstance(title, str) and title else url}
    return list(links.values())


def safe_message(message: dict, *, web: "WebCompatibility | None") -> dict:
    record = message.get(WEB_CONTEXT)
    clean = {name: value for name, value in message.items() if name not in WEB_MESSAGE_FIELDS}
    if message.get("role") != "assistant":
        return clean
    if (web and web.history_field
        and isinstance(record, dict) and record.get("protocol") == web.protocol
        and isinstance(record.get("value"), list)
    ):
        history = record["value"]
        clean[web.history_field] = history
        if (web.reasoning_prefix and not record.get("reasoning_tail")
            and isinstance(reasoning := clean.get("reasoning_content"), str)
        ):
            clean["reasoning_content"] = reasoning.removeprefix(web.reasoning_prefix(history))
    sources = [source["url"] for source in citations(message.get("web_sources")) if len(source["url"]) <= 512][:8]
    content = clean.get("content")
    if sources:
        note = "\n\n[Daphnis 联网记录 · 以下 URL 由服务端联网实际返回，来源内容需核对]\n" + json.dumps(sources)
        if isinstance(content, str) or content is None:
            clean["content"] = (content or "") + note
        elif isinstance(content, list):
            clean["content"] = [*content, {"type": "text", "text": note}]
    return clean


@dataclass(frozen=True)
class WebCompatibility:
    host: str
    search_tool: dict
    native_fee: int | None
    usage_fields: tuple[str, str, str | None, str | None]
    requires_activation: bool = False
    activation_hint: str | None = None
    blocked_mixed_thinking: tuple[str, ...] = ()
    mixed_hint: str | None = None
    request_validator: Callable[[dict], None] | None = None
    fetch_tool: dict | None = None
    protocol: str | None = None
    history_field: str | None = None
    activity: Callable[[Any], list[dict]] | None = None
    event: Callable[[dict], dict | None] | None = None
    reasoning_prefix: Callable[[list], str] | None = None
    annotation_key: str | None = None

    def accepts(self, base_url: Any, endpoint: Any) -> bool:
        if not isinstance(base_url, str) or endpoint != "chat/completions":
            return False
        try:
            url = urlsplit(base_url)
            return (url.scheme == "https" and url.hostname == self.host and url.port in (None, 443)
                    and url.username is None and url.password is None and not url.query and not url.fragment
                    and url.path.rstrip("/") in ("", "/v1"))
        except ValueError:
            return False

    def check_available(
        self,
        connection: Mapping[str, Any],
        *,
        thinking: str | None = None,
        has_functions: bool = False,
    ) -> str | None:
        if not (
            self.accepts(connection.get("base_url"), connection.get("endpoint_path", "chat/completions"))
            and (connection.get("api_key") or connection.get("auth_headers"))
        ):
            return "当前连接不是官方 HTTPS 接口或缺少密钥，无法使用原生联网"
        if self.requires_activation and connection.get("web_native") is not True:
            return self.activation_hint or "当前厂商连接尚未开启原生联网服务"
        if has_functions and thinking in self.blocked_mixed_thinking:
            return self.mixed_hint or "当前思考档位无法与本地工具共用原生联网"
        return None

    def available(self, connection: Mapping[str, Any]) -> bool:
        return self.check_available(connection) is None

    def validate_request(self, body: dict) -> None:
        if self.request_validator is not None:
            self.request_validator(body)

    def tools_for(self, native: NativeWeb) -> list[dict]:
        tools = []
        if native.search:
            tools.append(self.search_tool.copy())
        if native.fetch and self.fetch_tool is not None:
            tools.append(self.fetch_tool.copy())
        return tools

    def system_instruction(self, native: NativeWeb, *, local_fetch: bool) -> str:
        if not native.search:
            return ""
        instruction = (
            f"本请求的互联网搜索由模型服务端的 {self.search_tool['type']} 执行，"
            "本地函数清单只列客户端工具，不能用来判断联网是否可用。"
            "公开资料用服务端搜索，workspace_search、read_file、grep 只处理本地资料。"
            "已完成的联网调用及其来源可用于后续回答。"
        )
        if native.fetch:
            instruction += "本请求也提供服务端网页阅读。"
        elif local_fetch:
            instruction += "阅读指定公开网页用本地 web_fetch。"
        return instruction

    def request(self, body: dict, native: NativeWeb) -> None:
        if body.get("tool_choice") not in (None, "auto"):
            return
        tools = self.tools_for(native)
        if not tools:
            return
        body["tools"] = [*(body.get("tools") or ()), *tools]

    def response(self, data: dict, key: str) -> dict:
        usage = data.get("usage")
        if isinstance(usage, dict):
            section, search, fetch, pages = self.usage_fields
            value = usage.pop(section, None)
            if isinstance(value, dict):
                counts = {}
                for name, field in (("searches", search), ("fetches", fetch), ("pages", pages)):
                    if field and type(count := value.get(field)) is int and count >= 0:
                        counts[name] = count
                if counts:
                    usage["web"] = {**counts, "extra_fee": self.native_fee}
        choices = data.get("choices")
        if not isinstance(choices, list):
            return data
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            if key == "delta" and self.event and (event := self.event(choice)):
                choice["web_event"] = event
            message = choice.get(key)
            if not isinstance(message, dict):
                continue
            annotations = message.pop("annotations", None)
            if self.annotation_key and isinstance(annotations, list):
                annotations = [
                    item.get(self.annotation_key, item) for item in annotations if isinstance(item, dict)
                ]
            if sources := citations(annotations):
                message["web_sources"] = sources
            if self.history_field:
                history = message.pop(self.history_field, None)
                if isinstance(history, list) and history:
                    serialized = json.dumps(history, ensure_ascii=False, separators=(",", ":")).encode()
                    if len(serialized) <= _MAX_WEB_CONTEXT_BYTES:
                        message[WEB_CONTEXT] = {"protocol": self.protocol, "value": history}
                        if self.reasoning_prefix:
                            message[WEB_CONTEXT]["reasoning_tail"] = True
                    else:
                        logger.debug("跳过过大的原生联网上下文持久化（%s 字节）。", len(serialized))
                    if self.reasoning_prefix and key == "delta" and (prefix := self.reasoning_prefix(history)):
                        choice[REASONING_PREFIX] = prefix
                    if self.activity and (activity := self.activity(history)):
                        message["web_activity"] = activity
                        if "web_sources" not in message and (links := citations([
                            source for item in activity for source in item.get("sources", [])
                        ])):
                            message["web_sources"] = links
            if isinstance(error := message.pop("error_message", None), str) and error:
                warning = {"action": "search", "status": "failed", "error": error[:400]}
                choice["web_event"] = warning
                message.setdefault("web_activity", []).append(warning)
        return data
