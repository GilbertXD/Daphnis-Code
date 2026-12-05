"""Normalize vendor web extensions at the Chat Completions boundary."""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from ..web_access import NativeWeb, source_url

WEB_CONTEXT = "web_context"
WEB_MESSAGE_FIELDS = ("web_sources", "web_activity", WEB_CONTEXT)
REASONING_PREFIX = "reasoning_prefix"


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
    if sources and (isinstance(content, str) or content is None):
        clean["content"] = (content or "") + (
            "\n\n[Daphnis 联网记录 · 以下 URL 由服务端联网实际返回，来源内容需核对]\n" + json.dumps(sources)
        )
    return clean


@dataclass(frozen=True)
class WebCompatibility:
    host: str
    search_tool: dict
    native_fee: int | None
    usage_fields: tuple[str, str, str | None, str | None]
    requires_activation: bool = False
    mixed_requires_thinking: bool = False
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

    def available(self, connection: Mapping[str, Any]) -> bool:
        return bool(
            self.accepts(connection.get("base_url"), connection.get("endpoint_path", "chat/completions"))
            and (connection.get("api_key") or connection.get("auth_headers"))
            and (not self.requires_activation or connection.get("web_native") is True)
        )

    def request(self, body: dict, native: NativeWeb) -> None:
        if body.get("tool_choice") not in (None, "auto"):
            return
        tools = []
        if native.search:
            tools.append(self.search_tool.copy())
        if native.fetch and self.fetch_tool is not None:
            tools.append(self.fetch_tool.copy())
        if not tools:
            return

        body["tools"] = [*(body.get("tools") or ()), *tools]
        if native.search:
            instruction = (
                f"本请求的互联网搜索由模型服务端的 {self.search_tool['type']} 执行，"
                "本地函数清单只列客户端工具，不能用来判断联网是否可用。"
                "公开资料用服务端搜索，workspace_search、read_file、grep 只处理本地资料。"
                "已完成的联网调用及其来源可用于后续回答。"
            )
            if native.fetch:
                instruction += "本请求也提供服务端网页阅读。"
            elif any(tool.get("function", {}).get("name") == "web_fetch" for tool in body["tools"]):
                instruction += "阅读指定公开网页用本地 web_fetch。"
            messages = body.get("messages") or []
            if (messages and isinstance(messages[0], dict) and messages[0].get("role") == "system"
                and isinstance(messages[0].get("content"), str)
            ):
                messages[0]["content"] += "\n\n" + instruction
            else:
                body["messages"] = [{"role": "system", "content": instruction}, *messages]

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
                    message[WEB_CONTEXT] = {"protocol": self.protocol, "value": history}
                    if self.reasoning_prefix:
                        message[WEB_CONTEXT]["reasoning_tail"] = True
                        if key == "delta" and (prefix := self.reasoning_prefix(history)):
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
