"""DeepSeek Chat Completions protocol mappings."""

from typing import Any

from ..errors import ValidationError
from ..web_access import source_url
from .compatibility import Compatibility
from .deepseek_files import DeepSeekFiles
from .web_compatibility import WebCompatibility, citations


def _call(value: Any) -> dict | None:
    if not isinstance(value, dict) or not isinstance(action := value.get("action"), dict):
        return None
    raw = action.get("type")
    if raw not in ("search", "image_search", "open_page", "find_in_page", "read_link"):
        return None
    status = value.get("status")
    entry = {
        "action": "search" if raw in ("search", "image_search") else "fetch",
        "status": status if status in ("completed", "failed") else "running",
    }
    if isinstance(call_id := value.get("id"), str):
        entry["id"] = call_id[:150]
    if isinstance(error := value.get("error"), dict) and isinstance(code := error.get("code"), str):
        entry["error"] = code[:150]
    if isinstance(queries := action.get("queries"), list):
        entry["queries"] = [query[:250] for query in queries[:10] if isinstance(query, str)]
    if url := source_url(action.get("url")):
        entry["url"] = url
    if links := citations(value.get("sources")) or citations([value.get("page")]):
        entry["sources"] = links
    return entry


def _activity(value: Any) -> list[dict]:
    output = []
    for step in value[:30]:
        if isinstance(step, dict) and isinstance(calls := step.get("calls"), list):
            output.extend(result for call in calls[:30] if (result := _call(call)))
    return output[:30]


def _step_reasoning(value: list) -> str:
    return "".join(step["reasoning_content"] for step in value
                   if isinstance(step, dict) and isinstance(step.get("reasoning_content"), str))


def _event(choice: dict) -> dict | None:
    value = choice.pop("server_tool_event", None)
    if isinstance(value, dict) and value.get("type") in ("call_started", "call_completed"):
        return _call(value.get("call"))
    return None


def _validate_mixed_request(body: dict) -> None:
    if body.get("tools") and body.get("reasoning_effort") in ("none", "low"):
        raise ValidationError("DeepSeek native web search with function tools requires high/max thinking.")


COMPATIBILITY = Compatibility(
    field_mappings={
        "output_limit": "max_tokens",
        "thinking_mode": "reasoning_effort",
    },
    value_mappings={"thinking_mode": {"off": "none", "on": "high"}},
    content_part_mappings={"image_url": {"type": "image_url"}},
    web=WebCompatibility(
        host="api.deepseek.com",
        search_tool={"type": "deepseek_web_search"},
        fetch_tool={"type": "deepseek_read_url"},
        protocol="deepseek/chat-completions",
        history_field="server_tool_calls",
        native_fee=0,
        blocked_mixed_thinking=("off", "low"),
        mixed_hint="与本地工具共用 DeepSeek 原生联网时，请将思考档位设为 on、high 或 max",
        request_validator=_validate_mixed_request,
        usage_fields=("server_tool_use", "tool_search", "tool_fetch", None),
        activity=_activity,
        reasoning_prefix=_step_reasoning,
        annotation_key="url_citation",
        event=_event,
    ),
)

document_adapter = DeepSeekFiles
