"""Internal tool placeholders stored alongside their assistant calls."""

import json
from typing import Any

from .messages import Messages

TOOL_STATE = "daphnis_tool_state"
TOOL_SCOPE = "daphnis_tool_scope"
PENDING = "PENDING"
RUNNING = "RUNNING"
TERMINATED_SKIP_MESSAGE = "任务已终止，工具未执行。"
EXECUTION_RESULT_UNKNOWN = "execution_result_unknown"
EXECUTION_SKIPPED = "execution_skipped"
_RECOVERY_SOURCE = "daphnis_recovery"
WORKSPACE_SEARCH = "workspace_search"


def canonical_tool_name(name: str) -> str:
    """Translate the previous workspace search identifiers in saved state."""
    return WORKSPACE_SEARCH if name in ("search", "daphnis_workspace_search") else name


def restore_tool_names(messages: list[dict[str, Any]]) -> None:
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        if not isinstance(calls := message.get("tool_calls"), list):
            continue
        for call in calls:
            if (isinstance(call, dict) and isinstance(function := call.get("function"), dict)
                and isinstance(name := function.get("name"), str)
            ):
                function["name"] = canonical_tool_name(name)


def _recovery_result(code: str, message: str) -> str:
    return json.dumps({
        "ok": False,
        "source": _RECOVERY_SOURCE,
        "error": {"code": code, "message": message},
    }, ensure_ascii=False)


def recovery_error_code(content: Any) -> str | None:
    if not isinstance(content, str) or _RECOVERY_SOURCE not in content:
        return None
    try:
        value = json.loads(content)
    except (ValueError, RecursionError):
        return None
    if (
        isinstance(value, dict)
        and value.get("source") == _RECOVERY_SOURCE
        and isinstance(error := value.get("error"), dict)
        and (code := error.get("code")) in (EXECUTION_RESULT_UNKNOWN, EXECUTION_SKIPPED)
    ):
        return code
    return None


def resolve_tool_placeholders(
    messages: list[dict[str, Any]], indices: dict[str, int], *, terminate: bool,
) -> tuple[list[dict[str, Any]], bool]:
    """Record unknown results and skip pending calls when execution is unsafe."""
    unknown = any(
        messages[index].get(TOOL_STATE) == RUNNING
        or recovery_error_code(messages[index].get("content")) == EXECUTION_RESULT_UNKNOWN
        for index in indices.values()
    )
    for call_id, index in indices.items():
        state = messages[index].get(TOOL_STATE)
        if state == RUNNING:
            content = _recovery_result(EXECUTION_RESULT_UNKNOWN, "执行中断，工具可能已经产生副作用，请检查实际环境。")
        elif state == PENDING and (terminate or unknown):
            content = _recovery_result(
                EXECUTION_SKIPPED,
                TERMINATED_SKIP_MESSAGE if terminate else "前序工具结果未知，此工具未执行，需要重新规划。",
            )
        else:
            continue
        messages = update_tool_result(messages, index, call_id, content=content)
    return messages, unknown


def stage_tool_group(
    history: Messages, assistant: dict[str, Any], *, scopes: dict[str, str | None] | None = None,
) -> Messages:
    group = Messages(history.snapshot())
    group.add(assistant)
    for call in assistant["tool_calls"]:
        extra = {TOOL_STATE: PENDING}
        if scopes and (scope := scopes.get(call["id"])):
            extra[TOOL_SCOPE] = scope
        group.add_tool_result(tool_call_id=call["id"], content=None, extra=extra)
    return group


def update_tool_result(
    messages: list[dict[str, Any]], index: int, call_id: str, *, content: str | None = None,
) -> list[dict[str, Any]]:
    """Copy the snapshot and advance exactly one unfinished result."""
    current = messages[index]
    allowed = (PENDING,) if content is None else (PENDING, RUNNING)
    if (
        current["role"] != "tool"
        or current.get("tool_call_id") != call_id
        or current.get(TOOL_STATE) not in allowed
    ):
        raise ValueError(f"Invalid state transition for tool call {call_id!r}.")
    result = {"role": "tool", "tool_call_id": call_id, "content": content}
    if content is None:
        result[TOOL_STATE] = RUNNING
    snapshot = messages.copy()
    snapshot[index] = result
    return snapshot


def interrupted_tool_group(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]] | None:
    """Locate and validate the trailing group containing internal placeholders."""
    unfinished = {index for index, message in enumerate(messages) if TOOL_STATE in message}
    if not unfinished:
        return None
    start = len(messages) - 1
    while start >= 0 and messages[start]["role"] == "tool":
        start -= 1
    if start < 0 or messages[start]["role"] != "assistant" or min(unfinished) <= start:
        raise ValueError("Tool placeholders must belong to the last assistant tool group.")
    calls = messages[start].get("tool_calls")
    if not isinstance(calls, list) or len(calls) != len(messages) - start - 1:
        raise ValueError("Interrupted tool group has mismatched calls and results.")
    indices = {}
    for index, call in enumerate(calls, start=start + 1):
        result = messages[index]
        call_id = call.get("id") if isinstance(call, dict) else None
        state = result.get(TOOL_STATE)
        if (
            not isinstance(call_id, str) or not call_id.strip() or call_id in indices
            or result.get("tool_call_id") != call_id
        ):
            raise ValueError("Invalid tool result in interrupted tool group.")
        content = result.get("content")
        if index in unfinished:
            if state not in (PENDING, RUNNING) or content is not None:
                raise ValueError("Invalid unfinished tool result.")
        elif not isinstance(content, (str, list)):
            raise ValueError("Invalid finished tool result.")
        indices[call_id] = index
    return calls, indices
