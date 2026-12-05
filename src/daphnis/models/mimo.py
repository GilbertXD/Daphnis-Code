"""MiMo Chat Completions request mappings."""

from .compatibility import Compatibility
from .web_compatibility import WebCompatibility

COMPATIBILITY = Compatibility(
    field_mappings={
        "output_limit": "max_completion_tokens",
        "thinking_mode": "thinking",
    },
    value_mappings={
        "thinking_mode": {
            "off": {"type": "disabled"},
            "on": {"type": "enabled"},
        },
    },
    content_part_mappings={"image_url": {"type": "image_url"}},
    web=WebCompatibility(
        host="api.xiaomimimo.com",
        search_tool={"type": "web_search", "max_keyword": 3},
        native_fee=None,
        requires_activation=True,
        activation_hint="请先在 MiMo 控制台开通联网服务，并在 .env 配置 MIMO_NATIVE_WEB_SEARCH=1",
        usage_fields=("web_search_usage", "tool_usage", None, "page_usage"),
    ),
)
