"""协议无关的模型请求 Profile 定义。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from wire_api import WIRE_APIS


@dataclass(frozen=True, slots=True)
class RequestProfileDefinition:
    """描述模型请求差异的完整声明。

    Profile 只表达参数和消息语义，不选择 Wire API 适配器，也不包含厂商代码分支。
    """

    profile_id: str
    extra_body: dict[str, Any] = field(default_factory=dict)
    response_reasoning_paths: tuple[str, ...] = ()
    allowed_wire_apis: tuple[str, ...] = tuple(sorted(WIRE_APIS))
    semantic_revision: int = 1
    thinking_parameter: str | None = None
    thinking_enabled_value: Any = None
    thinking_disabled_value: Any = None
    reasoning_effort_parameter: str | None = None
    reasoning_effort_map: dict[str, Any] = field(default_factory=dict)
    reasoning_effort_location: str = "extra_body"
    normalize_effort_map: dict[str, str] = field(default_factory=dict)
    drop_extra_body_keys: tuple[str, ...] = ()
    fill_tool_call_content: bool = True
    strip_image_blocks: bool = False
    keep_reasoning_content: bool = False
    ensure_tool_reasoning_content: bool = False
    tool_reasoning_field: str = "reasoning_content"
    token_limit_parameter: str = "max_tokens"
    stream_include_usage: bool = False
    send_reasoning_effort_none: bool = False
    thinking_requested_when_effort_present: bool = False

    @classmethod
    def from_dict(
        cls,
        value: dict[str, Any],
        *,
        fallback_profile_id: str = "generic",
    ) -> "RequestProfileDefinition":
        """从持久化快照构造定义，忽略已经废弃的 adapter/strategy 字段。"""

        raw_paths = value.get("response_reasoning_paths") or ()
        raw_apis = value.get("allowed_wire_apis") or tuple(sorted(WIRE_APIS))
        return cls(
            profile_id=str(value.get("profile_id") or fallback_profile_id),
            extra_body=dict(value.get("extra_body") or {}),
            response_reasoning_paths=tuple(str(item) for item in raw_paths),
            allowed_wire_apis=tuple(str(item) for item in raw_apis),
            semantic_revision=int(value.get("semantic_revision") or 1),
            thinking_parameter=(
                str(value["thinking_parameter"])
                if value.get("thinking_parameter") is not None
                else None
            ),
            thinking_enabled_value=value.get("thinking_enabled_value"),
            thinking_disabled_value=value.get("thinking_disabled_value"),
            reasoning_effort_parameter=(
                str(value["reasoning_effort_parameter"])
                if value.get("reasoning_effort_parameter") is not None
                else None
            ),
            reasoning_effort_map=dict(value.get("reasoning_effort_map") or {}),
            reasoning_effort_location=str(
                value.get("reasoning_effort_location") or "extra_body"
            ),
            normalize_effort_map={
                str(key): str(item)
                for key, item in dict(value.get("normalize_effort_map") or {}).items()
            },
            drop_extra_body_keys=tuple(
                str(item) for item in (value.get("drop_extra_body_keys") or ())
            ),
            fill_tool_call_content=bool(value.get("fill_tool_call_content", True)),
            strip_image_blocks=bool(value.get("strip_image_blocks", False)),
            keep_reasoning_content=bool(value.get("keep_reasoning_content", False)),
            ensure_tool_reasoning_content=bool(
                value.get("ensure_tool_reasoning_content", False)
            ),
            tool_reasoning_field=str(
                value.get("tool_reasoning_field") or "reasoning_content"
            ),
            token_limit_parameter=str(
                value.get("token_limit_parameter") or "max_tokens"
            ),
            stream_include_usage=bool(value.get("stream_include_usage", False)),
            send_reasoning_effort_none=bool(
                value.get("send_reasoning_effort_none", False)
            ),
            thinking_requested_when_effort_present=bool(
                value.get("thinking_requested_when_effort_present", False)
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "extra_body": dict(self.extra_body),
            "response_reasoning_paths": list(self.response_reasoning_paths),
            "allowed_wire_apis": list(self.allowed_wire_apis),
            "semantic_revision": self.semantic_revision,
            "thinking_parameter": self.thinking_parameter,
            "thinking_enabled_value": self.thinking_enabled_value,
            "thinking_disabled_value": self.thinking_disabled_value,
            "reasoning_effort_parameter": self.reasoning_effort_parameter,
            "reasoning_effort_map": dict(self.reasoning_effort_map),
            "reasoning_effort_location": self.reasoning_effort_location,
            "normalize_effort_map": dict(self.normalize_effort_map),
            "drop_extra_body_keys": list(self.drop_extra_body_keys),
            "fill_tool_call_content": self.fill_tool_call_content,
            "strip_image_blocks": self.strip_image_blocks,
            "keep_reasoning_content": self.keep_reasoning_content,
            "ensure_tool_reasoning_content": self.ensure_tool_reasoning_content,
            "tool_reasoning_field": self.tool_reasoning_field,
            "token_limit_parameter": self.token_limit_parameter,
            "stream_include_usage": self.stream_include_usage,
            "send_reasoning_effort_none": self.send_reasoning_effort_none,
            "thinking_requested_when_effort_present": self.thinking_requested_when_effort_present,
        }


GENERIC_REQUEST_PROFILE = RequestProfileDefinition(
    "generic",
    # 通用兼容链无法安全解释厂商私有 thinking 别名，必须显式丢弃；
    # 专用 Profile 会先把它们归一化，再写入自己的协议字段。
    drop_extra_body_keys=("enable_thinking", "thinking", "reasoning_effort"),
)


__all__ = ["GENERIC_REQUEST_PROFILE", "RequestProfileDefinition"]
