"""模型请求 Profile 的领域定义与兼容映射。"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from agent.provider_profile import RequestProfileDefinition
from model_settings.models import ModelProfile


# 内置 Profile 是运行时唯一的行为事实源，不再引用厂商策略类。
BUILTIN_REQUEST_PROFILES: tuple[RequestProfileDefinition, ...] = (
    RequestProfileDefinition("generic"),
    RequestProfileDefinition(
        "deepseek_reasoning",
        semantic_revision=2,
        response_reasoning_paths=(
            "reasoning_content",
            "reasoning",
            "thinking_content",
            "reasoning_details",
        ),
        thinking_parameter="thinking.type",
        thinking_enabled_value="enabled",
        thinking_disabled_value="disabled",
        reasoning_effort_parameter="reasoning_effort",
        reasoning_effort_location="request",
        normalize_effort_map={"medium": "high", "xhigh": "max"},
        drop_extra_body_keys=("enable_thinking", "thinking", "reasoning_effort"),
        fill_tool_call_content=False,
        strip_image_blocks=True,
        keep_reasoning_content=True,
        ensure_tool_reasoning_content=True,
        stream_include_usage=True,
        thinking_requested_when_effort_present=True,
    ),
    RequestProfileDefinition(
        "qwen_thinking",
        semantic_revision=2,
        response_reasoning_paths=("reasoning_content",),
        thinking_parameter="enable_thinking",
        thinking_enabled_value=True,
        thinking_disabled_value=False,
        reasoning_effort_parameter="reasoning_effort",
        reasoning_effort_location="request",
        drop_extra_body_keys=("enable_thinking", "thinking", "reasoning_effort"),
    ),
    RequestProfileDefinition(
        "openai_reasoning",
        semantic_revision=2,
        response_reasoning_paths=("reasoning_content", "reasoning", "thinking_content"),
        reasoning_effort_parameter="reasoning_effort",
        reasoning_effort_location="request",
        drop_extra_body_keys=("enable_thinking", "thinking", "reasoning_effort"),
        token_limit_parameter="max_completion_tokens",
        send_reasoning_effort_none=True,
    ),
)
BUILTIN_REQUEST_PROFILE_MAP = {profile.profile_id: profile for profile in BUILTIN_REQUEST_PROFILES}
LEGACY_ADAPTER_TO_REQUEST_PROFILE = {
    "generic_openai": "generic",
    "deepseek": "deepseek_reasoning",
    "qwen_dashscope": "qwen_thinking",
    "openai_reasoning": "openai_reasoning",
}
REQUEST_PROFILE_TO_LEGACY_ADAPTER = {
    profile: adapter for adapter, profile in LEGACY_ADAPTER_TO_REQUEST_PROFILE.items()
}


def normalize_request_profile(value: Any, fallback_adapter: str = "generic_openai") -> str:
    text = str(value or "").strip()
    if text in BUILTIN_REQUEST_PROFILE_MAP:
        return text
    if text in LEGACY_ADAPTER_TO_REQUEST_PROFILE:
        return LEGACY_ADAPTER_TO_REQUEST_PROFILE[text]
    return LEGACY_ADAPTER_TO_REQUEST_PROFILE.get(fallback_adapter, "generic")


def apply_request_profile_definition(
    profile: ModelProfile, definition: RequestProfileDefinition
) -> ModelProfile:
    """把解析后的 Profile 快照附着到模型，运行时不再重新猜测厂商语义。"""

    capabilities = dict(profile.capabilities_json)
    capabilities["request_profile_definition"] = definition.to_dict()
    return replace(
        profile,
        request_profile=definition.profile_id,
        adapter=REQUEST_PROFILE_TO_LEGACY_ADAPTER.get(
            definition.profile_id, profile.adapter
        ),
        capabilities_json=capabilities,
    )


__all__ = [
    "BUILTIN_REQUEST_PROFILES",
    "BUILTIN_REQUEST_PROFILE_MAP",
    "LEGACY_ADAPTER_TO_REQUEST_PROFILE",
    "REQUEST_PROFILE_TO_LEGACY_ADAPTER",
    "RequestProfileDefinition",
    "apply_request_profile_definition",
    "normalize_request_profile",
]
