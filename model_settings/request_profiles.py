"""模型请求 Profile 的领域定义与兼容映射。"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from model_settings.models import ADAPTER_IDS, ModelProfile
from wire_api import WIRE_APIS


@dataclass(frozen=True, slots=True)
class RequestProfileDefinition:
    profile_id: str
    strategy: str = "generic_openai"
    extra_body: dict[str, Any] = field(default_factory=dict)
    response_reasoning_paths: tuple[str, ...] = ()
    allowed_wire_apis: tuple[str, ...] = tuple(sorted(WIRE_APIS))
    semantic_revision: int = 1
    thinking_parameter: str | None = None
    thinking_enabled_value: Any = None
    thinking_disabled_value: Any = None
    reasoning_effort_parameter: str | None = None
    reasoning_effort_map: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "strategy": self.strategy,
            "extra_body": dict(self.extra_body),
            "response_reasoning_paths": list(self.response_reasoning_paths),
            "allowed_wire_apis": list(self.allowed_wire_apis),
            "semantic_revision": self.semantic_revision,
            "thinking_parameter": self.thinking_parameter,
            "thinking_enabled_value": self.thinking_enabled_value,
            "thinking_disabled_value": self.thinking_disabled_value,
            "reasoning_effort_parameter": self.reasoning_effort_parameter,
            "reasoning_effort_map": dict(self.reasoning_effort_map),
        }


# 内置 Profile 只承接历史适配器语义；新差异优先通过配置定义扩展。
BUILTIN_REQUEST_PROFILES: tuple[RequestProfileDefinition, ...] = (
    RequestProfileDefinition("generic", "generic_openai"),
    RequestProfileDefinition("deepseek_reasoning", "deepseek"),
    RequestProfileDefinition("qwen_thinking", "qwen_dashscope"),
    RequestProfileDefinition("openai_reasoning", "openai_reasoning"),
)
BUILTIN_REQUEST_PROFILE_MAP = {profile.profile_id: profile for profile in BUILTIN_REQUEST_PROFILES}
LEGACY_ADAPTER_TO_REQUEST_PROFILE = {
    profile.strategy: profile.profile_id for profile in BUILTIN_REQUEST_PROFILES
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
        adapter=definition.strategy,
        capabilities_json=capabilities,
    )


__all__ = [
    "BUILTIN_REQUEST_PROFILES",
    "BUILTIN_REQUEST_PROFILE_MAP",
    "LEGACY_ADAPTER_TO_REQUEST_PROFILE",
    "RequestProfileDefinition",
    "apply_request_profile_definition",
    "normalize_request_profile",
]
