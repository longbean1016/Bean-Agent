"""模型设置领域对象，不依赖 Web、数据库或厂商 SDK。"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from wire_api import WIRE_APIS


# 旧 adapter 标识只用于读取既有数据和配置，不再参与运行时策略选择。
LEGACY_ADAPTER_TO_REQUEST_PROFILE = {
    "generic_openai": "generic",
    "deepseek": "deepseek_reasoning",
    "qwen_dashscope": "qwen_thinking",
    "openai_reasoning": "openai_reasoning",
}
ADAPTER_IDS = frozenset(LEGACY_ADAPTER_TO_REQUEST_PROFILE)
# 能力路由复用 ``model_routes.scope``，不为每种能力增加重复的关系型列。
# primary 是主对话模型；其余能力没有独立覆盖时自动回退到 primary。
MODEL_CAPABILITIES = ("primary", "embedding", "vision")
INDEPENDENT_MODEL_CAPABILITIES = frozenset({"embedding", "vision"})
REASONING_EFFORT_ORDER = (
    "none", "enabled", "minimal", "low", "medium", "high", "xhigh", "max",
)
REASONING_EFFORTS = frozenset(REASONING_EFFORT_ORDER)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True, slots=True)
class ModelConnection:
    id: str
    name: str
    provider: str
    base_url: str
    secret_ref: str
    enabled: bool = True
    default_adapter: str = "generic_openai"
    wire_api: str = "chat_completions"
    template_id: str = ""
    provider_config_revision: int = 0
    revision: int = 1
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)

    def public_dict(
        self, *, has_api_key: bool, api_key_preview: str | None = None
    ) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "provider": self.provider,
            "base_url": self.base_url,
            "has_api_key": has_api_key,
            "api_key_preview": api_key_preview,
            "enabled": self.enabled,
            "default_adapter": self.default_adapter,
            "wire_api": self.wire_api,
            "template_id": self.template_id,
            "provider_config_revision": self.provider_config_revision,
            "revision": self.revision,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True, slots=True)
class ModelProfile:
    connection_id: str
    model_id: str
    display_name: str
    context_window: int | None = None
    max_output_tokens: int | None = None
    supports_tools: bool | None = None
    supports_vision: bool | None = None
    supports_reasoning: bool | None = None
    reasoning_options: tuple[str, ...] = ()
    adapter: str = "generic_openai"
    request_profile: str = "generic"
    metadata_source: str = "unknown"
    metadata_updated_at: str | None = None
    user_overrides: dict[str, Any] = field(default_factory=dict)
    available: bool = True
    revision: int = 1
    discovered_at: str = field(default_factory=utc_now)
    protocol: str = "chat_completions"
    capability_source: str = "unknown"
    capability_confidence: str = "low"
    capabilities_json: dict[str, Any] = field(default_factory=dict)
    source: str = "personal"
    enabled: bool = True

    @property
    def route_key(self) -> str:
        return f"{self.connection_id}:{self.model_id}"

    def with_overrides(self, overrides: dict[str, Any]) -> ModelProfile:
        allowed = {
            "display_name", "context_window", "max_output_tokens",
            "supports_tools", "supports_vision", "supports_reasoning",
            "reasoning_options", "adapter", "enabled",
            "protocol", "capabilities_json", "prompt_cache",
        }
        values = {key: value for key, value in overrides.items() if key in allowed}
        if "reasoning_options" in values:
            values["reasoning_options"] = tuple(values["reasoning_options"] or ())
        capabilities = dict(self.capabilities_json)
        raw_capabilities = values.pop("capabilities_json", None)
        if isinstance(raw_capabilities, dict):
            # 编辑器提交的是完整高级能力对象，替换而不是增量合并，删除的键才会真正失效。
            capabilities = dict(raw_capabilities)
        prompt_cache = values.pop("prompt_cache", None)
        if isinstance(prompt_cache, dict):
            capabilities["prompt_cache"] = dict(prompt_cache)
        if capabilities != self.capabilities_json:
            values["capabilities_json"] = capabilities
        return replace(self, **values, user_overrides=dict(overrides))

    def public_dict(self) -> dict[str, Any]:
        return {
            "connection_id": self.connection_id,
            "model_id": self.model_id,
            "display_name": self.display_name,
            "context_window": self.context_window,
            "max_output_tokens": self.max_output_tokens,
            "supports_tools": self.supports_tools,
            "supports_vision": self.supports_vision,
            "supports_reasoning": self.supports_reasoning,
            "reasoning_options": list(self.reasoning_options),
            "adapter": self.adapter,
            "request_profile": self.request_profile,
            "metadata_source": self.metadata_source,
            "metadata_updated_at": self.metadata_updated_at,
            "user_overrides": dict(self.user_overrides),
            "available": self.available,
            "revision": self.revision,
            "discovered_at": self.discovered_at,
            "protocol": self.protocol,
            "capability_source": self.capability_source,
            "capability_confidence": self.capability_confidence,
            "capabilities_json": dict(self.capabilities_json),
            "source": self.source,
            "enabled": self.enabled,
        }


@dataclass(frozen=True, slots=True)
class DiscoveryRun:
    connection_id: str
    requested_url: str
    status: str
    model_count: int = 0
    response_hash: str | None = None
    error_message: str | None = None
    discovered_at: str = field(default_factory=utc_now)
    id: str = field(default_factory=lambda: uuid4().hex)

    def public_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "connection_id": self.connection_id,
            "requested_url": self.requested_url,
            "status": self.status,
            "model_count": self.model_count,
            "response_hash": self.response_hash,
            "error_message": self.error_message,
            "discovered_at": self.discovered_at,
        }


@dataclass(frozen=True, slots=True)
class CapabilityProbe:
    connection_id: str
    model_id: str
    probe_type: str
    requested_effort: str | None = None
    effective_effort: str | None = None
    protocol: str | None = None
    response_reasoning_field: str | None = None
    status: str = "unknown"
    error_message: str | None = None
    checked_at: str = field(default_factory=utc_now)
    id: str = field(default_factory=lambda: uuid4().hex)

    def public_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "connection_id": self.connection_id,
            "model_id": self.model_id,
            "probe_type": self.probe_type,
            "requested_effort": self.requested_effort,
            "effective_effort": self.effective_effort,
            "protocol": self.protocol,
            "response_reasoning_field": self.response_reasoning_field,
            "status": self.status,
            "error_message": self.error_message,
            "checked_at": self.checked_at,
        }


@dataclass(frozen=True, slots=True)
class ModelRoute:
    connection_id: str
    model_id: str
    reasoning_effort: str | None = None

    def public_dict(self) -> dict[str, Any]:
        return {
            "connection_id": self.connection_id,
            "model_id": self.model_id,
            "reasoning_effort": self.reasoning_effort,
        }


__all__ = [
    "ADAPTER_IDS",
    "LEGACY_ADAPTER_TO_REQUEST_PROFILE",
    "WIRE_APIS",
    "MODEL_CAPABILITIES",
    "INDEPENDENT_MODEL_CAPABILITIES",
    "REASONING_EFFORT_ORDER",
    "REASONING_EFFORTS",
    "ModelConnection",
    "ModelProfile",
    "ModelRoute",
    "DiscoveryRun",
    "CapabilityProbe",
    "utc_now",
]
