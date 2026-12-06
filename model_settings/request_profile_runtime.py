"""把模型请求 Profile 组合成运行时 Provider 策略。"""

from __future__ import annotations

from typing import Any

from agent.provider import ProviderStrategy
from model_settings.adapters import AdapterRegistry
from model_settings.models import ModelProfile
from model_settings.request_profiles import BUILTIN_REQUEST_PROFILE_MAP, RequestProfileDefinition


class ConfiguredRequestProfileStrategy(ProviderStrategy):
    """在不改变协议适配器的前提下应用模型级请求和响应映射。"""

    def __init__(self, base: ProviderStrategy, definition: RequestProfileDefinition) -> None:
        self._base = base
        self.definition = definition

    def normalize_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return self._base.normalize_messages(messages)

    def normalize_effort(self, model_id: str, requested_effort: str | None) -> str | None:
        return self._base.normalize_effort(model_id, requested_effort)

    def build_request(
        self,
        request: dict[str, Any],
        extra_body: dict[str, Any] | None = None,
        *,
        model_id: str = "",
        disable_thinking: bool = False,
    ) -> dict[str, Any]:
        built = self._base.build_request(
            request,
            extra_body,
            model_id=model_id,
            disable_thinking=disable_thinking,
        )
        body = dict(built.get("extra_body") or {})
        reasoning_effort = body.get("reasoning_effort")
        if reasoning_effort is None:
            reasoning_effort = built.get("reasoning_effort")
        if self.definition.thinking_parameter and reasoning_effort is not None:
            thinking_enabled = str(reasoning_effort).strip().lower() != "none"
            _set_path(
                body,
                self.definition.thinking_parameter,
                self.definition.thinking_enabled_value
                if thinking_enabled
                else self.definition.thinking_disabled_value,
            )
        if self.definition.reasoning_effort_parameter and reasoning_effort is not None:
            _set_path(
                body,
                self.definition.reasoning_effort_parameter,
                self.definition.reasoning_effort_map.get(
                    str(reasoning_effort), reasoning_effort
                ),
            )
            if self.definition.reasoning_effort_parameter != "reasoning_effort":
                built.pop("reasoning_effort", None)
                body.pop("reasoning_effort", None)
        # 调用路由和探测器生成的字段优先，Profile 只提供稳定默认值。
        for key, value in self.definition.extra_body.items():
            body.setdefault(key, value)
        if body:
            built["extra_body"] = body
        return built

    def apply_protocol_body(
        self,
        protocol: str,
        body: dict[str, Any],
        *,
        source_extra_body: dict[str, Any],
        model_id: str,
        disable_thinking: bool,
    ) -> dict[str, Any]:
        if disable_thinking:
            return body
        # 统一档位优先取调用方原始值，其次取协议适配器转换后的值；
        # 一旦写入新的 effort 路径，就移除旧字段，避免同时发送两套语义。
        requested_effort = source_extra_body.get("reasoning_effort")
        if requested_effort is None:
            current_reasoning = body.get("reasoning")
            if isinstance(current_reasoning, dict):
                requested_effort = current_reasoning.get("effort")
        if requested_effort is None:
            requested_effort = body.get("reasoning_effort")
        if self.definition.thinking_parameter and requested_effort is not None:
            if self.definition.thinking_parameter != "thinking.type":
                body.pop("thinking", None)
            _set_path(
                body,
                self.definition.thinking_parameter,
                self.definition.thinking_enabled_value
                if str(requested_effort).strip().lower() != "none"
                else self.definition.thinking_disabled_value,
            )
        if self.definition.reasoning_effort_parameter and requested_effort is not None:
            if self.definition.reasoning_effort_parameter != "reasoning.effort":
                body.pop("reasoning", None)
            _set_path(
                body,
                self.definition.reasoning_effort_parameter,
                self.definition.reasoning_effort_map.get(
                    str(requested_effort), requested_effort
                ),
            )
        for key, value in self.definition.extra_body.items():
            body.setdefault(key, value)
        return body

    def extract_protocol_reasoning(self, protocol: str, payload: Any) -> str | None:
        for path in self.definition.response_reasoning_paths:
            value = _get_path(payload, path)
            if value is not None and str(value).strip():
                return str(value)
        return None

    def extract_message(
        self,
        message: Any,
        content: str | None,
    ) -> tuple[str | None, str | None, dict[str, Any]]:
        extracted_content, thinking, fields = self._base.extract_message(message, content)
        if thinking is None:
            for path in self.definition.response_reasoning_paths:
                value = _get_path(message, path)
                if value is None:
                    continue
                thinking = str(value)
                fields = {**fields, "reasoning_content": thinking}
                break
        return extracted_content, thinking, fields

    def provider_fields_for_tool_call(
        self,
        fields: dict[str, Any],
        request: dict[str, Any],
    ) -> dict[str, Any]:
        return self._base.provider_fields_for_tool_call(fields, request)

    def prepare_stream_request(self, request: dict[str, Any]) -> dict[str, Any]:
        return self._base.prepare_stream_request(request)


class RequestProfileRegistry:
    def __init__(self, adapters: AdapterRegistry | None = None) -> None:
        self._adapters = adapters or AdapterRegistry()

    def create(self, profile: ModelProfile) -> ConfiguredRequestProfileStrategy:
        definition = self._definition(profile)
        return ConfiguredRequestProfileStrategy(
            self._adapters.create(definition.strategy), definition
        )

    def _definition(self, profile: ModelProfile) -> RequestProfileDefinition:
        raw = profile.capabilities_json.get("request_profile_definition")
        if isinstance(raw, dict):
            return RequestProfileDefinition(
                profile_id=str(raw.get("profile_id") or profile.request_profile),
                strategy=str(raw.get("strategy") or "generic_openai"),
                extra_body=dict(raw.get("extra_body") or {}),
                response_reasoning_paths=tuple(raw.get("response_reasoning_paths") or ()),
                allowed_wire_apis=tuple(raw.get("allowed_wire_apis") or ()),
                semantic_revision=int(raw.get("semantic_revision") or 1),
                thinking_parameter=(
                    str(raw["thinking_parameter"])
                    if raw.get("thinking_parameter") is not None else None
                ),
                thinking_enabled_value=raw.get("thinking_enabled_value"),
                thinking_disabled_value=raw.get("thinking_disabled_value"),
                reasoning_effort_parameter=(
                    str(raw["reasoning_effort_parameter"])
                    if raw.get("reasoning_effort_parameter") is not None else None
                ),
                reasoning_effort_map=dict(raw.get("reasoning_effort_map") or {}),
            )
        return BUILTIN_REQUEST_PROFILE_MAP.get(
            profile.request_profile,
            BUILTIN_REQUEST_PROFILE_MAP["generic"],
        )


def _set_path(value: dict[str, Any], path: str, assigned: Any) -> None:
    if assigned is None or not path:
        return
    current = value
    parts = path.split(".")
    for part in parts[:-1]:
        child = current.get(part)
        if not isinstance(child, dict):
            child = {}
            current[part] = child
        current = child
    current[parts[-1]] = assigned


def _get_path(value: Any, path: str) -> Any:
    current = value
    for part in path.split("."):
        if isinstance(current, dict):
            current = current.get(part)
        elif isinstance(current, (list, tuple)) and part.isdigit():
            index = int(part)
            current = current[index] if index < len(current) else None
        else:
            current = getattr(current, part, None)
        if current is None:
            return None
    return current


__all__ = ["ConfiguredRequestProfileStrategy", "RequestProfileRegistry"]
