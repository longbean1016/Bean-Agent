"""按冻结模型路由管理 Provider 生命周期。"""

from __future__ import annotations

import asyncio
import hashlib
import json
from urllib.parse import urlsplit
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Any

from agent.config_models import LLMConfig
from agent.model_capabilities import resolve_context_window
from agent.provider import LLMProvider, supported_wire_apis
from agent.provider_cache import (
    ProviderCachePolicy,
    resolve_provider_cache_policy,
)
from agent.tool_schema_plan import ToolSchemaPolicy, resolve_tool_schema_policy
from model_settings.request_profile_runtime import RequestProfileRegistry
from model_settings.models import CapabilityProbe, ModelConnection, ModelProfile, ModelRoute
from model_settings.secrets import SecretStore
from model_settings.service import ModelSettingsService, ModelSettingsValidationError
from model_settings.store import ModelSettingsStore


_PROVIDER_LABEL_SUFFIXES: tuple[tuple[str, str], ...] = (
    (".open-design.ai", "opendesign"),
    ("api.deepseek.com", "deepseek"),
    ("api.openai.com", "openai"),
    ("api.anthropic.com", "anthropic"),
    ("dashscope.aliyuncs.com", "dashscope"),
    ("open.bigmodel.cn", "zhipu"),
    ("api.moonshot.cn", "moonshot"),
)


def provider_label_from_url(base_url: str) -> str:
    """从连接 URL 推导稳定的观测 Provider 标签，不参与请求路由。"""

    try:
        hostname = (urlsplit(str(base_url or "")).hostname or "").lower()
    except ValueError:
        hostname = ""
    if not hostname:
        return ""
    for suffix, label in _PROVIDER_LABEL_SUFFIXES:
        if hostname == suffix.lstrip(".") or hostname.endswith(suffix):
            return label
    return hostname



@dataclass(frozen=True, slots=True)
class FrozenModelRoute:
    connection_id: str
    connection_revision: int
    model_id: str
    model_revision: int
    adapter: str
    request_profile: str
    reasoning_effort: str | None
    effective_reasoning_effort: str | None
    runtime_id: str
    provider_key: str
    lease_key: str
    prompt_cache_policy: ProviderCachePolicy
    tool_schema_policy: ToolSchemaPolicy
    connection_name: str = ""
    model_display_name: str = ""

    def metadata(self) -> dict[str, Any]:
        """只返回可进入消息 metadata 的公开路由事实。"""

        metadata = {
            "connection_id": self.connection_id,
            "connection_revision": self.connection_revision,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "adapter": self.adapter,
            "request_profile": self.request_profile,
            "reasoning_effort": self.reasoning_effort,
            "effective_reasoning_effort": self.effective_reasoning_effort,
            "model_runtime_id": self.runtime_id,
            "lease_key": self.lease_key,
            "prompt_cache_policy": self.prompt_cache_policy.to_dict(),
            "tool_schema_policy": self.tool_schema_policy.to_dict(),
        }
        if self.connection_name:
            metadata["connection_name"] = self.connection_name
        if self.model_display_name:
            metadata["model_display_name"] = self.model_display_name
        return metadata


@dataclass(frozen=True, slots=True)
class ProviderLease:
    provider: Any
    route: FrozenModelRoute


class ModelInvocationTestError(RuntimeError):
    def __init__(self, message: str, *, code: str, status_code: int) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class ProviderManager:
    """Provider 客户端的唯一所有者；密钥不离开本模块。"""

    def __init__(
        self,
        store: ModelSettingsStore,
        secrets: SecretStore,
        request_profiles: RequestProfileRegistry,
        legacy_config: LLMConfig,
    ) -> None:
        self._store = store
        self._secrets = secrets
        self._request_profiles = request_profiles
        self._legacy_config = legacy_config
        self._providers: dict[str, Any] = {}
        self._routes: dict[str, FrozenModelRoute] = {}
        self._active: dict[str, int] = {}
        self._lock = asyncio.Lock()
        self._closed = False

    def freeze(
        self,
        settings: ModelSettingsService,
        *,
        session_key: str,
        requested: ModelRoute | None,
    ) -> FrozenModelRoute:
        route = requested or settings.get_route(session_key)
        if route is None:
            raise ModelSettingsValidationError("尚未配置默认模型")
        # 冻结前统一走 Service 校验，但消息发送不改变已保存的默认路由。
        connection, profile = self._validated(route)
        strategy = self._request_profiles.create(profile)
        effective_effort = strategy.normalize_effort(profile.model_id, route.reasoning_effort)
        # Profile 语义 revision 必须进入 Provider 和 lease 身份：参数映射变化后，
        # 旧 Provider 缓存与未完成请求不能继续复用旧请求语义。
        key = ":".join((
            connection.id, str(connection.revision), profile.model_id,
            str(profile.revision), profile.request_profile,
            str(strategy.definition.semantic_revision), route.reasoning_effort or "",
        ))
        runtime_id = f"{connection.id}:{connection.revision}:{profile.model_id}:{profile.revision}"
        # Provider 客户端可跨会话复用，但缓存策略和 lease 必须按会话冻结；
        # 两者用同一个键保存会让后一次 freeze 覆盖前一会话的 cache key。
        prompt_cache_policy = resolve_provider_cache_policy(
            profile,
            session_key=session_key,
        )
        policy_identity = json.dumps(
            prompt_cache_policy.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        lease_key = hashlib.sha256(
            f"{key}\0{policy_identity}".encode("utf-8")
        ).hexdigest()[:32]
        frozen = FrozenModelRoute(
            connection_id=connection.id,
            connection_revision=connection.revision,
            model_id=profile.model_id,
            model_revision=profile.revision,
            adapter=strategy.definition.strategy,
            request_profile=profile.request_profile,
            reasoning_effort=route.reasoning_effort,
            effective_reasoning_effort=effective_effort,
            runtime_id=runtime_id,
            provider_key=key,
            lease_key=lease_key,
            prompt_cache_policy=prompt_cache_policy,
            tool_schema_policy=resolve_tool_schema_policy(profile),
            connection_name=connection.name,
            model_display_name=profile.display_name,
        )
        if key not in self._providers:
            self._providers[key] = self._create_provider(connection, profile, route, runtime_id)
        self._routes[lease_key] = frozen
        return frozen

    async def acquire(self, metadata: dict[str, Any]) -> ProviderLease:
        key = str(metadata.get("lease_key") or "")
        async with self._lock:
            if self._closed:
                raise RuntimeError("ProviderManager 已关闭")
            route = self._routes.get(key)
            provider = (
                self._providers.get(route.provider_key)
                if route is not None
                else None
            )
            if provider is None or route is None:
                raise ModelSettingsValidationError("模型路由快照已失效")
            self._active[key] = self._active.get(key, 0) + 1
        return ProviderLease(provider, route)

    async def release(self, lease: ProviderLease) -> None:
        key = lease.route.lease_key
        async with self._lock:
            count = self._active.get(key, 0)
            if count <= 1:
                self._active.pop(key, None)
            else:
                self._active[key] = count - 1

    async def test_model(
        self,
        settings: ModelSettingsService,
        route: ModelRoute,
        *,
        probe_type: str | None = None,
    ) -> dict[str, Any]:
        """使用实际 adapter 发起无工具的最小生成，验证模型级权限与协议。"""

        kind = probe_type or ("reasoning" if route.reasoning_effort else "basic")
        if kind not in {"basic", "reasoning", "tool_call"}:
            raise ModelSettingsValidationError("探测类型无效")
        frozen = self.freeze(settings, session_key="settings:model-test", requested=route)
        lease = await self.acquire(frozen.metadata())
        started = perf_counter()
        profile = self._store.get_model(frozen.connection_id, frozen.model_id)
        probe_messages = [{"role": "user", "content": "Reply OK."}]
        probe_tools = ([{
            "type": "function",
            "function": {
                "name": "probe_echo",
                "description": "Return the supplied probe text",
                "parameters": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                },
            },
        }] if kind == "tool_call" else None)
        probe_max_tokens = 2048 if kind == "reasoning" else 8
        provider_max_tokens = getattr(lease.provider, "max_tokens", None)
        if isinstance(provider_max_tokens, int) and provider_max_tokens > 0:
            probe_max_tokens = min(probe_max_tokens, provider_max_tokens)
        # 上下文预算包含输入；探测请求也必须为固定测试消息预留空间，
        # 否则 context_window - 1 仍可能在真实输入后越过供应商上限。
        context_window = getattr(lease.provider, "context_window", None)
        estimate_context = getattr(lease.provider, "estimate_context_tokens", None)
        if (
            isinstance(context_window, int)
            and context_window > 0
            and callable(estimate_context)
        ):
            system_prompt = str(getattr(lease.provider, "system_prompt", "") or "")
            estimate_messages = (
                [{"role": "system", "content": system_prompt}, *probe_messages]
                if system_prompt else probe_messages
            )
            input_tokens = max(
                0,
                int(estimate_context(estimate_messages, probe_tools) or 0),
            )
            remaining_tokens = context_window - input_tokens
            if remaining_tokens <= 0:
                raise ModelSettingsValidationError("模型上下文窗口不足以执行测试")
            probe_max_tokens = min(probe_max_tokens, remaining_tokens)
        disable_thinking = kind != "reasoning" or not bool(frozen.reasoning_effort)
        if kind == "reasoning" and profile and profile.max_output_tokens:
            probe_max_tokens = min(probe_max_tokens, profile.max_output_tokens)
        # 所有预算来源收口后统一判断，避免仅有上下文上限时漏关 thinking。
        if kind == "reasoning" and probe_max_tokens <= 1024:
            disable_thinking = True
        try:
            response = await lease.provider.chat(
                probe_messages,
                tools=probe_tools,
                max_tokens=probe_max_tokens,
                disable_thinking=disable_thinking,
            )
            thinking = getattr(response, "thinking", None)
            tool_calls = getattr(response, "tool_calls", None)
            effective = frozen.effective_reasoning_effort
            reasoning_field = "reasoning_content" if thinking is not None else None
            self._store.record_capability_probe(CapabilityProbe(
                connection_id=frozen.connection_id,
                model_id=frozen.model_id,
                probe_type=kind,
                requested_effort=frozen.reasoning_effort,
                effective_effort=effective,
                protocol=profile.protocol if profile else None,
                response_reasoning_field=reasoning_field,
                status=(
                    "verified"
                    if ((kind == "reasoning" and thinking is not None)
                        or (kind == "tool_call" and tool_calls)
                        or kind == "basic")
                    else "accepted_no_reasoning"
                ),
            ))
            if profile and kind == "reasoning" and frozen.reasoning_effort and thinking is not None:
                native = list(
                    (profile.capabilities_json.get("reasoning") or {}).get("native") or []
                )
                if effective and effective not in {"none", "enabled"} and effective not in native:
                    native.append(effective)
                capabilities = dict(profile.capabilities_json)
                capabilities["reasoning"] = {
                    **dict(capabilities.get("reasoning") or {}),
                    "mode": "effort",
                    "native": native,
                    "response_field": "reasoning_content",
                }
                self._store.save_model(replace(
                    profile,
                    supports_reasoning=True,
                    reasoning_options=tuple(dict.fromkeys(
                        (*profile.reasoning_options, *([effective] if effective else []))
                    )),
                    capability_source="probe",
                    capability_confidence="high",
                    capabilities_json=capabilities,
                ))
        except Exception as error:
            self._store.record_capability_probe(CapabilityProbe(
                connection_id=frozen.connection_id,
                model_id=frozen.model_id,
                probe_type=kind,
                requested_effort=frozen.reasoning_effort,
                protocol=profile.protocol if profile else None,
                status="failed",
                error_message=str(error)[:500],
            ))
            raise _model_test_error(error, frozen) from error
        finally:
            await self.release(lease)
        return {
            "ok": True,
            "connection_id": frozen.connection_id,
            "connection_name": frozen.connection_name,
            "model_id": frozen.model_id,
            "model_display_name": frozen.model_display_name,
            "adapter": frozen.adapter,
            "request_profile": frozen.request_profile,
            "requested_effort": frozen.reasoning_effort,
            "effective_effort": effective,
            "thinking_received": bool(thinking),
            "probe_type": kind,
            "tool_call_received": bool(tool_calls),
            "duration_ms": max(0, round((perf_counter() - started) * 1000)),
        }

    async def close(self) -> None:
        async with self._lock:
            if self._closed:
                return
            self._closed = True
            unique = []
            seen: set[int] = set()
            for provider in self._providers.values():
                if id(provider) not in seen:
                    seen.add(id(provider))
                    unique.append(provider)
            self._providers.clear()
            self._routes.clear()
        await asyncio.gather(*(provider.close() for provider in unique), return_exceptions=False)

    def _validated(self, route: ModelRoute) -> tuple[ModelConnection, ModelProfile]:
        connection = self._store.get_connection(route.connection_id)
        profile = self._store.get_model(route.connection_id, route.model_id)
        if (
            connection is None
            or profile is None
            or not connection.enabled
            or not profile.available
            or not profile.enabled
        ):
            raise ModelSettingsValidationError("所选连接或模型当前不可用")
        if route.reasoning_effort and (
            not profile.supports_reasoning
            or route.reasoning_effort not in profile.reasoning_options
        ):
            raise ModelSettingsValidationError("推理等级不在模型支持范围内")
        return connection, profile

    def _create_provider(
        self, connection: ModelConnection, profile: ModelProfile, route: ModelRoute, runtime_id: str
    ) -> LLMProvider:
        protocol = str(profile.protocol or "").strip()
        if protocol not in supported_wire_apis():
            raise ModelSettingsValidationError(
                f"不支持的 Wire API: {protocol or '<empty>'}"
            )
        api_key = self._secrets.get(connection.secret_ref) or ""
        if not api_key:
            raise ModelSettingsValidationError("连接尚未配置 API Key")
        extra_body = dict(self._legacy_config.extra_body)
        # 页面路由是主模型推理设置的唯一事实源，不能让旧 TOML 中的推理字段
        # 在用户选择“默认”时继续生效；其他兼容扩展参数仍可沿用。
        for key in ("enable_thinking", "thinking", "reasoning_effort"):
            extra_body.pop(key, None)
        if route.reasoning_effort:
            extra_body["reasoning_effort"] = route.reasoning_effort
        context_source = (
            "user_override" if "context_window" in profile.user_overrides
            else profile.metadata_source
        )
        capacity = resolve_context_window(
            provider=connection.provider, model=profile.model_id,
            configured=profile.context_window or 0, configured_source=context_source,
        )
        # 目录 output 是能力上限，不是每次请求的预算；只有显式覆盖才提高请求长度。
        output_override = profile.user_overrides.get("max_output_tokens")
        max_tokens = output_override or self._legacy_config.max_tokens
        if profile.max_output_tokens:
            max_tokens = min(max_tokens, profile.max_output_tokens)
        if capacity.context_window:
            if output_override and output_override >= capacity.context_window:
                raise ModelSettingsValidationError("手动输出预算必须小于模型上下文窗口")
            max_tokens = min(max_tokens, capacity.context_window - 1)
        if max_tokens <= 0:
            raise ModelSettingsValidationError("模型上下文窗口不足以保留输出预算")
        provider_label = (
            str(connection.provider or "").strip()
            or provider_label_from_url(connection.base_url)
            or connection.name
        )
        config = replace(
            self._legacy_config,
            provider=connection.provider,
            model=profile.model_id,
            api_key=api_key,
            base_url=connection.base_url,
            max_tokens=max_tokens,
            context_window=capacity.context_window,
            context_window_source=capacity.source,
            multimodal=bool(profile.supports_vision),
            extra_body=extra_body,
        )
        strategy = self._request_profiles.create(profile)
        allowed_apis = strategy.definition.allowed_wire_apis
        if protocol not in allowed_apis:
            raise ModelSettingsValidationError(
                f"模型请求 Profile {profile.request_profile} 不支持 Wire API {protocol}"
            )
        return LLMProvider(
            config,
            strategy=strategy,
            runtime_id=runtime_id,
            wire_api=protocol,
            provider_label=provider_label,
            adapter_name=profile.adapter,
        )


def _model_test_error(error: Exception, route: FrozenModelRoute) -> ModelInvocationTestError:
    status = getattr(error, "status_code", None)
    label = f"连接“{route.connection_name}” / 模型“{route.model_display_name or route.model_id}”"
    if status == 401:
        return ModelInvocationTestError(f"{label}认证失败（HTTP 401），请检查 API Key", code="model_authentication_failed", status_code=401)
    if status == 403:
        return ModelInvocationTestError(f"{label}调用被拒绝（HTTP 403），请检查中转站分组、模型权限或渠道", code="model_forbidden", status_code=403)
    if status == 404:
        return ModelInvocationTestError(f"{label}不存在或调用路径未开放（HTTP 404）", code="model_not_found", status_code=404)
    if status in {400, 422}:
        return ModelInvocationTestError(f"{label}请求协议或参数不兼容（HTTP {status}）", code="model_request_invalid", status_code=422)
    if isinstance(status, int):
        return ModelInvocationTestError(f"{label}调用失败（HTTP {status}）", code="model_invocation_failed", status_code=502)
    return ModelInvocationTestError(f"{label}无法连接模型服务", code="model_connection_failed", status_code=502)


__all__ = ["FrozenModelRoute", "ModelInvocationTestError", "ProviderLease", "ProviderManager"]
