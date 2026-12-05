"""Provider 缓存能力的协议化策略。"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

from model_settings.models import ModelProfile


_SAFE_CACHE_REQUEST_FIELDS = frozenset({
    "prompt_cache_key",
    "prompt_cache_retention",
    "cache_control",
})


@dataclass(frozen=True, slots=True)
class ProviderCachePolicy:
    """一次会话冻结的 Provider 缓存请求字段。"""

    protocol: str
    cache_key: str | None = None
    retention: str | None = None
    request_fields: dict[str, Any] = field(default_factory=dict)

    @property
    def safe_request_fields(self) -> dict[str, Any]:
        """只允许明确的缓存字段进入请求，防止覆盖 model/input/messages。"""

        return {
            key: value
            for key, value in self.request_fields.items()
            if key in _SAFE_CACHE_REQUEST_FIELDS
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol": self.protocol,
            "cache_key": self.cache_key,
            "retention": self.retention,
            "request_fields": self.safe_request_fields,
        }

    @classmethod
    def from_dict(cls, value: object) -> "ProviderCachePolicy":
        if not isinstance(value, dict):
            return cls(protocol="")
        fields = value.get("request_fields")
        return cls(
            protocol=str(value.get("protocol") or ""),
            cache_key=(
                str(value["cache_key"])
                if value.get("cache_key") is not None
                else None
            ),
            retention=(
                str(value["retention"])
                if value.get("retention") is not None
                else None
            ),
            request_fields=(
                {
                    key: value
                    for key, value in fields.items()
                    if key in _SAFE_CACHE_REQUEST_FIELDS
                }
                if isinstance(fields, dict)
                else {}
            ),
        )


def resolve_provider_cache_policy(
    profile: ModelProfile,
    *,
    session_key: str,
) -> ProviderCachePolicy:
    """只根据显式能力生成请求字段，未知能力一律安全省略。"""

    protocol = str(profile.protocol or "").strip()
    raw = profile.capabilities_json.get("prompt_cache")
    if not protocol or not isinstance(raw, dict):
        return ProviderCachePolicy(protocol=protocol)
    protocols = raw.get("protocols")
    capabilities = (
        protocols.get(protocol)
        if isinstance(protocols, dict)
        else None
    )
    if not isinstance(capabilities, dict):
        return ProviderCachePolicy(protocol=protocol)

    request_fields: dict[str, Any] = {}
    cache_key: str | None = None
    retention: str | None = None

    key_policy = str(raw.get("key_policy") or "omit").strip().lower()
    # 能力位必须是显式布尔真值；字符串或缺失值都按不支持处理并安全省略。
    if capabilities.get("supports_cache_key") is True:
        if key_policy == "session":
            key_session = str(session_key or "").strip()
            if key_session:
                # Cache Key 只表达 Provider 路由亲和性，必须与业务 Session ID
                # 分离，使用稳定摘要避免把内部会话标识直接发送给 Provider。
                digest = hashlib.sha256(
                    key_session.encode("utf-8")
                ).hexdigest()[:48]
                cache_key = f"bean-{digest}"
        elif key_policy == "custom":
            custom_key = str(raw.get("custom_key") or "").strip()
            if custom_key:
                cache_key = custom_key
        if cache_key:
            key_field = str(
                capabilities.get("cache_key_field") or "prompt_cache_key"
            )
            if key_field not in _SAFE_CACHE_REQUEST_FIELDS:
                key_field = "prompt_cache_key"
            request_fields[key_field] = cache_key

    retention_value = str(raw.get("retention") or "").strip()
    allowed_retention = capabilities.get("retention_values")
    if (
        capabilities.get("supports_retention") is True
        and retention_value
        and isinstance(allowed_retention, list)
        and retention_value in allowed_retention
    ):
        retention = retention_value
        retention_field = str(
            capabilities.get("retention_field") or "prompt_cache_retention"
        )
        if retention_field not in _SAFE_CACHE_REQUEST_FIELDS:
            retention_field = "prompt_cache_retention"
        request_fields[retention_field] = retention

    explicit_fields = capabilities.get("explicit_fields")
    if (
        raw.get("explicit") is True
        and capabilities.get("supports_explicit_cache") is True
        and isinstance(explicit_fields, dict)
    ):
        request_fields.update({
            key: value
            for key, value in explicit_fields.items()
            if key in _SAFE_CACHE_REQUEST_FIELDS
        })

    return ProviderCachePolicy(
        protocol=protocol,
        cache_key=cache_key,
        retention=retention,
        request_fields=request_fields,
    )


__all__ = ["ProviderCachePolicy", "resolve_provider_cache_policy"]
