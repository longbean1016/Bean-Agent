"""模型输入的无敏感诊断、Request Prefix Guard 与缓存失效分类。"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from agent.context_budget import estimate_payload_tokens, estimate_tokens


def canonical_json(value: object) -> str:
    """使用稳定 JSON 表示请求内容；对象键排序但不改变消息和 block 顺序。"""

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def canonical_payload_hash(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> str:
    """返回模型输入消息和工具 schema 的 SHA-256 摘要。"""

    payload = {"messages": messages, "tools": list(tools or [])}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def canonical_header_hash(header: object) -> str:
    """返回请求 header/config 的 SHA-256 摘要，不把明文写入诊断。"""

    return hashlib.sha256(canonical_json(header).encode("utf-8")).hexdigest()


class CacheInvalidationReason(str, Enum):
    """请求不能继续复用上一缓存前缀的稳定分类。"""

    INITIAL = "initial"
    PROVIDER_CHANGED = "provider_changed"
    MODEL_CHANGED = "model_changed"
    PROTOCOL_CHANGED = "protocol_changed"
    TOOLS_CHANGED = "tools_changed"
    STABLE_PREFIX_CHANGED = "stable_prefix_changed"
    GENERATION_CHANGED = "generation_changed"
    CACHE_POLICY_CHANGED = "cache_policy_changed"
    REQUEST_OPTIONS_CHANGED = "request_options_changed"
    HISTORY_SHORTENED = "history_shortened"
    REFERENCE_MISSING = "reference_missing"
    INPUT_MISMATCH = "input_mismatch"
    CACHE_EXPIRED = "cache_expired"


@dataclass(frozen=True, slots=True)
class RequestPrefixGuardInput:
    """Pipeline 在发送前提供的最终请求作用域。"""

    messages: tuple[dict[str, Any], ...]
    tools: tuple[dict[str, Any], ...]
    properties: dict[str, Any]
    provider: str
    model: str
    protocol: str
    cache_policy: dict[str, Any]
    stable_prefix_hash: str
    generation: int
    baseline_reason: CacheInvalidationReason | None = None
    observed_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class RequestPrefixGuardState:
    """可持久化的上一请求无敏感锚点，不包含 Prompt 或工具正文。"""

    message_fingerprints: tuple[str, ...]
    tools_hash: str
    provider: str
    model: str
    protocol: str
    cache_policy_hash: str
    stable_prefix_hash: str
    generation: int
    options_hash: str
    epoch_id: str
    expires_at: float | None = None

    @property
    def message_count(self) -> int:
        return len(self.message_fingerprints)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "message_fingerprints": list(self.message_fingerprints),
            "tools_hash": self.tools_hash,
            "provider": self.provider,
            "model": self.model,
            "protocol": self.protocol,
            "cache_policy_hash": self.cache_policy_hash,
            "stable_prefix_hash": self.stable_prefix_hash,
            "generation": self.generation,
            "options_hash": self.options_hash,
            "epoch_id": self.epoch_id,
            "expires_at": self.expires_at,
        }

    @classmethod
    def from_dict(cls, value: object) -> "RequestPrefixGuardState | None":
        if not isinstance(value, dict):
            return None
        try:
            version = int(value.get("version") or 0)
            generation = max(0, int(value.get("generation") or 0))
        except (TypeError, ValueError):
            return None
        raw_messages = value.get("message_fingerprints")
        if (
            version != 1
            or not isinstance(raw_messages, list)
            or any(
                (
                    not isinstance(item, str)
                    or len(item) != 64
                    or any(character not in "0123456789abcdef" for character in item)
                )
                for item in raw_messages
            )
        ):
            return None
        expires_at: float | None = None
        if value.get("expires_at") is not None:
            try:
                expires_at = float(value["expires_at"])
            except (TypeError, ValueError):
                return None
        epoch_id = str(value.get("epoch_id") or "").strip()
        if not epoch_id:
            return None
        return cls(
            message_fingerprints=tuple(raw_messages),
            tools_hash=str(value.get("tools_hash") or ""),
            provider=str(value.get("provider") or ""),
            model=str(value.get("model") or ""),
            protocol=str(value.get("protocol") or ""),
            cache_policy_hash=str(value.get("cache_policy_hash") or ""),
            stable_prefix_hash=str(value.get("stable_prefix_hash") or ""),
            generation=generation,
            options_hash=str(value.get("options_hash") or ""),
            epoch_id=epoch_id,
            expires_at=expires_at,
        )


@dataclass(frozen=True, slots=True)
class PromptCacheRequestDiagnostics:
    """一次实际模型请求的结构诊断，不包含正文或工具参数。"""

    canonical_hash: str
    header_hash: str
    epoch_id: str
    message_count: int
    tool_count: int
    estimated_input_tokens: int
    common_prefix_messages: int
    common_prefix_tokens: int
    invalidation_reason: CacheInvalidationReason | None = None
    surface_seq: int | None = None
    guard_state: RequestPrefixGuardState | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    def as_log_fields(self) -> dict[str, object]:
        """转换为 Prompt Cache JSONL 可追加的无敏感字段。"""

        fields = {
            "canonical_hash": self.canonical_hash,
            "header_hash": self.header_hash,
            "epoch_id": self.epoch_id,
            "message_count": self.message_count,
            "tool_count": self.tool_count,
            "estimated_input_tokens": self.estimated_input_tokens,
            "common_prefix_messages": self.common_prefix_messages,
            "common_prefix_tokens": self.common_prefix_tokens,
        }
        if self.surface_seq is not None:
            fields["surface_seq"] = self.surface_seq
        if self.invalidation_reason is not None:
            fields["cache_invalidation_reason"] = self.invalidation_reason.value
        return fields


class PromptCacheDiagnostics:
    """按会话比较相邻最终请求，区分结构失效与普通追加。"""

    def __init__(self) -> None:
        self._previous: dict[str, RequestPrefixGuardState] = {}

    def observe(
        self,
        session_key: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        header: object | None = None,
        surface_seq: int | None = None,
        *,
        guard_input: RequestPrefixGuardInput | None = None,
        commit: bool = True,
    ) -> PromptCacheRequestDiagnostics:
        """记录最终请求并返回完整前缀 Guard 结果。"""

        key = str(session_key)
        normalized_messages = (
            list(guard_input.messages)
            if guard_input is not None
            else list(messages)
        )
        normalized_tools = (
            list(guard_input.tools)
            if guard_input is not None
            else list(tools or [])
        )
        message_fingerprints = tuple(
            _hash_value(item)
            for item in normalized_messages
        )
        header_hash = canonical_header_hash(header) if header is not None else ""
        previous = self._previous.get(key)
        common = 0
        if previous is not None:
            limit = min(previous.message_count, len(message_fingerprints))
            while common < limit and (
                previous.message_fingerprints[common]
                == message_fingerprints[common]
            ):
                common += 1

        current = _guard_state(
            guard_input=guard_input,
            messages=normalized_messages,
            tools=normalized_tools,
            header=header,
            message_fingerprints=message_fingerprints,
            common_prefix=common,
        )
        invalidation_reason = _classify_invalidation(
            previous=previous,
            current=current,
            common_prefix=common,
            baseline_reason=(
                guard_input.baseline_reason
                if guard_input is not None
                else None
            ),
        )
        reported_common = (
            0
            if invalidation_reason in {
                CacheInvalidationReason.PROVIDER_CHANGED,
                CacheInvalidationReason.MODEL_CHANGED,
                CacheInvalidationReason.PROTOCOL_CHANGED,
                CacheInvalidationReason.TOOLS_CHANGED,
                CacheInvalidationReason.STABLE_PREFIX_CHANGED,
                CacheInvalidationReason.GENERATION_CHANGED,
                CacheInvalidationReason.CACHE_POLICY_CHANGED,
                CacheInvalidationReason.REQUEST_OPTIONS_CHANGED,
            }
            else common
        )
        epoch_id = (
            current.epoch_id
            if previous is None
            else (
                previous.epoch_id
                if invalidation_reason is None
                else _next_epoch_id(previous, current, invalidation_reason)
            )
        )
        current = RequestPrefixGuardState(
            message_fingerprints=current.message_fingerprints,
            tools_hash=current.tools_hash,
            provider=current.provider,
            model=current.model,
            protocol=current.protocol,
            cache_policy_hash=current.cache_policy_hash,
            stable_prefix_hash=current.stable_prefix_hash,
            generation=current.generation,
            options_hash=current.options_hash,
            epoch_id=epoch_id,
            expires_at=current.expires_at,
        )
        common_prefix_tokens = (
            estimate_tokens(list(normalized_messages[:reported_common]))
            + reported_common * 4
        )
        diagnostics = PromptCacheRequestDiagnostics(
            canonical_hash=canonical_payload_hash(
                normalized_messages,
                normalized_tools,
            ),
            header_hash=header_hash,
            epoch_id=epoch_id,
            message_count=len(normalized_messages),
            tool_count=len(normalized_tools),
            estimated_input_tokens=estimate_payload_tokens(
                normalized_messages,
                normalized_tools,
            ),
            common_prefix_messages=reported_common,
            common_prefix_tokens=common_prefix_tokens,
            invalidation_reason=invalidation_reason,
            surface_seq=(
                max(0, int(surface_seq))
                if surface_seq is not None
                else None
            ),
            guard_state=current,
        )
        if commit:
            self._previous[key] = current
        return diagnostics

    def state(self, session_key: str) -> RequestPrefixGuardState | None:
        """返回当前可持久化 Guard 锚点。"""

        return self._previous.get(str(session_key))

    def restore_state(self, session_key: str, payload: object) -> bool:
        """恢复持久化锚点；格式不完整时由调用方回退完整快照。"""

        state = RequestPrefixGuardState.from_dict(payload)
        if state is None:
            return False
        self._previous[str(session_key)] = state
        return True

    def reset(self, session_key: str) -> None:
        """清除一个会话的比较锚点，供压缩 replace 或会话删除使用。"""

        self._previous.pop(str(session_key), None)


def _guard_state(
    *,
    guard_input: RequestPrefixGuardInput | None,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    header: object | None,
    message_fingerprints: tuple[str, ...],
    common_prefix: int,
) -> RequestPrefixGuardState:
    header_map = header if isinstance(header, dict) else {}
    options = (
        dict(guard_input.properties)
        if guard_input is not None
        else dict(header_map.get("options") or {})
    )
    provider = (
        guard_input.provider
        if guard_input is not None
        else str(header_map.get("provider") or "")
    )
    model = (
        guard_input.model
        if guard_input is not None
        else str(header_map.get("model") or "")
    )
    protocol = (
        guard_input.protocol
        if guard_input is not None
        else str(header_map.get("wire_api") or "")
    )
    cache_policy = (
        dict(guard_input.cache_policy)
        if guard_input is not None
        else dict(header_map.get("prompt_cache_policy") or {})
    )
    stable_prefix_hash = (
        guard_input.stable_prefix_hash
        if guard_input is not None
        else _stable_prefix_hash(messages)
    )
    generation = (
        max(0, int(guard_input.generation))
        if guard_input is not None
        else max(0, int(header_map.get("generation") or 0))
    )
    observed_at = (
        guard_input.observed_at
        if guard_input is not None
        else None
    )
    base = {
        "has_request_domain": guard_input is not None or header is not None,
        "provider": provider,
        "model": model,
        "protocol": protocol,
        "tools_hash": _hash_value(tools),
        "cache_policy_hash": _hash_value(cache_policy),
        "stable_prefix_hash": stable_prefix_hash,
        "generation": generation,
        "options_hash": _hash_value(options),
    }
    epoch_id = _initial_epoch_id(base, message_fingerprints, common_prefix)
    return RequestPrefixGuardState(
        message_fingerprints=message_fingerprints,
        tools_hash=base["tools_hash"],
        provider=provider,
        model=model,
        protocol=protocol,
        cache_policy_hash=base["cache_policy_hash"],
        stable_prefix_hash=stable_prefix_hash,
        generation=generation,
        options_hash=base["options_hash"],
        epoch_id=epoch_id,
        expires_at=_cache_expires_at(observed_at, cache_policy),
    )


def _classify_invalidation(
    *,
    previous: RequestPrefixGuardState | None,
    current: RequestPrefixGuardState,
    common_prefix: int,
    baseline_reason: CacheInvalidationReason | None,
) -> CacheInvalidationReason | None:
    if previous is None:
        return baseline_reason or CacheInvalidationReason.INITIAL
    if current.generation != previous.generation:
        return CacheInvalidationReason.GENERATION_CHANGED
    if current.stable_prefix_hash != previous.stable_prefix_hash:
        return CacheInvalidationReason.STABLE_PREFIX_CHANGED
    if current.provider != previous.provider:
        return CacheInvalidationReason.PROVIDER_CHANGED
    if current.model != previous.model:
        return CacheInvalidationReason.MODEL_CHANGED
    if current.protocol != previous.protocol:
        return CacheInvalidationReason.PROTOCOL_CHANGED
    if current.tools_hash != previous.tools_hash:
        return CacheInvalidationReason.TOOLS_CHANGED
    if current.cache_policy_hash != previous.cache_policy_hash:
        return CacheInvalidationReason.CACHE_POLICY_CHANGED
    if current.options_hash != previous.options_hash:
        return CacheInvalidationReason.REQUEST_OPTIONS_CHANGED
    if current.message_count < previous.message_count:
        return CacheInvalidationReason.HISTORY_SHORTENED
    if common_prefix < previous.message_count:
        return CacheInvalidationReason.INPUT_MISMATCH
    if (
        previous.expires_at is not None
        and _current_timestamp() >= previous.expires_at
    ):
        return CacheInvalidationReason.CACHE_EXPIRED
    return None


def _initial_epoch_id(
    domain: dict[str, Any],
    message_fingerprints: tuple[str, ...],
    common_prefix: int,
) -> str:
    if not bool(domain.get("has_request_domain")):
        return "default"
    seed = canonical_json({
        "domain": domain,
        "messages": message_fingerprints,
        "common_prefix": common_prefix,
    })
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]


def _next_epoch_id(
    previous: RequestPrefixGuardState,
    current: RequestPrefixGuardState,
    reason: CacheInvalidationReason,
) -> str:
    """每次结构失效都生成新的 Epoch，避免回退后复用旧标识。"""

    seed = canonical_json({
        "previous_epoch": previous.epoch_id,
        "reason": reason.value,
        "current": current.to_dict(),
    })
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]


def _stable_prefix_hash(messages: list[dict[str, Any]]) -> str:
    system = (
        messages[0].get("content")
        if messages and messages[0].get("role") == "system"
        else ""
    )
    return _hash_value(system)


def _hash_value(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


_RETENTION_RE = re.compile(r"^\s*(\d+)\s*([smhd])\s*$", re.IGNORECASE)


def _cache_expires_at(
    observed_at: datetime | None,
    cache_policy: dict[str, Any],
) -> float | None:
    if observed_at is None:
        return None
    retention = str(cache_policy.get("prompt_cache_retention") or "").strip()
    match = _RETENTION_RE.match(retention)
    if match is None:
        return None
    amount = int(match.group(1))
    unit_seconds = {
        "s": 1,
        "m": 60,
        "h": 60 * 60,
        "d": 24 * 60 * 60,
    }[match.group(2).lower()]
    return observed_at.timestamp() + amount * unit_seconds


def _current_timestamp() -> float:
    return datetime.now(timezone.utc).timestamp()


__all__ = [
    "CacheInvalidationReason",
    "PromptCacheDiagnostics",
    "PromptCacheRequestDiagnostics",
    "RequestPrefixGuardInput",
    "RequestPrefixGuardState",
    "canonical_json",
    "canonical_header_hash",
    "canonical_payload_hash",
]
