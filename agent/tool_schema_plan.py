"""工具 Schema 稳定性、指纹与显式代际。"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Any

from agent.prompt_cache_diagnostics import canonical_json
from model_settings.models import ModelProfile


class ToolSchemaMode(str, Enum):
    EXPLICIT_EPOCH = "explicit_epoch"
    ALLOWED_TOOLS = "allowed_tools"
    GENERIC_DISPATCHER = "generic_dispatcher"


@dataclass(frozen=True, slots=True)
class ToolSchemaPolicy:
    mode: ToolSchemaMode = ToolSchemaMode.EXPLICIT_EPOCH
    allowed_tools_field: str | None = None
    protocol: str = "chat_completions"

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "allowed_tools_field": self.allowed_tools_field,
            "protocol": self.protocol,
        }


@dataclass(frozen=True, slots=True)
class ToolSchemaPlan:
    mode: ToolSchemaMode
    schema_epoch: int
    schema_names: tuple[str, ...]
    allowed_names: tuple[str, ...]
    schemas: tuple[dict[str, Any], ...]
    schema_hash: str
    cache_epoch_id: str
    protocol: str
    allowed_tools_field: str | None = None
    change_reason: str = "initial"

    @property
    def cache_epoch(self) -> str:
        return self.cache_epoch_id

    def diagnostics(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "protocol": self.protocol,
            "schema_epoch": self.schema_epoch,
            "schema_hash": self.schema_hash,
            "schema_names": list(self.schema_names),
            "allowed_names": list(self.allowed_names),
            "cache_epoch": self.cache_epoch,
            "change_reason": self.change_reason,
        }

    def cache_identity(self) -> dict[str, Any]:
        """只返回缓存代际身份；允许调用集合变化不应伪造 schema 换代。"""

        return {
            "mode": self.mode.value,
            "protocol": self.protocol,
            "schema_epoch": self.schema_epoch,
            "schema_hash": self.schema_hash,
            "cache_epoch": self.cache_epoch,
        }


class ToolSchemaPlanner:
    """在 Turn 内保持 schema 稳定，只在契约允许时创建新代际。"""

    def __init__(
        self,
        *,
        policy: ToolSchemaPolicy,
        schema_order: tuple[str, ...],
        visible_order: tuple[str, ...],
        schema_loader: Callable[[Iterable[str]], list[dict[str, Any]]],
        initial_schema_epoch: int = 0,
        initial_cache_epoch_id: str = "",
    ) -> None:
        self._policy = policy
        self._schema_loader = schema_loader
        self.current = self._build(
            schema_epoch=initial_schema_epoch,
            schema_names=schema_order,
            allowed_names=visible_order,
            change_reason="initial",
            cache_epoch_id=initial_cache_epoch_id,
        )

    @classmethod
    def create(
        cls,
        *,
        policy: ToolSchemaPolicy,
        schema_order: Iterable[str],
        visible_order: Iterable[str],
        schema_loader: Callable[[Iterable[str]], list[dict[str, Any]]],
        initial_schema_epoch: int = 0,
        initial_cache_epoch_id: str = "",
    ) -> "ToolSchemaPlanner":
        return cls(
            policy=policy,
            schema_order=tuple(dict.fromkeys(str(item) for item in schema_order)),
            visible_order=tuple(dict.fromkeys(str(item) for item in visible_order)),
            schema_loader=schema_loader,
            initial_schema_epoch=initial_schema_epoch,
            initial_cache_epoch_id=initial_cache_epoch_id,
        )

    def restore(
        self,
        *,
        schema_epoch: int,
        cache_epoch_id: str,
    ) -> ToolSchemaPlan:
        """恢复同会话上一请求仍连续的 schema 代际。"""

        self.current = self._build(
            schema_epoch=max(0, int(schema_epoch)),
            schema_names=self.current.schema_names,
            allowed_names=self.current.allowed_names,
            change_reason="resume",
            cache_epoch_id=cache_epoch_id,
        )
        return self.current

    def ensure_schema_names(
        self,
        schema_order: Iterable[str],
        *,
        reason: str,
    ) -> ToolSchemaPlan:
        """目录变化若会改写顶层 schema，就显式开启新代际。"""

        names = tuple(dict.fromkeys(str(item) for item in schema_order))
        previous = self.current
        if self._policy.mode is ToolSchemaMode.GENERIC_DISPATCHER:
            # 通用调度模式只暴露稳定入口，目录扩容不应改写请求最前方 schema。
            return previous
        if names == previous.schema_names:
            return previous
        self.current = self._build(
            schema_epoch=previous.schema_epoch + 1,
            schema_names=names,
            allowed_names=previous.allowed_names,
            change_reason=reason,
            cache_epoch_id="",
        )
        return self.current

    def update_visible_names(
        self,
        visible_order: Iterable[str],
        *,
        reason: str,
    ) -> ToolSchemaPlan:
        visible = tuple(dict.fromkeys(str(item) for item in visible_order))
        previous = self.current
        if self._policy.mode in {
            ToolSchemaMode.ALLOWED_TOOLS,
            ToolSchemaMode.GENERIC_DISPATCHER,
        }:
            schema_names = previous.schema_names
            schema_epoch = previous.schema_epoch
            cache_epoch_id = previous.cache_epoch_id
        else:
            schema_names = visible
            schema_epoch = previous.schema_epoch + 1
            cache_epoch_id = ""
        self.current = self._build(
            schema_epoch=schema_epoch,
            schema_names=schema_names,
            allowed_names=visible,
            change_reason=reason,
            cache_epoch_id=cache_epoch_id,
        )
        return self.current

    def _build(
        self,
        *,
        schema_epoch: int,
        schema_names: tuple[str, ...],
        allowed_names: tuple[str, ...],
        change_reason: str,
        cache_epoch_id: str,
    ) -> ToolSchemaPlan:
        schemas = tuple(self._schema_loader(schema_names))
        schema_hash = hashlib.sha256(
            canonical_json(list(schemas)).encode("utf-8")
        ).hexdigest()
        if not cache_epoch_id:
            cache_epoch_id = hashlib.sha256(
                (
                    f"{self._policy.protocol}\0{schema_epoch}\0"
                    f"{schema_hash}\0{canonical_json(list(allowed_names))}"
                ).encode("utf-8")
            ).hexdigest()[:24]
        return ToolSchemaPlan(
            mode=self._policy.mode,
            schema_epoch=schema_epoch,
            schema_names=schema_names,
            allowed_names=allowed_names,
            schemas=schemas,
            schema_hash=schema_hash,
            cache_epoch_id=cache_epoch_id,
            protocol=self._policy.protocol,
            allowed_tools_field=self._policy.allowed_tools_field,
            change_reason=change_reason,
        )


def resolve_tool_schema_policy(profile: ModelProfile) -> ToolSchemaPolicy:
    """只按显式协议能力选择稳定限制，默认走显式 Schema 代际。"""

    raw = profile.capabilities_json.get("tool_schema")
    protocols = raw.get("protocols") if isinstance(raw, dict) else None
    capability = (
        protocols.get(profile.protocol)
        if isinstance(protocols, dict)
        else None
    )
    if not isinstance(capability, dict):
        return ToolSchemaPolicy()
    mode = str(capability.get("mode") or "").strip().lower()
    if mode == ToolSchemaMode.ALLOWED_TOOLS.value:
        field = str(capability.get("allowed_tools_field") or "").strip()
        if field == "allowed_tools":
            return ToolSchemaPolicy(
                mode=ToolSchemaMode.ALLOWED_TOOLS,
                allowed_tools_field=field,
                protocol=profile.protocol,
            )
    elif mode == ToolSchemaMode.GENERIC_DISPATCHER.value:
        return ToolSchemaPolicy(
            mode=ToolSchemaMode.GENERIC_DISPATCHER,
            protocol=profile.protocol,
        )
    return ToolSchemaPolicy(protocol=profile.protocol)


def serialize_tool_schemas(
    tools: list[dict[str, Any]],
    *,
    protocol: str,
) -> list[dict[str, Any]]:
    """生成 Wire API 最终使用的工具定义，保证指纹覆盖真实序列化。"""

    if protocol != "responses":
        return [dict(item) for item in tools]
    converted: list[dict[str, Any]] = []
    for tool in tools:
        function = tool.get("function")
        if isinstance(function, dict):
            item = {
                "type": "function",
                "name": str(function.get("name") or ""),
                "description": str(function.get("description") or ""),
                "parameters": dict(function.get("parameters") or {}),
            }
            if "strict" in function:
                item["strict"] = function["strict"]
            converted.append(item)
        else:
            converted.append(dict(tool))
    return converted


__all__ = [
    "ToolSchemaMode",
    "ToolSchemaPlan",
    "ToolSchemaPlanner",
    "ToolSchemaPolicy",
    "resolve_tool_schema_policy",
    "serialize_tool_schemas",
]
