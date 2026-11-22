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


@dataclass(frozen=True, slots=True)
class ToolSchemaPolicy:
    mode: ToolSchemaMode = ToolSchemaMode.EXPLICIT_EPOCH
    allowed_tools_field: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "allowed_tools_field": self.allowed_tools_field,
        }


@dataclass(frozen=True, slots=True)
class ToolSchemaPlan:
    mode: ToolSchemaMode
    schema_epoch: int
    schema_names: tuple[str, ...]
    allowed_names: tuple[str, ...]
    schemas: tuple[dict[str, Any], ...]
    schema_hash: str
    allowed_tools_field: str | None = None
    change_reason: str = "initial"

    @property
    def cache_epoch(self) -> str:
        return f"{self.mode.value}:{self.schema_epoch}:{self.schema_hash[:16]}"

    def diagnostics(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "schema_epoch": self.schema_epoch,
            "schema_hash": self.schema_hash,
            "schema_names": list(self.schema_names),
            "cache_epoch": self.cache_epoch,
            "change_reason": self.change_reason,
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
    ) -> None:
        self._policy = policy
        self._schema_loader = schema_loader
        self.current = self._build(
            schema_epoch=0,
            schema_names=schema_order,
            allowed_names=visible_order,
            change_reason="initial",
        )

    @classmethod
    def create(
        cls,
        *,
        policy: ToolSchemaPolicy,
        schema_order: Iterable[str],
        visible_order: Iterable[str],
        schema_loader: Callable[[Iterable[str]], list[dict[str, Any]]],
    ) -> "ToolSchemaPlanner":
        return cls(
            policy=policy,
            schema_order=tuple(dict.fromkeys(str(item) for item in schema_order)),
            visible_order=tuple(dict.fromkeys(str(item) for item in visible_order)),
            schema_loader=schema_loader,
        )

    def update_visible_names(
        self,
        visible_order: Iterable[str],
        *,
        reason: str,
    ) -> ToolSchemaPlan:
        visible = tuple(dict.fromkeys(str(item) for item in visible_order))
        previous = self.current
        if self._policy.mode is ToolSchemaMode.ALLOWED_TOOLS:
            schema_names = previous.schema_names
            schema_epoch = previous.schema_epoch
        else:
            schema_names = visible
            schema_epoch = previous.schema_epoch + 1
        self.current = self._build(
            schema_epoch=schema_epoch,
            schema_names=schema_names,
            allowed_names=visible,
            change_reason=reason,
        )
        return self.current

    def _build(
        self,
        *,
        schema_epoch: int,
        schema_names: tuple[str, ...],
        allowed_names: tuple[str, ...],
        change_reason: str,
    ) -> ToolSchemaPlan:
        schemas = tuple(self._schema_loader(schema_names))
        schema_hash = hashlib.sha256(
            canonical_json(list(schemas)).encode("utf-8")
        ).hexdigest()
        return ToolSchemaPlan(
            mode=self._policy.mode,
            schema_epoch=schema_epoch,
            schema_names=schema_names,
            allowed_names=allowed_names,
            schemas=schemas,
            schema_hash=schema_hash,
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
            )
    return ToolSchemaPolicy()


__all__ = [
    "ToolSchemaMode",
    "ToolSchemaPlan",
    "ToolSchemaPlanner",
    "ToolSchemaPolicy",
    "resolve_tool_schema_policy",
]
