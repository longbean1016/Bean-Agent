"""版本化内置供应商模板配置。"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from model_settings.models import ADAPTER_IDS, REASONING_EFFORTS, WIRE_APIS


logger = logging.getLogger(__name__)


class ProviderConfigError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class BuiltinModelDefinition:
    model_id: str
    display_name: str
    aliases: tuple[str, ...] = ()
    enabled: bool = True
    context_window: int | None = None
    max_output_tokens: int | None = None
    supports_tools: bool | None = None
    supports_vision: bool | None = None
    supports_reasoning: bool | None = None
    reasoning_options: tuple[str, ...] = ()
    adapter: str | None = None
    wire_api: str | None = None
    capabilities_json: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ProviderTemplate:
    template_id: str
    name: str
    provider: str
    base_url: str
    default_adapter: str
    wire_api: str
    description: str
    builtin_models: tuple[BuiltinModelDefinition, ...]

    def public_dict(self) -> dict[str, Any]:
        return {
            "template_id": self.template_id,
            "name": self.name,
            "provider": self.provider,
            "base_url": self.base_url,
            "default_adapter": self.default_adapter,
            "wire_api": self.wire_api,
            "description": self.description,
            "models": [
                {
                    "model_id": model.model_id,
                    "display_name": model.display_name,
                    "aliases": list(model.aliases),
                    "enabled": model.enabled,
                }
                for model in self.builtin_models
            ],
        }


@dataclass(frozen=True, slots=True)
class ModelRuleDefinition:
    match: str
    values: dict[str, Any]

    def applies_to(self, model_id: str) -> bool:
        # 与 ZCode 的 modelMatch 语义一致：整个模型 ID 必须匹配规则。
        return re.fullmatch(self.match, model_id) is not None


@dataclass(frozen=True, slots=True)
class ProviderConfig:
    schema_version: int
    revision: int
    templates: tuple[ProviderTemplate, ...]
    model_rules: tuple[ModelRuleDefinition, ...] = ()

    def template(self, template_id: str) -> ProviderTemplate | None:
        return next(
            (item for item in self.templates if item.template_id == template_id),
            None,
        )

    def model_rule_values(self, model_id: str) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for rule in self.model_rules:
            if rule.applies_to(model_id):
                values.update(rule.values)
        return values

    def public_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "revision": self.revision,
            "templates": [template.public_dict() for template in self.templates],
        }


class ProviderConfigService:
    """加载并缓存最近一份有效配置。"""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        self._config: ProviderConfig | None = None
        self._signature: tuple[int, int] | None = None

    def load(self) -> ProviderConfig:
        try:
            stat = self.path.stat()
            signature = (stat.st_mtime_ns, stat.st_size)
            if self._config is not None and self._signature == signature:
                return self._config
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            config = _parse_config(payload)
        except Exception as error:
            if self._config is not None:
                logger.warning(
                    "供应商配置重新加载失败，继续使用 revision %s: %s",
                    self._config.revision,
                    error,
                )
                return self._config
            if isinstance(error, ProviderConfigError):
                raise
            raise ProviderConfigError("供应商配置无法加载") from error
        self._config = config
        self._signature = signature
        return config


def _parse_config(payload: Any) -> ProviderConfig:
    if not isinstance(payload, dict):
        raise ProviderConfigError("供应商配置必须是对象")
    schema_version = _positive_int(payload.get("schema_version"), "schema_version")
    if schema_version != 1:
        raise ProviderConfigError("schema_version 不受支持")
    revision = _positive_int(payload.get("revision"), "revision")
    raw_templates = payload.get("templates")
    if not isinstance(raw_templates, list):
        raise ProviderConfigError("templates 必须是数组")
    raw_model_rules = payload.get("model_rules", [])
    if not isinstance(raw_model_rules, list):
        raise ProviderConfigError("model_rules 必须是数组")
    model_rules = tuple(_parse_model_rule(item) for item in raw_model_rules)
    templates: list[ProviderTemplate] = []
    seen_templates: set[str] = set()
    for raw in raw_templates:
        template = _parse_template(raw)
        if template.template_id in seen_templates:
            raise ProviderConfigError(f"template_id 重复: {template.template_id}")
        seen_templates.add(template.template_id)
        templates.append(template)
    return ProviderConfig(schema_version, revision, tuple(templates), model_rules)


def _parse_model_rule(value: Any) -> ModelRuleDefinition:
    if not isinstance(value, dict):
        raise ProviderConfigError("model_rules 项必须是对象")
    match = _required_text(value.get("match"), "model_rules.match", 500)
    try:
        re.compile(match)
    except re.error as error:
        raise ProviderConfigError("model_rules.match 不是有效正则") from error
    values: dict[str, Any] = {}
    if value.get("context_window") is not None:
        values["context_window"] = _positive_int(value["context_window"], "context_window")
    if value.get("max_output_tokens") is not None:
        values["max_output_tokens"] = _positive_int(
            value["max_output_tokens"], "max_output_tokens"
        )
    for key in ("supports_tools", "supports_vision", "supports_reasoning"):
        parsed = _optional_bool(value.get(key))
        if parsed is not None:
            values[key] = parsed
    options = value.get("reasoning_options")
    if options is not None:
        if not isinstance(options, list) or any(
            str(item) not in REASONING_EFFORTS for item in options
        ):
            raise ProviderConfigError("model_rules.reasoning_options 无效")
        values["reasoning_options"] = tuple(dict.fromkeys(str(item) for item in options))
    adapter = value.get("adapter")
    if adapter is not None:
        if str(adapter) not in ADAPTER_IDS:
            raise ProviderConfigError("model_rules.adapter 无效")
        values["adapter"] = str(adapter)
    wire_api = value.get("wire_api")
    if wire_api is not None:
        if str(wire_api) not in WIRE_APIS:
            raise ProviderConfigError("model_rules.wire_api 无效")
        values["protocol"] = str(wire_api)
    capabilities = value.get("capabilities_json")
    if capabilities is not None:
        if not isinstance(capabilities, dict):
            raise ProviderConfigError("model_rules.capabilities_json 必须是对象")
        values["capabilities_json"] = dict(capabilities)
    return ModelRuleDefinition(match, values)


def _parse_template(value: Any) -> ProviderTemplate:
    if not isinstance(value, dict):
        raise ProviderConfigError("模板必须是对象")
    template_id = _required_text(value.get("template_id"), "template_id", 100)
    name = _required_text(value.get("name"), f"{template_id}.name", 120)
    provider = _required_text(value.get("provider"), f"{template_id}.provider", 80)
    base_url = _required_text(value.get("base_url"), f"{template_id}.base_url", 1000).rstrip("/")
    parsed_url = urlsplit(base_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise ProviderConfigError(f"{template_id}.base_url 必须是有效的 HTTP/HTTPS 地址")
    wire_api = _required_text(value.get("wire_api"), f"{template_id}.wire_api", 80)
    if wire_api not in WIRE_APIS:
        raise ProviderConfigError(f"{template_id}.wire_api 无效")
    default_adapter = _optional_text(
        value.get("default_adapter") or "generic_openai",
        f"{template_id}.default_adapter",
        80,
    )
    if default_adapter not in ADAPTER_IDS:
        raise ProviderConfigError(f"{template_id}.default_adapter 无效")
    description = _optional_text(
        value.get("description"), f"{template_id}.description", 500
    )
    raw_models = value.get("models")
    if not isinstance(raw_models, list) or not raw_models:
        raise ProviderConfigError(f"{template_id}.models 必须是非空数组")
    models: list[BuiltinModelDefinition] = []
    seen_models: set[str] = set()
    for raw_model in raw_models:
        model = _parse_model(raw_model, template_id)
        identities = (model.model_id, *model.aliases)
        for identity in identities:
            if identity in seen_models:
                raise ProviderConfigError(f"{template_id} 模型或别名重复: {identity}")
            seen_models.add(identity)
        models.append(model)
    return ProviderTemplate(
        template_id=template_id,
        name=name,
        provider=provider,
        base_url=base_url,
        default_adapter=default_adapter,
        wire_api=wire_api,
        description=description,
        builtin_models=tuple(models),
    )


def _parse_model(value: Any, template_id: str) -> BuiltinModelDefinition:
    if not isinstance(value, dict):
        raise ProviderConfigError(f"{template_id}.models 包含非对象")
    model_id = _required_text(value.get("model_id"), f"{template_id}.model_id", 300)
    display_name = _optional_text(
        value.get("display_name"), f"{template_id}.{model_id}.display_name", 300
    ) or model_id
    aliases = value.get("aliases") or []
    if not isinstance(aliases, list):
        raise ProviderConfigError(f"{template_id}.{model_id}.aliases 必须是数组")
    normalized_aliases = tuple(
        dict.fromkeys(
            _required_text(item, f"{template_id}.{model_id}.alias", 300)
            for item in aliases
        )
    )
    enabled = value.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ProviderConfigError(f"{template_id}.{model_id}.enabled 必须是布尔值")
    reasoning_options = value.get("reasoning_options") or []
    if not isinstance(reasoning_options, list) or any(
        str(item) not in REASONING_EFFORTS for item in reasoning_options
    ):
        raise ProviderConfigError(f"{template_id}.{model_id}.reasoning_options 无效")
    adapter = value.get("adapter")
    if adapter is not None and str(adapter) not in ADAPTER_IDS:
        raise ProviderConfigError(f"{template_id}.{model_id}.adapter 无效")
    wire_api = value.get("wire_api")
    if wire_api is not None and str(wire_api) not in WIRE_APIS:
        raise ProviderConfigError(f"{template_id}.{model_id}.wire_api 无效")
    capabilities = value.get("capabilities_json") or {}
    if not isinstance(capabilities, dict):
        raise ProviderConfigError(f"{template_id}.{model_id}.capabilities_json 必须是对象")
    return BuiltinModelDefinition(
        model_id=model_id,
        display_name=display_name,
        aliases=normalized_aliases,
        enabled=enabled,
        context_window=_optional_positive_int(value.get("context_window")),
        max_output_tokens=_optional_positive_int(value.get("max_output_tokens")),
        supports_tools=_optional_bool(value.get("supports_tools")),
        supports_vision=_optional_bool(value.get("supports_vision")),
        supports_reasoning=_optional_bool(value.get("supports_reasoning")),
        reasoning_options=tuple(str(item) for item in reasoning_options),
        adapter=str(adapter) if adapter is not None else None,
        wire_api=str(wire_api) if wire_api is not None else None,
        capabilities_json=dict(capabilities),
    )


def _required_text(value: Any, label: str, max_length: int) -> str:
    text = str(value or "").strip()
    if not text or len(text) > max_length:
        raise ProviderConfigError(f"{label} 无效")
    return text


def _optional_text(value: Any, label: str, max_length: int) -> str:
    text = str(value or "").strip()
    if len(text) > max_length:
        raise ProviderConfigError(f"{label} 过长")
    return text


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise ProviderConfigError(f"{label} 必须是正整数")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise ProviderConfigError(f"{label} 必须是正整数") from error
    if parsed <= 0:
        raise ProviderConfigError(f"{label} 必须是正整数")
    return parsed


def _optional_positive_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    return _positive_int(value, "capacity")


def _optional_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ProviderConfigError("能力字段必须是布尔值")
    return value


__all__ = [
    "BuiltinModelDefinition",
    "ModelRuleDefinition",
    "ProviderConfig",
    "ProviderConfigError",
    "ProviderConfigService",
    "ProviderTemplate",
]
