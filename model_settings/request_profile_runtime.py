"""解析模型请求 Profile 并创建通用运行时策略。"""

from __future__ import annotations

from agent.provider import ConfiguredRequestProfileStrategy
from model_settings.models import ADAPTER_IDS, ModelProfile
from model_settings.request_profiles import (
    BUILTIN_REQUEST_PROFILE_MAP,
    RequestProfileDefinition,
    normalize_request_profile,
)


class RequestProfileRegistry:
    """只解析冻结的 Profile 快照，不持有适配器注册表。"""

    def create(self, profile: ModelProfile) -> ConfiguredRequestProfileStrategy:
        return ConfiguredRequestProfileStrategy(self._definition(profile))

    def _definition(self, profile: ModelProfile) -> RequestProfileDefinition:
        raw = profile.capabilities_json.get("request_profile_definition")
        if not isinstance(raw, dict):
            profile_id = normalize_request_profile(profile.request_profile)
            return BUILTIN_REQUEST_PROFILE_MAP.get(
                profile_id,
                BUILTIN_REQUEST_PROFILE_MAP["generic"],
            )

        # 旧快照可能只保存 strategy 和少量字段。先按 profile ID 或旧标识找到
        # 对应内置定义，再用快照覆盖，避免升级后丢失尚未迁移的消息与思考规则。
        declared_profile_id = str(raw.get("profile_id") or "").strip()
        legacy_strategy = str(raw.get("strategy") or "").strip()
        raw_profile_id = (
            legacy_strategy
            if legacy_strategy and declared_profile_id in {"", "generic"}
            else declared_profile_id or profile.request_profile or "generic"
        )
        legacy_profile_id = normalize_request_profile(raw_profile_id)
        # 内置或旧 adapter 标识继承对应内置定义；自定义 Profile 从空声明
        # 开始，避免无意继承 generic 的字段丢弃规则或其他厂商语义。
        if raw_profile_id in BUILTIN_REQUEST_PROFILE_MAP or raw_profile_id in ADAPTER_IDS:
            base = BUILTIN_REQUEST_PROFILE_MAP.get(
                legacy_profile_id,
                BUILTIN_REQUEST_PROFILE_MAP["generic"],
            )
        else:
            base = RequestProfileDefinition(raw_profile_id)
        merged = base.to_dict()
        is_legacy_snapshot = bool(str(raw.get("strategy") or "").strip())
        for key, value in raw.items():
            # 旧快照会用 null 表示“当时没有该能力”，迁移时应继承新内置定义，
            # 否则会把 thinking/effort 等新增规则覆盖回空值。
            if is_legacy_snapshot and value is None:
                continue
            merged[key] = value
        return RequestProfileDefinition.from_dict(
            merged, fallback_profile_id=legacy_profile_id
        )


__all__ = ["RequestProfileRegistry"]
