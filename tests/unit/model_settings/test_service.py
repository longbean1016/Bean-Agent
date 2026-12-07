from pathlib import Path

import pytest

from agent.provider import supported_wire_apis
from model_settings.catalog import ModelCatalogService
from model_settings.discovery import DiscoveredModel
from model_settings.models import WIRE_APIS, ModelRoute
from model_settings.secrets import MemorySecretStore
from model_settings.service import ModelSettingsService, ModelSettingsValidationError
from model_settings.store import ModelSettingsStore


class Discovery:
    async def list_models(self, connection, api_key):
        assert api_key == "top-secret"
        return [DiscoveredModel("model-a", "Model A")]


def service(tmp_path: Path) -> ModelSettingsService:
    return ModelSettingsService(
        ModelSettingsStore(tmp_path / "models.db"),
        MemorySecretStore(),
        Discovery(),
        ModelCatalogService(tmp_path / "catalog.json"),
    )


@pytest.mark.asyncio
async def test_connection_discovery_and_route_round_trip_without_key_exposure(tmp_path: Path) -> None:
    settings = service(tmp_path)
    connection = settings.create_connection({
        "name": "私有网关", "provider": "", "base_url": "https://example.com/v1/chat/completions",
        "api_key": "top-secret", "default_adapter": "generic_openai",
    })
    models = await settings.discover_models(connection["id"])
    assert settings.discovery_runs(connection["id"])[0]["status"] == "success"
    route = settings.set_route(ModelRoute(connection["id"], models[0]["model_id"]))

    payload = settings.list_connections()[0]
    assert payload["base_url"] == "https://example.com/v1"
    assert payload["wire_api"] == "chat_completions"
    assert payload["has_api_key"] is True
    assert payload["api_key_preview"] == "top-...cret"
    assert "api_key" not in payload
    assert settings.get_connection_api_key(connection["id"]) == "top-secret"
    assert settings.get_route() == route
    assert b"top-secret" not in (tmp_path / "models.db").read_bytes()


@pytest.mark.asyncio
async def test_model_list_test_does_not_replace_saved_models(tmp_path: Path) -> None:
    settings = service(tmp_path)
    connection = settings.create_connection({
        "name": "私有网关", "base_url": "https://example.com/v1", "api_key": "top-secret",
    })

    result = await settings.test_model_list(connection["id"])

    assert result == {
        "ok": True,
        "connection_id": connection["id"],
        "connection_name": "私有网关",
        "model_count": 1,
    }
    assert settings.store.list_models(connection["id"]) == []


@pytest.mark.parametrize(
    ("provider", "base_url", "wire_api", "expected"),
    [
        ("deepseek", "https://api.deepseek.com/v1", "chat_completions", "generic_openai"),
        ("qwen", "https://dashscope.aliyuncs.com/compatible-mode/v1", "chat_completions", "generic_openai"),
        ("openai", "https://api.openai.com/v1", "responses", "generic_openai"),
        ("private", "https://gateway.example.com/v1", "chat_completions", "generic_openai"),
    ],
)
def test_connection_creation_uses_generic_adapter_without_template(
    tmp_path: Path, provider: str, base_url: str, wire_api: str, expected: str
) -> None:
    settings = service(tmp_path)

    connection = settings.create_connection({
        "name": provider,
        "provider": provider,
        "base_url": base_url,
        "api_key": "top-secret",
        "wire_api": wire_api,
    })

    assert connection["default_adapter"] == expected


def test_connection_update_does_not_infer_adapter_from_provider(tmp_path: Path) -> None:
    settings = service(tmp_path)
    connection = settings.create_connection({
        "name": "Gateway",
        "provider": "private",
        "base_url": "https://gateway.example.com/v1",
        "api_key": "top-secret",
    })

    updated = settings.update_connection(connection["id"], {
        "provider": "deepseek",
        "base_url": "https://api.deepseek.com/v1",
    })

    assert updated["default_adapter"] == "generic_openai"


def test_connection_creation_rejects_renderer_supplied_builtin_members(tmp_path: Path) -> None:
    settings = service(tmp_path)

    with pytest.raises(ModelSettingsValidationError, match="供应商模板"):
        settings.create_connection({
            "name": "连接",
            "base_url": "https://example.com/v1",
            "api_key": "top-secret",
            "builtin_model_ids": ["deepseek-v4.1-flash"],
        })


def test_route_rejects_unsupported_reasoning_effort(tmp_path: Path) -> None:
    settings = service(tmp_path)
    connection = settings.create_connection({
        "name": "连接", "base_url": "https://example.com/v1", "api_key": "top-secret",
    })
    settings.save_manual_model(connection["id"], {"model_id": "plain"})
    with pytest.raises(ModelSettingsValidationError, match="不支持"):
        settings.set_route(ModelRoute(connection["id"], "plain", "high"))


def test_manual_model_accepts_explicit_prompt_cache_capabilities(tmp_path: Path) -> None:
    settings = service(tmp_path)
    connection = settings.create_connection({
        "name": "连接",
        "base_url": "https://example.com/v1",
        "api_key": "top-secret",
    })

    saved = settings.save_manual_model(connection["id"], {
        "model_id": "cached-model",
        "prompt_cache": {
            "key_policy": "session",
            "protocols": {
                "chat_completions": {"supports_cache_key": True},
            },
        },
    })

    profile = settings.store.get_model(connection["id"], saved["model_id"])
    assert profile is not None
    assert profile.capabilities_json["prompt_cache"]["key_policy"] == "session"


def test_route_explains_that_disabled_connection_must_be_enabled(tmp_path: Path) -> None:
    settings = service(tmp_path)
    connection = settings.create_connection({
        "name": "连接", "base_url": "https://example.com/v1", "api_key": "top-secret",
        "enabled": False,
    })
    settings.save_manual_model(connection["id"], {"model_id": "plain"})

    with pytest.raises(ModelSettingsValidationError, match="连接已停用"):
        settings.set_route(ModelRoute(connection["id"], "plain"))


def test_manual_reasoning_toggle_can_be_saved_and_routed(tmp_path: Path) -> None:
    settings = service(tmp_path)
    connection = settings.create_connection({
        "name": "连接", "base_url": "https://example.com/v1", "api_key": "top-secret",
    })
    settings.save_manual_model(connection["id"], {"model_id": "toggle-model"})

    updated = settings.update_model(connection["id"], "toggle-model", {
        "supports_reasoning": True,
        "reasoning_options": ["none", "enabled"],
    })
    route = settings.set_route(ModelRoute(connection["id"], "toggle-model", "enabled"))

    assert updated["reasoning_options"] == ["none", "enabled"]
    assert route.reasoning_effort == "enabled"


def test_manual_reasoning_options_reject_unknown_value(tmp_path: Path) -> None:
    settings = service(tmp_path)
    connection = settings.create_connection({
        "name": "连接", "base_url": "https://example.com/v1", "api_key": "top-secret",
    })
    settings.save_manual_model(connection["id"], {"model_id": "reasoner"})

    with pytest.raises(ModelSettingsValidationError, match="推理选项无效"):
        settings.update_model(connection["id"], "reasoner", {
            "supports_reasoning": True,
            "reasoning_options": ["turbo"],
        })
def test_connection_wire_api_defaults_and_model_override(tmp_path: Path) -> None:
    settings = service(tmp_path)
    connection = settings.create_connection({
        "name": "Responses 网关",
        "base_url": "https://example.com/v1",
        "api_key": "top-secret",
        "wire_api": "responses",
    })
    assert connection["wire_api"] == "responses"

    settings.save_manual_model(connection["id"], {"model_id": "inherit"})
    settings.save_manual_model(connection["id"], {
        "model_id": "override",
        "protocol": "chat_completions",
    })
    inherited = settings.store.get_model(connection["id"], "inherit")
    overridden = settings.store.get_model(connection["id"], "override")
    assert inherited is not None and inherited.protocol == "responses"
    assert overridden is not None and overridden.protocol == "chat_completions"

    settings.update_connection(connection["id"], {"wire_api": "chat_completions"})
    inherited = settings.store.get_model(connection["id"], "inherit")
    overridden = settings.store.get_model(connection["id"], "override")
    assert inherited is not None and inherited.protocol == "chat_completions"
    assert overridden is not None and overridden.protocol == "chat_completions"

    settings.update_connection(connection["id"], {"wire_api": "responses"})
    inherited = settings.store.get_model(connection["id"], "inherit")
    overridden = settings.store.get_model(connection["id"], "override")
    assert inherited is not None and inherited.protocol == "responses"
    assert overridden is not None and overridden.protocol == "chat_completions"


def test_connection_rejects_unknown_wire_api(tmp_path: Path) -> None:
    settings = service(tmp_path)
    with pytest.raises(ModelSettingsValidationError, match="Wire API"):
        settings.create_connection({
            "name": "bad",
            "base_url": "https://example.com/v1",
            "api_key": "top-secret",
            "wire_api": "unsupported",
        })


@pytest.mark.parametrize("wire_api", [None, "", "  "])
def test_connection_rejects_blank_wire_api(tmp_path: Path, wire_api: str | None) -> None:
    settings = service(tmp_path)
    with pytest.raises(ModelSettingsValidationError, match="Wire API"):
        settings.create_connection({
            "name": "bad",
            "base_url": "https://example.com/v1",
            "api_key": "top-secret",
            "wire_api": wire_api,
        })


def test_model_can_restore_connection_wire_api_inheritance(tmp_path: Path) -> None:
    settings = service(tmp_path)
    connection = settings.create_connection({
        "name": "连接",
        "base_url": "https://example.com/v1",
        "api_key": "top-secret",
        "wire_api": "responses",
    })
    settings.save_manual_model(connection["id"], {
        "model_id": "model-a",
        "protocol": "chat_completions",
    })

    saved = settings.update_model(connection["id"], "model-a", {"inherit_protocol": True})
    profile = settings.store.get_model(connection["id"], "model-a")

    assert saved["protocol"] == "responses"
    assert profile is not None
    assert profile.protocol == "responses"
    assert "protocol" not in profile.user_overrides


def test_model_capabilities_json_replaces_previous_override(tmp_path: Path) -> None:
    settings = service(tmp_path)
    connection = settings.create_connection({
        "name": "连接",
        "base_url": "https://example.com/v1",
        "api_key": "top-secret",
    })
    settings.save_manual_model(connection["id"], {
        "model_id": "model-a",
        "capabilities_json": {
            "reasoning": {"native": ["high"]},
            "prompt_cache": {"key_policy": "session"},
        },
    })

    settings.update_model(connection["id"], "model-a", {
        "capabilities_json": {"prompt_cache": {"key_policy": "omit"}},
    })
    profile = settings.store.get_model(connection["id"], "model-a")

    assert profile is not None
    assert profile.capabilities_json == {"prompt_cache": {"key_policy": "omit"}}


def test_model_capabilities_reject_invalid_known_sections(tmp_path: Path) -> None:
    settings = service(tmp_path)
    connection = settings.create_connection({
        "name": "连接",
        "base_url": "https://example.com/v1",
        "api_key": "top-secret",
    })
    settings.save_manual_model(connection["id"], {"model_id": "model-a"})

    with pytest.raises(ModelSettingsValidationError, match="能力配置"):
        settings.update_model(connection["id"], "model-a", {
            "capabilities_json": {"reasoning": "bad"},
        })


def test_inherit_protocol_requires_json_boolean(tmp_path: Path) -> None:
    settings = service(tmp_path)
    connection = settings.create_connection({
        "name": "连接",
        "base_url": "https://example.com/v1",
        "api_key": "top-secret",
    })
    settings.save_manual_model(connection["id"], {"model_id": "model-a"})

    with pytest.raises(ModelSettingsValidationError, match="inherit_protocol"):
        settings.update_model(connection["id"], "model-a", {"inherit_protocol": "false"})


@pytest.mark.parametrize("capabilities", [
    {"reasoning": None},
    {"prompt_cache": {"protocols": "bad"}},
    {"tool_schema": {"protocols": {"responses": {"mode": "unsupported"}}}},
])
def test_model_capabilities_reject_invalid_nested_structure(tmp_path: Path, capabilities: dict) -> None:
    settings = service(tmp_path)
    connection = settings.create_connection({
        "name": "连接",
        "base_url": "https://example.com/v1",
        "api_key": "top-secret",
    })
    settings.save_manual_model(connection["id"], {"model_id": "model-a"})

    with pytest.raises(ModelSettingsValidationError, match="能力配置"):
        settings.update_model(connection["id"], "model-a", {
            "capabilities_json": capabilities,
        })

def test_updating_model_reasoning_capabilities_normalizes_saved_routes(tmp_path: Path) -> None:
    settings = service(tmp_path)
    connection = settings.create_connection({
        "name": "连接",
        "base_url": "https://example.com/v1",
        "api_key": "top-secret",
    })
    settings.save_manual_model(connection["id"], {
        "model_id": "reasoner",
        "supports_reasoning": True,
        "reasoning_options": ["none", "high"],
    })
    settings.set_route(ModelRoute(connection["id"], "reasoner", "high"))

    settings.update_model(connection["id"], "reasoner", {
        "supports_reasoning": True,
        "reasoning_options": ["none", "low"],
    })

    route = settings.get_route()
    assert route is not None
    assert route.reasoning_effort is None

def test_connection_supports_anthropic_messages_and_model_inheritance(tmp_path: Path) -> None:
    settings = service(tmp_path)
    connection = settings.create_connection({
        "name": "Anthropic",
        "base_url": "https://api.anthropic.com/v1/messages",
        "api_key": "top-secret",
        "wire_api": "anthropic_messages",
    })

    assert connection["wire_api"] == "anthropic_messages"
    assert connection["base_url"] == "https://api.anthropic.com/v1"
    settings.save_manual_model(connection["id"], {"model_id": "claude-test"})
    profile = settings.store.get_model(connection["id"], "claude-test")
    assert profile is not None
    assert profile.protocol == "anthropic_messages"

def test_wire_api_registry_matches_runtime_adapters() -> None:
    assert set(WIRE_APIS) == set(supported_wire_apis())
