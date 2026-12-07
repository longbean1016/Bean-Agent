import json
from dataclasses import replace
from pathlib import Path

import pytest

from model_settings.catalog import ModelCatalogService
from model_settings.discovery import DiscoveredModel
from model_settings.models import ModelRoute
from model_settings.provider_config import ProviderConfigService
from model_settings.secrets import MemorySecretStore
from model_settings.service import ModelSettingsService, ModelSettingsValidationError
from model_settings.store import ModelSettingsStore


class Discovery:
    async def list_models(self, connection, api_key):
        return [DiscoveredModel("dynamic-model", "Dynamic Model")]


def provider_config(tmp_path: Path) -> ProviderConfigService:
    path = tmp_path / "provider-config.json"
    path.write_text(json.dumps({
        "schema_version": 1,
        "revision": 7,
        "request_profiles": [{
            "profile_id": "deepseek_reasoning",
            "strategy": "deepseek",
            "extra_body": {"thinking_mode": "deep"},
            "response_reasoning_paths": ["reasoning_content"],
            "allowed_wire_apis": ["chat_completions"],
            "semantic_revision": 1,
        }],
        "model_rules": [{
            "match": ".*deepseek-flash",
            "supports_reasoning": True,
            "reasoning_options": ["none", "low", "high", "max"],
            "request_profile": "deepseek_reasoning",
        }],
        "templates": [{
            "template_id": "deepseek",
            "name": "DeepSeek",
            "provider": "deepseek",
            "base_url": "https://api.deepseek.com/v1",
            "default_adapter": "deepseek",
            "wire_api": "chat_completions",
            "description": "DeepSeek Chat",
            "models": [
                {"model_id": "deepseek-flash", "display_name": "DeepSeek Flash", "enabled": True},
                {"model_id": "legacy-model", "display_name": "Legacy", "enabled": False},
            ],
        }],
    }, ensure_ascii=False), encoding="utf-8")
    return ProviderConfigService(path)


def service(tmp_path: Path) -> tuple[ModelSettingsService, ProviderConfigService]:
    provider = provider_config(tmp_path)
    settings = ModelSettingsService(
        ModelSettingsStore(tmp_path / "models.db"),
        MemorySecretStore(),
        Discovery(),
        ModelCatalogService(tmp_path / "catalog.json"),
        provider_config=provider,
    )
    return settings, provider


def test_template_connection_uses_versioned_builtin_members(tmp_path: Path) -> None:
    settings, _provider = service(tmp_path)

    connection = settings.create_connection({
        "template_id": "deepseek",
        "name": "我的 DeepSeek",
        "api_key": "secret",
    })

    assert connection["template_id"] == "deepseek"
    assert connection["provider_config_revision"] == 7
    assert connection["base_url"] == "https://api.deepseek.com/v1"
    models = {item["model_id"]: item for item in settings.list_connections()[0]["models"]}
    assert set(models) == {"deepseek-flash", "legacy-model"}
    assert models["deepseek-flash"]["source"] == "builtin"
    assert models["deepseek-flash"]["enabled"] is True
    assert models["deepseek-flash"]["supports_reasoning"] is True
    assert models["deepseek-flash"]["reasoning_options"] == ["none", "low", "high", "max"]
    assert models["deepseek-flash"]["request_profile"] == "deepseek_reasoning"
    assert models["legacy-model"]["enabled"] is False


def test_personal_model_survives_builtin_sync(tmp_path: Path) -> None:
    settings, _provider = service(tmp_path)
    connection = settings.create_connection({"template_id": "deepseek", "name": "DeepSeek", "api_key": "secret"})
    settings.save_manual_model(connection["id"], {"model_id": "personal-model"})

    settings.sync_provider_config()

    models = {item["model_id"]: item for item in settings.list_connections()[0]["models"]}
    assert models["personal-model"]["source"] == "personal"
    assert models["personal-model"]["available"] is True


def test_catalog_payload_exposes_provider_templates(tmp_path: Path) -> None:
    settings, _provider = service(tmp_path)

    payload = settings.provider_template_catalog()

    assert payload["revision"] == 7
    assert payload["templates"][0]["template_id"] == "deepseek"
    assert payload["templates"][0]["models"][0]["model_id"] == "deepseek-flash"


def test_provider_config_sync_migrates_explicit_alias_and_keeps_effort(tmp_path: Path) -> None:
    settings, provider = service(tmp_path)
    connection = settings.create_connection({
        "template_id": "deepseek",
        "name": "DeepSeek",
        "api_key": "secret",
    })
    settings.store.set_route("global", ModelRoute(
        connection["id"], "legacy-model", None
    ))
    provider.path.write_text(json.dumps({
        "schema_version": 1,
        "revision": 8,
        "templates": [{
            "template_id": "deepseek",
            "name": "DeepSeek",
            "provider": "deepseek",
            "base_url": "https://api.deepseek.com/v1",
            "default_adapter": "deepseek",
            "wire_api": "chat_completions",
            "description": "DeepSeek Chat",
            "models": [{
                "model_id": "deepseek-flash",
                "display_name": "DeepSeek Flash",
                "aliases": ["legacy-model"],
                "enabled": True,
                "supports_reasoning": True,
                "reasoning_options": ["none", "high"],
            }],
        }],
    }, ensure_ascii=False), encoding="utf-8")

    settings.sync_provider_config()

    route = settings.get_route()
    assert route is not None
    assert route.model_id == "deepseek-flash"
    models = {item.model_id: item for item in settings.store.list_models(connection["id"])}
    assert models["deepseek-flash"].source == "builtin"
    assert models["legacy-model"].source == "builtin"
    assert models["legacy-model"].enabled is False
    assert models["legacy-model"].available is False


def test_provider_config_sync_retires_removed_builtin_but_keeps_personal(tmp_path: Path) -> None:
    settings, provider = service(tmp_path)
    connection = settings.create_connection({
        "template_id": "deepseek",
        "name": "DeepSeek",
        "api_key": "secret",
    })
    settings.save_manual_model(connection["id"], {"model_id": "personal-model"})
    provider.path.write_text(json.dumps({
        "schema_version": 1,
        "revision": 9,
        "templates": [{
            "template_id": "deepseek",
            "name": "DeepSeek",
            "provider": "deepseek",
            "base_url": "https://api.deepseek.com/v1",
            "default_adapter": "deepseek",
            "wire_api": "chat_completions",
            "description": "DeepSeek Chat",
            "models": [{
                "model_id": "deepseek-flash",
                "display_name": "DeepSeek Flash",
            }],
        }],
    }, ensure_ascii=False), encoding="utf-8")

    settings.sync_provider_config()

    models = {item.model_id: item for item in settings.store.list_models(connection["id"])}
    assert models["legacy-model"].available is False
    assert models["legacy-model"].enabled is False
    assert models["personal-model"].source == "personal"

def test_provider_config_sync_preserves_explicit_model_enabled_override(tmp_path: Path) -> None:
    settings, provider = service(tmp_path)
    connection = settings.create_connection({
        "template_id": "deepseek",
        "name": "DeepSeek",
        "api_key": "secret",
    })
    settings.update_model(connection["id"], "deepseek-flash", {"enabled": False})
    provider.path.write_text(json.dumps({
        "schema_version": 1,
        "revision": 8,
        "templates": [{
            "template_id": "deepseek",
            "name": "DeepSeek",
            "provider": "deepseek",
            "base_url": "https://api.deepseek.com/v1",
            "default_adapter": "deepseek",
            "wire_api": "chat_completions",
            "description": "DeepSeek Chat",
            "models": [{
                "model_id": "deepseek-flash",
                "display_name": "DeepSeek Flash",
                "enabled": True,
            }],
        }],
    }, ensure_ascii=False), encoding="utf-8")

    settings.sync_provider_config()

    model = settings.store.get_model(connection["id"], "deepseek-flash")
    assert model is not None
    assert model.enabled is False
    assert model.user_overrides["enabled"] is False

def test_provider_config_sync_normalizes_route_when_model_loses_reasoning(tmp_path: Path) -> None:
    settings, provider = service(tmp_path)
    connection = settings.create_connection({
        "template_id": "deepseek",
        "name": "DeepSeek",
        "api_key": "secret",
    })
    base_template = {
        "template_id": "deepseek",
        "name": "DeepSeek",
        "provider": "deepseek",
        "base_url": "https://api.deepseek.com/v1",
        "default_adapter": "deepseek",
        "wire_api": "chat_completions",
        "description": "DeepSeek Chat",
    }
    provider.path.write_text(json.dumps({
        "schema_version": 1,
        "revision": 8,
        "templates": [{
            **base_template,
            "models": [{
                "model_id": "deepseek-flash",
                "display_name": "DeepSeek Flash",
                "supports_reasoning": True,
                "reasoning_options": ["none", "high"],
            }],
        }],
    }, ensure_ascii=False), encoding="utf-8")
    settings.sync_provider_config()
    settings.store.set_route("global", ModelRoute(connection["id"], "deepseek-flash", "high"))

    provider.path.write_text(json.dumps({
        "schema_version": 1,
        "revision": 9,
        "templates": [{
            **base_template,
            "models": [{
                "model_id": "deepseek-flash",
                "display_name": "DeepSeek Flash",
                "supports_reasoning": False,
            }],
        }],
    }, ensure_ascii=False), encoding="utf-8")

    settings.sync_provider_config()

    route = settings.get_route()
    assert route is not None
    assert route.reasoning_effort is None

def test_provider_config_sync_adds_models_keeps_user_fields_and_is_idempotent(tmp_path: Path) -> None:
    settings, provider = service(tmp_path)
    connection = settings.create_connection({
        "template_id": "deepseek",
        "name": "我的 DeepSeek",
        "api_key": "secret",
    })
    settings.update_connection(connection["id"], {
        "name": "私有 DeepSeek",
        "base_url": "https://proxy.example.com/v1",
    })
    settings.update_model(connection["id"], "deepseek-flash", {
        "display_name": "我的 Flash",
    })
    provider.path.write_text(json.dumps({
        "schema_version": 1,
        "revision": 8,
        "templates": [{
            "template_id": "deepseek",
            "name": "DeepSeek",
            "provider": "deepseek",
            "base_url": "https://api.deepseek.com/v1",
            "default_adapter": "deepseek",
            "wire_api": "chat_completions",
            "description": "DeepSeek Chat",
            "models": [
                {"model_id": "deepseek-flash", "display_name": "DeepSeek Flash"},
                {"model_id": "deepseek-v4-pro", "display_name": "DeepSeek V4 Pro"},
                {"model_id": "deepseek-v4-max", "display_name": "DeepSeek V4 Max"},
            ],
        }],
    }, ensure_ascii=False), encoding="utf-8")

    settings.sync_provider_config()

    saved_connection = settings.store.get_connection(connection["id"])
    assert saved_connection is not None
    assert saved_connection.name == "私有 DeepSeek"
    assert saved_connection.base_url == "https://proxy.example.com/v1"
    assert saved_connection.provider_config_revision == 8
    models = {item.model_id: item for item in settings.store.list_models(connection["id"])}
    assert models["deepseek-flash"].display_name == "我的 Flash"
    assert models["deepseek-v4-max"].source == "builtin"
    revisions = {model_id: model.revision for model_id, model in models.items()}

    settings.sync_provider_config()

    models_after = {item.model_id: item for item in settings.store.list_models(connection["id"])}
    assert {model_id: model.revision for model_id, model in models_after.items()} == revisions
    assert settings.store.get_connection(connection["id"]).provider_config_revision == 8

@pytest.mark.asyncio
async def test_discovery_preserves_builtin_and_personal_membership(tmp_path: Path) -> None:
    settings, _provider = service(tmp_path)
    connection = settings.create_connection({
        "template_id": "deepseek",
        "name": "DeepSeek",
        "api_key": "secret",
    })
    settings.save_manual_model(connection["id"], {"model_id": "personal-model"})

    await settings.discover_models(connection["id"])

    models = {item.model_id: item for item in settings.store.list_models(connection["id"])}
    assert models["deepseek-flash"].source == "builtin"
    assert models["deepseek-flash"].available is True
    assert models["personal-model"].source == "personal"
    assert models["dynamic-model"].source == "discovered"

def test_provider_config_sync_does_not_migrate_alias_to_disabled_target(tmp_path: Path) -> None:
    settings, provider = service(tmp_path)
    connection = settings.create_connection({
        "template_id": "deepseek",
        "name": "DeepSeek",
        "api_key": "secret",
    })
    settings.store.set_route("global", ModelRoute(connection["id"], "legacy-model", None))
    provider.path.write_text(json.dumps({
        "schema_version": 1,
        "revision": 8,
        "templates": [{
            "template_id": "deepseek",
            "name": "DeepSeek",
            "provider": "deepseek",
            "base_url": "https://api.deepseek.com/v1",
            "default_adapter": "deepseek",
            "wire_api": "chat_completions",
            "description": "DeepSeek Chat",
            "models": [{
                "model_id": "deepseek-flash",
                "display_name": "DeepSeek Flash",
                "aliases": ["legacy-model"],
                "enabled": False,
            }],
        }],
    }, ensure_ascii=False), encoding="utf-8")

    settings.sync_provider_config()

    route = settings.get_route()
    assert route is not None
    assert route.model_id == "legacy-model"
    target = settings.store.get_model(connection["id"], "deepseek-flash")
    assert target is not None and target.enabled is False

def test_template_connection_rolls_back_when_model_save_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings, _provider = service(tmp_path)
    original_save_model = settings.store.save_model
    calls = 0

    def fail_second_model(profile):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("model write failed")
        return original_save_model(profile)

    monkeypatch.setattr(settings.store, "save_model", fail_second_model)

    with pytest.raises(RuntimeError, match="model write failed"):
        settings.create_connection({
            "template_id": "deepseek",
            "name": "DeepSeek",
            "api_key": "secret",
        })

    assert settings.store.list_connections() == []
    assert settings._secrets._values == {}

def test_manual_model_cannot_take_over_template_member(tmp_path: Path) -> None:
    settings, _provider = service(tmp_path)
    connection = settings.create_connection({
        "template_id": "deepseek",
        "name": "DeepSeek",
        "api_key": "secret",
    })

    with pytest.raises(ModelSettingsValidationError, match="供应商模板"):
        settings.save_manual_model(connection["id"], {"model_id": "deepseek-flash"})

    model = settings.store.get_model(connection["id"], "deepseek-flash")
    assert model is not None
    assert model.source == "builtin"


def test_provider_config_sync_is_idempotent_with_catalog_metadata(tmp_path: Path) -> None:
    settings, _provider = service(tmp_path)
    settings._catalog._catalog = {
        "deepseek": {
            "models": {
                "deepseek-flash": {"name": "Catalog Flash"},
            }
        }
    }
    connection = settings.create_connection({
        "template_id": "deepseek",
        "name": "DeepSeek",
        "api_key": "secret",
    })
    settings.sync_provider_config()
    before = {item.model_id: item.revision for item in settings.store.list_models(connection["id"])}

    settings.sync_provider_config()

    after = {item.model_id: item.revision for item in settings.store.list_models(connection["id"])}
    assert after == before

def test_manual_model_receives_provider_request_profile(tmp_path: Path) -> None:
    settings, _provider = service(tmp_path)
    connection = settings.create_connection({
        "name": "DeepSeek Gateway",
        "provider": "deepseek",
        "base_url": "https://gateway.example.com/v1",
        "api_key": "secret",
    })

    saved = settings.save_manual_model(
        connection["id"], {"model_id": "deepseek-flash"}
    )

    assert saved["request_profile"] == "deepseek_reasoning"
    assert saved["adapter"] == "deepseek"
    assert saved["supports_reasoning"] is True

@pytest.mark.asyncio
async def test_discovered_model_receives_provider_request_profile(tmp_path: Path) -> None:
    settings, _provider = service(tmp_path)
    connection = settings.create_connection({
        "name": "DeepSeek Gateway",
        "provider": "deepseek",
        "base_url": "https://gateway.example.com/v1",
        "api_key": "secret",
    })

    class DeepSeekDiscovery:
        async def list_models(self, connection, api_key):
            return [DiscoveredModel("deepseek-flash", "DeepSeek Flash")]

    settings._discovery = DeepSeekDiscovery()
    await settings.discover_models(connection["id"])

    model = settings.store.get_model(connection["id"], "deepseek-flash")
    assert model is not None
    assert model.request_profile == "deepseek_reasoning"
    assert model.adapter == "deepseek"

def test_provider_rules_preserve_probe_capabilities_during_refresh(tmp_path: Path) -> None:
    settings, _provider = service(tmp_path)
    connection = settings.create_connection({
        "template_id": "deepseek",
        "name": "DeepSeek",
        "api_key": "secret",
    })
    model = settings.store.get_model(connection["id"], "deepseek-flash")
    assert model is not None
    settings.store.save_model(replace(
        model,
        supports_reasoning=False,
        reasoning_options=(),
        capability_source="probe",
        capability_confidence="high",
        capabilities_json={"probe": {"verified": True}},
        user_overrides={"reasoning_options": []},
    ))
    settings._catalog._catalog = {
        "deepseek": {"models": {"deepseek-flash": {"name": "Catalog Flash"}}}
    }

    settings.refresh_cached_profiles()

    refreshed = settings.store.get_model(connection["id"], "deepseek-flash")
    assert refreshed is not None
    assert refreshed.capability_source == "probe"
    assert refreshed.capability_confidence == "high"
    assert refreshed.supports_reasoning is False
    assert refreshed.capabilities_json["probe"] == {"verified": True}
