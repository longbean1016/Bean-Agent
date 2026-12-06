import json
from pathlib import Path

import pytest

from model_settings.catalog import ModelCatalogService
from model_settings.discovery import DiscoveredModel
from model_settings.models import ModelRoute
from model_settings.provider_config import ProviderConfigService
from model_settings.secrets import MemorySecretStore
from model_settings.service import ModelSettingsService
from model_settings.store import ModelSettingsStore


class Discovery:
    async def list_models(self, connection, api_key):
        return [DiscoveredModel("dynamic-model", "Dynamic Model")]


def provider_config(tmp_path: Path) -> ProviderConfigService:
    path = tmp_path / "provider-config.json"
    path.write_text(json.dumps({
        "schema_version": 1,
        "revision": 7,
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
    assert models["personal-model"].available is True
