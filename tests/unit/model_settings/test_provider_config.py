import json
from pathlib import Path

import pytest

from model_settings.provider_config import (
    ProviderConfigError,
    ProviderConfigService,
)


def write_config(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def test_provider_config_loads_templates_models_and_aliases(tmp_path: Path) -> None:
    path = write_config(tmp_path / "providers.json", {
        "schema_version": 1,
        "revision": 3,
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
                "display_name": "DeepSeek V4.1 Flash",
                "aliases": ["deepseek-v4.1-flash"],
                "enabled": True,
            }],
        }],
    })

    config = ProviderConfigService(path).load()

    assert config.revision == 3
    template = config.template("deepseek")
    assert template is not None
    assert template.builtin_models[0].model_id == "deepseek-flash"
    assert template.builtin_models[0].aliases == ("deepseek-v4.1-flash",)
    assert template.builtin_models[0].display_name == "DeepSeek V4.1 Flash"


@pytest.mark.parametrize("template_id", ["", "duplicate"])
def test_provider_config_rejects_invalid_or_duplicate_template_ids(
    tmp_path: Path, template_id: str
) -> None:
    first = {
        "template_id": template_id,
        "name": "First",
        "provider": "one",
        "base_url": "https://one.example/v1",
        "wire_api": "chat_completions",
        "models": [{"model_id": "m1", "display_name": "M1"}],
    }
    templates = [first]
    if template_id == "duplicate":
        templates.append({**first, "name": "Second"})
    path = write_config(tmp_path / "providers.json", {
        "schema_version": 1,
        "revision": 1,
        "templates": templates,
    })

    with pytest.raises(ProviderConfigError, match="template_id"):
        ProviderConfigService(path).load()


def test_provider_config_rejects_duplicate_models_and_invalid_protocol(tmp_path: Path) -> None:
    path = write_config(tmp_path / "providers.json", {
        "schema_version": 1,
        "revision": 1,
        "templates": [{
            "template_id": "dup",
            "name": "Dup",
            "provider": "dup",
            "base_url": "https://dup.example/v1",
            "wire_api": "unknown_wire",
            "models": [
                {"model_id": "m1", "display_name": "M1"},
                {"model_id": "m1", "display_name": "M1 duplicate"},
            ],
        }],
    })

    with pytest.raises(ProviderConfigError):
        ProviderConfigService(path).load()


def test_provider_config_preserves_last_good_snapshot_on_reload_failure(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    path = write_config(tmp_path / "providers.json", {
        "schema_version": 1,
        "revision": 2,
        "templates": [{
            "template_id": "one",
            "name": "One",
            "provider": "one",
            "base_url": "https://one.example/v1",
            "wire_api": "responses",
            "models": [{"model_id": "m1", "display_name": "M1"}],
        }],
    })
    service = ProviderConfigService(path)
    assert service.load().revision == 2
    path.write_text("not-json", encoding="utf-8")

    assert service.load().revision == 2
    assert "供应商配置重新加载失败" in caplog.text


def test_provider_config_rejects_invalid_base_url_and_schema_version(tmp_path: Path) -> None:
    base = {
        "schema_version": 1,
        "revision": 1,
        "templates": [{
            "template_id": "one",
            "name": "One",
            "provider": "one",
            "base_url": "not-a-url",
            "wire_api": "chat_completions",
            "models": [{"model_id": "m1", "display_name": "M1"}],
        }],
    }
    with pytest.raises(ProviderConfigError, match="base_url"):
        ProviderConfigService(write_config(tmp_path / "bad-url.json", base)).load()

    unsupported = {**base, "schema_version": 2}
    unsupported["templates"] = [{**base["templates"][0], "base_url": "https://one.example/v1"}]
    with pytest.raises(ProviderConfigError, match="schema_version"):
        ProviderConfigService(write_config(tmp_path / "bad-schema.json", unsupported)).load()



def test_provider_config_requires_template_provider_identity(tmp_path: Path) -> None:
    path = write_config(tmp_path / "providers.json", {
        "schema_version": 1,
        "revision": 1,
        "templates": [{
            "template_id": "one",
            "name": "One",
            "base_url": "https://one.example/v1",
            "wire_api": "chat_completions",
            "models": [{"model_id": "m1", "display_name": "M1"}],
        }],
    })

    with pytest.raises(ProviderConfigError, match="provider"):
        ProviderConfigService(path).load()


def test_repository_provider_config_is_valid() -> None:
    path = Path(__file__).resolve().parents[3] / "config" / "model-providers" / "builtin-providers.json"

    config = ProviderConfigService(path).load()

    assert config.revision >= 1
    assert len(config.templates) >= 20
    deepseek = config.template("deepseek")
    assert deepseek is not None
    assert deepseek.name == "DeepSeek"
    assert [model.model_id for model in deepseek.builtin_models] == [
        "deepseek-flash", "deepseek-v4-pro",
    ]
    assert deepseek.wire_api == "chat_completions"
    capabilities = config.model_rule_values(
        "deepseek-v4-pro", provider="deepseek", wire_api="chat_completions"
    )
    assert capabilities["supports_reasoning"] is True
    assert capabilities["reasoning_options"] == ("none", "low", "high", "max")
    assert capabilities["supports_tools"] is True

def test_provider_config_loads_request_profiles_and_model_rule_selection(tmp_path: Path) -> None:
    path = write_config(tmp_path / "providers.json", {
        "schema_version": 1,
        "revision": 4,
        "request_profiles": [{
            "profile_id": "deepseek_reasoning",
            "strategy": "deepseek",
            "extra_body": {"thinking_mode": "deep"},
            "response_reasoning_paths": ["reasoning_content", "reasoning"],
            "allowed_wire_apis": ["chat_completions"],
            "semantic_revision": 2,
        }],
        "model_rules": [{
            "match": "deepseek-.*",
            "request_profile": "deepseek_reasoning",
        }],
        "templates": [{
            "template_id": "deepseek",
            "name": "DeepSeek",
            "provider": "deepseek",
            "base_url": "https://api.deepseek.com/v1",
            "wire_api": "chat_completions",
            "models": [{"model_id": "deepseek-flash", "display_name": "DeepSeek Flash"}],
        }],
    })

    config = ProviderConfigService(path).load()

    profile = config.request_profile("deepseek_reasoning")
    assert profile is not None
    assert profile.profile_id == "deepseek_reasoning"
    assert profile.normalize_effort_map == {"medium": "high", "xhigh": "max"}
    assert profile.extra_body == {"thinking_mode": "deep"}
    assert profile.response_reasoning_paths == ("reasoning_content", "reasoning")
    assert profile.allowed_wire_apis == ("chat_completions",)
    assert profile.semantic_revision == 2
    assert config.model_rule_values("deepseek-flash")["request_profile"] == "deepseek_reasoning"

def test_provider_config_matches_model_rules_by_connection_identity(tmp_path: Path) -> None:
    path = write_config(tmp_path / "providers.json", {
        "schema_version": 1,
        "revision": 5,
        "request_profiles": [
            {"profile_id": "deepseek_reasoning", "strategy": "deepseek"},
            {"profile_id": "qwen_thinking", "strategy": "qwen_dashscope"},
        ],
        "model_rules": [
            {
                "match": "same-model",
                "provider_match": "deepseek",
                "request_profile": "deepseek_reasoning",
            },
            {
                "match": "same-model",
                "provider_match": "qwen",
                "wire_api": "chat_completions",
                "request_profile": "qwen_thinking",
            },
        ],
        "templates": [{
            "template_id": "one",
            "name": "One",
            "provider": "one",
            "base_url": "https://one.example/v1",
            "wire_api": "chat_completions",
            "models": [{"model_id": "same-model", "display_name": "Same"}],
        }],
    })

    config = ProviderConfigService(path).load()

    assert config.model_rule_values(
        "same-model", provider="deepseek", template_id="one",
        wire_api="chat_completions", base_url="https://one.example/v1",
    )["request_profile"] == "deepseek_reasoning"
    assert config.model_rule_values(
        "same-model", provider="qwen", template_id="one",
        wire_api="chat_completions", base_url="https://one.example/v1",
    )["request_profile"] == "qwen_thinking"
    assert "request_profile" not in config.model_rule_values(
        "same-model", provider="qwen", template_id="one",
        wire_api="anthropic_messages", base_url="https://one.example/v1",
    )

def test_template_model_can_reference_configured_request_profile(tmp_path: Path) -> None:
    path = write_config(tmp_path / "providers.json", {
        "schema_version": 1,
        "revision": 6,
        "request_profiles": [{
            "profile_id": "custom_reasoning",
            "strategy": "generic_openai",
            "thinking_parameter": "thinking.type",
            "thinking_enabled_value": "enabled",
            "thinking_disabled_value": "disabled",
            "reasoning_effort_parameter": "reasoning.effort",
            "reasoning_effort_map": {"high": "deep"},
        }],
        "templates": [{
            "template_id": "custom",
            "name": "Custom",
            "provider": "custom",
            "base_url": "https://custom.example/v1",
            "wire_api": "chat_completions",
            "models": [{
                "model_id": "custom-reasoner",
                "display_name": "Custom Reasoner",
                "request_profile": "custom_reasoning",
            }],
        }],
    })

    config = ProviderConfigService(path).load()

    template = config.template("custom")
    assert template is not None
    assert template.builtin_models[0].request_profile == "custom_reasoning"
    profile = config.request_profile("custom_reasoning")
    assert profile is not None
    assert profile.thinking_parameter == "thinking.type"
    assert profile.reasoning_effort_map == {"high": "deep"}

def test_generic_profile_with_legacy_strategy_migrates_to_builtin_definition(
    tmp_path: Path,
) -> None:
    path = write_config(tmp_path / "providers.json", {
        "schema_version": 1,
        "revision": 9,
        "request_profiles": [{
            "profile_id": "generic",
            "strategy": "deepseek",
        }],
        "templates": [{
            "template_id": "test",
            "name": "Test",
            "provider": "test",
            "base_url": "https://example.com/v1",
            "wire_api": "chat_completions",
            "models": [{"model_id": "model"}],
        }],
    })

    profile = ProviderConfigService(path).load().request_profile("generic")

    assert profile is not None
    assert profile.normalize_effort_map == {"medium": "high", "xhigh": "max"}
    assert profile.ensure_tool_reasoning_content is True


def test_request_profile_rejects_empty_protocol_allow_list(tmp_path: Path) -> None:
    path = write_config(tmp_path / "providers.json", {
        "schema_version": 1,
        "revision": 7,
        "request_profiles": [{
            "profile_id": "blocked",
            "allowed_wire_apis": [],
        }],
        "templates": [{
            "template_id": "one",
            "name": "One",
            "provider": "one",
            "base_url": "https://one.example/v1",
            "wire_api": "chat_completions",
            "models": [{"model_id": "m1", "display_name": "M1"}],
        }],
    })

    with pytest.raises(ProviderConfigError, match="allowed_wire_apis"):
        ProviderConfigService(path).load()
