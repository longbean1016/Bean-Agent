from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path

import pytest

from agent.config_models import LLMConfig
from model_settings.request_profile_runtime import RequestProfileRegistry
from model_settings.catalog import ModelCatalogService
from model_settings.models import ModelConnection, ModelProfile, ModelRoute
from model_settings.provider_manager import (
    ModelInvocationTestError,
    ProviderManager,
    provider_label_from_url,
)
from model_settings.secrets import MemorySecretStore
from model_settings.service import ModelSettingsService, ModelSettingsValidationError
from model_settings.store import ModelSettingsStore


class Discovery:
    async def list_models(self, connection, api_key):
        return []


def setup(
    tmp_path: Path,
    *,
    protocol: str = "chat_completions",
    capabilities_json: dict[str, object] | None = None,
    provider: str = "deepseek",
    base_url: str = "https://example.com/v1",
    request_profile: str = "deepseek_reasoning",
    adapter: str = "deepseek",
    supports_vision: bool | None = None,
):
    store = ModelSettingsStore(tmp_path / "models.db")
    secrets = MemorySecretStore()
    connection = store.save_connection(ModelConnection(
        "one", "连接", provider, base_url, "connection:one"
    ))
    profile = store.save_model(ModelProfile(
        "one", "reasoner", "Reasoner", context_window=64000, max_output_tokens=8000,
        supports_reasoning=True, reasoning_options=("low", "high"), adapter=adapter,
        request_profile=request_profile,
        supports_vision=supports_vision,
        metadata_source="models.dev:deepseek", protocol=protocol,
        capabilities_json=dict(capabilities_json or {}),
    ))
    secrets.set(connection.secret_ref, "secret-value")
    settings = ModelSettingsService(
        store, secrets, Discovery(), ModelCatalogService(tmp_path / "catalog.json")
    )
    manager = ProviderManager(store, secrets, RequestProfileRegistry(), LLMConfig(
        api_key="legacy",
        extra_body={
            "temperature": 0.2,
            "enable_thinking": True,
            "thinking": {"type": "enabled"},
            "reasoning_effort": "max",
        },
    ))
    return store, settings, manager, connection, profile


def _capture_chat_requests(provider) -> list[dict[str, object]]:
    requests: list[dict[str, object]] = []

    class Completions:
        async def create(self, **kwargs):
            requests.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(
                    message=SimpleNamespace(content="ok", tool_calls=[])
                )],
                usage=None,
            )

    async def close_client() -> None:
        return None

    provider._client = SimpleNamespace(
        chat=SimpleNamespace(completions=Completions()),
        close=close_client,
    )
    return requests

def test_unsupported_wire_api_is_rejected_before_provider_creation(tmp_path: Path) -> None:
    _store, settings, manager, _connection, _profile = setup(
        tmp_path,
        protocol="unsupported_wire",
    )

    with pytest.raises(ModelSettingsValidationError, match="不支持的 Wire API"):
        manager.freeze(
            settings,
            session_key="web:s",
            requested=ModelRoute("one", "reasoner"),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("supports_vision", [True, False])
async def test_provider_freezes_model_vision_capability(
    tmp_path: Path, supports_vision: bool
) -> None:
    _store, settings, manager, _connection, _profile = setup(
        tmp_path,
        supports_vision=supports_vision,
    )

    frozen = manager.freeze(
        settings,
        session_key="web:vision",
        requested=ModelRoute("one", "reasoner"),
    )
    lease = await manager.acquire(frozen.metadata())
    requests = _capture_chat_requests(lease.provider)

    await lease.provider.chat([{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            {"type": "text", "text": "看看这张图"},
        ],
    }])

    assert lease.provider.supports_vision is supports_vision
    content = requests[-1]["messages"][0]["content"]
    if supports_vision:
        assert content[0]["type"] == "image_url"
    else:
        assert "image_url" not in str(content)
        assert "当前模型不支持视觉输入" in str(content)
    await manager.release(lease)
    await manager.close()


@pytest.mark.asyncio
async def test_responses_protocol_is_frozen_from_model_profile(tmp_path: Path) -> None:
    _store, settings, manager, _connection, _profile = setup(
        tmp_path,
        protocol="responses",
    )

    frozen = manager.freeze(
        settings,
        session_key="web:responses",
        requested=ModelRoute("one", "reasoner"),
    )
    lease = await manager.acquire(frozen.metadata())

    assert lease.provider.wire_api == "responses"
    await manager.release(lease)
    await manager.close()


@pytest.mark.asyncio
async def test_session_cache_policy_is_frozen_without_using_session_as_key(
    tmp_path: Path,
) -> None:
    _store, settings, manager, _connection, _profile = setup(
        tmp_path,
        capabilities_json={
            "prompt_cache": {
                "key_policy": "session",
                "protocols": {
                    "chat_completions": {
                        "supports_cache_key": True,
                    },
                },
            },
        },
    )

    frozen = manager.freeze(
        settings,
        session_key="web:alpha",
        requested=ModelRoute("one", "reasoner"),
    )
    cache_policy = frozen.metadata()["prompt_cache_policy"]
    cache_key = cache_policy["request_fields"]["prompt_cache_key"]

    assert cache_key.startswith("bean-")
    assert cache_key != "web:alpha"
    assert cache_policy["cache_key"] == cache_key
    await manager.close()


@pytest.mark.asyncio
async def test_session_cache_policies_do_not_overwrite_each_other(
    tmp_path: Path,
) -> None:
    _store, settings, manager, _connection, _profile = setup(
        tmp_path,
        capabilities_json={
            "prompt_cache": {
                "key_policy": "session",
                "protocols": {
                    "chat_completions": {
                        "supports_cache_key": True,
                    },
                },
            },
        },
    )
    first = manager.freeze(
        settings,
        session_key="web:alpha",
        requested=ModelRoute("one", "reasoner"),
    )
    second = manager.freeze(
        settings,
        session_key="web:beta",
        requested=ModelRoute("one", "reasoner"),
    )

    first_lease = await manager.acquire(first.metadata())
    second_lease = await manager.acquire(second.metadata())

    first_key = first_lease.route.prompt_cache_policy.cache_key
    second_key = second_lease.route.prompt_cache_policy.cache_key
    assert first_key != second_key
    assert first.lease_key != second.lease_key
    assert first_lease.provider is second_lease.provider
    await manager.release(first_lease)
    await manager.release(second_lease)
    await manager.close()


@pytest.mark.asyncio
async def test_tool_schema_policy_is_frozen_from_profile_capability(
    tmp_path: Path,
) -> None:
    _store, settings, manager, _connection, _profile = setup(
        tmp_path,
        capabilities_json={
            "tool_schema": {
                "protocols": {
                    "chat_completions": {
                        "mode": "allowed_tools",
                        "allowed_tools_field": "allowed_tools",
                    },
                },
            },
        },
    )

    frozen = manager.freeze(
        settings,
        session_key="web:alpha",
        requested=ModelRoute("one", "reasoner"),
    )

    assert frozen.tool_schema_policy.mode.value == "allowed_tools"
    assert frozen.tool_schema_policy.allowed_tools_field == "allowed_tools"
    await manager.close()


@pytest.mark.asyncio
async def test_frozen_route_keeps_original_provider_after_connection_update(tmp_path: Path) -> None:
    store, settings, manager, connection, _profile = setup(tmp_path)
    first = manager.freeze(
        settings, session_key="web:s", requested=ModelRoute("one", "reasoner", "high")
    )
    store.save_connection(ModelConnection(
        connection.id, connection.name, connection.provider,
        "https://changed.example/v1", connection.secret_ref,
    ))
    second = manager.freeze(
        settings, session_key="web:s", requested=ModelRoute("one", "reasoner", "high")
    )

    first_lease = await manager.acquire(first.metadata())
    second_lease = await manager.acquire(second.metadata())
    assert first.lease_key != second.lease_key
    assert first_lease.provider is not second_lease.provider
    assert first_lease.provider._base_url == "https://example.com/v1"
    assert second_lease.provider._base_url == "https://changed.example/v1"
    assert first_lease.provider.runtime_id == first.runtime_id
    assert second_lease.provider.runtime_id == second.runtime_id
    assert "secret-value" not in str(first.metadata())
    await manager.release(first_lease)
    await manager.release(second_lease)
    await manager.close()


@pytest.mark.asyncio
async def test_same_frozen_route_reuses_client_and_reference_counts(tmp_path: Path) -> None:
    _store, settings, manager, _connection, _profile = setup(tmp_path)
    frozen = manager.freeze(settings, session_key="web:s", requested=ModelRoute("one", "reasoner", "low"))
    first = await manager.acquire(frozen.metadata())
    second = await manager.acquire(frozen.metadata())
    assert first.provider is second.provider
    assert manager._active[frozen.lease_key] == 2
    await manager.release(first)
    await manager.release(second)
    assert frozen.lease_key not in manager._active
    await manager.close()


@pytest.mark.asyncio
async def test_page_route_replaces_legacy_reasoning_fields_at_chat_boundary(
    tmp_path: Path,
) -> None:
    _store, settings, manager, _connection, _profile = setup(tmp_path)

    default_route = manager.freeze(
        settings, session_key="web:default", requested=ModelRoute("one", "reasoner")
    )
    explicit_route = manager.freeze(
        settings, session_key="web:high", requested=ModelRoute("one", "reasoner", "high")
    )
    default_lease = await manager.acquire(default_route.metadata())
    explicit_lease = await manager.acquire(explicit_route.metadata())
    default_requests = _capture_chat_requests(default_lease.provider)
    explicit_requests = _capture_chat_requests(explicit_lease.provider)

    await default_lease.provider.chat([{"role": "user", "content": "default"}])
    await explicit_lease.provider.chat([{"role": "user", "content": "explicit"}])

    assert default_requests[0]["reasoning_effort"] == "max"
    assert default_requests[0]["extra_body"] == {
        "temperature": 0.2,
        "thinking": {"type": "enabled"},
    }
    assert explicit_requests[0]["reasoning_effort"] == "high"
    assert explicit_requests[0]["extra_body"] == {
        "temperature": 0.2,
        "thinking": {"type": "enabled"},
    }
    await manager.release(default_lease)
    await manager.release(explicit_lease)
    await manager.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("request_profile", ["generic", "unknown_profile"])
async def test_generic_profile_does_not_forward_vendor_thinking_aliases(
    tmp_path: Path,
    request_profile: str,
) -> None:
    _store, settings, manager, _connection, _profile = setup(
        tmp_path,
        request_profile=request_profile,
        adapter="generic_openai",
    )
    frozen = manager.freeze(
        settings, session_key="web:generic", requested=ModelRoute("one", "reasoner")
    )
    lease = await manager.acquire(frozen.metadata())
    requests = _capture_chat_requests(lease.provider)

    await lease.provider.chat([{"role": "user", "content": "hello"}])

    assert requests[0]["extra_body"] == {"temperature": 0.2}
    assert "reasoning_effort" not in requests[0]
    await manager.release(lease)
    await manager.close()


@pytest.mark.asyncio
async def test_legacy_toml_extra_body_reaches_chat_through_migrated_profile(
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace

    _store, settings, manager, _connection, _profile = setup(tmp_path)
    frozen = manager.freeze(
        settings, session_key="web:legacy", requested=ModelRoute("one", "reasoner")
    )
    lease = await manager.acquire(frozen.metadata())
    requests = _capture_chat_requests(lease.provider)
    await lease.provider.chat([{"role": "user", "content": "hello"}])

    assert requests[0]["reasoning_effort"] == "max"
    assert requests[0]["extra_body"] == {
        "temperature": 0.2,
        "thinking": {"type": "enabled"},
    }
    await manager.release(lease)
    await manager.close()


@pytest.mark.asyncio
async def test_model_test_uses_selected_route_and_returns_public_identity(tmp_path: Path) -> None:
    _store, settings, manager, _connection, _profile = setup(tmp_path)
    frozen = manager.freeze(settings, session_key="web:s", requested=ModelRoute("one", "reasoner"))
    calls = []

    class Provider:
        async def chat(self, messages, tools=None, **kwargs):
            calls.append((messages, tools, kwargs))

        async def close(self):
            return None

    manager._providers[frozen.provider_key] = Provider()
    result = await manager.test_model(settings, ModelRoute("one", "reasoner"))

    assert result["connection_name"] == "连接"
    assert result["model_display_name"] == "Reasoner"
    assert result["adapter"] == "deepseek"
    assert result["request_profile"] == "deepseek_reasoning"
    assert calls[0][1] is None
    assert calls[0][2]["max_tokens"] == 8
    await manager.close()


@pytest.mark.asyncio
async def test_reasoning_model_test_uses_requested_effort_instead_of_forcing_disabled(
    tmp_path: Path,
) -> None:
    store, settings, manager, _connection, _profile = setup(tmp_path)
    frozen = manager.freeze(
        settings, session_key="web:s", requested=ModelRoute("one", "reasoner", "high")
    )
    calls = []

    class Provider:
        async def chat(self, messages, tools=None, **kwargs):
            calls.append(kwargs)
            return type("Response", (), {"thinking": "verified reasoning"})()

        async def close(self):
            return None

    manager._providers[frozen.provider_key] = Provider()
    result = await manager.test_model(settings, ModelRoute("one", "reasoner", "high"))

    assert calls[0]["disable_thinking"] is False
    assert calls[0]["max_tokens"] == 2048
    assert result["thinking_received"] is True
    updated = store.get_model("one", "reasoner")
    assert updated.capability_source == "probe"
    assert updated.capability_confidence == "high"
    await manager.close()


@pytest.mark.asyncio
async def test_model_test_classifies_forbidden_without_upstream_body(tmp_path: Path) -> None:
    _store, settings, manager, _connection, _profile = setup(tmp_path)
    frozen = manager.freeze(settings, session_key="web:s", requested=ModelRoute("one", "reasoner"))

    class ForbiddenProvider:
        async def chat(self, *args, **kwargs):
            error = RuntimeError("sensitive upstream response")
            error.status_code = 403
            raise error

        async def close(self):
            return None

    manager._providers[frozen.provider_key] = ForbiddenProvider()
    with pytest.raises(ModelInvocationTestError) as captured:
        await manager.test_model(settings, ModelRoute("one", "reasoner"))

    assert captured.value.code == "model_forbidden"
    assert captured.value.status_code == 403
    assert "连接“连接”" in str(captured.value)
    assert "sensitive" not in str(captured.value)
    await manager.close()

def test_provider_label_from_url_maps_known_hosts_and_preserves_unknown_hosts() -> None:
    assert provider_label_from_url("https://amr-link.open-design.ai/v1") == "opendesign"
    assert provider_label_from_url("https://api.deepseek.com/v1") == "deepseek"
    assert provider_label_from_url("https://custom.example.com/v1") == "custom.example.com"
    assert provider_label_from_url("not-a-url") == ""


@pytest.mark.asyncio
async def test_provider_label_falls_back_to_url_not_connection_name(tmp_path: Path) -> None:
    store, settings, manager, _connection, _profile = setup(
        tmp_path,
        provider="",
        base_url="https://amr-link.open-design.ai/v1",
    )
    try:
        frozen = manager.freeze(
            settings,
            session_key="web:provider-label",
            requested=ModelRoute("one", "reasoner"),
        )
        lease = await manager.acquire(frozen.metadata())
        assert lease.provider.provider_name == ""
        assert lease.provider.provider_label == "opendesign"
        assert lease.provider.endpoint_host == "amr-link.open-design.ai"
        assert lease.provider.adapter_name == "deepseek"
        await manager.release(lease)
    finally:
        await manager.close()
        store.close()
@pytest.mark.asyncio
async def test_anthropic_messages_protocol_is_frozen_from_model_profile(tmp_path: Path) -> None:
    _store, settings, manager, _connection, _profile = setup(
        tmp_path,
        protocol="anthropic_messages",
    )

    frozen = manager.freeze(
        settings,
        session_key="web:anthropic",
        requested=ModelRoute("one", "reasoner"),
    )
    lease = await manager.acquire(frozen.metadata())

    assert lease.provider.wire_api == "anthropic_messages"
    await manager.release(lease)
    await manager.close()


@pytest.mark.asyncio
async def test_reasoning_probe_respects_model_output_limit(tmp_path: Path) -> None:
    store, settings, manager, connection, profile = setup(tmp_path)
    store.save_model(replace(profile, max_output_tokens=1000))
    frozen = manager.freeze(
        settings, session_key="web:s", requested=ModelRoute("one", "reasoner", "high")
    )
    calls = []

    class Provider:
        async def chat(self, messages, tools=None, **kwargs):
            calls.append(kwargs)
            return type("Response", (), {"thinking": None})()

        async def close(self):
            return None

    manager._providers[frozen.provider_key] = Provider()
    await manager.test_model(settings, ModelRoute("one", "reasoner", "high"))

    assert calls[0]["max_tokens"] == 1000
    assert calls[0]["disable_thinking"] is True
    await manager.close()


@pytest.mark.asyncio
async def test_reasoning_probe_respects_context_window_budget(tmp_path: Path) -> None:
    store, settings, manager, _connection, profile = setup(tmp_path)
    store.save_model(replace(profile, context_window=1000, max_output_tokens=None))
    frozen = manager.freeze(
        settings, session_key="web:s", requested=ModelRoute("one", "reasoner", "high")
    )
    provider_max_tokens = manager._providers[frozen.provider_key].max_tokens
    calls = []

    class Provider:
        max_tokens = provider_max_tokens
        context_window = 1000
        system_prompt = "固定系统提示"

        def estimate_context_tokens(self, messages, tools=None):
            assert messages[0] == {"role": "system", "content": "固定系统提示"}
            return 8

        async def chat(self, messages, tools=None, **kwargs):
            calls.append(kwargs)
            return type("Response", (), {"thinking": None})()

        async def close(self):
            return None

    manager._providers[frozen.provider_key] = Provider()
    await manager.test_model(settings, ModelRoute("one", "reasoner", "high"))

    assert calls[0]["max_tokens"] == 992
    assert calls[0]["max_tokens"] <= provider_max_tokens
    assert calls[0]["disable_thinking"] is True
    await manager.close()
