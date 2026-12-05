"""Provider 缓存能力策略测试。"""

from __future__ import annotations

from model_settings.models import ModelProfile


def _profile(
    *,
    protocol: str = "chat_completions",
    cache: dict[str, object] | None = None,
) -> ModelProfile:
    return ModelProfile(
        "connection",
        "model",
        "Model",
        adapter="generic_openai",
        protocol=protocol,
        capabilities_json={"prompt_cache": cache or {}},
    )


def test_session_cache_key_is_stable_and_separate_from_session_identity() -> None:
    from agent.provider_cache import resolve_provider_cache_policy

    profile = _profile(cache={
        "key_policy": "session",
        "protocols": {
            "chat_completions": {
                "supports_cache_key": True,
            },
        },
    })

    first = resolve_provider_cache_policy(profile, session_key="web:alpha")
    repeated = resolve_provider_cache_policy(profile, session_key="web:alpha")
    other = resolve_provider_cache_policy(profile, session_key="web:beta")

    key = first.request_fields["prompt_cache_key"]
    assert key == repeated.request_fields["prompt_cache_key"]
    assert key != other.request_fields["prompt_cache_key"]
    assert "web:alpha" not in key
    assert first.cache_key != "web:alpha"


def test_custom_and_omit_cache_key_policies_are_explicit() -> None:
    from agent.provider_cache import resolve_provider_cache_policy

    base = {
        "protocols": {
            "chat_completions": {"supports_cache_key": True},
        },
    }
    custom = resolve_provider_cache_policy(
        _profile(cache={**base, "key_policy": "custom", "custom_key": "shared"}),
        session_key="web:alpha",
    )
    omitted = resolve_provider_cache_policy(
        _profile(cache={**base, "key_policy": "omit"}),
        session_key="web:alpha",
    )

    assert custom.request_fields == {"prompt_cache_key": "shared"}
    assert omitted.request_fields == {}


def test_retention_and_explicit_fields_require_protocol_capability() -> None:
    from agent.provider_cache import resolve_provider_cache_policy

    profile = _profile(protocol="responses", cache={
        "key_policy": "omit",
        "retention": "24h",
        "explicit": True,
        "protocols": {
            "responses": {
                "supports_retention": True,
                "retention_values": ["24h"],
                "supports_explicit_cache": True,
                "explicit_fields": {"cache_control": {"type": "ephemeral"}},
            },
        },
    })
    invalid = _profile(protocol="responses", cache={
        "key_policy": "omit",
        "retention": "1h",
        "protocols": {
            "responses": {
                "supports_retention": True,
                "retention_values": ["24h"],
            },
        },
    })

    supported = resolve_provider_cache_policy(profile, session_key="web:alpha")
    unsupported = resolve_provider_cache_policy(
        invalid,
        session_key="web:alpha",
    )

    assert supported.request_fields == {
        "prompt_cache_retention": "24h",
        "cache_control": {"type": "ephemeral"},
    }
    assert unsupported.request_fields == {}


def test_unknown_or_non_boolean_capabilities_are_omitted() -> None:
    from agent.provider_cache import resolve_provider_cache_policy

    profile = _profile(cache={
        "key_policy": "session",
        "retention": "24h",
        "explicit": True,
        "protocols": {
            "chat_completions": {
                "supports_cache_key": "yes",
                "supports_retention": True,
                "supports_explicit_cache": True,
            },
        },
    })

    policy = resolve_provider_cache_policy(profile, session_key="web:alpha")

    assert policy.request_fields == {}
