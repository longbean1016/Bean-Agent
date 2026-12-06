from types import SimpleNamespace

import pytest

from agent.config_models import LLMConfig
from agent.provider import LLMProvider
from model_settings.adapters import AdapterRegistry
from model_settings.models import ModelProfile
from model_settings.request_profile_runtime import RequestProfileRegistry




class ReasoningCompletions:
    async def create(self, **kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(
                content="answer",
                tool_calls=[],
                reasoning=SimpleNamespace(summary="profile reasoning"),
            ))],
            usage=None,
        )


class Completions:
    def __init__(self):
        self.request = None

    async def create(self, **kwargs):
        self.request = kwargs
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=[]))],
            usage=None,
        )


@pytest.mark.asyncio
async def test_openai_reasoning_adapter_maps_effort_and_output_limit() -> None:
    provider = LLMProvider(
        LLMConfig(model="o-model", api_key="key", max_tokens=900, extra_body={"reasoning_effort": "high"}),
        strategy=AdapterRegistry().create("openai_reasoning"),
    )
    completions = Completions()
    provider._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    await provider.chat([{"role": "user", "content": "hello"}])

    assert completions.request["reasoning_effort"] == "high"
    assert completions.request["max_completion_tokens"] == 900
    assert "max_tokens" not in completions.request
    assert "extra_body" not in completions.request


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("adapter", "effort", "expected_extra_body", "expected_effort"),
    [
        ("deepseek", "none", {"thinking": {"type": "disabled"}}, None),
        ("deepseek", "enabled", {"thinking": {"type": "enabled"}}, None),
        ("deepseek", "high", {"thinking": {"type": "enabled"}}, "high"),
        ("qwen_dashscope", "none", {"enable_thinking": False}, None),
        ("qwen_dashscope", "enabled", {"enable_thinking": True}, None),
        ("qwen_dashscope", "high", {"enable_thinking": True}, "high"),
    ],
)
async def test_adapter_maps_unified_reasoning_effort(
    adapter: str,
    effort: str,
    expected_extra_body: dict[str, object] | None,
    expected_effort: str | None,
) -> None:
    provider = LLMProvider(
        LLMConfig(model="reasoner", api_key="key", extra_body={"reasoning_effort": effort}),
        strategy=AdapterRegistry().create(adapter),
    )
    completions = Completions()
    provider._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    await provider.chat([{"role": "user", "content": "hello"}])

    if expected_extra_body is None:
        assert "extra_body" not in completions.request
    else:
        assert completions.request["extra_body"] == expected_extra_body
    if expected_effort is None:
        assert "reasoning_effort" not in completions.request
    else:
        assert completions.request["reasoning_effort"] == expected_effort


@pytest.mark.asyncio
async def test_openai_toggle_uses_provider_default_reasoning_effort() -> None:
    provider = LLMProvider(
        LLMConfig(model="o-model", api_key="key", extra_body={"reasoning_effort": "enabled"}),
        strategy=AdapterRegistry().create("openai_reasoning"),
    )
    completions = Completions()
    provider._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    await provider.chat([{"role": "user", "content": "hello"}])

    assert "reasoning_effort" not in completions.request
    assert "extra_body" not in completions.request


def test_registry_exposes_only_supported_explicit_adapters() -> None:
    assert AdapterRegistry().ids() == (
        "generic_openai", "deepseek", "qwen_dashscope", "openai_reasoning"
    )


def test_dashscope_non_stream_response_preserves_reasoning_content() -> None:
    strategy = AdapterRegistry().create("qwen_dashscope")
    content, thinking, fields = strategy.extract_response(
        SimpleNamespace(content="answer", reasoning_content="internal steps"),
        "answer",
    )
    assert content == "answer"
    assert thinking == "internal steps"
    assert fields == {"reasoning_content": "internal steps"}


def test_adapter_normalizes_unified_effort_before_protocol_mapping() -> None:
    deepseek = AdapterRegistry().create("deepseek")
    assert deepseek.normalize_effort("deepseek-v4-flash", "medium") == "high"
    assert deepseek.normalize_effort("deepseek-v4-flash", "xhigh") == "max"

@pytest.mark.asyncio
async def test_request_profile_applies_extra_body_and_response_paths() -> None:
    profile = ModelProfile(
        "one",
        "custom-reasoner",
        "Custom Reasoner",
        adapter="generic_openai",
        request_profile="custom_reasoning",
        capabilities_json={
            "request_profile_definition": {
                "profile_id": "custom_reasoning",
                "strategy": "generic_openai",
                "extra_body": {"vendor_mode": "think"},
                "response_reasoning_paths": ["reasoning.summary"],
                "allowed_wire_apis": ["chat_completions"],
                "semantic_revision": 3,
            }
        },
    )
    provider = LLMProvider(
        LLMConfig(model=profile.model_id, api_key="key", extra_body={"reasoning_effort": "high"}),
        strategy=RequestProfileRegistry().create(profile),
    )
    completions = Completions()
    provider._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    await provider.chat([{"role": "user", "content": "hello"}])

    assert completions.request["extra_body"] == {
        "reasoning_effort": "high",
        "vendor_mode": "think",
    }

    provider._client = SimpleNamespace(chat=SimpleNamespace(completions=ReasoningCompletions()))
    response = await provider.chat([{"role": "user", "content": "hello"}])
    assert response.content == "answer"
    assert response.thinking == "profile reasoning"
    assert response.provider_fields["reasoning_content"] == "profile reasoning"

@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("effort", "expected_thinking", "expected_mapped_effort"),
    [
        (None, None, None),
        ("high", "enabled", "deep"),
        ("none", "disabled", None),
    ],
)
async def test_request_profile_maps_declarative_thinking_fields(
    effort: str | None, expected_thinking: str | None, expected_mapped_effort: str | None
) -> None:
    profile = ModelProfile(
        "one",
        "custom-reasoner",
        "Custom Reasoner",
        request_profile="custom_reasoning",
        capabilities_json={
            "request_profile_definition": {
                "profile_id": "custom_reasoning",
                "strategy": "generic_openai",
                "extra_body": {},
                "response_reasoning_paths": [],
                "allowed_wire_apis": ["chat_completions"],
                "semantic_revision": 1,
                "thinking_parameter": "thinking.type",
                "thinking_enabled_value": "enabled",
                "thinking_disabled_value": "disabled",
                "reasoning_effort_parameter": "reasoning.effort",
                "reasoning_effort_map": {"high": "deep"},
            }
        },
    )
    extra_body = {} if effort is None else {"reasoning_effort": effort}
    provider = LLMProvider(
        LLMConfig(model=profile.model_id, api_key="key", extra_body=extra_body),
        strategy=RequestProfileRegistry().create(profile),
    )
    completions = Completions()
    provider._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    await provider.chat([{"role": "user", "content": "hello"}])

    request_body = completions.request.get("extra_body", {})
    if expected_thinking is None:
        assert "thinking" not in request_body
    else:
        assert request_body["thinking"] == {"type": expected_thinking}
    if expected_mapped_effort is None:
        assert "reasoning_effort" not in completions.request
    else:
        assert request_body["reasoning"] == {"effort": expected_mapped_effort}
        assert "reasoning_effort" not in request_body

@pytest.mark.parametrize("protocol", ["responses", "anthropic_messages"])
def test_request_profile_applies_fields_to_non_chat_protocol_body(protocol: str) -> None:
    profile = ModelProfile(
        "one",
        "custom-reasoner",
        "Custom Reasoner",
        request_profile="custom_reasoning",
        capabilities_json={
            "request_profile_definition": {
                "profile_id": "custom_reasoning",
                "strategy": "generic_openai",
                "extra_body": {"vendor_flag": True},
                "response_reasoning_paths": [],
                "allowed_wire_apis": [protocol],
                "semantic_revision": 1,
                "thinking_parameter": "thinking.type",
                "thinking_enabled_value": "enabled",
                "thinking_disabled_value": "disabled",
                "reasoning_effort_parameter": "reasoning.effort",
                "reasoning_effort_map": {"high": "deep"},
            }
        },
    )
    strategy = RequestProfileRegistry().create(profile)

    body = strategy.apply_protocol_body(
        protocol,
        {"reasoning": {"effort": "high"}},
        source_extra_body={"reasoning_effort": "high"},
        model_id=profile.model_id,
        disable_thinking=False,
    )

    assert body["thinking"] == {"type": "enabled"}
    assert body["reasoning"] == {"effort": "deep"}
    assert body["vendor_flag"] is True

@pytest.mark.parametrize("protocol", ["responses", "anthropic_messages"])
def test_request_profile_extracts_non_chat_reasoning_path(protocol: str) -> None:
    profile = ModelProfile(
        "one",
        "custom-reasoner",
        "Custom Reasoner",
        request_profile="custom_reasoning",
        capabilities_json={
            "request_profile_definition": {
                "profile_id": "custom_reasoning",
                "strategy": "generic_openai",
                "response_reasoning_paths": ["response.reasoning.0.summary"],
                "allowed_wire_apis": [protocol],
            }
        },
    )
    strategy = RequestProfileRegistry().create(profile)

    assert strategy.extract_protocol_reasoning(
        protocol, {"response": {"reasoning": [{"summary": "profile thinking"}]}}
    ) == "profile thinking"
