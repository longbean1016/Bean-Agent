"""LLM Provider 的离线协议测试。"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from agent.config_models import LLMConfig, VisionConfig
import agent.provider as provider_module
from agent.provider import (
    ContentSafetyError,
    ContextLengthError,
    LLMProvider,
    RequestPrefixGuardRejected,
    WireProtocolError,
    WireTransportError,
    create_vision_provider,
)
from agent.provider_cache import ProviderCachePolicy
from agent.tool_schema_plan import (
    ToolSchemaMode,
    ToolSchemaPlan,
    ToolSchemaPolicy,
    ToolSchemaPlanner,
)


def _ns(**values: Any) -> SimpleNamespace:
    """用轻量对象模拟 OpenAI SDK 返回的数据模型。"""

    return SimpleNamespace(**values)


class _Completions:
    """记录请求并按脚本返回结果或抛出异常。"""

    def __init__(self, *results: object) -> None:
        self.results = list(results)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> object:
        self.calls.append(kwargs)
        result = self.results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


class _Client:
    """提供 Provider 实际使用的最小 OpenAI 客户端结构。"""

    def __init__(self, *results: object) -> None:
        self.completions = _Completions(*results)
        self.chat = _ns(completions=self.completions)
        self.close = AsyncMock()


class _Stream:
    """把预设 chunk 暴露为异步迭代器。"""

    def __init__(self, *chunks: object) -> None:
        self._chunks = iter(chunks)

    def __aiter__(self) -> AsyncIterator[object]:
        return self

    async def __anext__(self) -> object:
        try:
            return next(self._chunks)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


async def _collect_delta(target: list[dict[str, str]], delta: dict[str, str]) -> None:
    target.append(delta)


def _provider(client: _Client, **config_overrides: Any) -> LLMProvider:
    config = LLMConfig(api_key="test-key", **config_overrides)
    provider = LLMProvider(config)
    provider._client = client
    return provider


def test_constructor_injects_llm_config_into_openai_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    client = _Client()

    def create_client(**kwargs: Any) -> _Client:
        captured.update(kwargs)
        return client

    monkeypatch.setattr("agent.provider.AsyncOpenAI", create_client)

    LLMProvider(
        LLMConfig(
            api_key="secret",
            base_url="https://proxy.example/v1",
            model="test-model",
        )
    )

    assert captured == {
        "api_key": "secret",
        "base_url": "https://proxy.example/v1",
    }


def test_provider_exposes_context_budget_and_estimator() -> None:
    provider = _provider(
        _Client(),
        model="budget-model",
        max_tokens=200,
        context_window=1000,
    )

    assert provider.model == "budget-model"
    assert provider.max_tokens == 200
    assert provider.context_window == 1000
    assert provider.estimate_context_tokens(
        [{"role": "user", "content": "问题"}],
        [{"type": "function", "function": {"name": "tool"}}],
    ) > 0


@pytest.mark.asyncio
async def test_provider_uses_explicit_chat_completions_wire_api() -> None:
    response = _ns(
        choices=[_ns(message=_ns(content="完成", tool_calls=[]))],
        usage=None,
    )
    client = _Client(response)
    config = LLMConfig(api_key="test-key", model="responses-looking-model")
    provider = LLMProvider(
        config,
        wire_api="chat_completions",
    )
    provider._client = client

    result = await provider.complete([{"role": "user", "content": "问题"}])

    assert result.content == "完成"
    assert provider.wire_api == "chat_completions"
    assert len(client.completions.calls) == 1


@pytest.mark.asyncio
async def test_unknown_wire_api_fails_before_provider_request() -> None:
    client = _Client()
    config = LLMConfig(api_key="test-key", model="test-model")
    provider = LLMProvider(
        config,
        wire_api="unknown_wire",
    )
    provider._client = client

    with pytest.raises(ValueError, match="不支持的 Wire API"):
        await provider.complete([{"role": "user", "content": "问题"}])

    assert client.completions.calls == []


@pytest.mark.asyncio
async def test_malformed_wire_response_is_normalized_without_retry() -> None:
    client = _Client(_ns(choices=[], usage=None))
    provider = _provider(client)

    with pytest.raises(WireProtocolError, match="choices"):
        await provider.complete([{"role": "user", "content": "问题"}])

    assert len(client.completions.calls) == 1


@pytest.mark.asyncio
async def test_chat_wire_serializes_resolved_cache_policy_fields() -> None:
    response = _ns(
        choices=[_ns(message=_ns(content="完成", tool_calls=[]))],
        usage=None,
    )
    client = _Client(response)
    provider = _provider(client)
    policy = ProviderCachePolicy(
        protocol="chat_completions",
        cache_key="shared-prefix",
        retention="24h",
        request_fields={
            "prompt_cache_key": "shared-prefix",
            "prompt_cache_retention": "24h",
        },
    )

    await provider.complete(
        [{"role": "user", "content": "问题"}],
        prompt_cache_policy=policy,
    )

    request = client.completions.calls[0]
    assert request["prompt_cache_key"] == "shared-prefix"
    assert request["prompt_cache_retention"] == "24h"


@pytest.mark.asyncio
async def test_chat_wire_strips_unapproved_cache_fields_from_extra_body() -> None:
    response = _ns(
        choices=[_ns(message=_ns(content="完成", tool_calls=[]))],
        usage=None,
    )
    client = _Client(response)
    provider = _provider(
        client,
        extra_body={
            "prompt_cache_key": "leaked",
            "prompt_cache_retention": "24h",
            "cache_control": {"type": "ephemeral"},
            "allowed_tools": ["unsafe"],
            "temperature": 0.2,
        },
    )

    await provider.complete([{"role": "user", "content": "问题"}])

    request = client.completions.calls[0]
    assert request["extra_body"] == {"temperature": 0.2}
    assert "prompt_cache_key" not in request


@pytest.mark.asyncio
async def test_cache_policy_cannot_override_core_wire_fields() -> None:
    response = _ns(
        choices=[_ns(message=_ns(content="完成", tool_calls=[]))],
        usage=None,
    )
    client = _Client(response)
    provider = _provider(client)
    policy = ProviderCachePolicy(
        protocol="chat_completions",
        request_fields={
            "model": "hijacked",
            "messages": [],
            "prompt_cache_key": "safe-key",
        },
    )

    await provider.complete(
        [{"role": "user", "content": "问题"}],
        prompt_cache_policy=policy,
    )

    request = client.completions.calls[0]
    assert request["model"] == provider.model
    assert request["messages"][0]["content"] == "问题"
    assert request["prompt_cache_key"] == "safe-key"


@pytest.mark.asyncio
async def test_chat_wire_serializes_allowed_tools_without_changing_schema() -> None:
    response = _ns(
        choices=[_ns(message=_ns(content="完成", tool_calls=[]))],
        usage=None,
    )
    client = _Client(response)
    provider = _provider(client)
    schemas = [{
        "type": "function",
        "function": {"name": "tool_search", "parameters": {"type": "object"}},
    }, {
        "type": "function",
        "function": {"name": "hidden", "parameters": {"type": "object"}},
    }]
    planner = ToolSchemaPlanner.create(
        policy=ToolSchemaPolicy(
            mode=ToolSchemaMode.ALLOWED_TOOLS,
            allowed_tools_field="allowed_tools",
        ),
        schema_order=("tool_search", "hidden"),
        visible_order=("tool_search",),
        schema_loader=lambda names: schemas,
    )
    plan = planner.update_visible_names(
        ("tool_search", "hidden"),
        reason="tool_search_unlocked",
    )

    await provider.complete(
        [{"role": "user", "content": "问题"}],
        tools=schemas,
        tool_schema_plan=plan,
    )

    request = client.completions.calls[0]
    assert request["extra_body"]["allowed_tools"] == ["tool_search", "hidden"]
    assert request["tools"] == schemas


def test_create_vision_provider_builds_independent_configured_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clients: list[dict[str, Any]] = []

    def create_client(**kwargs: Any) -> _Client:
        clients.append(kwargs)
        return _Client()

    monkeypatch.setattr("agent.provider.AsyncOpenAI", create_client)
    provider = create_vision_provider(
        VisionConfig(
            provider="qwen",
            model="qwen-vl-max",
            api_key="vl-secret",
            base_url="https://vl.example/v1",
            request_timeout_s=35,
        )
    )

    assert provider is not None
    assert provider._model == "qwen-vl-max"
    assert provider._request_timeout_s == 35
    assert clients == [
        {"api_key": "vl-secret", "base_url": "https://vl.example/v1"}
    ]
    assert create_vision_provider(None) is None


@pytest.mark.asyncio
async def test_generic_strategy_does_not_send_deepseek_reasoning_fields() -> None:
    response = _ns(
        choices=[_ns(message=_ns(content="完成", tool_calls=[]))],
        usage=None,
    )
    client = _Client(response)
    provider = _provider(client, provider="openai", model="gpt-test")
    messages = [
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "不能发送",
            "tool_calls": [
                {"function": {"name": "search", "arguments": "{}"}}
            ],
        }
    ]

    await provider.complete(messages)

    sent = client.completions.calls[-1]["messages"][0]
    assert "reasoning_content" not in sent
    assert sent["content"] == "调用工具 search"
    assert messages[0]["reasoning_content"] == "不能发送"


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_name", ["openai", "deepseek"])
async def test_chat_protocols_strip_anthropic_private_history(
    provider_name: str,
) -> None:
    response = _ns(
        choices=[_ns(message=_ns(content="完成", tool_calls=[]))],
        usage=None,
    )
    client = _Client(response)
    provider = _provider(client, provider=provider_name, model="chat-model")
    messages = [{
        "role": "assistant",
        "content": "完成",
        "anthropic_content": [{"type": "thinking", "thinking": "私有历史"}],
    }]

    await provider.complete(messages)

    sent = client.completions.calls[-1]["messages"][0]
    assert "anthropic_content" not in sent
    assert messages[0]["anthropic_content"][0]["type"] == "thinking"


@pytest.mark.asyncio
async def test_generic_strategy_extracts_think_tags() -> None:
    response = _ns(
        choices=[
            _ns(
                message=_ns(
                    content="<think>先分析</think>最终回答",
                    tool_calls=[],
                )
            )
        ],
        usage=None,
    )
    provider = _provider(
        _Client(response), provider="openai", model="gpt-test"
    )

    result = await provider.complete([{"role": "user", "content": "问题"}])

    assert result.thinking == "先分析"
    assert result.content == "最终回答"


@pytest.mark.asyncio
async def test_dashscope_strategy_keeps_enabled_thinking_config() -> None:
    response = _ns(
        choices=[_ns(message=_ns(content="完成", tool_calls=[]))],
        usage=None,
    )
    client = _Client(response)
    provider = _provider(
        client,
        provider="qwen",
        model="qwen-plus",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        extra_body={"enable_thinking": True, "custom": "保留"},
    )

    await provider.complete([{"role": "user", "content": "问题"}])

    assert client.completions.calls[-1]["extra_body"] == {
        "enable_thinking": True,
        "custom": "保留",
    }


@pytest.mark.asyncio
async def test_dashscope_strategy_disables_thinking_for_one_call() -> None:
    response = _ns(
        choices=[_ns(message=_ns(content="完成", tool_calls=[]))],
        usage=None,
    )
    client = _Client(response)
    provider = _provider(
        client,
        provider="qwen",
        model="qwen-plus",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        extra_body={
            "enable_thinking": True,
            "thinking": {"type": "enabled"},
            "reasoning_effort": "high",
            "custom": "保留",
        },
    )

    await provider.complete(
        [{"role": "user", "content": "简单问题"}],
        disable_thinking=True,
    )

    assert client.completions.calls[-1]["extra_body"] == {
        "enable_thinking": False,
        "custom": "保留",
    }


@pytest.mark.asyncio
async def test_mimo_base_url_uses_dashscope_thinking_behavior() -> None:
    response = _ns(
        choices=[_ns(message=_ns(content="完成", tool_calls=[]))],
        usage=None,
    )
    client = _Client(response)
    provider = _provider(
        client,
        provider="",
        model="mimo-v2.5",
        base_url="https://token-plan-cn.xiaomimimo.com/v1",
        extra_body={"enable_thinking": True},
    )

    await provider.complete(
        [{"role": "user", "content": "问题"}],
        disable_thinking=True,
    )

    assert client.completions.calls[-1]["extra_body"] == {
        "enable_thinking": False
    }


@pytest.mark.asyncio
async def test_chat_selects_strategy_from_each_call_model() -> None:
    response = _ns(
        choices=[_ns(message=_ns(content="完成", reasoning_content=None, tool_calls=[]))],
        usage=None,
    )
    client = _Client(response)
    provider = _provider(
        client,
        provider="",
        model="generic-model",
        base_url="https://gateway.example/v1",
        extra_body={"enable_thinking": True},
    )

    await provider.complete(
        [{"role": "assistant", "content": "旧回复"}],
        model="deepseek-v4-flash",
    )

    request = client.completions.calls[-1]
    assert request["extra_body"] == {"thinking": {"type": "enabled"}}
    assert request["messages"][0]["reasoning_content"] == ""


@pytest.mark.asyncio
async def test_leading_system_messages_are_merged() -> None:
    response = _ns(
        choices=[_ns(message=_ns(content="完成", tool_calls=[]))],
        usage=None,
    )
    client = _Client(response)
    provider = _provider(client, provider="openai", model="gpt-test")

    await provider.complete(
        [
            {"role": "system", "content": "规则一"},
            {"role": "system", "content": "规则二"},
            {"role": "user", "content": "问题"},
        ]
    )

    assert client.completions.calls[-1]["messages"] == [
        {"role": "system", "content": "规则一\n\n规则二"},
        {"role": "user", "content": "问题"},
    ]


@pytest.mark.asyncio
async def test_request_observer_sees_normalized_provider_messages() -> None:
    response = _ns(
        choices=[_ns(message=_ns(content="完成", tool_calls=[]))],
        usage=None,
    )
    client = _Client(response)
    provider = _provider(client, provider="openai", model="gpt-test")
    observed: list[object] = []

    await provider.chat(
        [
            {"role": "system", "content": "规则一"},
            {"role": "system", "content": "规则二"},
            {"role": "user", "content": "问题"},
        ],
        on_request=observed.append,
    )

    assert len(observed) == 1
    snapshot = observed[0]
    assert snapshot.messages == (
        {"role": "system", "content": "规则一\n\n规则二"},
        {"role": "user", "content": "问题"},
    )
    assert snapshot.tools == ()
    assert "on_request" not in client.completions.calls[-1]


@pytest.mark.asyncio
async def test_request_observer_sees_final_chat_request_domain() -> None:
    response = _ns(
        choices=[_ns(message=_ns(content="完成", tool_calls=[]))],
        usage=None,
    )
    client = _Client(response)
    provider = _provider(client, provider="openai", model="gpt-test")
    observed: list[object] = []
    tool = {
        "type": "function",
        "function": {
            "name": "echo",
            "description": "回显",
            "parameters": {"type": "object", "properties": {}},
        },
    }
    policy = ProviderCachePolicy(
        protocol="chat_completions",
        cache_key="shared",
        retention="24h",
        request_fields={
            "prompt_cache_key": "shared",
            "prompt_cache_retention": "24h",
        },
    )

    await provider.chat(
        [{"role": "user", "content": "问题"}],
        [tool],
        tool_choice="auto",
        max_tokens=100,
        extra_body={"service_tier": "priority"},
        prompt_cache_policy=policy,
        on_request=observed.append,
    )

    assert len(observed) == 1
    snapshot = observed[0]
    assert snapshot.protocol == "chat_completions"
    assert snapshot.messages == ({"role": "user", "content": "问题"},)
    assert snapshot.tools == (tool,)
    assert snapshot.properties == {
        "model": "gpt-test",
        "max_tokens": 100,
        "tool_choice": "auto",
        "extra_body": {"service_tier": "priority"},
        "prompt_cache_key": "shared",
        "prompt_cache_retention": "24h",
    }
    assert "on_request" not in client.completions.calls[-1]


@pytest.mark.asyncio
async def test_request_guard_rejection_stops_request_before_transport() -> None:
    response = _ns(
        choices=[_ns(message=_ns(content="不应发送", tool_calls=[]))],
        usage=None,
    )
    client = _Client(response)
    provider = _provider(client)

    def reject(_snapshot: object) -> None:
        raise RequestPrefixGuardRejected("input_mismatch")

    with pytest.raises(RequestPrefixGuardRejected, match="input_mismatch"):
        await provider.chat(
            [{"role": "user", "content": "问题"}],
            on_request=reject,
        )

    assert client.completions.calls == []


@pytest.mark.asyncio
async def test_request_observer_sees_final_chat_stream_payload() -> None:
    stream = _Stream(
        _ns(
            choices=[
                _ns(
                    delta=_ns(
                        content="完成",
                        reasoning_content=None,
                        tool_calls=[],
                    )
                )
            ],
            usage=None,
        ),
        _ns(choices=[], usage=None),
    )
    client = _Client(stream)
    provider = _provider(client)
    observed: list[object] = []

    async def collect(_delta: dict[str, str]) -> None:
        return None

    await provider.chat(
        [{"role": "user", "content": "问题"}],
        on_content_delta=collect,
        on_request=observed.append,
    )

    assert observed[0].properties["stream"] is True
    assert observed[0].properties["stream_options"] == {
        "include_usage": True
    }
    assert client.completions.calls[0]["stream"] is True


def test_base_url_removes_completion_endpoint_suffix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def create_client(**kwargs: Any) -> _Client:
        captured.update(kwargs)
        return _Client()

    monkeypatch.setattr("agent.provider.AsyncOpenAI", create_client)

    LLMProvider(
        LLMConfig(
            api_key="test",
            model="test",
            base_url="https://gateway.example/v1/chat/completions",
        )
    )

    assert captured["base_url"] == "https://gateway.example/v1"


@pytest.mark.asyncio
async def test_force_disable_thinking_overrides_every_call() -> None:
    response = _ns(
        choices=[_ns(message=_ns(content="完成", reasoning_content=None, tool_calls=[]))],
        usage=None,
    )
    client = _Client(response)
    config = LLMConfig(
        provider="deepseek",
        model="deepseek-v4-flash",
        api_key="test",
        extra_body={"enable_thinking": True},
    )
    provider = LLMProvider(config, force_disable_thinking=True)
    provider._client = client

    await provider.complete([{"role": "user", "content": "问题"}])

    assert client.completions.calls[-1]["extra_body"] == {
        "thinking": {"type": "disabled"}
    }


@pytest.mark.asyncio
async def test_content_safety_error_is_converted_without_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _Client(RuntimeError("content_policy_violation"))
    provider = _provider(client)
    sleep = AsyncMock()
    monkeypatch.setattr("agent.provider.asyncio.sleep", sleep)

    with pytest.raises(ContentSafetyError, match="content_policy_violation"):
        await provider.complete([{"role": "user", "content": "问题"}])

    assert len(client.completions.calls) == 1
    sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_payload_snapshot_is_default_off_and_instance_opt_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot_dir = tmp_path / "payloads"
    last_snapshot = tmp_path / "last.json"
    monkeypatch.setattr(provider_module, "_PAYLOAD_SNAPSHOT_DIR", snapshot_dir)
    monkeypatch.setattr(provider_module, "_LAST_PAYLOAD_PATH", last_snapshot)

    response_off = _ns(
        choices=[_ns(message=_ns(content="关闭", tool_calls=[]))], usage=None
    )
    provider_off = _provider(_Client(response_off))
    await provider_off.complete([{"role": "user", "content": "不记录"}])

    assert not snapshot_dir.exists()
    assert not last_snapshot.exists()

    response_on = _ns(
        choices=[_ns(message=_ns(content="开启", tool_calls=[]))], usage=None
    )
    config = LLMConfig(api_key="test", model="deepseek-v4-flash")
    provider_on = LLMProvider(config, payload_snapshot_enabled=True)
    provider_on._client = _Client(response_on)
    await provider_on.complete([{"role": "user", "content": "记录我"}])

    files = list(snapshot_dir.glob("*.json"))
    assert len(files) == 1
    payload = json.loads(files[0].read_text(encoding="utf-8"))
    assert payload["messages"][0]["content"] == "记录我"
    assert json.loads(last_snapshot.read_text(encoding="utf-8")) == payload


@pytest.mark.asyncio
async def test_complete_builds_request_and_parses_tool_call_and_cache() -> None:
    message = _ns(
        content=None,
        reasoning_content="需要查询天气",
        tool_calls=[
            _ns(
                id="call-1",
                function=_ns(name="weather", arguments='{"city":"上海"}'),
            )
        ],
    )
    response = _ns(
        choices=[_ns(message=message)],
        usage=_ns(
            prompt_tokens=120,
            prompt_tokens_details=_ns(cached_tokens=80),
        ),
    )
    client = _Client(response)
    provider = _provider(
        client,
        model="deepseek-test",
        max_tokens=2048,
        system_prompt="你是测试助手",
    )
    tools = [{"type": "function", "function": {"name": "weather"}}]

    result = await provider.complete(
        messages=[{"role": "user", "content": "天气如何"}], tools=tools
    )

    request = client.completions.calls[0]
    assert request["model"] == "deepseek-test"
    assert request["max_tokens"] == 2048
    assert request["messages"][0] == {
        "role": "system",
        "content": "你是测试助手",
    }
    assert request["tools"] == tools
    assert request["tool_choice"] == "auto"
    assert "stream" not in request
    assert result.content is None
    assert result.thinking == "需要查询天气"
    assert result.tool_calls[0].id == "call-1"
    assert result.tool_calls[0].name == "weather"
    assert result.tool_calls[0].arguments == {"city": "上海"}
    assert result.cache_prompt_tokens == 120
    assert result.cache_hit_tokens == 80


@pytest.mark.asyncio
async def test_chat_streams_deltas_and_assembles_fragmented_tool_calls() -> None:
    stream = _Stream(
        _ns(
            choices=[
                _ns(delta=_ns(reasoning_content="先思考", content=None, tool_calls=[]))
            ],
            usage=None,
        ),
        _ns(
            choices=[_ns(delta=_ns(reasoning_content=None, content="正在", tool_calls=[]))],
            usage=None,
        ),
        _ns(
            choices=[
                _ns(
                    delta=_ns(
                        reasoning_content=None,
                        content=None,
                        tool_calls=[
                            _ns(
                                index=0,
                                id="call-",
                                function=_ns(name="wea", arguments='{"city":'),
                            )
                        ],
                    )
                )
            ],
            usage=None,
        ),
        _ns(
            choices=[
                _ns(
                    delta=_ns(
                        reasoning_content=None,
                        content=None,
                        tool_calls=[
                            _ns(
                                index=0,
                                id="1",
                                function=_ns(name="ther", arguments='"上海"}'),
                            )
                        ],
                    )
                )
            ],
            usage=None,
        ),
        _ns(
            choices=[],
            usage=_ns(prompt_cache_hit_tokens=90, prompt_cache_miss_tokens=30),
        ),
    )
    client = _Client(stream)
    provider = _provider(client)
    deltas: list[dict[str, str]] = []
    usages: list[tuple[int, int]] = []

    async def receive_delta(delta: dict[str, str]) -> None:
        deltas.append(delta)

    async def receive_usage(usage: provider_module.ProviderUsage) -> None:
        usages.append((usage.uncached_input_tokens, usage.cache_read_tokens))

    result = await provider.chat(
        messages=[{"role": "system", "content": "已有系统提示"}],
        tools=[],
        on_content_delta=receive_delta,
        on_usage=receive_usage,
    )

    assert client.completions.calls[0]["stream"] is True
    assert client.completions.calls[0]["stream_options"] == {
        "include_usage": True
    }
    assert deltas == [
        {"thinking_delta": "先思考"},
        {"content_delta": "正在"},
    ]
    assert usages == [(30, 90)]
    assert result.content == "正在"
    assert result.thinking == "先思考"
    assert result.tool_calls[0].id == "call-1"
    assert result.tool_calls[0].name == "weather"
    assert result.tool_calls[0].arguments == {"city": "上海"}
    assert result.cache_prompt_tokens == 120
    assert result.cache_hit_tokens == 90


@pytest.mark.asyncio
async def test_chat_preserves_usage_observed_before_stream_failure() -> None:
    class FailingStream:
        def __init__(self) -> None:
            self.sent_usage = False

        def __aiter__(self) -> "FailingStream":
            return self

        async def __anext__(self) -> object:
            if not self.sent_usage:
                self.sent_usage = True
                return _ns(
                    choices=[],
                    usage=_ns(prompt_cache_hit_tokens=90, prompt_cache_miss_tokens=30),
                )
            raise RuntimeError("stream failed after usage")

    provider = _provider(_Client(FailingStream()))
    usages: list[tuple[int, int]] = []

    async def receive_delta(_delta: dict[str, str]) -> None:
        return None

    async def receive_usage(usage: provider_module.ProviderUsage) -> None:
        usages.append((usage.uncached_input_tokens, usage.cache_read_tokens))

    with pytest.raises(RuntimeError, match="stream failed after usage"):
        await provider.chat(
            messages=[{"role": "user", "content": "测试"}],
            on_content_delta=receive_delta,
            on_usage=receive_usage,
        )

    assert usages == [(30, 90)]


@pytest.mark.asyncio
async def test_retryable_error_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    retryable_error = RuntimeError("503 server error")
    response = _ns(
        choices=[_ns(message=_ns(content="成功", reasoning_content=None, tool_calls=[]))],
        usage=None,
    )
    client = _Client(retryable_error, response)
    provider = _provider(client)
    sleep = AsyncMock()
    monkeypatch.setattr("agent.provider.asyncio.sleep", sleep)

    result = await provider.complete([{"role": "user", "content": "你好"}])

    assert result.content == "成功"
    assert len(client.completions.calls) == 2
    sleep.assert_awaited_once_with(1.0)


@pytest.mark.asyncio
async def test_context_length_error_is_converted_without_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _Client(RuntimeError("maximum context length exceeded"))
    provider = _provider(client)
    sleep = AsyncMock()
    monkeypatch.setattr("agent.provider.asyncio.sleep", sleep)

    with pytest.raises(ContextLengthError, match="maximum context length"):
        await provider.complete([{"role": "user", "content": "很长的消息"}])

    assert len(client.completions.calls) == 1
    sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_non_retryable_error_is_raised_immediately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _Client(RuntimeError("401 invalid api key"))
    provider = _provider(client)
    sleep = AsyncMock()
    monkeypatch.setattr("agent.provider.asyncio.sleep", sleep)

    with pytest.raises(RuntimeError, match="invalid api key"):
        await provider.complete([{"role": "user", "content": "你好"}])

    assert len(client.completions.calls) == 1
    sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_close_is_idempotent() -> None:
    client = _Client()
    provider = _provider(client)

    await provider.close()
    await provider.close()

    client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_deepseek_strategy_maps_thinking_config_and_effort() -> None:
    response = _ns(
        choices=[_ns(message=_ns(content="完成", reasoning_content=None, tool_calls=[]))],
        usage=None,
    )
    client = _Client(response)
    provider = _provider(
        client,
        extra_body={"enable_thinking": True, "reasoning_effort": "xhigh"},
    )

    await provider.complete([{"role": "user", "content": "分析问题"}])

    request = client.completions.calls[-1]
    assert request["extra_body"] == {"thinking": {"type": "enabled"}}
    assert request["reasoning_effort"] == "max"


@pytest.mark.asyncio
async def test_deepseek_strategy_disables_thinking_for_one_call() -> None:
    response = _ns(
        choices=[_ns(message=_ns(content="完成", reasoning_content=None, tool_calls=[]))],
        usage=None,
    )
    client = _Client(response)
    provider = _provider(
        client,
        extra_body={
            "enable_thinking": True,
            "thinking": {"type": "enabled"},
            "reasoning_effort": "high",
        },
    )

    await provider.chat(
        [{"role": "user", "content": "简单回答"}],
        disable_thinking=True,
    )

    request = client.completions.calls[-1]
    assert request["extra_body"] == {"thinking": {"type": "disabled"}}
    assert "reasoning_effort" not in request


@pytest.mark.asyncio
async def test_deepseek_strategy_patches_dirty_assistant_history() -> None:
    response = _ns(
        choices=[_ns(message=_ns(content="完成", reasoning_content=None, tool_calls=[]))],
        usage=None,
    )
    client = _Client(response)
    provider = _provider(client, extra_body={"enable_thinking": True})
    messages = [
        {"role": "user", "content": "第一次"},
        {"role": "assistant", "content": "旧回复"},
        {"role": "assistant", "content": "已有", "reasoning_content": "保留我"},
        {"role": "user", "content": "继续"},
    ]

    await provider.complete(messages)

    sent_messages = client.completions.calls[-1]["messages"]
    assert sent_messages[1]["reasoning_content"] == ""
    assert sent_messages[2]["reasoning_content"] == "保留我"
    assert "reasoning_content" not in messages[1]


@pytest.mark.asyncio
async def test_deepseek_strategy_strips_image_blocks_but_keeps_text() -> None:
    response = _ns(
        choices=[_ns(message=_ns(content="完成", reasoning_content=None, tool_calls=[]))],
        usage=None,
    )
    client = _Client(response)
    provider = _provider(client)

    await provider.complete(
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,AAAA"},
                    },
                    {"type": "text", "text": "看看这张图"},
                ],
            }
        ]
    )

    content = client.completions.calls[-1]["messages"][0]["content"]
    assert content == (
        "看看这张图\n"
        "[已移除 1 个 image_url 图片块：DeepSeek 当前接口只接受文本消息。]"
    )


@pytest.mark.asyncio
async def test_deepseek_tool_call_preserves_reasoning_in_provider_fields() -> None:
    response = _ns(
        choices=[
            _ns(
                message=_ns(
                    content=None,
                    reasoning_content="先查资料",
                    tool_calls=[
                        _ns(
                            id="call-1",
                            function=_ns(name="search", arguments='{"q":"x"}'),
                        )
                    ],
                )
            )
        ],
        usage=None,
    )
    provider = _provider(_Client(response))

    result = await provider.complete(
        [{"role": "user", "content": "查询"}],
        tools=[{"type": "function", "function": {"name": "search"}}],
    )

    assert result.thinking == "先查资料"
    assert result.provider_fields == {"reasoning_content": "先查资料"}


@pytest.mark.asyncio
async def test_deepseek_tool_call_fills_empty_reasoning_when_not_disabled() -> None:
    response = _ns(
        choices=[
            _ns(
                message=_ns(
                    content=None,
                    reasoning_content=None,
                    tool_calls=[
                        _ns(
                            id="call-1",
                            function=_ns(name="search", arguments="{}"),
                        )
                    ],
                )
            )
        ],
        usage=None,
    )
    provider = _provider(_Client(response))

    result = await provider.complete(
        [{"role": "user", "content": "查询"}],
        tools=[{"type": "function"}],
    )

    assert result.provider_fields == {"reasoning_content": ""}


@pytest.mark.asyncio
async def test_native_deepseek_thinking_config_patches_history() -> None:
    response = _ns(
        choices=[
            _ns(message=_ns(content="完成", reasoning_content=None, tool_calls=[]))
        ],
        usage=None,
    )
    client = _Client(response)
    provider = _provider(
        client, extra_body={"thinking": {"type": "enabled"}}
    )

    await provider.complete([{"role": "assistant", "content": "旧回复"}])

    assert client.completions.calls[-1]["messages"][0]["reasoning_content"] == ""


@pytest.mark.asyncio
async def test_disabled_thinking_tool_call_does_not_fill_reasoning() -> None:
    response = _ns(
        choices=[
            _ns(
                message=_ns(
                    content=None,
                    reasoning_content=None,
                    tool_calls=[
                        _ns(
                            id="call-1",
                            function=_ns(name="search", arguments="{}"),
                        )
                    ],
                )
            )
        ],
        usage=None,
    )
    provider = _provider(
        _Client(response), extra_body={"thinking": {"type": "disabled"}}
    )

    result = await provider.complete(
        [{"role": "user", "content": "查询"}],
        tools=[{"type": "function"}],
    )

    assert result.provider_fields == {}


@pytest.mark.asyncio
async def test_non_stream_reasoning_details_summary_is_visible() -> None:
    response = _ns(
        choices=[_ns(message=_ns(
            content="391",
            reasoning_details=[
                {"type": "reasoning.summary", "summary": "先计算 17*23。"},
                {"type": "reasoning.encrypted", "data": "opaque"},
            ],
            tool_calls=[],
        ))],
        usage=None,
    )
    provider = _provider(_Client(response), provider="deepseek", model="reasoner")

    result = await provider.complete([{"role": "user", "content": "17*23"}])

    assert result.thinking == "先计算 17*23。"
    assert result.provider_fields == {"reasoning_content": "先计算 17*23。"}


@pytest.mark.asyncio
async def test_stream_accepts_reasoning_alias_delta() -> None:
    stream = _Stream(
        _ns(
            choices=[_ns(delta=_ns(reasoning="先分析", content=None, tool_calls=[]))],
            usage=None,
        ),
        _ns(
            choices=[_ns(delta=_ns(reasoning=None, content="完成", tool_calls=[]))],
            usage=None,
        ),
    )
    provider = _provider(_Client(stream), provider="deepseek", model="reasoner")
    deltas: list[dict[str, str]] = []

    result = await provider.chat(
        [{"role": "user", "content": "问题"}],
        on_content_delta=lambda delta: _collect_delta(deltas, delta),
    )

    assert deltas == [{"thinking_delta": "先分析"}, {"content_delta": "完成"}]
    assert result.thinking == "先分析"
    assert result.content == "完成"


@pytest.mark.asyncio
async def test_stream_stops_forwarding_temporary_deltas_after_tool_call() -> None:
    stream = _Stream(
        _ns(
            choices=[_ns(delta=_ns(reasoning_content="先想", content=None, tool_calls=[]))],
            usage=None,
        ),
        _ns(
            choices=[
                _ns(
                    delta=_ns(
                        reasoning_content=None,
                        content=None,
                        tool_calls=[
                            _ns(
                                index=0,
                                id="call-1",
                                function=_ns(name="search", arguments="{}"),
                            )
                        ],
                    )
                )
            ],
            usage=None,
        ),
        _ns(
            choices=[
                _ns(
                    delta=_ns(
                        reasoning_content="不应转发",
                        content="临时文本",
                        tool_calls=[],
                    )
                )
            ],
            usage=None,
        ),
    )
    provider = _provider(_Client(stream))
    deltas: list[dict[str, str]] = []

    async def receive_delta(delta: dict[str, str]) -> None:
        deltas.append(delta)

    result = await provider.chat(
        [{"role": "user", "content": "查询"}],
        tools=[{"type": "function"}],
        on_content_delta=receive_delta,
    )

    assert deltas == [{"thinking_delta": "先想"}]
    assert result.thinking == "先想不应转发"
    assert result.content == "临时文本"
    assert result.provider_fields == {"reasoning_content": "先想不应转发"}


def test_extract_provider_usage_normalizes_deepseek_fields() -> None:
    usage = provider_module._extract_provider_usage(_ns(
        prompt_tokens=1_000,
        prompt_cache_hit_tokens=700,
        prompt_cache_miss_tokens=300,
        completion_tokens=42,
    ))

    assert usage is not None
    assert usage.uncached_input_tokens == 300
    assert usage.cache_read_tokens == 700
    assert usage.cache_write_tokens == 0
    assert usage.output_tokens == 42
    assert usage.pressure_tokens == 1_000


def test_extract_provider_usage_normalizes_openai_cached_details() -> None:
    usage = provider_module._extract_provider_usage(_ns(
        prompt_tokens=900,
        prompt_tokens_details=_ns(cached_tokens=600),
        completion_tokens=18,
    ))

    assert usage is not None
    assert usage.uncached_input_tokens == 300
    assert usage.cache_read_tokens == 600
    assert usage.output_tokens == 18

@pytest.mark.asyncio
async def test_anthropic_messages_non_streaming_converts_request_and_response() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "先分析", "signature": "sig-1"},
                {"type": "text", "text": "完成"},
                {"type": "tool_use", "id": "tool-1", "name": "read_file", "input": {"path": "a.txt"}},
            ],
            "stop_reason": "tool_use",
            "usage": {
                "input_tokens": 10,
                "cache_creation_input_tokens": 3,
                "cache_read_input_tokens": 2,
                "output_tokens": 4,
            },
        })

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = LLMProvider(
        LLMConfig(api_key="anthropic-secret", base_url="https://anthropic.example", model="claude-test"),
        wire_api="anthropic_messages",
    )
    provider._http_client = client

    result = await provider.complete(
        [
            {"role": "system", "content": "系统一"},
            {"role": "system", "content": "系统二"},
            {"role": "user", "content": "读取文件"},
        ],
        tools=[{
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "读取文件",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
        }],
        max_tokens=128,
    )

    assert captured["url"] == "https://anthropic.example/v1/messages"
    assert captured["headers"]["x-api-key"] == "anthropic-secret"
    assert captured["headers"]["anthropic-version"] == "2023-06-01"
    assert captured["body"]["system"] == "系统一\n\n系统二"
    assert captured["body"]["messages"] == [{"role": "user", "content": [{"type": "text", "text": "读取文件"}]}]
    assert captured["body"]["tools"] == [{
        "name": "read_file",
        "description": "读取文件",
        "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
    }]
    assert result.content == "完成"
    assert result.thinking == "先分析"
    assert [call.name for call in result.tool_calls] == ["read_file"]
    assert result.tool_calls[0].arguments == {"path": "a.txt"}
    assert result.provider_fields["anthropic_content"][0]["type"] == "thinking"
    assert result.usage is not None
    assert result.usage.uncached_input_tokens == 10
    assert result.usage.cache_write_tokens == 3
    assert result.usage.cache_read_tokens == 2
    assert result.usage.output_tokens == 4
    await client.aclose()


@pytest.mark.asyncio
async def test_anthropic_thinking_omits_sampling_parameters() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "type": "message",
            "content": [{"type": "text", "text": "完成"}],
            "usage": {"input_tokens": 2, "output_tokens": 1},
        })

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = LLMProvider(
        LLMConfig(
            api_key="anthropic-secret",
            base_url="https://anthropic.example",
            model="claude-test",
            extra_body={
                "reasoning_effort": "high",
                "temperature": 0.2,
                "top_p": 0.8,
                "top_k": 20,
            },
        ),
        wire_api="anthropic_messages",
    )
    provider._http_client = client

    await provider.complete(
        [{"role": "user", "content": "问题"}],
        max_tokens=4096,
    )

    body = captured["body"]
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 4095}
    assert "temperature" not in body
    assert "top_p" not in body
    assert "top_k" not in body
    await client.aclose()


@pytest.mark.asyncio
async def test_anthropic_messages_streaming_emits_text_and_assembles_tool_input() -> None:
    sse = "".join([
        "event: message_start\n",
        "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":8,\"cache_read_input_tokens\":2,\"output_tokens\":0}}}\n\n",
        "event: content_block_start\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"你好\"}}\n\n",
        "event: content_block_stop\n",
        "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        "event: content_block_start\n",
        "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tool-1\",\"name\":\"read_file\",\"input\":{}}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\"}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\\\"a.txt\\\"}\"}}\n\n",
        "event: content_block_stop\n",
        "data: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
        "event: message_delta\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":5}}\n\n",
        "event: message_stop\n",
        "data: {\"type\":\"message_stop\"}\n\n",
    ])

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse.encode("utf-8"), headers={"content-type": "text/event-stream"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = LLMProvider(
        LLMConfig(api_key="anthropic-secret", base_url="https://anthropic.example/v1", model="claude-test"),
        wire_api="anthropic_messages",
    )
    provider._http_client = client
    deltas: list[dict[str, str]] = []

    async def on_delta(delta: dict[str, str]) -> None:
        deltas.append(delta)

    result = await provider.chat(
        [{"role": "user", "content": "读取 a.txt"}],
        tools=[{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}],
        on_content_delta=on_delta,
    )

    assert deltas == [{"content_delta": "你好"}]
    assert result.content == "你好"
    assert [call.name for call in result.tool_calls] == ["read_file"]
    assert result.tool_calls[0].arguments == {"path": "a.txt"}
    assert result.usage is not None
    assert result.usage.uncached_input_tokens == 8
    assert result.usage.cache_read_tokens == 2
    assert result.usage.output_tokens == 5
    await client.aclose()

@pytest.mark.asyncio
async def test_anthropic_messages_replays_assistant_tool_blocks_without_duplication() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "type": "message",
            "content": [{"type": "text", "text": "继续"}],
            "usage": {"input_tokens": 2, "output_tokens": 1},
        })

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = LLMProvider(
        LLMConfig(api_key="anthropic-secret", base_url="https://anthropic.example/v1", model="claude-test"),
        wire_api="anthropic_messages",
    )
    provider._http_client = client

    await provider.complete([
        {"role": "user", "content": "读取 a.txt"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "tool-1",
                "type": "function",
                "function": {"name": "read_file", "arguments": "{\"path\":\"a.txt\"}"},
            }],
            "anthropic_content": [
                {"type": "thinking", "thinking": "需要读取", "signature": "sig-1"},
                {"type": "tool_use", "id": "tool-1", "name": "read_file", "input": {"path": "a.txt"}},
            ],
        },
        {"role": "tool", "tool_call_id": "tool-1", "content": "文件内容"},
    ])

    messages = captured["body"]["messages"]
    assert messages[1] == {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "需要读取", "signature": "sig-1"},
            {"type": "tool_use", "id": "tool-1", "name": "read_file", "input": {"path": "a.txt"}},
        ],
    }
    assert messages[2] == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "tool-1", "content": "文件内容"}],
    }
    await client.aclose()

@pytest.mark.asyncio
async def test_anthropic_messages_streaming_preserves_thinking_signature() -> None:
    sse = "".join([
        "event: message_start\n",
        "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":4,\"output_tokens\":0}}}\n\n",
        "event: content_block_start\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"推理\"}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"sig-stream\"}}\n\n",
        "event: content_block_stop\n",
        "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        "event: message_stop\n",
        "data: {\"type\":\"message_stop\"}\n\n",
    ])

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse.encode("utf-8"), headers={"content-type": "text/event-stream"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = LLMProvider(
        LLMConfig(api_key="anthropic-secret", base_url="https://anthropic.example/v1", model="claude-test"),
        wire_api="anthropic_messages",
    )
    provider._http_client = client
    deltas: list[dict[str, str]] = []

    async def on_delta(delta: dict[str, str]) -> None:
        deltas.append(delta)

    result = await provider.chat(
        [{"role": "user", "content": "思考"}],
        on_content_delta=on_delta,
    )

    assert deltas == [{"thinking_delta": "推理"}]
    assert result.thinking == "推理"
    assert result.provider_fields["anthropic_content"] == [{
        "type": "thinking",
        "thinking": "推理",
        "signature": "sig-stream",
    }]
    await client.aclose()


@pytest.mark.asyncio
async def test_anthropic_messages_http_error_is_normalized_and_not_retried() -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401, json={"error": {"message": "invalid key"}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = LLMProvider(
        LLMConfig(api_key="bad", base_url="https://anthropic.example/v1", model="claude-test"),
        wire_api="anthropic_messages",
        max_retries=2,
    )
    provider._http_client = client

    with pytest.raises(WireTransportError, match="HTTP 401") as error:
        await provider.complete([{"role": "user", "content": "问题"}])

    assert error.value.status_code == 401
    assert calls == 1
    await client.aclose()


@pytest.mark.asyncio
async def test_anthropic_messages_retries_retryable_http_error() -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, json={"error": {"message": "rate limited"}})
        return httpx.Response(200, json={
            "type": "message",
            "content": [{"type": "text", "text": "成功"}],
            "usage": {"input_tokens": 3, "output_tokens": 1},
        })

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = LLMProvider(
        LLMConfig(api_key="secret", base_url="https://anthropic.example/v1", model="claude-test"),
        wire_api="anthropic_messages",
        max_retries=1,
    )
    provider._http_client = client

    result = await provider.complete([{"role": "user", "content": "问题"}])

    assert result.content == "成功"
    assert calls == 2
    await client.aclose()

@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [429, 529])
async def test_anthropic_messages_stream_retries_before_first_event(status_code: int) -> None:
    calls = 0
    sse = "".join([
        "event: message_start\n",
        "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}\n\n",
        "event: content_block_start\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n",
        "event: message_stop\n",
        "data: {\"type\":\"message_stop\"}\n\n",
    ])

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(status_code, json={"error": {"message": "overloaded"}})
        return httpx.Response(200, content=sse.encode("utf-8"), headers={"content-type": "text/event-stream"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = LLMProvider(
        LLMConfig(api_key="secret", base_url="https://anthropic.example/v1", model="claude-test"),
        wire_api="anthropic_messages",
        max_retries=1,
    )
    provider._http_client = client

    async def on_delta(_delta: dict[str, str]) -> None:
        return None

    result = await provider.chat(
        [{"role": "user", "content": "问题"}],
        on_content_delta=on_delta,
    )

    assert result.content == "ok"
    assert calls == 2
    await client.aclose()

@pytest.mark.asyncio
async def test_anthropic_messages_stream_idle_timeout_is_normalized() -> None:
    class SlowStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            await asyncio.sleep(0.05)
            yield b""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=SlowStream(),
            headers={"content-type": "text/event-stream"},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = LLMProvider(
        LLMConfig(api_key="secret", base_url="https://anthropic.example/v1", model="claude-test"),
        wire_api="anthropic_messages",
        stream_idle_timeout_s=0.005,
        max_retries=0,
    )
    provider._http_client = client

    async def on_delta(_delta: dict[str, str]) -> None:
        return None

    with pytest.raises(WireTransportError, match="超时"):
        await provider.chat(
            [{"role": "user", "content": "问题"}],
            on_content_delta=on_delta,
        )

    await client.aclose()

@pytest.mark.asyncio
async def test_anthropic_messages_stream_error_event_is_not_retried() -> None:
    calls = 0
    sse = "".join([
        "event: error\n",
        "data: {\"type\":\"error\",\"error\":{\"message\":\"bad stream\"}}\n\n",
    ])

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, content=sse.encode("utf-8"), headers={"content-type": "text/event-stream"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = LLMProvider(
        LLMConfig(api_key="secret", base_url="https://anthropic.example/v1", model="claude-test"),
        wire_api="anthropic_messages",
        max_retries=2,
    )
    provider._http_client = client

    async def on_delta(_delta: dict[str, str]) -> None:
        return None

    with pytest.raises(WireProtocolError, match="bad stream"):
        await provider.chat(
            [{"role": "user", "content": "问题"}],
            on_content_delta=on_delta,
        )

    assert calls == 1
    await client.aclose()

def test_anthropic_provider_does_not_create_openai_client(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def create_client(**_kwargs: Any) -> _Client:
        nonlocal calls
        calls += 1
        return _Client()

    monkeypatch.setattr("agent.provider.AsyncOpenAI", create_client)
    provider = LLMProvider(
        LLMConfig(api_key="secret", base_url="https://anthropic.example/v1", model="claude-test"),
        wire_api="anthropic_messages",
    )

    assert calls == 0
    assert provider._client is None
