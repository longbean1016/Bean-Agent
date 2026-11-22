"""Responses Wire API 的离线协议测试。"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import AsyncOpenAI

from agent.config_models import LLMConfig
from agent.provider import (
    ContentSafetyError,
    ContextLengthError,
    LLMProvider,
    WireProtocolError,
)
from agent.provider_cache import ProviderCachePolicy
from agent.tool_schema_plan import (
    ToolSchemaMode,
    ToolSchemaPlan,
    ToolSchemaPolicy,
    ToolSchemaPlanner,
)


def _ns(**values: Any) -> SimpleNamespace:
    return SimpleNamespace(**values)


class _Responses:
    def __init__(self, *results: object) -> None:
        self.results = list(results)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> object:
        self.calls.append(kwargs)
        result = self.results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


class _Completions:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> object:
        self.calls.append(kwargs)
        raise AssertionError("Responses 请求不能回退到 Chat Completions")


class _Client:
    def __init__(self, *results: object) -> None:
        self.responses = _Responses(*results)
        self.chat = _ns(completions=_Completions())
        self.close = AsyncMock()


class _Stream:
    def __init__(self, *events: object) -> None:
        self._events = iter(events)

    def __aiter__(self) -> AsyncIterator[object]:
        return self

    async def __anext__(self) -> object:
        try:
            return next(self._events)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


def _provider(client: _Client, **overrides: Any) -> LLMProvider:
    config = LLMConfig(
        api_key="test-key",
        model="responses-model",
        **overrides,
    )
    provider = LLMProvider(config, wire_api="responses")
    provider._client = client
    return provider


@pytest.mark.asyncio
async def test_responses_request_observer_sees_final_request_domain() -> None:
    response = _ns(
        output=[
            _ns(
                type="message",
                role="assistant",
                content=[_ns(type="output_text", text="完成")],
            )
        ],
        usage=None,
    )
    client = _Client(response)
    provider = _provider(client, max_tokens=321)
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
        protocol="responses",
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
        prompt_cache_policy=policy,
        on_request=observed.append,
    )

    assert len(observed) == 1
    snapshot = observed[0]
    assert snapshot.protocol == "responses"
    assert snapshot.messages == ({"role": "user", "content": "问题"},)
    assert snapshot.tools == ({
        "type": "function",
        "name": "echo",
        "description": "回显",
        "parameters": {"type": "object", "properties": {}},
    },)
    assert snapshot.properties == {
        "model": "responses-model",
        "max_output_tokens": 321,
        "tool_choice": "auto",
        "prompt_cache_key": "shared",
        "prompt_cache_retention": "24h",
    }


@pytest.mark.asyncio
async def test_responses_request_observer_sees_final_stream_payload() -> None:
    stream = _Stream(
        _ns(type="response.output_text.delta", delta="完成"),
        _ns(
            type="response.completed",
            response=_ns(
                output=[
                    _ns(
                        type="message",
                        role="assistant",
                        content=[_ns(type="output_text", text="完成")],
                    )
                ],
                usage=None,
            ),
        ),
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
    assert client.responses.calls[0]["stream"] is True


@pytest.mark.asyncio
async def test_responses_request_uses_full_typed_input_and_tools() -> None:
    response = _ns(
        output=[
            _ns(
                type="message",
                role="assistant",
                content=[_ns(type="output_text", text="完成")],
            )
        ],
        usage=_ns(
            input_tokens=900,
            input_tokens_details=_ns(cached_tokens=600, cache_write_tokens=100),
            output_tokens=12,
        ),
    )
    client = _Client(response)
    provider = _provider(client, max_tokens=2048)
    messages = [
        {"role": "system", "content": "系统规则"},
        {"role": "user", "content": "查询记录"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call-1",
                "type": "function",
                "function": {"name": "lookup", "arguments": '{"id":"1"}'},
            }],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "记录一"},
    ]
    tools = [{
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "查询记录",
            "parameters": {
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"],
            },
        },
    }]

    result = await provider.complete(messages, tools=tools)

    request = client.responses.calls[0]
    assert request["model"] == "responses-model"
    assert request["instructions"] == "系统规则"
    assert request["max_output_tokens"] == 2048
    assert request["input"] == [
        {"role": "user", "content": "查询记录"},
        {
            "type": "function_call",
            "call_id": "call-1",
            "name": "lookup",
            "arguments": '{"id":"1"}',
        },
        {"type": "function_call_output", "call_id": "call-1", "output": "记录一"},
    ]
    assert request["tools"] == [{
        "type": "function",
        "name": "lookup",
        "description": "查询记录",
        "parameters": {
            "type": "object",
            "properties": {"id": {"type": "string"}},
            "required": ["id"],
        },
    }]
    assert "previous_response_id" not in request
    assert result.content == "完成"
    assert result.usage is not None
    assert result.usage.uncached_input_tokens == 200
    assert result.usage.cache_read_tokens == 600
    assert result.usage.cache_write_tokens == 100


@pytest.mark.asyncio
async def test_responses_mock_http_serializes_full_request() -> None:
    captured: list[dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/responses")
        captured.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "resp-1",
                "object": "response",
                "status": "completed",
                "output": [{
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "完成"}],
                }],
                "usage": {
                    "input_tokens": 10,
                    "input_tokens_details": {"cached_tokens": 6},
                    "output_tokens": 2,
                },
            },
        )

    provider = _provider(_Client())
    provider._client = AsyncOpenAI(
        api_key="test-key",
        base_url="https://gateway.example/v1",
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
        ),
    )

    result = await provider.complete([{"role": "user", "content": "问题"}])

    assert result.content == "完成"
    assert captured[0]["input"] == [{"role": "user", "content": "问题"}]
    await provider.close()


@pytest.mark.asyncio
async def test_responses_wire_serializes_protocol_cache_fields() -> None:
    response = _ns(
        output=[
            _ns(
                type="message",
                role="assistant",
                content=[_ns(type="output_text", text="完成")],
            )
        ],
        usage=None,
    )
    client = _Client(response)
    provider = _provider(client)
    policy = ProviderCachePolicy(
        protocol="responses",
        cache_key="shared-prefix",
        retention="24h",
        request_fields={
            "prompt_cache_key": "shared-prefix",
            "prompt_cache_retention": "24h",
            "cache_control": {"type": "ephemeral"},
        },
    )

    await provider.complete(
        [{"role": "user", "content": "问题"}],
        prompt_cache_policy=policy,
    )

    request = client.responses.calls[0]
    assert request["prompt_cache_key"] == "shared-prefix"
    assert request["prompt_cache_retention"] == "24h"
    assert request["cache_control"] == {"type": "ephemeral"}


@pytest.mark.asyncio
async def test_responses_wire_serializes_allowed_tools_plan() -> None:
    response = _ns(
        output=[
            _ns(
                type="message",
                role="assistant",
                content=[_ns(type="output_text", text="完成")],
            )
        ],
        usage=None,
    )
    client = _Client(response)
    provider = _provider(client)
    schemas = [{
        "type": "function",
        "name": "tool_search",
        "parameters": {"type": "object"},
    }]
    plan = ToolSchemaPlanner.create(
        policy=ToolSchemaPolicy(
            mode=ToolSchemaMode.ALLOWED_TOOLS,
            allowed_tools_field="allowed_tools",
        ),
        schema_order=("tool_search",),
        visible_order=("tool_search",),
        schema_loader=lambda names: schemas,
    ).current

    await provider.complete(
        [{"role": "user", "content": "问题"}],
        tools=schemas,
        tool_schema_plan=plan,
    )

    assert client.responses.calls[0]["extra_body"]["allowed_tools"] == [
        "tool_search"
    ]


@pytest.mark.asyncio
async def test_responses_stream_aggregates_text_tools_and_usage() -> None:
    stream = _Stream(
        _ns(type="response.output_text.delta", delta="正在"),
        _ns(
            type="response.function_call_arguments.delta",
            item_id="fc-1",
            delta='{"city":',
        ),
        _ns(
            type="response.function_call_arguments.delta",
            item_id="fc-1",
            delta='"上海"}',
        ),
        _ns(
            type="response.output_item.done",
            item=_ns(
                type="function_call",
                id="fc-1",
                call_id="call-1",
                name="weather",
                arguments='{"city":"上海"}',
            ),
        ),
        _ns(
            type="response.completed",
            response=_ns(
                usage=_ns(
                    input_tokens=120,
                    input_tokens_details=_ns(cached_tokens=80),
                    output_tokens=9,
                )
            ),
        ),
    )
    client = _Client(stream)
    provider = _provider(client)
    deltas: list[dict[str, str]] = []

    async def collect(delta: dict[str, str]) -> None:
        deltas.append(delta)

    result = await provider.chat(
        [{"role": "user", "content": "天气"}],
        tools=[{
            "type": "function",
            "function": {"name": "weather", "parameters": {"type": "object"}},
        }],
        on_content_delta=collect,
    )

    assert client.responses.calls[0]["stream"] is True
    assert deltas == [{"content_delta": "正在"}]
    assert result.content == "正在"
    assert result.tool_calls[0].id == "call-1"
    assert result.tool_calls[0].name == "weather"
    assert result.tool_calls[0].arguments == {"city": "上海"}
    assert result.usage is not None
    assert result.usage.cache_read_tokens == 80


@pytest.mark.asyncio
async def test_responses_missing_usage_remains_unavailable() -> None:
    response = _ns(
        output=[
            _ns(
                type="message",
                role="assistant",
                content=[_ns(type="output_text", text="完成")],
            )
        ],
        usage=None,
    )
    provider = _provider(_Client(response))

    result = await provider.complete([{"role": "user", "content": "问题"}])

    assert result.content == "完成"
    assert result.usage is None
    assert result.cache_prompt_tokens is None
    assert result.cache_hit_tokens is None


@pytest.mark.asyncio
async def test_responses_failure_event_is_normalized_without_fallback() -> None:
    stream = _Stream(
        _ns(
            type="response.failed",
            response=_ns(
                error=_ns(
                    code="context_length_exceeded",
                    message="input too long",
                )
            ),
        )
    )
    client = _Client(stream)
    provider = _provider(client)

    with pytest.raises(ContextLengthError, match="input too long"):
        await provider.chat(
            [{"role": "user", "content": "问题"}],
            on_content_delta=AsyncMock(),
        )

    assert len(client.responses.calls) == 1
    assert client.chat.completions.calls == []


@pytest.mark.asyncio
async def test_responses_invalid_output_is_wire_protocol_error() -> None:
    provider = _provider(_Client(_ns(output=[_ns(type="unknown_item")], usage=None)))

    with pytest.raises(WireProtocolError, match="Responses"):
        await provider.complete([{"role": "user", "content": "问题"}])


@pytest.mark.asyncio
async def test_responses_stream_requires_completed_event() -> None:
    provider = _provider(_Client(_Stream(
        _ns(type="response.output_text.delta", delta="未完成"),
    )))

    with pytest.raises(WireProtocolError, match="completed"):
        await provider.chat(
            [{"role": "user", "content": "问题"}],
            on_content_delta=AsyncMock(),
        )


@pytest.mark.asyncio
async def test_responses_incomplete_content_filter_is_safety_error() -> None:
    response = _ns(
        status="incomplete",
        incomplete_details=_ns(reason="content_filter"),
        output=[],
        usage=_ns(input_tokens=10, output_tokens=0),
    )
    provider = _provider(_Client(response))

    with pytest.raises(ContentSafetyError, match="content_filter"):
        await provider.complete([{"role": "user", "content": "问题"}])


@pytest.mark.asyncio
async def test_responses_stream_incomplete_content_filter_is_safety_error() -> None:
    provider = _provider(_Client(_Stream(
        _ns(
            type="response.incomplete",
            response=_ns(
                status="incomplete",
                incomplete_details=_ns(reason="content_filter"),
                usage=_ns(input_tokens=10, output_tokens=0),
            ),
        )
    )))

    with pytest.raises(ContentSafetyError, match="content_filter"):
        await provider.chat(
            [{"role": "user", "content": "问题"}],
            on_content_delta=AsyncMock(),
        )


@pytest.mark.asyncio
async def test_responses_previous_response_id_is_omitted_by_default() -> None:
    response = _ns(
        output=[
            _ns(
                type="message",
                role="assistant",
                content=[_ns(type="output_text", text="完成")],
            )
        ],
        usage=None,
    )
    client = _Client(response)
    provider = _provider(
        client,
        extra_body={"previous_response_id": "resp_previous"},
    )

    await provider.complete([{"role": "user", "content": "问题"}])

    assert "previous_response_id" not in client.responses.calls[0]


@pytest.mark.asyncio
async def test_responses_preserves_non_leading_developer_message_order() -> None:
    response = _ns(
        output=[
            _ns(
                type="message",
                role="assistant",
                content=[_ns(type="output_text", text="完成")],
            )
        ],
        usage=None,
    )
    client = _Client(response)
    provider = _provider(client)

    await provider.complete([
        {"role": "system", "content": "全局规则"},
        {"role": "user", "content": "第一轮"},
        {"role": "developer", "content": "追加规则"},
    ])

    request = client.responses.calls[0]
    assert request["instructions"] == "全局规则"
    assert request["input"] == [
        {"role": "user", "content": "第一轮"},
        {"role": "developer", "content": "追加规则"},
    ]


@pytest.mark.asyncio
async def test_responses_preserves_image_detail_and_converts_tool_choice() -> None:
    response = _ns(
        output=[
            _ns(
                type="message",
                role="assistant",
                content=[_ns(type="output_text", text="完成")],
            )
        ],
        usage=None,
    )
    client = _Client(response)
    provider = _provider(client)

    await provider.complete(
        [{
            "role": "user",
            "content": [{
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png;base64,AAAA",
                    "detail": "high",
                },
            }],
        }],
        tools=[{
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object"}},
        }],
        tool_choice={"type": "function", "function": {"name": "lookup"}},
    )

    request = client.responses.calls[0]
    assert request["input"][0]["content"] == [{
        "type": "input_image",
        "image_url": "data:image/png;base64,AAAA",
        "detail": "high",
    }]
    assert request["tool_choice"] == {"type": "function", "name": "lookup"}
