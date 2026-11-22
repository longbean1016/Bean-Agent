"""Responses Wire API 的离线协议测试。"""

from __future__ import annotations

from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from agent.config_models import LLMConfig
from agent.provider import ContextLengthError, LLMProvider, WireProtocolError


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
