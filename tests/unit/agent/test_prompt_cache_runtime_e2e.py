"""Prompt Cache Runtime 的确定性端到端验收场景。"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agent.agent_loop import AgentLoop
from agent.config_models import LLMConfig
from agent.event_bus import EventBus
from agent.message_bus import InboundMessage, MessageBus
from agent.pipeline import Pipeline
from agent.prompt_assembler import MessageEnvelopeBuilder, PromptAssembler
from agent.prompt_block import SectionCache, SystemPromptBuilder, default_prompt_blocks
from agent.prompt_cache_log import PromptCacheLogWriter
from agent.provider import LLMProvider
from agent.tool_schema_plan import ToolSchemaMode, ToolSchemaPolicy
from session.manager import SessionManager
from tools.base import Tool
from tools.registry import ToolRegistry
from tools.tool_dispatch import ToolDispatchTool
from tools.tool_search import ToolSearchTool


def _ns(**values: Any) -> SimpleNamespace:
    return SimpleNamespace(**values)


class AsyncStream:
    def __init__(self, chunks: list[object]) -> None:
        self._chunks = iter(chunks)

    def __aiter__(self) -> "AsyncStream":
        return self

    async def __anext__(self) -> object:
        try:
            return next(self._chunks)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


class ChatClient:
    def __init__(self, scripts: list[list[object]]) -> None:
        self.completions = _Completions(scripts)
        self.chat = _ns(completions=self.completions)

    async def close(self) -> None:
        return None


class _Completions:
    def __init__(self, scripts: list[list[object]]) -> None:
        self._scripts = list(scripts)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> object:
        self.calls.append(deepcopy(kwargs))
        return AsyncStream(self._scripts.pop(0))


class ResponsesClient:
    def __init__(self, scripts: list[list[object]]) -> None:
        self.responses = _Responses(scripts)
        self.chat = _ns(completions=_RejectedCompletions())

    async def close(self) -> None:
        return None


class _Responses:
    def __init__(self, scripts: list[list[object]]) -> None:
        self._scripts = list(scripts)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> object:
        self.calls.append(deepcopy(kwargs))
        return AsyncStream(self._scripts.pop(0))


class _RejectedCompletions:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> object:
        self.calls.append(dict(kwargs))
        raise AssertionError("Responses 请求不能回退到 Chat Completions")


class Memory:
    def __init__(self) -> None:
        self.retrieved = ["记忆-A", "记忆-A", "记忆-B"]

    async def retrieve_for_turn(self, message):
        return self.retrieved.pop(0)

    def read_self(self) -> str:
        return ""

    def get_memory_context(self) -> str:
        return ""

    def read_checkpoint_summary(self, session_key: str) -> str:
        return ""


class GenerationMemory(Memory):
    def __init__(self) -> None:
        super().__init__()
        self.generation = 0

    def prompt_snapshot(self, session_key: str):
        return SimpleNamespace(
            generation=self.generation,
            bean="稳定人格",
            self_model="",
            long_term_memory="",
        )


def _context_frames(messages: list[dict[str, Any]]) -> list[str]:
    return [
        str(item.get("content") or "")
        for item in messages
        if (
            item.get("role") == "user"
            and str(item.get("content") or "").startswith(
                '<system-reminder data-system-context-frame="true">'
            )
        )
    ]


def _contains_key(value: object, target: str) -> bool:
    if isinstance(value, dict):
        return target in value or any(
            _contains_key(item, target)
            for item in value.values()
        )
    if isinstance(value, list):
        return any(_contains_key(item, target) for item in value)
    return False


def _cache_log_reasons(tmp_path: Path) -> list[str | None]:
    path = next((tmp_path / "logs" / "prompt-cache").glob("*.log"))
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    return [row.get("cache_invalidation_reason") for row in rows]


def _text_stream(
    text: str,
    *,
    prompt_tokens: int,
    cached_tokens: int,
    completion_tokens: int = 8,
) -> list[object]:
    return [
        _ns(
            choices=[
                _ns(
                    delta=_ns(
                        content=text,
                        reasoning_content=None,
                        tool_calls=[],
                    )
                )
            ],
            usage=None,
        ),
        _ns(
            choices=[],
            usage=_ns(
                prompt_tokens=prompt_tokens,
                prompt_tokens_details=_ns(cached_tokens=cached_tokens),
                completion_tokens=completion_tokens,
            ),
        ),
    ]


def _tool_stream(
    *,
    call_id: str,
    name: str,
    arguments: dict[str, Any],
    prompt_tokens: int,
    cached_tokens: int,
) -> list[object]:
    return [
        _ns(
            choices=[
                _ns(
                    delta=_ns(
                        content=None,
                        reasoning_content=None,
                        tool_calls=[
                            _ns(
                                index=0,
                                id=call_id,
                                function=_ns(
                                    name=name,
                                    arguments=json.dumps(
                                        arguments,
                                        ensure_ascii=False,
                                    ),
                                ),
                            )
                        ],
                    )
                )
            ],
            usage=None,
        ),
        _ns(
            choices=[],
            usage=_ns(
                prompt_tokens=prompt_tokens,
                prompt_tokens_details=_ns(cached_tokens=cached_tokens),
                completion_tokens=4,
            ),
        ),
    ]


def _responses_stream(
    text: str,
    *,
    input_tokens: int,
    cached_tokens: int,
) -> list[object]:
    return [
        _ns(type="response.output_text.delta", delta=text),
        _ns(
            type="response.completed",
            response=_ns(
                output=[
                    _ns(
                        type="message",
                        role="assistant",
                        content=[_ns(type="output_text", text=text)],
                    )
                ],
                usage=_ns(
                    input_tokens=input_tokens,
                    input_tokens_details=_ns(cached_tokens=cached_tokens),
                    output_tokens=8,
                ),
            ),
        ),
    ]


class HiddenTool(Tool):
    name = "mcp_demo__lookup"
    description = "查询演示记录"
    parameters = {"type": "object", "properties": {}}

    async def execute(self, **kwargs):
        return "record"


class StaticProviderManager:
    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider
        self.schema_policy = ToolSchemaPolicy(
            mode=ToolSchemaMode.GENERIC_DISPATCHER,
            protocol="chat_completions",
        )

    async def acquire(self, metadata):
        return SimpleNamespace(
            provider=self.provider,
            route=SimpleNamespace(
                prompt_cache_policy=None,
                tool_schema_policy=self.schema_policy,
            ),
        )

    async def release(self, lease):
        return None


def _chat_provider(client: ChatClient) -> LLMProvider:
    return _chat_provider_with_config(client)


def _chat_provider_with_config(
    client: ChatClient,
    *,
    context_window: int | None = None,
    extra_body: dict[str, object] | None = None,
) -> LLMProvider:
    provider = LLMProvider(LLMConfig(
        api_key="test",
        provider="openai",
        model="e2e-model",
        max_tokens=128,
        context_window=context_window,
        extra_body=extra_body or {},
    ))
    provider._client = client
    return provider


def _responses_provider(client: ResponsesClient) -> LLMProvider:
    provider = LLMProvider(
        LLMConfig(
            api_key="test",
            provider="openai",
            model="e2e-responses",
            max_tokens=128,
        ),
        wire_api="responses",
    )
    provider._client = client
    return provider


@pytest.mark.asyncio
async def test_eight_turn_chat_payload_keeps_complete_prefix_and_warm_usage(
    tmp_path: Path,
) -> None:
    scripts = [
        _text_stream(
            f"回答{turn}",
            prompt_tokens=100 + turn * 10,
            cached_tokens=60 + turn * 10,
        )
        for turn in range(1, 9)
    ]
    client = ChatClient(scripts)
    provider = _chat_provider(client)
    sessions = SessionManager(tmp_path)

    async def save_usage(session_key, turn_id, iteration, usage):
        return sessions.store.save_session_usage(
            session_key,
            turn_id,
            iteration,
            usage,
        )

    pipeline = Pipeline(
        provider,
        ToolRegistry(),
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace=str(tmp_path),
        history_loader=sessions.load_history,
        session_usage_writer=save_usage,
    )
    bus = MessageBus()
    loop = AgentLoop(bus, EventBus(), pipeline, sessions)

    for turn in range(1, 9):
        await bus.publish_inbound(
            InboundMessage("web", "u", "eight-turn", f"第{turn}轮")
        )
        await loop.run_once()

    assert len(client.completions.calls) == 8
    stable_domains = [
        {
            key: value
            for key, value in request.items()
            if key != "messages"
        }
        for request in client.completions.calls
    ]
    assert all(domain == stable_domains[0] for domain in stable_domains[1:])
    for previous, current in zip(
        client.completions.calls,
        client.completions.calls[1:],
    ):
        assert current["messages"][:len(previous["messages"])] == previous["messages"]

    trajectory = sessions.store.get_session_usage_trajectory("web:eight-turn")
    assert len(trajectory) == 8
    assert trajectory[0]["request_type"] == "cold_start"
    assert all(
        row["request_type"] == "warm_main"
        for row in trajectory[1:]
    )
    assert all(row["usage_status"] == "available" for row in trajectory)
    aggregate = sessions.store.get_session_usage("web:eight-turn")
    assert aggregate["scenarios"]["warm_main"]["request_hit_rate"] == 1.0

    await sessions.close()
    await provider.close()


@pytest.mark.asyncio
async def test_tool_search_keeps_final_top_level_schema_stable(
    tmp_path: Path,
) -> None:
    client = ChatClient([
        _tool_stream(
            call_id="search-1",
            name="tool_search",
            arguments={"query": "演示"},
            prompt_tokens=100,
            cached_tokens=0,
        ),
        _tool_stream(
            call_id="dispatch-1",
            name="tool_dispatch",
            arguments={
                "name": "mcp_demo__lookup",
                "arguments": {},
            },
            prompt_tokens=120,
            cached_tokens=80,
        ),
        _text_stream("完成", prompt_tokens=140, cached_tokens=110),
    ])
    provider = _chat_provider(client)
    registry = ToolRegistry()
    registry.register(ToolSearchTool(registry), always_on=True)
    registry.register(ToolDispatchTool(registry), always_on=False)
    registry.register(
        HiddenTool(),
        always_on=False,
        risk="read-only",
        source_type="mcp",
        source_name="demo",
    )
    pipeline = Pipeline(
        provider,
        registry,
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace=str(tmp_path),
        provider_manager=StaticProviderManager(provider),
    )

    result = await pipeline.process(
        InboundMessage(
            "web",
            "u",
            "tool-search",
            "查询演示记录",
            metadata={"model_route": {"lease_key": "tool-search"}},
        ),
        turn_id="tool-search-turn",
    )

    assert result.content == "完成"
    assert result.tools_used == ["tool_search", "mcp_demo__lookup"]
    first, second, third = client.completions.calls
    assert [
        item["function"]["name"]
        for item in first["tools"]
    ] == ["tool_search", "tool_dispatch"]
    assert first["tools"] == second["tools"] == third["tools"]
    assert second["messages"][:len(first["messages"])] == first["messages"]
    assert third["messages"][:len(second["messages"])] == second["messages"]
    assert any(
        item.get("role") == "tool" and "record" in str(item.get("content"))
        for item in third["messages"]
    )

    await provider.close()


@pytest.mark.asyncio
async def test_context_delta_changes_once_and_omits_unsupported_cache_fields(
    tmp_path: Path,
) -> None:
    client = ChatClient([
        _text_stream("回答1", prompt_tokens=100, cached_tokens=0),
        _text_stream("回答2", prompt_tokens=110, cached_tokens=70),
        _text_stream("回答3", prompt_tokens=130, cached_tokens=90),
    ])
    provider = _chat_provider_with_config(
        client,
        extra_body={
            "prompt_cache_key": "unsupported",
            "prompt_cache_retention": "24h",
            "cache_control": {"type": "ephemeral"},
        },
    )
    sessions = SessionManager(tmp_path)
    pipeline = Pipeline(
        provider,
        ToolRegistry(),
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace=str(tmp_path),
        memory=Memory(),
        history_loader=sessions.load_history,
    )
    bus = MessageBus()
    loop = AgentLoop(bus, EventBus(), pipeline, sessions)

    for turn in range(1, 4):
        await bus.publish_inbound(
            InboundMessage("web", "u", "delta", f"第{turn}轮")
        )
        await loop.run_once()

    first, second, third = client.completions.calls
    assert len(_context_frames(first["messages"])) == 1
    assert len(_context_frames(second["messages"])) == 1
    assert second["messages"][:len(first["messages"])] == first["messages"]
    assert len(_context_frames(third["messages"])) == 2
    assert third["messages"][:len(second["messages"])] == second["messages"]
    third_delta = _context_frames(third["messages"])[-1]
    assert "记忆-B" in third_delta
    assert "记忆-A" not in third_delta

    unsupported = {
        "prompt_cache_key",
        "prompt_cache_retention",
        "cache_control",
    }
    assert all(
        not any(_contains_key(request, key) for key in unsupported)
        for request in client.completions.calls
    )

    await sessions.close()
    await provider.close()


@pytest.mark.asyncio
async def test_responses_adapter_preserves_instructions_and_input_prefix(
    tmp_path: Path,
) -> None:
    client = ResponsesClient([
        _responses_stream("回答1", input_tokens=100, cached_tokens=0),
        _responses_stream("回答2", input_tokens=120, cached_tokens=90),
    ])
    provider = _responses_provider(client)
    sessions = SessionManager(tmp_path)
    pipeline = Pipeline(
        provider,
        ToolRegistry(),
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace=str(tmp_path),
        history_loader=sessions.load_history,
    )
    bus = MessageBus()
    loop = AgentLoop(bus, EventBus(), pipeline, sessions)

    await bus.publish_inbound(InboundMessage("web", "u", "responses", "第一问"))
    await loop.run_once()
    await bus.publish_inbound(InboundMessage("web", "u", "responses", "第二问"))
    await loop.run_once()

    first, second = client.responses.calls
    assert second["instructions"] == first["instructions"]
    assert second["model"] == first["model"] == "e2e-responses"
    assert second["input"][:len(first["input"])] == first["input"]
    assert client.chat.completions.calls == []

    await sessions.close()
    await provider.close()


@pytest.mark.asyncio
async def test_compaction_rebuilds_once_then_delta_recovery_resumes(
    tmp_path: Path,
) -> None:
    client = ChatClient([
        _text_stream("回答1", prompt_tokens=100, cached_tokens=0),
        _text_stream("回答2", prompt_tokens=110, cached_tokens=0),
        _text_stream("回答3", prompt_tokens=130, cached_tokens=100),
    ])
    provider = _chat_provider_with_config(client, context_window=1_000)
    sessions = SessionManager(tmp_path)
    memory = GenerationMemory()
    compacted = False
    compactor_calls = 0
    estimate_calls = 0

    def estimate_context_tokens(messages, tools):
        nonlocal estimate_calls
        estimate_calls += 1
        if estimate_calls == 1 or compacted:
            return 100
        return 800

    provider.estimate_context_tokens = estimate_context_tokens

    async def compact_session(session_key: str, **kwargs) -> bool:
        nonlocal compacted, compactor_calls
        compactor_calls += 1
        compacted = True
        memory.generation = 1
        return True

    async def save_usage(session_key, turn_id, iteration, usage):
        return sessions.store.save_session_usage(
            session_key,
            turn_id,
            iteration,
            usage,
        )

    pipeline = Pipeline(
        provider,
        ToolRegistry(),
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace=str(tmp_path),
        memory=memory,
        history_loader=sessions.load_history,
        context_compactor=compact_session,
        session_usage_writer=save_usage,
    )
    bus = MessageBus()
    loop = AgentLoop(bus, EventBus(), pipeline, sessions)

    await bus.publish_inbound(InboundMessage("web", "u", "compaction", "第一问"))
    await loop.run_once()
    await bus.publish_inbound(InboundMessage("web", "u", "compaction", "第二问"))
    await loop.run_once()
    memory.retrieved = ["记忆-B"]
    await bus.publish_inbound(InboundMessage("web", "u", "compaction", "第三问"))
    await loop.run_once()

    first, second, third = client.completions.calls
    assert compactor_calls == 1
    assert len(_context_frames(second["messages"])) == 2
    assert third["messages"][:len(second["messages"])] == second["messages"]
    assert len(_context_frames(third["messages"])) == 3
    assert "记忆-B" in _context_frames(third["messages"])[-1]

    trajectory = sessions.store.get_session_usage_trajectory("web:compaction")
    assert trajectory[1]["request_type"] == "post_compaction"
    assert trajectory[2]["request_type"] == "post_compaction"

    await sessions.close()
    await provider.close()


@pytest.mark.asyncio
async def test_resume_uses_persisted_reference_through_real_session_lifecycle(
    tmp_path: Path,
) -> None:
    first_client = ChatClient([
        _text_stream("回答1", prompt_tokens=100, cached_tokens=0),
    ])
    first_provider = _chat_provider(first_client)
    memory = Memory()
    first_sessions = SessionManager(tmp_path)
    first_pipeline = Pipeline(
        first_provider,
        ToolRegistry(),
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace=str(tmp_path),
        memory=memory,
        history_loader=first_sessions.load_history,
        reference_context_loader=first_sessions.load_reference_context,
        reference_context_writer=first_sessions.save_reference_context,
    )
    first_bus = MessageBus()
    first_loop = AgentLoop(
        first_bus,
        EventBus(),
        first_pipeline,
        first_sessions,
    )
    await first_bus.publish_inbound(
        InboundMessage("web", "u", "resume", "第一问")
    )
    await first_loop.run_once()
    await first_provider.close()
    await first_sessions.close()

    second_client = ChatClient([
        _text_stream("回答2", prompt_tokens=120, cached_tokens=90),
    ])
    second_provider = _chat_provider(second_client)
    second_sessions = SessionManager(tmp_path)
    second_pipeline = Pipeline(
        second_provider,
        ToolRegistry(),
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace=str(tmp_path),
        memory=memory,
        history_loader=second_sessions.load_history,
        reference_context_loader=second_sessions.load_reference_context,
        reference_context_writer=second_sessions.save_reference_context,
    )
    second_bus = MessageBus()
    second_loop = AgentLoop(
        second_bus,
        EventBus(),
        second_pipeline,
        second_sessions,
    )
    await second_bus.publish_inbound(
        InboundMessage("web", "u", "resume", "第二问")
    )
    await second_loop.run_once()

    first_request = first_client.completions.calls[0]["messages"]
    second_request = second_client.completions.calls[0]["messages"]
    assert second_request[:len(first_request)] == first_request
    assert len(_context_frames(second_request)) == 1
    persisted = second_sessions.store.get_reference_context("web:resume")
    assert persisted["request_guard"]["message_fingerprints"]

    await second_provider.close()
    await second_sessions.close()


@pytest.mark.asyncio
async def test_history_shortening_and_expiry_fall_back_with_reasons(
    tmp_path: Path,
) -> None:
    storage: dict[str, dict[str, Any]] = {}
    history: list[dict[str, Any]] = [
        {"role": "assistant", "content": "历史一"},
        {"role": "assistant", "content": "历史二"},
    ]
    client = ChatClient([
        _text_stream("回答1", prompt_tokens=100, cached_tokens=0),
        _text_stream("回答2", prompt_tokens=120, cached_tokens=80),
        _text_stream("回答3", prompt_tokens=130, cached_tokens=90),
    ])
    provider = _chat_provider(client)

    async def load_history(session_key, limit):
        return deepcopy(history)

    async def load_reference(session_key: str):
        value = storage.get(session_key)
        return deepcopy(value) if value is not None else None

    async def save_reference(session_key: str, value: dict[str, Any]):
        storage[session_key] = deepcopy(value)
        return value

    pipeline = Pipeline(
        provider,
        ToolRegistry(),
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace=str(tmp_path),
        memory=Memory(),
        history_loader=load_history,
        prompt_cache_log=PromptCacheLogWriter(tmp_path),
        reference_context_loader=load_reference,
        reference_context_writer=save_reference,
    )

    await pipeline.process(
        InboundMessage("web", "u", "fallback", "第一问"),
        turn_id="fallback-1",
    )
    history[:] = [history[0]]
    await pipeline.process(
        InboundMessage("web", "u", "fallback", "第二问"),
        turn_id="fallback-2",
    )
    assert len(_context_frames(client.completions.calls[1]["messages"])) == 1

    history[:] = [
        *deepcopy(client.completions.calls[1]["messages"][1:]),
        {"role": "assistant", "content": "回答2"},
    ]
    storage["web:fallback"]["request_guard"]["expires_at"] = 1.0
    await pipeline.process(
        InboundMessage("web", "u", "fallback", "第三问"),
        turn_id="fallback-3",
    )

    assert _cache_log_reasons(tmp_path) == [
        "reference_missing",
        "history_shortened",
        "cache_expired",
    ]

    await provider.close()
