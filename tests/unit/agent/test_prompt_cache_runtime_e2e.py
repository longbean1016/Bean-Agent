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
from agent.provider import LLMProvider
from agent.tool_schema_plan import ToolSchemaMode, ToolSchemaPolicy
from session.manager import SessionManager
from tools.base import Tool
from tools.registry import ToolRegistry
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


class HiddenTool(Tool):
    name = "mcp_demo__lookup"
    description = "查询演示记录"
    parameters = {"type": "object", "properties": {}}

    async def execute(self, **kwargs):
        return "record"


class DispatchTool(Tool):
    name = "tool_dispatch"
    description = "调度已加载工具"
    parameters = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "arguments": {"type": "object"},
        },
        "required": ["name"],
    }

    async def execute(self, **kwargs):
        return "dispatched"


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
    provider = LLMProvider(LLMConfig(
        api_key="test",
        provider="openai",
        model="e2e-model",
        max_tokens=128,
    ))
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
        _text_stream("完成", prompt_tokens=140, cached_tokens=100),
    ])
    provider = _chat_provider(client)
    registry = ToolRegistry()
    registry.register(ToolSearchTool(registry), always_on=True)
    registry.register(DispatchTool(), always_on=False)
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
    first, second = client.completions.calls
    assert [
        item["function"]["name"]
        for item in first["tools"]
    ] == ["tool_search", "tool_dispatch"]
    assert first["tools"] == second["tools"]
    assert second["messages"][:len(first["messages"])] == first["messages"]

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
    provider = _chat_provider(client)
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
        not (unsupported & set(request))
        for request in client.completions.calls
    )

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
    provider = _chat_provider(client)
    sessions = SessionManager(tmp_path)
    memory = GenerationMemory()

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
        session_usage_writer=save_usage,
    )
    bus = MessageBus()
    loop = AgentLoop(bus, EventBus(), pipeline, sessions)

    await bus.publish_inbound(InboundMessage("web", "u", "compaction", "第一问"))
    await loop.run_once()
    memory.generation = 1
    await bus.publish_inbound(InboundMessage("web", "u", "compaction", "第二问"))
    await loop.run_once()
    memory.retrieved = ["记忆-B"]
    await bus.publish_inbound(InboundMessage("web", "u", "compaction", "第三问"))
    await loop.run_once()

    first, second, third = client.completions.calls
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
