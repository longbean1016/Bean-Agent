"""Prompt Cache usage 逐请求轨迹与场景聚合的 Pipeline 测试。"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agent.agent_loop import AgentLoop
from agent.event_bus import EventBus
from agent.message_bus import InboundMessage, MessageBus
from agent.pipeline import Pipeline
from agent.prompt_assembler import MessageEnvelopeBuilder, PromptAssembler
from agent.prompt_block import SectionCache, SystemPromptBuilder, default_prompt_blocks
from agent.provider import (
    LLMResponse,
    ProviderRequestSnapshot,
    ProviderUsage,
    ToolCall,
    WireTransportError,
)
from session.manager import SessionManager
from tools.base import Tool
from tools.registry import ToolRegistry


class EchoTool(Tool):
    name = "echo"
    description = "回显"
    parameters = {"type": "object", "properties": {}}

    async def execute(self, **kwargs):
        return "echo"


class TrajectoryProvider:
    provider_name = "fake"
    model = "cache-model"
    wire_api = "chat_completions"
    context_window = 100_000
    max_tokens = 100

    def __init__(self) -> None:
        self.calls = 0

    async def chat(
        self,
        messages,
        tools=None,
        on_request=None,
        on_usage=None,
        **kwargs,
    ):
        self.calls += 1
        if on_request is not None:
            on_request(ProviderRequestSnapshot(
                protocol=self.wire_api,
                messages=tuple(deepcopy(messages)),
                tools=tuple(deepcopy(tools or [])),
                properties={
                    "model": self.model,
                    "max_tokens": self.max_tokens,
                    "tool_choice": kwargs.get("tool_choice", "auto"),
                },
            ))
        usage = {
            1: ProviderUsage(30, 60, 10, 5, 100),
            2: ProviderUsage(10, 80, 0, 7, 90),
            3: None,
        }[self.calls]
        if on_usage is not None and usage is not None:
            await on_usage(usage)
        if self.calls == 1:
            return LLMResponse(
                None,
                [ToolCall("call-1", "echo", {})],
                usage=usage,
            )
        return LLMResponse(f"回答{self.calls}", usage=usage)


class UsageProvider:
    provider_name = "fake"
    model = "cache-model"
    wire_api = "chat_completions"
    context_window = 100_000
    max_tokens = 100

    def __init__(self) -> None:
        self.requests: list[ProviderRequestSnapshot] = []

    async def chat(
        self,
        messages,
        tools=None,
        on_request=None,
        on_usage=None,
        **kwargs,
    ):
        snapshot = ProviderRequestSnapshot(
            protocol=self.wire_api,
            messages=tuple(deepcopy(messages)),
            tools=tuple(deepcopy(tools or [])),
            properties={
                "model": self.model,
                "max_tokens": self.max_tokens,
                "tool_choice": kwargs.get("tool_choice", "auto"),
            },
        )
        self.requests.append(snapshot)
        if on_request is not None:
            on_request(snapshot)
        usage = ProviderUsage(10, 20, 0, 5, 30)
        if on_usage is not None:
            await on_usage(usage)
        return LLMResponse("完成", usage=usage)


class UsageMemory:
    def __init__(self) -> None:
        self.generation = 0

    async def retrieve_for_turn(self, message):
        return ""

    def prompt_snapshot(self, session_key: str):
        return SimpleNamespace(
            generation=self.generation,
            bean="稳定人格",
            self_model="",
            long_term_memory="",
        )


class EmptyRetryProvider(UsageProvider):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    async def chat(
        self,
        messages,
        tools=None,
        on_request=None,
        on_usage=None,
        **kwargs,
    ):
        self.calls += 1
        snapshot = ProviderRequestSnapshot(
            protocol=self.wire_api,
            messages=tuple(deepcopy(messages)),
            tools=tuple(deepcopy(tools or [])),
            properties={
                "model": self.model,
                "max_tokens": self.max_tokens,
                "tool_choice": kwargs.get("tool_choice", "auto"),
            },
        )
        self.requests.append(snapshot)
        if on_request is not None:
            on_request(snapshot)
        usage = ProviderUsage(10, 20, 0, self.calls, 30)
        if on_usage is not None:
            await on_usage(usage)
        if self.calls == 1:
            return LLMResponse("", thinking="仅有思考", usage=usage)
        return LLMResponse("补答完成", usage=usage)


class FailedUsageProvider(UsageProvider):
    async def chat(
        self,
        messages,
        tools=None,
        on_request=None,
        on_usage=None,
        **kwargs,
    ):
        snapshot = ProviderRequestSnapshot(
            protocol=self.wire_api,
            messages=tuple(deepcopy(messages)),
            tools=tuple(deepcopy(tools or [])),
            properties={"model": self.model, "max_tokens": self.max_tokens},
        )
        self.requests.append(snapshot)
        if on_request is not None:
            on_request(snapshot)
        raise WireTransportError("transport failed")


@pytest.mark.asyncio
async def test_pipeline_records_request_usage_trajectory_and_aggregates(
    tmp_path: Path,
) -> None:
    sessions = SessionManager(tmp_path)
    sessions.store.create_session("web:trajectory")
    provider = TrajectoryProvider()
    tools = ToolRegistry()
    tools.register(EchoTool())

    async def save_usage(session_key, turn_id, iteration, usage):
        return sessions.store.save_session_usage(
            session_key,
            turn_id,
            iteration,
            usage,
        )

    pipeline = Pipeline(
        provider,
        tools,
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

    await bus.publish_inbound(InboundMessage("web", "u", "trajectory", "调用工具"))
    await loop.run_once()
    await bus.publish_inbound(InboundMessage("web", "u", "trajectory", "继续"))
    await loop.run_once()

    trajectory = sessions.store.get_session_usage_trajectory("web:trajectory")
    assert [row["request_seq"] for row in trajectory] == [1, 2, 3]
    assert [row["request_type"] for row in trajectory] == [
        "cold_start",
        "react",
        "warm_main",
    ]
    assert [row["request_kind"] for row in trajectory] == [
        "main",
        "react",
        "main",
    ]
    assert [row["usage_status"] for row in trajectory] == [
        "available",
        "available",
        "unavailable",
    ]
    assert [row["iteration"] for row in trajectory] == [1, 2, 1]
    assert trajectory[0]["normalized_input_tokens"] == 100
    assert trajectory[0]["cache_read_tokens"] == 60
    assert trajectory[0]["cache_write_tokens"] == 10
    assert trajectory[0]["output_tokens"] == 5
    assert trajectory[1]["output_tokens"] == 7
    assert trajectory[0]["cache_invalidation_reason"] == "initial"
    assert trajectory[1]["cache_invalidation_reason"] is None
    assert trajectory[2]["normalized_input_tokens"] is None
    assert trajectory[2]["cache_read_tokens"] is None
    assert trajectory[2]["cache_write_tokens"] is None
    assert trajectory[2]["output_tokens"] is None
    assert [row["cold_start"] for row in trajectory] == [True, False, False]
    assert trajectory[0]["cache_hit_rate"] == pytest.approx(0.6)
    assert trajectory[1]["cache_hit_rate"] == pytest.approx(80 / 90)
    assert trajectory[0]["request_hit_rate"] == 1.0
    assert trajectory[2]["request_hit_rate"] is None
    assert all(row["provider"] == "fake" for row in trajectory)
    assert all(row["model"] == "cache-model" for row in trajectory)
    assert all(row["wire_api"] == "chat_completions" for row in trajectory)
    assert trajectory[0]["cache_epoch"] == trajectory[1]["cache_epoch"]
    assert trajectory[1]["cache_epoch"] == trajectory[2]["cache_epoch"]

    aggregate = sessions.store.get_session_usage("web:trajectory")
    assert aggregate is not None
    assert aggregate["cache_hit_rate"] == pytest.approx(140 / 190)
    assert aggregate["request_hit_rate"] == 1.0
    assert aggregate["available_request_count"] == 2
    assert aggregate["unavailable_request_count"] == 1
    assert aggregate["scenarios"]["cold_start"]["request_hit_rate"] == 1.0
    assert aggregate["scenarios"]["react"]["available_request_count"] == 1
    assert aggregate["scenarios"]["warm_main"]["available_request_count"] == 0
    assert aggregate["scenarios"]["warm_main"]["unavailable_request_count"] == 1

    await sessions.close()


@pytest.mark.asyncio
async def test_usage_trajectory_records_empty_response_retry_request(
    tmp_path: Path,
) -> None:
    sessions = SessionManager(tmp_path)
    sessions.store.create_session("web:retry")
    provider = EmptyRetryProvider()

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
        session_usage_writer=save_usage,
    )
    await pipeline.process(
        InboundMessage("web", "u", "retry", "需要补答"),
        turn_id="retry-turn",
    )

    trajectory = sessions.store.get_session_usage_trajectory("web:retry")
    assert len(trajectory) == 2
    assert [row["turn_id"] for row in trajectory] == ["retry-turn", "retry-turn"]
    assert [row["iteration"] for row in trajectory] == [1, 1]
    assert [row["usage_status"] for row in trajectory] == [
        "available",
        "available",
    ]
    assert trajectory[0]["storage_turn_id"] == "retry-turn"
    assert trajectory[1]["storage_turn_id"] == "retry-turn:attempt-2"

    await sessions.close()


@pytest.mark.asyncio
async def test_usage_trajectory_records_failed_request_as_unavailable(
    tmp_path: Path,
) -> None:
    sessions = SessionManager(tmp_path)
    sessions.store.create_session("web:failed")
    provider = FailedUsageProvider()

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
        session_usage_writer=save_usage,
    )
    with pytest.raises(WireTransportError, match="transport failed"):
        await pipeline.process(
            InboundMessage("web", "u", "failed", "请求失败"),
            turn_id="failed-turn",
        )

    trajectory = sessions.store.get_session_usage_trajectory("web:failed")
    assert len(trajectory) == 1
    assert trajectory[0]["usage_status"] == "unavailable"
    assert trajectory[0]["normalized_input_tokens"] is None
    assert trajectory[0]["storage_turn_id"] == "failed-turn"

    await sessions.close()


@pytest.mark.asyncio
async def test_usage_trajectory_separates_post_compaction_request(
    tmp_path: Path,
) -> None:
    sessions = SessionManager(tmp_path)
    sessions.store.create_session("web:post-compaction")
    provider = UsageProvider()
    memory = UsageMemory()
    history: list[dict[str, Any]] = []

    async def load_history(session_key, limit):
        return deepcopy(history)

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
        history_loader=load_history,
        session_usage_writer=save_usage,
    )

    await pipeline.process(
        InboundMessage("web", "u", "post-compaction", "第一问"),
        turn_id="post-compaction-1",
    )
    history[:] = [
        *deepcopy(list(provider.requests[-1].messages[1:])),
        {"role": "assistant", "content": "回答1"},
    ]
    memory.generation = 1
    await pipeline.process(
        InboundMessage("web", "u", "post-compaction", "第二问"),
        turn_id="post-compaction-2",
    )
    history[:] = [
        *deepcopy(list(provider.requests[-1].messages[1:])),
        {"role": "assistant", "content": "回答2"},
    ]
    await pipeline.process(
        InboundMessage("web", "u", "post-compaction", "第三问"),
        turn_id="post-compaction-3",
    )

    trajectory = sessions.store.get_session_usage_trajectory(
        "web:post-compaction"
    )
    assert [row["request_type"] for row in trajectory] == [
        "cold_start",
        "post_compaction",
        "post_compaction",
    ]
    assert trajectory[1]["cache_invalidation_reason"] == "generation_changed"
    assert trajectory[1]["generation"] == 1
    assert trajectory[2]["cache_invalidation_reason"] is None
    aggregate = sessions.store.get_session_usage("web:post-compaction")
    assert aggregate["scenarios"]["post_compaction"]["request_count"] == 2

    await sessions.close()


@pytest.mark.asyncio
async def test_usage_trajectory_separates_cache_expired_request(
    tmp_path: Path,
) -> None:
    sessions = SessionManager(tmp_path)
    sessions.store.create_session("web:expired")
    storage: dict[str, dict[str, Any]] = {}
    history: list[dict[str, Any]] = []

    async def load_reference(session_key: str):
        value = storage.get(session_key)
        return deepcopy(value) if value is not None else None

    async def save_reference(session_key: str, value: dict[str, Any]):
        storage[session_key] = deepcopy(value)
        return value

    async def load_history(session_key, limit):
        return deepcopy(history)

    async def save_usage(session_key, turn_id, iteration, usage):
        return sessions.store.save_session_usage(
            session_key,
            turn_id,
            iteration,
            usage,
        )

    def make_pipeline(provider: UsageProvider) -> Pipeline:
        return Pipeline(
            provider,
            ToolRegistry(),
            EventBus(),
            PromptAssembler(
                SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
                MessageEnvelopeBuilder(),
            ),
            workspace=str(tmp_path),
            history_loader=load_history,
            session_usage_writer=save_usage,
            reference_context_loader=load_reference,
            reference_context_writer=save_reference,
        )

    first_provider = UsageProvider()
    await make_pipeline(first_provider).process(
        InboundMessage("web", "u", "expired", "第一问"),
        turn_id="expired-1",
    )
    storage["web:expired"]["request_guard"]["expires_at"] = 1.0
    history[:] = [
        *deepcopy(list(first_provider.requests[0].messages[1:])),
        {"role": "assistant", "content": "回答"},
    ]

    second_provider = UsageProvider()
    await make_pipeline(second_provider).process(
        InboundMessage("web", "u", "expired", "第二问"),
        turn_id="expired-2",
    )

    trajectory = sessions.store.get_session_usage_trajectory("web:expired")
    assert [row["request_type"] for row in trajectory] == [
        "cold_start",
        "cache_expired",
    ]
    assert trajectory[1]["cache_invalidation_reason"] == "cache_expired"
    aggregate = sessions.store.get_session_usage("web:expired")
    assert aggregate["scenarios"]["cache_expired"]["request_count"] == 1

    await sessions.close()
