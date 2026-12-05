"""Reference Context 持久化恢复与失效回退的 Pipeline 测试。"""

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
from agent.provider import LLMResponse
from tools.base import Tool
from tools.registry import ToolRegistry
from session.manager import SessionManager


class Memory:
    bean = "Bean-A"

    async def retrieve_for_turn(self, message):
        return "稳定记忆"

    def read_self(self) -> str:
        return ""

    def read_bean(self) -> str:
        return f"# Bean\n{self.bean}"

    def get_memory_context(self) -> str:
        return ""

    def read_checkpoint_summary(self, session_key: str) -> str:
        return ""


class EchoTool(Tool):
    name = "echo"
    description = "回显"
    parameters = {"type": "object", "properties": {}}

    async def execute(self, **kwargs):
        return "echo"


class SecondTool(Tool):
    name = "second"
    description = "第二个工具"
    parameters = {"type": "object", "properties": {}}

    async def execute(self, **kwargs):
        return "second"


class CapturingProvider:
    def __init__(self, content: str = "回答") -> None:
        self.content = content
        self.messages: list[list[dict[str, Any]]] = []
        self.plans: list[object] = []

    async def chat(self, messages, tools=None, **kwargs):
        self.messages.append(deepcopy(messages))
        if kwargs.get("tool_schema_plan") is not None:
            self.plans.append(kwargs["tool_schema_plan"])
        return LLMResponse(self.content)


def _frames(messages: list[dict[str, Any]]) -> list[str]:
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


def _pipeline(
    provider: CapturingProvider,
    registry: ToolRegistry,
    tmp_path: Path,
    *,
    history: list[dict[str, Any]],
    storage: dict[str, dict[str, Any]],
    memory: Memory | None = None,
) -> Pipeline:
    async def load_history(
        session_key: str,
        limit: int | None,
    ) -> list[dict[str, Any]]:
        return deepcopy(history)

    async def load_reference(session_key: str):
        value = storage.get(session_key)
        return deepcopy(value) if value is not None else None

    async def save_reference(session_key: str, value: dict[str, Any]):
        storage[session_key] = deepcopy(value)
        return value

    return Pipeline(
        provider,
        registry,
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace=str(tmp_path),
        memory=memory or Memory(),
        history_loader=load_history,
        reference_context_loader=load_reference,
        reference_context_writer=save_reference,
    )


def _advance_history(
    history: list[dict[str, Any]],
    request: list[dict[str, Any]],
    answer: str,
) -> None:
    history[:] = [
        *request[1:],
        {"role": "assistant", "content": answer},
    ]


@pytest.mark.asyncio
async def test_restart_resumes_delta_from_persisted_reference_context(
    tmp_path: Path,
) -> None:
    storage: dict[str, dict[str, Any]] = {}
    history: list[dict[str, Any]] = []
    registry = ToolRegistry()
    registry.register(EchoTool(), always_on=True)

    first_provider = CapturingProvider("回答1")
    first_pipeline = _pipeline(
        first_provider,
        registry,
        tmp_path,
        history=history,
        storage=storage,
    )
    await first_pipeline.process(
        InboundMessage("web", "u", "reference-warm", "第一问"),
        turn_id="reference-warm-1",
    )
    _advance_history(history, first_provider.messages[0], "回答1")

    second_provider = CapturingProvider("回答2")
    second_pipeline = _pipeline(
        second_provider,
        registry,
        tmp_path,
        history=history,
        storage=storage,
    )
    await second_pipeline.process(
        InboundMessage("web", "u", "reference-warm", "第二问"),
        turn_id="reference-warm-2",
    )

    request = second_provider.messages[0]
    assert len(_frames(request)) == 1
    assert request[:len(first_provider.messages[0])] == first_provider.messages[0]


@pytest.mark.asyncio
async def test_cold_recovery_without_reference_injects_full_snapshot(
    tmp_path: Path,
) -> None:
    storage: dict[str, dict[str, Any]] = {}
    history = [{"role": "assistant", "content": "旧历史"}]
    registry = ToolRegistry()
    registry.register(EchoTool(), always_on=True)
    provider = CapturingProvider("回答")
    pipeline = _pipeline(
        provider,
        registry,
        tmp_path,
        history=history,
        storage=storage,
    )

    await pipeline.process(
        InboundMessage("web", "u", "reference-cold", "冷恢复"),
        turn_id="reference-cold-1",
    )

    frames = _frames(provider.messages[0])
    assert len(frames) == 1
    assert "## active_tools" in frames[0]
    assert "web:reference-cold" in storage


@pytest.mark.asyncio
async def test_history_shortening_forces_full_reference_rebuild(
    tmp_path: Path,
) -> None:
    storage: dict[str, dict[str, Any]] = {}
    history: list[dict[str, Any]] = []
    registry = ToolRegistry()
    registry.register(EchoTool(), always_on=True)

    first_provider = CapturingProvider("回答1")
    first_pipeline = _pipeline(
        first_provider,
        registry,
        tmp_path,
        history=history,
        storage=storage,
    )
    await first_pipeline.process(
        InboundMessage("web", "u", "reference-short", "第一问"),
        turn_id="reference-short-1",
    )

    history.clear()
    second_provider = CapturingProvider("回答2")
    second_pipeline = _pipeline(
        second_provider,
        registry,
        tmp_path,
        history=history,
        storage=storage,
    )
    await second_pipeline.process(
        InboundMessage("web", "u", "reference-short", "第二问"),
        turn_id="reference-short-2",
    )

    frames = _frames(second_provider.messages[0])
    assert len(frames) == 1
    assert "## active_tools" in frames[0]


@pytest.mark.asyncio
async def test_history_mismatch_and_corrupt_reference_use_full_snapshot(
    tmp_path: Path,
) -> None:
    storage: dict[str, dict[str, Any]] = {}
    history: list[dict[str, Any]] = []
    registry = ToolRegistry()
    registry.register(EchoTool(), always_on=True)

    first_provider = CapturingProvider("回答1")
    first_pipeline = _pipeline(
        first_provider,
        registry,
        tmp_path,
        history=history,
        storage=storage,
    )
    await first_pipeline.process(
        InboundMessage("web", "u", "reference-corrupt", "第一问"),
        turn_id="reference-corrupt-1",
    )
    _advance_history(history, first_provider.messages[0], "回答1")
    history[1] = {"role": "user", "content": "被改写的历史"}
    storage["web:reference-corrupt"] = {
        "version": 1,
        "session_key": "web:reference-corrupt",
        "generation": 0,
        "sections": "invalid",
    }

    second_provider = CapturingProvider("回答2")
    second_pipeline = _pipeline(
        second_provider,
        registry,
        tmp_path,
        history=history,
        storage=storage,
    )
    await second_pipeline.process(
        InboundMessage("web", "u", "reference-corrupt", "第二问"),
        turn_id="reference-corrupt-2",
    )

    assert len(_frames(second_provider.messages[0])) == 2


@pytest.mark.asyncio
async def test_malformed_reference_version_falls_back_without_error(
    tmp_path: Path,
) -> None:
    storage: dict[str, dict[str, Any]] = {}
    history: list[dict[str, Any]] = []
    registry = ToolRegistry()
    registry.register(EchoTool(), always_on=True)

    first_provider = CapturingProvider("回答1")
    first_pipeline = _pipeline(
        first_provider,
        registry,
        tmp_path,
        history=history,
        storage=storage,
    )
    await first_pipeline.process(
        InboundMessage("web", "u", "reference-version", "第一问"),
        turn_id="reference-version-1",
    )
    _advance_history(history, first_provider.messages[0], "回答1")
    storage["web:reference-version"]["version"] = "bad"

    second_provider = CapturingProvider("回答2")
    second_pipeline = _pipeline(
        second_provider,
        registry,
        tmp_path,
        history=history,
        storage=storage,
    )
    await second_pipeline.process(
        InboundMessage("web", "u", "reference-version", "第二问"),
        turn_id="reference-version-2",
    )

    assert len(_frames(second_provider.messages[0])) == 2


@pytest.mark.asyncio
async def test_stable_prefix_change_invalidates_reference_context(
    tmp_path: Path,
) -> None:
    storage: dict[str, dict[str, Any]] = {}
    history: list[dict[str, Any]] = []
    registry = ToolRegistry()
    registry.register(EchoTool(), always_on=True)
    first_memory = Memory()

    first_provider = CapturingProvider("回答1")
    first_pipeline = _pipeline(
        first_provider,
        registry,
        tmp_path,
        history=history,
        storage=storage,
        memory=first_memory,
    )
    await first_pipeline.process(
        InboundMessage("web", "u", "reference-prefix", "第一问"),
        turn_id="reference-prefix-1",
    )
    _advance_history(history, first_provider.messages[0], "回答1")

    changed_memory = Memory()
    changed_memory.bean = "Bean-B"
    second_provider = CapturingProvider("回答2")
    second_pipeline = _pipeline(
        second_provider,
        registry,
        tmp_path,
        history=history,
        storage=storage,
        memory=changed_memory,
    )
    await second_pipeline.process(
        InboundMessage("web", "u", "reference-prefix", "第二问"),
        turn_id="reference-prefix-2",
    )

    assert "Bean-B" in str(second_provider.messages[0][0]["content"])
    assert len(_frames(second_provider.messages[0])) == 2


@pytest.mark.asyncio
async def test_restart_continues_tool_schema_epoch(
    tmp_path: Path,
) -> None:
    storage: dict[str, dict[str, Any]] = {}
    history: list[dict[str, Any]] = []
    registry = ToolRegistry()
    registry.register(EchoTool(), always_on=True)
    registry.register(SecondTool(), always_on=True)

    first_provider = CapturingProvider("回答1")
    first_pipeline = _pipeline(
        first_provider,
        registry,
        tmp_path,
        history=history,
        storage=storage,
    )
    await first_pipeline.process(
        InboundMessage(
            "web",
            "u",
            "reference-schema",
            "第一问",
            metadata={"allowed_tools": ["echo"]},
        ),
        turn_id="reference-schema-1",
    )
    _advance_history(history, first_provider.messages[0], "回答1")

    second_provider = CapturingProvider("回答2")
    second_pipeline = _pipeline(
        second_provider,
        registry,
        tmp_path,
        history=history,
        storage=storage,
    )
    await second_pipeline.process(
        InboundMessage(
            "web",
            "u",
            "reference-schema",
            "第二问",
            metadata={"allowed_tools": ["second"]},
        ),
        turn_id="reference-schema-2",
    )

    assert first_provider.plans[0].schema_epoch == 0
    assert second_provider.plans[0].schema_epoch == 1


@pytest.mark.asyncio
async def test_persisted_new_generation_builds_once_after_compaction(
    tmp_path: Path,
) -> None:
    class GenerationMemory(Memory):
        generation = 0

        def prompt_snapshot(self, session_key: str):
            return SimpleNamespace(
                generation=self.generation,
                bean=f"# Bean\n代 {self.generation}",
                self_model="",
                long_term_memory="",
            )

    storage: dict[str, dict[str, Any]] = {}
    history: list[dict[str, Any]] = []
    registry = ToolRegistry()
    registry.register(EchoTool(), always_on=True)
    memory = GenerationMemory()

    async def load_history(
        session_key: str,
        limit: int | None,
    ) -> list[dict[str, Any]]:
        return deepcopy(history)

    async def load_reference(session_key: str):
        value = storage.get(session_key)
        return deepcopy(value) if value is not None else None

    async def save_reference(session_key: str, value: dict[str, Any]):
        storage[session_key] = deepcopy(value)
        return value

    first_provider = CapturingProvider("回答1")
    first_pipeline = Pipeline(
        first_provider,
        registry,
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace=str(tmp_path),
        memory=memory,
        history_loader=load_history,
        reference_context_loader=load_reference,
        reference_context_writer=save_reference,
    )
    await first_pipeline.process(
        InboundMessage("web", "u", "reference-generation", "第一问"),
        turn_id="reference-generation-1",
    )
    _advance_history(history, first_provider.messages[0], "回答1")

    memory.generation = 1
    second_provider = CapturingProvider("回答2")
    second_pipeline = Pipeline(
        second_provider,
        registry,
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace=str(tmp_path),
        memory=memory,
        history_loader=load_history,
        reference_context_loader=load_reference,
        reference_context_writer=save_reference,
    )
    await second_pipeline.process(
        InboundMessage("web", "u", "reference-generation", "第二问"),
        turn_id="reference-generation-2",
    )
    history[:] = [
        *second_provider.messages[0][1:],
        {"role": "assistant", "content": "回答2"},
    ]

    third_provider = CapturingProvider("回答3")
    third_pipeline = Pipeline(
        third_provider,
        registry,
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace=str(tmp_path),
        memory=memory,
        history_loader=load_history,
        reference_context_loader=load_reference,
        reference_context_writer=save_reference,
    )
    await third_pipeline.process(
        InboundMessage("web", "u", "reference-generation", "第三问"),
        turn_id="reference-generation-3",
    )

    assert len(_frames(second_provider.messages[0])) == 2
    assert len(_frames(third_provider.messages[0])) == 2


@pytest.mark.asyncio
async def test_reference_context_recovers_through_real_session_lifecycle(
    tmp_path: Path,
) -> None:
    registry = ToolRegistry()
    registry.register(EchoTool(), always_on=True)
    first_sessions = SessionManager(tmp_path)
    first_provider = CapturingProvider("回答1")
    first_pipeline = Pipeline(
        first_provider,
        registry,
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace=str(tmp_path),
        memory=Memory(),
        history_loader=first_sessions.load_history,
        surface_loader=first_sessions.load_surface,
        surface_appender=first_sessions.append_surface,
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
    try:
        await first_bus.publish_inbound(
            InboundMessage("web", "u", "reference-real", "第一问")
        )
        await first_loop.run_once()
    finally:
        await first_sessions.close()

    second_sessions = SessionManager(tmp_path)
    second_provider = CapturingProvider("回答2")
    second_pipeline = Pipeline(
        second_provider,
        registry,
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace=str(tmp_path),
        memory=Memory(),
        history_loader=second_sessions.load_history,
        surface_loader=second_sessions.load_surface,
        surface_appender=second_sessions.append_surface,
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
    try:
        await second_bus.publish_inbound(
            InboundMessage("web", "u", "reference-real", "第二问")
        )
        await second_loop.run_once()

        assert len(_frames(second_provider.messages[0])) == 1
        assert (
            second_sessions.store.get_reference_context("web:reference-real")
            is not None
        )
    finally:
        await second_sessions.close()
