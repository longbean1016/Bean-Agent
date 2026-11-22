"""Context Snapshot 与 Context Delta 的 Pipeline 行为测试。"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from agent.event_bus import EventBus
from agent.message_bus import InboundMessage
from agent.pipeline import Pipeline
from agent.prompt_assembler import MessageEnvelopeBuilder, PromptAssembler
from agent.prompt_block import SectionCache, SystemPromptBuilder, default_prompt_blocks
from agent.provider import LLMResponse, ToolCall
from tools.base import Tool
from tools.registry import ToolRegistry
from tools.shell import ShellTool
from tools.tool_search import ToolSearchTool


class Memory:
    def __init__(self, retrieved: str) -> None:
        self.retrieved = retrieved

    async def retrieve_for_turn(self, message):
        return self.retrieved

    def read_self(self) -> str:
        return ""

    def get_memory_context(self) -> str:
        return ""

    def read_checkpoint_summary(self, session_key: str) -> str:
        return ""


class EchoTool(Tool):
    name = "echo"
    description = "回显文本"
    parameters = {"type": "object", "properties": {}}

    async def execute(self, **kwargs):
        return "echo"


class SecondTool(Tool):
    name = "second"
    description = "第二个工具"
    parameters = {"type": "object", "properties": {}}

    async def execute(self, **kwargs):
        return "second"


class HiddenTool(Tool):
    name = "mcp_demo__lookup"
    description = "查询演示记录"
    parameters = {"type": "object", "properties": {}}

    async def execute(self, **kwargs):
        return "record"


class CapturingProvider:
    def __init__(self, responses: list[LLMResponse] | None = None) -> None:
        self.messages: list[list[dict[str, Any]]] = []
        self._responses = list(responses or [])

    async def chat(self, messages, tools=None, **kwargs):
        self.messages.append(deepcopy(messages))
        if self._responses:
            return self._responses.pop(0)
        return LLMResponse(f"回答{len(self.messages)}")


def _pipeline(
    provider: CapturingProvider,
    registry: ToolRegistry,
    tmp_path: Path,
    *,
    memory: Memory | None = None,
    history: list[dict[str, Any]] | None = None,
    shell_environment_loader=None,
) -> Pipeline:
    persisted = history if history is not None else []

    async def load_history(
        session_key: str,
        limit: int | None,
    ) -> list[dict[str, Any]]:
        return deepcopy(persisted)

    return Pipeline(
        provider,
        registry,
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace=str(tmp_path),
        memory=memory,
        history_loader=load_history,
        shell_environment_loader=shell_environment_loader,
    )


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


@pytest.mark.asyncio
async def test_snapshot_is_not_repeated_when_dynamic_sections_do_not_change(
    tmp_path: Path,
) -> None:
    registry = ToolRegistry()
    registry.register(EchoTool(), always_on=True)
    memory = Memory("稳定检索记忆")
    history: list[dict[str, Any]] = []
    provider = CapturingProvider()
    pipeline = _pipeline(
        provider,
        registry,
        tmp_path,
        memory=memory,
        history=history,
    )

    await pipeline.process(
        InboundMessage("web", "u", "snapshot-static", "第一问"),
        turn_id="snapshot-static-1",
    )
    history.extend([
        *provider.messages[0][1:],
        {"role": "assistant", "content": "回答1"},
    ])
    await pipeline.process(
        InboundMessage("web", "u", "snapshot-static", "第二问"),
        turn_id="snapshot-static-2",
    )

    first_frames = _frames(provider.messages[0])
    second_frames = _frames(provider.messages[1])
    assert len(first_frames) == 1
    assert len(second_frames) == 1
    assert "## active_tools" in first_frames[0]
    assert "## retrieved_memory" in first_frames[0]
    assert provider.messages[1][:len(provider.messages[0])] == provider.messages[0]


@pytest.mark.asyncio
async def test_unchanged_sections_are_omitted_from_context_delta(
    tmp_path: Path,
) -> None:
    registry = ToolRegistry()
    registry.register(EchoTool(), always_on=True)
    memory = Memory("第一份记忆")
    history: list[dict[str, Any]] = []
    provider = CapturingProvider()
    pipeline = _pipeline(
        provider,
        registry,
        tmp_path,
        memory=memory,
        history=history,
    )

    await pipeline.process(
        InboundMessage("web", "u", "snapshot-change", "第一问"),
        turn_id="snapshot-change-1",
    )
    history.extend([
        *provider.messages[0][1:],
        {"role": "assistant", "content": "回答1"},
    ])
    memory.retrieved = "第二份记忆"
    await pipeline.process(
        InboundMessage("web", "u", "snapshot-change", "第二问"),
        turn_id="snapshot-change-2",
    )

    first_request = provider.messages[0]
    second_request = provider.messages[1]
    second_frames = _frames(second_request)
    assert len(second_frames) == 2
    assert second_request[:len(first_request)] == first_request
    delta = second_frames[1]
    assert "## retrieved_memory" in delta
    assert "第二份记忆" in delta
    assert "第一份记忆" not in delta
    assert "## active_tools" not in delta
    assert second_request[-2]["role"] == "user"
    assert second_request[-1]["role"] == "user"


@pytest.mark.asyncio
async def test_multiple_section_changes_follow_fixed_order(
    tmp_path: Path,
) -> None:
    registry = ToolRegistry()
    registry.register(EchoTool(), always_on=True)
    registry.register(SecondTool(), always_on=True)
    memory = Memory("旧记忆")
    history: list[dict[str, Any]] = []
    provider = CapturingProvider()
    pipeline = _pipeline(
        provider,
        registry,
        tmp_path,
        memory=memory,
        history=history,
    )

    await pipeline.process(
        InboundMessage(
            "web",
            "u",
            "snapshot-order",
            "第一问",
            metadata={"allowed_tools": ["echo"]},
        ),
        turn_id="snapshot-order-1",
    )
    history.extend([
        *provider.messages[0][1:],
        {"role": "assistant", "content": "回答1"},
    ])
    memory.retrieved = "新记忆"
    await pipeline.process(
        InboundMessage(
            "web",
            "u",
            "snapshot-order",
            "第二问",
            metadata={"allowed_tools": ["echo", "second"]},
        ),
        turn_id="snapshot-order-2",
    )

    delta = _frames(provider.messages[1])[-1]
    assert delta.index("## active_tools") < delta.index("## retrieved_memory")
    assert "second" in delta
    assert "新记忆" in delta


@pytest.mark.asyncio
async def test_removed_dynamic_section_is_emitted_as_explicit_delta(
    tmp_path: Path,
) -> None:
    registry = ToolRegistry()
    registry.register(EchoTool(), always_on=True)
    history: list[dict[str, Any]] = []
    provider = CapturingProvider()
    pipeline = _pipeline(
        provider,
        registry,
        tmp_path,
        history=history,
    )

    await pipeline.process(
        InboundMessage(
            "web",
            "u",
            "snapshot-remove",
            "第一问",
            metadata={"allowed_tools": ["echo"]},
        ),
        turn_id="snapshot-remove-1",
    )
    history.extend([
        *provider.messages[0][1:],
        {"role": "assistant", "content": "回答1"},
    ])
    await pipeline.process(
        InboundMessage(
            "web",
            "u",
            "snapshot-remove",
            "第二问",
            metadata={"allowed_tools": []},
        ),
        turn_id="snapshot-remove-2",
    )

    delta = _frames(provider.messages[1])[-1]
    assert "## active_tools" in delta
    assert "[本节已移除]" in delta


@pytest.mark.asyncio
async def test_tool_search_delta_is_appended_without_rewriting_base_prefix(
    tmp_path: Path,
) -> None:
    registry = ToolRegistry()
    registry.register(ToolSearchTool(registry), always_on=True)
    registry.register(HiddenTool(), always_on=False)
    provider = CapturingProvider([
        LLMResponse(
            None,
            [ToolCall(
                "search",
                "tool_search",
                {"query": "select:mcp_demo__lookup"},
            )],
        ),
        LLMResponse("完成"),
    ])
    pipeline = _pipeline(provider, registry, tmp_path)

    await pipeline.process(
        InboundMessage("web", "u", "snapshot-react", "查询演示"),
        turn_id="snapshot-react-1",
    )

    first_request, second_request = provider.messages
    assert second_request[:len(first_request)] == first_request
    frames = _frames(second_request)
    assert len(frames) == 2
    assert "mcp_demo__lookup" not in frames[0].split("## active_tools", 1)[1].split(
        "## deferred_tools_hint",
        1,
    )[0]
    assert "mcp_demo__lookup" in frames[1]
    assert "## active_tools" in frames[1]
    assert "## deferred_tools_hint" in frames[1]
    assert second_request[-2]["role"] == "tool"
    assert second_request[-1]["role"] == "user"


@pytest.mark.asyncio
async def test_environment_change_is_dynamic_delta_not_system_rewrite(
    tmp_path: Path,
) -> None:
    environments = iter(("Shell-A", "Shell-B"))

    async def load_environment(session_key: str) -> str:
        return next(environments)

    registry = ToolRegistry()
    registry.register(ShellTool(working_dir=tmp_path), always_on=True)
    history: list[dict[str, Any]] = []
    provider = CapturingProvider()
    pipeline = _pipeline(
        provider,
        registry,
        tmp_path,
        history=history,
        shell_environment_loader=load_environment,
    )

    await pipeline.process(
        InboundMessage("web", "u", "snapshot-env", "第一问"),
        turn_id="snapshot-env-1",
    )
    history.extend([
        *provider.messages[0][1:],
        {"role": "assistant", "content": "回答1"},
    ])
    await pipeline.process(
        InboundMessage("web", "u", "snapshot-env", "第二问"),
        turn_id="snapshot-env-2",
    )

    first_request = provider.messages[0]
    second_request = provider.messages[1]
    assert first_request[0]["content"] == second_request[0]["content"]
    assert "Shell-A" not in str(first_request[0]["content"])
    assert "Shell-A" in _frames(first_request)[0]
    delta = _frames(second_request)[-1]
    assert "Shell-B" in delta
    assert "Shell-A" not in delta
