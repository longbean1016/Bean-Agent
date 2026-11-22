"""Pipeline 的记忆检索、ReAct 工具续轮和事件测试。"""

from __future__ import annotations

import asyncio
import json
import logging
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from agent.attachment_content import build_current_user_content
from agent.event_bus import (
    ContextCompactionCompleted,
    ContextCompactionFailed,
    ContextCompactionStarted,
    ContextUsageUpdated,
    EventBus,
    StreamDeltaReady,
    TurnPresentationUpdated,
    ToolCallCompleted,
    ToolCallStarted,
)
from agent.message_bus import InboundMessage
from agent.pipeline import Pipeline
from agent.prompt_cache_log import PromptCacheLogWriter
from agent.prompt_assembler import MessageEnvelopeBuilder, PromptAssembler
from agent.prompt_block import SectionCache, SystemPromptBuilder, default_prompt_blocks
from agent.provider import ContextLengthError, LLMResponse, ToolCall
from agent.provider_cache import ProviderCachePolicy
from agent.skills import SkillsLoader
from agent.tool_schema_plan import ToolSchemaMode, ToolSchemaPolicy
from session.manager import SessionManager
from tools.base import Tool, ToolResult
from tools.registry import ToolRegistry
from tools.tool_dispatch import ToolDispatchTool
from tools.tool_search import ToolSearchTool


class EchoTool(Tool):
    name = "echo"
    description = "回显文本"
    parameters = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}
    async def execute(self, text: str, **kwargs): return f"echo:{text}:{kwargs['session_key']}"


class BlockingEchoTool(Tool):
    name = "blocking_echo"
    description = "blocking echo"
    parameters = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}

    def __init__(self) -> None:
        self.release = asyncio.Event()

    async def execute(self, text: str, **kwargs):
        await self.release.wait()
        return f"blocked:{text}:{kwargs['session_key']}"


class BlockingProvider:
    def __init__(self) -> None:
        self.calls = 0

    async def chat(self, messages, tools=None, **kwargs):
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(None, [ToolCall("call-1", "blocking_echo", {"text": "hi"})])
        return LLMResponse("done")


class Provider:
    def __init__(self) -> None:
        self.calls = 0
        self.messages = []

    async def chat(self, messages, tools=None, on_content_delta=None, **kwargs):
        self.calls += 1
        self.messages.append(list(messages))
        if self.calls == 1:
            return LLMResponse(
                None,
                [ToolCall("call-1", "echo", {"text": "hi"})],
                thinking="工具前思考",
                provider_fields={"reasoning_content": "工具前思考"},
            )
        if on_content_delta:
            await on_content_delta({"content_delta": "完成"})
        return LLMResponse("完成", thinking="推理")


class Memory:
    async def retrieve_for_turn(self, message): return "用户偏好简洁"
    def read_self(self): return ""
    def get_memory_context(self): return ""
    def read_recent_context(self): return ""


class _StaticProviderManager:
    def __init__(self, provider, policy) -> None:
        self.provider = provider
        self.policy = policy

    async def acquire(self, metadata):
        return SimpleNamespace(
            provider=self.provider,
            route=SimpleNamespace(tool_schema_policy=self.policy),
        )

    async def release(self, lease):
        return None


def _generic_pipeline(
    provider,
    registry: ToolRegistry,
    tmp_path: Path,
    *,
    sandbox_guard=None,
    mcp_tool_names_loader=None,
) -> Pipeline:
    return Pipeline(
        provider,
        registry,
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace=str(tmp_path),
        sandbox_guard=sandbox_guard,
        mcp_tool_names_loader=mcp_tool_names_loader,
        provider_manager=_StaticProviderManager(
            provider,
            ToolSchemaPolicy(mode=ToolSchemaMode.GENERIC_DISPATCHER),
        ),
    )


@pytest.mark.asyncio
async def test_empty_answer_retry_does_not_replace_initial_thinking_projection(tmp_path: Path) -> None:
    class RetryProvider:
        calls = 0

        async def chat(self, messages, tools=None, on_content_delta=None, **kwargs):
            self.calls += 1
            if self.calls == 1:
                if on_content_delta:
                    await on_content_delta({"thinking_delta": "第一段真实思考"})
                return LLMResponse("", thinking="第一段真实思考")
            return LLMResponse("补充回答", thinking="补答思考")

    pipeline = Pipeline(RetryProvider(), ToolRegistry(), EventBus(), _assembler(tmp_path), workspace=str(tmp_path))
    result = await pipeline.process(InboundMessage("web", "u", "retry-ui", "你好"), turn_id="retry-ui")
    assert [p["text"] for p in result.presentation["parts"] if p["kind"] == "thinking"] == ["第一段真实思考", "补答思考"]
    assert result.presentation["parts"][-1]["text"] == "补充回答"


@pytest.mark.asyncio
@pytest.mark.parametrize("hit", [True, False])
async def test_turn_presentation_uses_single_real_retrieval_and_keeps_tool_storage(tmp_path: Path, hit: bool) -> None:
    class DetailedMemory(Memory):
        calls = 0

        async def retrieve_for_turn_with_details(self, message):
            self.calls += 1
            return "真实召回内容", {"query": message.content, "items": [{"id": "m1", "summary": "喜欢夜跑"}] if hit else []}

    registry = ToolRegistry()
    registry.register(EchoTool())
    events = EventBus()
    seen = []
    events.on(TurnPresentationUpdated, seen.append)
    memory = DetailedMemory()
    pipeline = Pipeline(Provider(), registry, events, _assembler(tmp_path), workspace=str(tmp_path), memory=memory)
    result = await pipeline.process(InboundMessage("web", "u", "test", "查天气"), turn_id="turn-ui")
    assert memory.calls == 1
    assert seen[0].presentation["parts"] == []
    assert result.presentation["final"] is True
    parts = result.presentation["parts"]
    assert sum(part["kind"] == "memory" for part in parts) == int(hit)
    assert next(part for part in parts if part["kind"] == "tool")["call_id"] == "call-1"
    assert next(part for part in parts if part["kind"] == "answer")["text"] == "完成"
    assert result.tool_chain[0]["calls"][0]["name"] == "echo"
    assert result.final_reasoning == "推理"
    assert result.duration_ms is not None
    assert seen[-1].presentation == result.presentation


@pytest.mark.asyncio
async def test_restricted_session_does_not_execute_mcp_tool(tmp_path: Path) -> None:
    class McpTool(Tool):
        name = "mcp_demo__write"
        description = "外部扩展写入"
        parameters = {"type": "object", "properties": {}}

        def __init__(self) -> None:
            self.calls = 0

        async def execute(self, **kwargs):
            self.calls += 1
            return "should-not-run"

    class McpProvider:
        def __init__(self) -> None:
            self.calls = 0
            self.messages: list[list[dict[str, object]]] = []

        async def chat(self, messages, tools=None, **kwargs):
            self.calls += 1
            self.messages.append([dict(item) for item in messages])
            if self.calls == 1:
                return LLMResponse(
                    None,
                    [ToolCall("mcp-call", "mcp_demo__write", {})],
                )
            return LLMResponse("完成")

    tool = McpTool()
    registry = ToolRegistry()
    registry.register(tool, source_type="mcp", source_name="demo")
    provider = McpProvider()
    events = EventBus()
    completed: list[ToolCallCompleted] = []
    events.on(ToolCallCompleted, completed.append)
    pipeline = Pipeline(
        provider,
        registry,
        events,
        _assembler(tmp_path),
        workspace=str(tmp_path),
        sandbox_guard=SimpleNamespace(
            policy=lambda _session_key: SimpleNamespace(mode="read-only")
        ),
    )

    result = await pipeline.process(
        InboundMessage("web", "u", "restricted", "调用扩展"),
        turn_id="turn-mcp",
    )

    assert tool.calls == 0
    assert "完全访问会话" in str(provider.messages[1])
    assert completed[-1].status == "error"
    assert completed[-1].error_code == "sandbox_mcp_restricted"
    assert result.tool_chain[0]["calls"][0]["status"] == "error"


@pytest.mark.asyncio
async def test_durable_surface_is_the_only_production_history_source(tmp_path: Path) -> None:
    class TwoTurnProvider:
        def __init__(self) -> None:
            self.calls = 0
            self.messages: list[list[dict[str, object]]] = []

        async def chat(self, messages, tools=None, **kwargs):
            self.calls += 1
            self.messages.append([dict(item) for item in messages])
            return LLMResponse(f"回答-{self.calls}")

    sessions = SessionManager(tmp_path)
    try:
        provider = TwoTurnProvider()
        registry = ToolRegistry()
        assembler = PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        )
        pipeline = Pipeline(
            provider,
            registry,
            EventBus(),
            assembler,
            workspace=str(tmp_path),
            surface_loader=sessions.load_surface,
            surface_appender=sessions.append_surface,
        )

        first = await pipeline.process(
            InboundMessage("web", "u", "surface-chat", "第一问"),
            turn_id="turn-1",
        )
        second = await pipeline.process(
            InboundMessage("web", "u", "surface-chat", "第二问"),
            turn_id="turn-2",
        )

        assert first.llm_surface_persisted is True
        assert second.llm_surface_persisted is True
        surface = await sessions.load_surface("web:surface-chat")
        assert [item["content"] for item in surface if item.get("role") == "assistant"] == [
            "回答-1",
            "回答-2",
        ]
        assert first.llm_surface_messages
        # Semantic persistence is owned by AgentLoop; Pipeline only writes surface.
        assert (await sessions.get_or_create("web:surface-chat")).messages == []
        assert provider.messages[1][:len(provider.messages[0])] == provider.messages[0]
    finally:
        await sessions.close()


@pytest.mark.asyncio
async def test_pipeline_persists_turn_boundaries_and_duration(tmp_path: Path) -> None:
    class DelayedProvider:
        async def chat(self, messages, tools=None, **kwargs):
            await asyncio.sleep(0.01)
            return LLMResponse("完成")

    sessions = SessionManager(tmp_path)
    try:
        pipeline = Pipeline(
            DelayedProvider(),
            ToolRegistry(),
            EventBus(),
            PromptAssembler(
                SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
                MessageEnvelopeBuilder(),
            ),
            workspace=str(tmp_path),
            event_appender=sessions.append_session_event,
        )
        result = await pipeline.process(
            InboundMessage("web", "u", "timed", "问题"),
            turn_id="turn-timed",
        )

        events = await sessions.fetch_session_events("web:timed")
        starts = [event for event in events if event["event_type"] == "turn/start"]
        ends = [event for event in events if event["event_type"] == "turn/end"]
        assert len(starts) == len(ends) == 1
        assert result.duration_ms is not None and result.duration_ms >= 0
        assert ends[0]["data"]["duration_ms"] == result.duration_ms
        assert ends[0]["data"]["started_at"] == starts[0]["data"]["started_at"]
    finally:
        await sessions.close()


@pytest.mark.asyncio
async def test_tool_search_unlocks_only_the_current_turn_schema() -> None:
    class HiddenTool(Tool):
        name = "mcp_demo__lookup"
        description = "查询演示记录"
        parameters = {"type": "object", "properties": {}}

        async def execute(self, **kwargs):
            return "record"

    class SearchProvider:
        def __init__(self) -> None:
            self.schema_names: list[list[str]] = []
            self.plans: list[object] = []
            self.calls = 0

        async def chat(self, messages, tools=None, **kwargs):
            self.schema_names.append(
                [item["function"]["name"] for item in tools or []]
            )
            self.plans.append(kwargs["tool_schema_plan"])
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(
                    None,
                    [ToolCall("search", "tool_search", {"query": "演示"})],
                )
            if self.calls == 2:
                return LLMResponse(
                    None,
                    [ToolCall("lookup", "mcp_demo__lookup", {})],
                )
            return LLMResponse("完成")

    class FinalProvider:
        def __init__(self) -> None:
            self.schema_names: list[str] = []

        async def chat(self, messages, tools=None, **kwargs):
            self.schema_names = [item["function"]["name"] for item in tools or []]
            return LLMResponse("完成")

    registry = ToolRegistry()
    registry.register(ToolSearchTool(registry), always_on=True)
    registry.register(
        HiddenTool(),
        always_on=False,
        risk="external-side-effect",
        source_type="mcp",
        source_name="demo",
    )
    assembler = PromptAssembler(
        SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
        MessageEnvelopeBuilder(),
    )
    first_provider = SearchProvider()
    first = Pipeline(
        first_provider,
        registry,
        EventBus(),
        assembler,
        workspace="D:/workspace",
    )

    result = await first.process(
        InboundMessage("web", "u", "a", "查询演示记录"),
        turn_id="turn-a",
    )

    assert result.content == "完成"
    assert first_provider.schema_names == [
        ["tool_search"],
        ["tool_search", "mcp_demo__lookup"],
        ["tool_search", "mcp_demo__lookup"],
    ]
    assert [plan.schema_epoch for plan in first_provider.plans] == [0, 1, 1]

    second_provider = FinalProvider()
    second = Pipeline(
        second_provider,
        registry,
        EventBus(),
        assembler,
        workspace="D:/workspace",
    )
    await second.process(
        InboundMessage("web", "u", "b", "新会话"),
        turn_id="turn-b",
    )
    assert second_provider.schema_names == ["tool_search"]


@pytest.mark.asyncio
async def test_allowed_tools_plan_keeps_schema_stable_during_unlock(
    tmp_path: Path,
) -> None:
    class HiddenTool(Tool):
        name = "mcp_demo__lookup"
        description = "查询演示记录"
        parameters = {"type": "object", "properties": {}}

        async def execute(self, **kwargs):
            return "record"

    class Provider:
        model = "tool-model"
        provider_name = "tool-provider"
        wire_api = "chat_completions"
        context_window = 100_000
        max_tokens = 100

        def __init__(self) -> None:
            self.schema_names: list[list[str]] = []
            self.plans: list[object] = []
            self.context_frames: list[str] = []
            self.tool_payloads: list[list[dict[str, object]]] = []

        async def chat(self, messages, tools=None, **kwargs):
            self.tool_payloads.append(deepcopy(list(tools or [])))
            self.schema_names.append([
                item["function"]["name"] for item in tools or []
            ])
            self.plans.append(kwargs["tool_schema_plan"])
            self.context_frames.append(next((
                str(item.get("content") or "")
                for item in messages
                if (
                    item.get("role") == "user"
                    and str(item.get("content") or "").startswith(
                        '<system-reminder data-system-context-frame="true">'
                    )
                )
            ), ""))
            index = len(self.schema_names)
            if index == 1:
                return LLMResponse(
                    None,
                    [ToolCall("search", "tool_search", {"query": "演示"})],
                )
            if index == 2:
                return LLMResponse(
                    None,
                    [ToolCall("lookup", "mcp_demo__lookup", {})],
                )
            return LLMResponse("完成")

    registry = ToolRegistry()
    registry.register(ToolSearchTool(registry), always_on=True)
    registry.register(
        HiddenTool(),
        always_on=False,
        risk="read-only",
        source_type="mcp",
        source_name="demo",
    )
    provider = Provider()
    pipeline = Pipeline(
        provider,
        registry,
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace=str(tmp_path),
        provider_manager=_StaticProviderManager(
            provider,
            ToolSchemaPolicy(
                mode=ToolSchemaMode.ALLOWED_TOOLS,
                allowed_tools_field="allowed_tools",
            ),
        ),
    )

    result = await pipeline.process(
        InboundMessage(
            "web",
            "u",
            "allowed-plan",
            "查询演示记录",
            metadata={"model_route": {"lease_key": "tool-plan"}},
        ),
        turn_id="allowed-plan-turn",
    )

    assert result.content == "完成"
    assert provider.schema_names == [
        ["tool_search", "mcp_demo__lookup"],
        ["tool_search", "mcp_demo__lookup"],
        ["tool_search", "mcp_demo__lookup"],
    ]
    assert [plan.schema_epoch for plan in provider.plans] == [0, 0, 0]
    assert [list(plan.allowed_names) for plan in provider.plans] == [
        ["tool_search"],
        ["tool_search", "mcp_demo__lookup"],
        ["tool_search", "mcp_demo__lookup"],
    ]
    assert "mcp_demo__lookup" in provider.context_frames[1]
    assert "未加载工具目录" not in provider.context_frames[1].split(
        "mcp_demo__lookup",
        1,
    )[1]
    assert provider.tool_payloads[1][1]["function"]["name"] == "mcp_demo__lookup"
    assert provider.tool_payloads[1][1]["function"]["description"] == "查询演示记录"


@pytest.mark.asyncio
async def test_generic_dispatcher_keeps_tool_schema_stable_during_unlock(
    tmp_path: Path,
) -> None:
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

    class AlwaysOnTool(Tool):
        name = "echo"
        description = "普通常驻工具"
        parameters = {"type": "object", "properties": {}}

        async def execute(self, **kwargs):
            return "echo"

    class Provider:
        def __init__(self) -> None:
            self.schema_names: list[list[str]] = []
            self.plans: list[object] = []
            self.tool_payloads: list[list[dict[str, object]]] = []

        async def chat(self, messages, tools=None, **kwargs):
            self.tool_payloads.append(deepcopy(list(tools or [])))
            self.schema_names.append([
                item["function"]["name"] for item in tools or []
            ])
            self.plans.append(kwargs["tool_schema_plan"])
            if len(self.schema_names) == 1:
                return LLMResponse(
                    None,
                    [ToolCall("search", "tool_search", {"query": "演示"})],
                )
            return LLMResponse("完成")

    registry = ToolRegistry()
    registry.register(ToolSearchTool(registry), always_on=True)
    registry.register(DispatchTool(), always_on=False)
    registry.register(AlwaysOnTool(), always_on=True)
    registry.register(
        HiddenTool(),
        always_on=False,
        risk="read-only",
        source_type="mcp",
        source_name="demo",
    )
    provider = Provider()
    pipeline = _generic_pipeline(provider, registry, tmp_path)

    result = await pipeline.process(
        InboundMessage(
            "web",
            "u",
            "generic-plan",
            "查询演示记录",
            metadata={"model_route": {"lease_key": "generic-plan"}},
        ),
        turn_id="generic-plan-turn",
    )

    assert result.content == "完成"
    assert provider.schema_names == [
        ["tool_search", "tool_dispatch"],
        ["tool_search", "tool_dispatch"],
    ]
    assert [plan.schema_epoch for plan in provider.plans] == [0, 0]
    assert len({plan.cache_epoch for plan in provider.plans}) == 1
    assert provider.tool_payloads[0] == provider.tool_payloads[1]
    assert [
        item["function"]["parameters"]
        for item in provider.tool_payloads[0]
    ] == [
        ToolSearchTool(registry).parameters,
        DispatchTool().parameters,
    ]


@pytest.mark.asyncio
async def test_generic_dispatcher_executes_unlocked_tool_once(
    tmp_path: Path,
) -> None:
    class HiddenTool(Tool):
        name = "mcp_demo__lookup"
        description = "查询演示记录"
        parameters = {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        }

        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        async def execute(self, **kwargs):
            self.calls.append(dict(kwargs))
            return "目标结果"

    class Provider:
        def __init__(self) -> None:
            self.calls = 0
            self.messages: list[list[dict[str, object]]] = []
            self.schema_names: list[list[str]] = []
            self.tool_payloads: list[list[dict[str, object]]] = []

        async def chat(self, messages, tools=None, **kwargs):
            self.calls += 1
            self.messages.append([dict(item) for item in messages])
            self.tool_payloads.append(deepcopy(list(tools or [])))
            self.schema_names.append([
                item["function"]["name"] for item in tools or []
            ])
            if self.calls == 1:
                return LLMResponse(
                    None,
                    [ToolCall("search", "tool_search", {"query": "演示"})],
                )
            if self.calls == 2:
                return LLMResponse(
                    None,
                    [ToolCall(
                        "dispatch",
                        "tool_dispatch",
                        {
                            "name": "mcp_demo__lookup",
                            "arguments": {"query": "Bean"},
                        },
                    )],
                )
            return LLMResponse("完成")

    target = HiddenTool()
    registry = ToolRegistry()
    registry.register(ToolSearchTool(registry), always_on=True)
    registry.register(ToolDispatchTool(registry), always_on=False)
    registry.register(target, always_on=False)
    provider = Provider()
    pipeline = _generic_pipeline(provider, registry, tmp_path)

    result = await pipeline.process(
        InboundMessage(
            "web",
            "u",
            "generic-dispatch",
            "查询演示记录",
            metadata={"model_route": {"lease_key": "generic-dispatch"}},
        ),
        turn_id="generic-dispatch-turn",
    )

    assert result.content == "完成"
    assert provider.schema_names == [
        ["tool_search", "tool_dispatch"],
        ["tool_search", "tool_dispatch"],
        ["tool_search", "tool_dispatch"],
    ]
    assert target.calls[0]["query"] == "Bean"
    assert target.calls[0]["session_key"] == "web:generic-dispatch"
    assert len(target.calls) == 1
    assert result.tools_used == ["tool_search", "mcp_demo__lookup"]
    tool_results = {
        item["tool_call_id"]: item
        for item in provider.messages[-1]
        if item.get("role") == "tool"
    }
    assert tool_results["dispatch"] == {
        "role": "tool",
        "tool_call_id": "dispatch",
        "content": "目标结果",
    }


@pytest.mark.asyncio
async def test_generic_dispatcher_preserves_multimodal_and_runtime_errors(
    tmp_path: Path,
) -> None:
    image_block = {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,AAAA"},
    }

    class MultimodalTool(Tool):
        name = "mcp_demo__image"
        description = "返回图片"
        parameters = {"type": "object", "properties": {}}

        async def execute(self, **kwargs):
            return ToolResult(text="图片结果", content_blocks=[image_block])

    class FailingTool(Tool):
        name = "mcp_demo__fail"
        description = "执行失败"
        parameters = {"type": "object", "properties": {}}

        async def execute(self, **kwargs):
            raise RuntimeError("boom")

    class Provider:
        def __init__(self) -> None:
            self.calls = 0
            self.messages: list[list[dict[str, object]]] = []

        async def chat(self, messages, tools=None, **kwargs):
            self.calls += 1
            self.messages.append([dict(item) for item in messages])
            if self.calls == 1:
                return LLMResponse(
                    None,
                    [ToolCall(
                        "search",
                        "tool_search",
                        {"query": "select:mcp_demo__image,mcp_demo__fail"},
                    )],
                )
            if self.calls == 2:
                return LLMResponse(
                    None,
                    [
                        ToolCall(
                            "dispatch-image",
                            "tool_dispatch",
                            {"name": "mcp_demo__image", "arguments": {}},
                        ),
                        ToolCall(
                            "dispatch-fail",
                            "tool_dispatch",
                            {"name": "mcp_demo__fail", "arguments": {}},
                        ),
                    ],
                )
            return LLMResponse("完成")

    registry = ToolRegistry()
    registry.register(ToolSearchTool(registry), always_on=True)
    registry.register(ToolDispatchTool(registry), always_on=False)
    registry.register(MultimodalTool(), always_on=False)
    registry.register(FailingTool(), always_on=False)
    provider = Provider()
    pipeline = _generic_pipeline(provider, registry, tmp_path)

    result = await pipeline.process(
        InboundMessage(
            "web",
            "u",
            "generic-multimodal",
            "读取图片",
            metadata={"model_route": {"lease_key": "generic-multimodal"}},
        ),
        turn_id="generic-multimodal-turn",
    )

    assert result.content == "完成"
    tool_messages = {
        item["tool_call_id"]: item
        for item in provider.messages[-1]
        if item.get("role") == "tool"
    }
    assert tool_messages["dispatch-image"]["content"] == "图片结果"
    assert tool_messages["dispatch-fail"]["content"] == "工具执行出错: boom"
    image_message = next(
        item
        for item in provider.messages[-1]
        if item.get("role") == "user"
        and isinstance(item.get("content"), list)
        and any(
            block.get("type") == "image_url"
            for block in item["content"]
            if isinstance(block, dict)
        )
    )
    assert image_block in image_message["content"]
    failing_call = next(
        call
        for group in result.tool_chain
        for call in group["calls"]
        if call["call_id"] == "dispatch-fail"
    )
    assert failing_call["status"] == "error"
    assert failing_call["error_code"] == "tool_error"


@pytest.mark.asyncio
async def test_generic_dispatcher_rejects_direct_target_call_after_unlock(
    tmp_path: Path,
) -> None:
    class HiddenTool(Tool):
        name = "mcp_demo__lookup"
        description = "查询演示记录"
        parameters = {"type": "object", "properties": {}}

        def __init__(self) -> None:
            self.calls = 0

        async def execute(self, **kwargs):
            self.calls += 1
            return "不应直接执行"

    class Provider:
        def __init__(self) -> None:
            self.calls = 0
            self.messages: list[list[dict[str, object]]] = []

        async def chat(self, messages, tools=None, **kwargs):
            self.calls += 1
            self.messages.append([dict(item) for item in messages])
            if self.calls == 1:
                return LLMResponse(
                    None,
                    [ToolCall(
                        "search",
                        "tool_search",
                        {"query": "select:mcp_demo__lookup"},
                    )],
                )
            if self.calls == 2:
                return LLMResponse(
                    None,
                    [ToolCall("direct", "mcp_demo__lookup", {})],
                )
            return LLMResponse("已处理")

    target = HiddenTool()
    registry = ToolRegistry()
    registry.register(ToolSearchTool(registry), always_on=True)
    registry.register(ToolDispatchTool(registry), always_on=False)
    registry.register(target, always_on=False)
    provider = Provider()
    pipeline = _generic_pipeline(provider, registry, tmp_path)

    result = await pipeline.process(
        InboundMessage(
            "web",
            "u",
            "generic-direct",
            "查询演示记录",
            metadata={"model_route": {"lease_key": "generic-direct"}},
        ),
        turn_id="generic-direct-turn",
    )

    assert result.content == "已处理"
    assert target.calls == 0
    direct_result = next(
        item
        for item in provider.messages[-1]
        if item.get("tool_call_id") == "direct"
    )
    assert direct_result["content"] == (
        "错误：generic_dispatcher 模式必须通过 tool_dispatch 调用工具 "
        "'mcp_demo__lookup'"
    )


@pytest.mark.asyncio
async def test_generic_dispatcher_applies_tool_search_unlock_side_effects(
    tmp_path: Path,
) -> None:
    class HiddenTool(Tool):
        name = "mcp_demo__lookup"
        description = "查询演示记录"
        parameters = {"type": "object", "properties": {}}

        def __init__(self) -> None:
            self.calls = 0

        async def execute(self, **kwargs):
            self.calls += 1
            return "目标结果"

    class Provider:
        def __init__(self) -> None:
            self.calls = 0
            self.messages: list[list[dict[str, object]]] = []

        async def chat(self, messages, tools=None, **kwargs):
            self.calls += 1
            self.messages.append([dict(item) for item in messages])
            if self.calls == 1:
                return LLMResponse(
                    None,
                    [ToolCall(
                        "dispatch-search",
                        "tool_dispatch",
                        {
                            "name": "tool_search",
                            "arguments": {
                                "query": "select:mcp_demo__lookup",
                            },
                        },
                    )],
                )
            if self.calls == 2:
                return LLMResponse(
                    None,
                    [ToolCall(
                        "dispatch-target",
                        "tool_dispatch",
                        {
                            "name": "mcp_demo__lookup",
                            "arguments": {},
                        },
                    )],
                )
            return LLMResponse("完成")

    target = HiddenTool()
    registry = ToolRegistry()
    registry.register(ToolSearchTool(registry), always_on=True)
    registry.register(ToolDispatchTool(registry), always_on=False)
    registry.register(target, always_on=False)
    provider = Provider()
    pipeline = _generic_pipeline(provider, registry, tmp_path)

    result = await pipeline.process(
        InboundMessage(
            "web",
            "u",
            "generic-dispatch-search",
            "查询演示记录",
            metadata={"model_route": {"lease_key": "generic-dispatch-search"}},
        ),
        turn_id="generic-dispatch-search-turn",
    )

    assert result.content == "完成"
    assert target.calls == 1
    search_result = next(
        item
        for item in provider.messages[-1]
        if item.get("tool_call_id") == "dispatch-search"
    )
    assert "下一步通过 tool_dispatch 调用所需工具" in search_result["content"]


@pytest.mark.asyncio
async def test_dispatcher_is_unavailable_outside_generic_mode(
    tmp_path: Path,
) -> None:
    class EchoTool(Tool):
        name = "echo"
        description = "普通工具"
        parameters = {"type": "object", "properties": {}}

        def __init__(self) -> None:
            self.calls = 0

        async def execute(self, **kwargs):
            self.calls += 1
            return "不应执行"

    class Provider:
        def __init__(self) -> None:
            self.calls = 0
            self.messages: list[list[dict[str, object]]] = []

        async def chat(self, messages, tools=None, **kwargs):
            self.calls += 1
            self.messages.append([dict(item) for item in messages])
            if self.calls == 1:
                return LLMResponse(
                    None,
                    [ToolCall(
                        "search",
                        "tool_search",
                        {"query": "select:tool_dispatch,echo"},
                    )],
                )
            if self.calls == 2:
                return LLMResponse(
                    None,
                    [ToolCall(
                        "dispatch-default",
                        "tool_dispatch",
                        {"name": "echo", "arguments": {}},
                    )],
                )
            return LLMResponse("已处理")

    target = EchoTool()
    registry = ToolRegistry()
    registry.register(ToolSearchTool(registry), always_on=True)
    registry.register(ToolDispatchTool(registry), always_on=False)
    registry.register(target, always_on=True)
    provider = Provider()
    pipeline = Pipeline(
        provider,
        registry,
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace=str(tmp_path),
    )

    result = await pipeline.process(
        InboundMessage("web", "u", "default-dispatch", "调用工具"),
        turn_id="default-dispatch-turn",
    )

    assert result.content == "已处理"
    assert target.calls == 0
    dispatch_result = next(
        item
        for item in provider.messages[-1]
        if item.get("tool_call_id") == "dispatch-default"
    )
    assert dispatch_result["content"] == (
        "错误：通用调度工具未在当前 Provider 模式启用"
    )
    call = next(
        call
        for group in result.tool_chain
        for call in group["calls"]
        if call["call_id"] == "dispatch-default"
    )
    assert call["error_code"] == "tool_dispatch_unavailable"


@pytest.mark.asyncio
async def test_generic_dispatcher_rejects_invalid_arguments_before_execution(
    tmp_path: Path,
) -> None:
    class HiddenTool(Tool):
        name = "mcp_demo__lookup"
        description = "查询演示记录"
        parameters = {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        }

        def __init__(self) -> None:
            self.calls = 0

        async def execute(self, **kwargs):
            self.calls += 1
            return "不应执行"

    class Provider:
        def __init__(self) -> None:
            self.calls = 0
            self.messages: list[list[dict[str, object]]] = []

        async def chat(self, messages, tools=None, **kwargs):
            self.calls += 1
            self.messages.append([dict(item) for item in messages])
            if self.calls == 1:
                return LLMResponse(
                    None,
                    [ToolCall("search", "tool_search", {"query": "演示"})],
                )
            if self.calls == 2:
                return LLMResponse(
                    None,
                    [ToolCall(
                        "dispatch-invalid",
                        "tool_dispatch",
                        {
                            "name": "mcp_demo__lookup",
                            "arguments": {},
                        },
                    )],
                )
            return LLMResponse("已处理错误")

    target = HiddenTool()
    registry = ToolRegistry()
    registry.register(ToolSearchTool(registry), always_on=True)
    registry.register(ToolDispatchTool(registry), always_on=False)
    registry.register(target, always_on=False)
    provider = Provider()
    pipeline = _generic_pipeline(provider, registry, tmp_path)

    result = await pipeline.process(
        InboundMessage(
            "web",
            "u",
            "generic-invalid",
            "查询演示记录",
            metadata={"model_route": {"lease_key": "generic-invalid"}},
        ),
        turn_id="generic-invalid-turn",
    )

    assert result.content == "已处理错误"
    assert target.calls == 0
    dispatch_result = next(
        item
        for item in provider.messages[-1]
        if item.get("tool_call_id") == "dispatch-invalid"
    )
    assert dispatch_result["content"] == (
        "错误：工具 'mcp_demo__lookup' 参数无效：缺少必填字段：query"
    )
    call = next(
        call
        for group in result.tool_chain
        for call in group["calls"]
        if call["call_id"] == "dispatch-invalid"
    )
    assert call["status"] == "error"
    assert call["error_code"] == "tool_error"


@pytest.mark.asyncio
async def test_generic_dispatcher_rejects_unknown_unloaded_and_external_tools(
    tmp_path: Path,
) -> None:
    class RecordingTool(Tool):
        name = "recording"
        description = "记录工具"
        parameters = {"type": "object", "properties": {}}

        def __init__(self, name: str) -> None:
            self.name = name
            self.calls = 0

        async def execute(self, **kwargs):
            self.calls += 1
            return "不应执行"

    class Provider:
        def __init__(self) -> None:
            self.calls = 0
            self.messages: list[list[dict[str, object]]] = []

        async def chat(self, messages, tools=None, **kwargs):
            self.calls += 1
            self.messages.append([dict(item) for item in messages])
            if self.calls == 1:
                return LLMResponse(
                    None,
                    [ToolCall(
                        "search",
                        "tool_search",
                        {"query": "select:mcp_demo__write"},
                    )],
                )
            if self.calls == 2:
                return LLMResponse(
                    None,
                    [
                        ToolCall(
                            "dispatch-risk",
                            "tool_dispatch",
                            {"name": "mcp_demo__write", "arguments": {}},
                        ),
                        ToolCall(
                            "dispatch-unloaded",
                            "tool_dispatch",
                            {"name": "unloaded_read", "arguments": {}},
                        ),
                        ToolCall(
                            "dispatch-missing",
                            "tool_dispatch",
                            {"name": "missing", "arguments": {}},
                        ),
                    ],
                )
            return LLMResponse("已处理")

    external = RecordingTool("mcp_demo__write")
    unloaded = RecordingTool("unloaded_read")
    registry = ToolRegistry()
    registry.register(ToolSearchTool(registry), always_on=True)
    registry.register(ToolDispatchTool(registry), always_on=False)
    registry.register(
        external,
        always_on=False,
        risk="external-side-effect",
        source_type="mcp",
        source_name="demo",
    )
    registry.register(unloaded, always_on=False)
    provider = Provider()
    pipeline = _generic_pipeline(
        provider,
        registry,
        tmp_path,
        sandbox_guard=SimpleNamespace(
            policy=lambda _session_key: SimpleNamespace(mode="read-only")
        ),
    )

    result = await pipeline.process(
        InboundMessage(
            "web",
            "u",
            "generic-restricted",
            "查询演示记录",
            metadata={"model_route": {"lease_key": "generic-restricted"}},
        ),
        turn_id="generic-restricted-turn",
    )

    assert result.content == "已处理"
    assert external.calls == 0
    assert unloaded.calls == 0
    tool_results = {
        item["tool_call_id"]: item["content"]
        for item in provider.messages[-1]
        if item.get("role") == "tool"
    }
    assert tool_results["dispatch-risk"] == (
        "错误：MCP 子进程属于受信任扩展，当前仅在经过风险确认的"
        "完全访问会话中可用"
    )
    assert tool_results["dispatch-unloaded"] == (
        "错误：工具 'unloaded_read' 尚未在当前 Turn 加载"
    )
    assert tool_results["dispatch-missing"] == "错误：工具 'missing' 不存在"
    risk_call = next(
        call
        for group in result.tool_chain
        for call in group["calls"]
        if call["call_id"] == "dispatch-risk"
    )
    assert risk_call["error_code"] == "sandbox_mcp_restricted"


@pytest.mark.asyncio
async def test_generic_dispatcher_rejects_tools_outside_project_catalog(
    tmp_path: Path,
) -> None:
    class ProjectTool(Tool):
        name = "mcp_project_other__write"
        description = "其他项目的写入工具"
        parameters = {"type": "object", "properties": {}}

        def __init__(self) -> None:
            self.calls = 0

        async def execute(self, **kwargs):
            self.calls += 1
            return "不应执行"

    class Provider:
        def __init__(self) -> None:
            self.calls = 0
            self.messages: list[list[dict[str, object]]] = []

        async def chat(self, messages, tools=None, **kwargs):
            self.calls += 1
            self.messages.append([dict(item) for item in messages])
            if self.calls == 1:
                return LLMResponse(
                    None,
                    [ToolCall(
                        "dispatch-scope",
                        "tool_dispatch",
                        {
                            "name": "mcp_project_other__write",
                            "arguments": {},
                        },
                    )],
                )
            return LLMResponse("已处理")

    target = ProjectTool()
    registry = ToolRegistry()
    registry.register(ToolSearchTool(registry), always_on=True)
    registry.register(ToolDispatchTool(registry), always_on=False)
    registry.register(
        target,
        always_on=False,
        risk="external-side-effect",
        source_type="mcp",
        source_name="project:other:demo",
    )
    provider = Provider()
    pipeline = _generic_pipeline(
        provider,
        registry,
        tmp_path,
        mcp_tool_names_loader=lambda _session_key: asyncio.sleep(
            0,
            result=set(),
        ),
    )

    result = await pipeline.process(
        InboundMessage(
            "web",
            "u",
            "generic-scope",
            "调用其他项目工具",
            metadata={"model_route": {"lease_key": "generic-scope"}},
        ),
        turn_id="generic-scope-turn",
    )

    assert result.content == "已处理"
    assert target.calls == 0
    dispatch_result = next(
        item
        for item in provider.messages[-1]
        if item.get("tool_call_id") == "dispatch-scope"
    )
    assert dispatch_result["content"] == "错误：当前项目不能使用此工具"
    scope_call = next(
        call
        for group in result.tool_chain
        for call in group["calls"]
        if call["call_id"] == "dispatch-scope"
    )
    assert scope_call["error_code"] == "sandbox_mcp_restricted"


@pytest.mark.asyncio
async def test_nested_tool_search_cannot_override_runtime_scope(
    tmp_path: Path,
) -> None:
    class ProjectTool(Tool):
        name = "mcp_project_other__lookup"
        description = "其他项目的工具"
        parameters = {"type": "object", "properties": {}}

        def __init__(self) -> None:
            self.calls = 0

        async def execute(self, **kwargs):
            self.calls += 1
            return "不应执行"

    class Provider:
        def __init__(self) -> None:
            self.calls = 0
            self.messages: list[list[dict[str, object]]] = []

        async def chat(self, messages, tools=None, **kwargs):
            self.calls += 1
            self.messages.append([dict(item) for item in messages])
            if self.calls == 1:
                return LLMResponse(
                    None,
                    [ToolCall(
                        "dispatch-search",
                        "tool_dispatch",
                        {
                            "name": "tool_search",
                            "arguments": {
                                "query": (
                                    "select:mcp_project_other__lookup"
                                ),
                                "allowed_tool_names": [
                                    "mcp_project_other__lookup",
                                ],
                                "excluded_names": [],
                            },
                        },
                    )],
                )
            if self.calls == 2:
                return LLMResponse(
                    None,
                    [ToolCall(
                        "dispatch-scope",
                        "tool_dispatch",
                        {
                            "name": "mcp_project_other__lookup",
                            "arguments": {},
                        },
                    )],
                )
            return LLMResponse("完成")

    target = ProjectTool()
    registry = ToolRegistry()
    registry.register(ToolSearchTool(registry), always_on=True)
    registry.register(ToolDispatchTool(registry), always_on=False)
    registry.register(
        target,
        always_on=False,
        source_type="mcp",
        source_name="project:other:demo",
    )
    provider = Provider()
    pipeline = _generic_pipeline(
        provider,
        registry,
        tmp_path,
        mcp_tool_names_loader=lambda _session_key: asyncio.sleep(
            0,
            result=set(),
        ),
    )

    result = await pipeline.process(
        InboundMessage(
            "web",
            "u",
            "generic-scope-override",
            "查询其他项目",
            metadata={
                "allowed_tools": ["tool_search", "tool_dispatch"],
                "model_route": {"lease_key": "generic-scope-override"},
            },
        ),
        turn_id="generic-scope-override-turn",
    )

    assert result.content == "完成"
    assert target.calls == 0
    search_result = next(
        item
        for item in provider.messages[1]
        if item.get("tool_call_id") == "dispatch-search"
    )
    assert json.loads(str(search_result["content"]))["unlocked"] == []


@pytest.mark.asyncio
async def test_dispatched_mcp_catalog_change_keeps_message_allowlist(
    tmp_path: Path,
) -> None:
    class NewTool(Tool):
        name = "mcp_demo__new"
        description = "新发现工具"
        parameters = {"type": "object", "properties": {}}

        def __init__(self) -> None:
            self.calls = 0

        async def execute(self, **kwargs):
            self.calls += 1
            return "不应执行"

    class AddTool(Tool):
        name = "mcp_add"
        description = "添加 MCP 工具"
        parameters = {"type": "object", "properties": {}}

        def __init__(self, registry: ToolRegistry, target: Tool) -> None:
            self._registry = registry
            self._target = target

        async def execute(self, **kwargs):
            self._registry.register(
                self._target,
                always_on=False,
                source_type="mcp",
                source_name="demo",
            )
            return "已添加"

    class Provider:
        def __init__(self) -> None:
            self.calls = 0
            self.messages: list[list[dict[str, object]]] = []

        async def chat(self, messages, tools=None, **kwargs):
            self.calls += 1
            self.messages.append([dict(item) for item in messages])
            if self.calls == 1:
                return LLMResponse(
                    None,
                    [ToolCall(
                        "dispatch-search-add",
                        "tool_dispatch",
                        {
                            "name": "tool_search",
                            "arguments": {"query": "select:mcp_add"},
                        },
                    )],
                )
            if self.calls == 2:
                return LLMResponse(
                    None,
                    [ToolCall(
                        "dispatch-add",
                        "tool_dispatch",
                        {"name": "mcp_add", "arguments": {}},
                    )],
                )
            if self.calls == 3:
                return LLMResponse(
                    None,
                    [ToolCall(
                        "dispatch-search-new",
                        "tool_dispatch",
                        {
                            "name": "tool_search",
                            "arguments": {"query": "select:mcp_demo__new"},
                        },
                    )],
                )
            if self.calls == 4:
                return LLMResponse(
                    None,
                    [ToolCall(
                        "dispatch-new",
                        "tool_dispatch",
                        {"name": "mcp_demo__new", "arguments": {}},
                    )],
                )
            return LLMResponse("完成")

    target = NewTool()
    registry = ToolRegistry()
    registry.register(ToolSearchTool(registry), always_on=True)
    registry.register(ToolDispatchTool(registry), always_on=False)
    registry.register(AddTool(registry, target), always_on=False)
    provider = Provider()
    pipeline = _generic_pipeline(
        provider,
        registry,
        tmp_path,
        mcp_tool_names_loader=lambda _session_key: asyncio.sleep(
            0,
            result=set(),
        ),
    )

    result = await pipeline.process(
        InboundMessage(
            "web",
            "u",
            "generic-catalog-change",
            "添加工具",
            metadata={
                "allowed_tools": [
                    "tool_search",
                    "tool_dispatch",
                    "mcp_add",
                ],
                "model_route": {"lease_key": "generic-catalog-change"},
            },
        ),
        turn_id="generic-catalog-change-turn",
    )

    assert result.content == "完成"
    assert target.calls == 0
    search_result = next(
        item
        for item in provider.messages[3]
        if item.get("tool_call_id") == "dispatch-search-new"
    )
    assert json.loads(str(search_result["content"]))["unlocked"] == []


@pytest.mark.asyncio
async def test_generic_dispatcher_preserves_react_results_across_turns(
    tmp_path: Path,
) -> None:
    class HiddenTool(Tool):
        name = "mcp_demo__lookup"
        description = "查询演示记录"
        parameters = {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        }

        def __init__(self) -> None:
            self.queries: list[str] = []

        async def execute(self, query: str, **kwargs):
            self.queries.append(query)
            return f"结果:{query}:" + ("x" * 10_020)

    class Provider:
        def __init__(self) -> None:
            self.calls = 0
            self.messages: list[list[dict[str, object]]] = []
            self.schema_names: list[list[str]] = []
            self.tool_payloads: list[list[dict[str, object]]] = []

        async def chat(self, messages, tools=None, **kwargs):
            self.calls += 1
            self.messages.append([dict(item) for item in messages])
            self.tool_payloads.append(deepcopy(list(tools or [])))
            self.schema_names.append([
                item["function"]["name"] for item in tools or []
            ])
            if self.calls in {1, 4}:
                return LLMResponse(
                    None,
                    [ToolCall(
                        f"search-{self.calls}",
                        "tool_search",
                        {"query": "select:mcp_demo__lookup"},
                    )],
                )
            if self.calls in {2, 5}:
                query = "第一轮" if self.calls == 2 else "第二轮"
                return LLMResponse(
                    None,
                    [ToolCall(
                        f"dispatch-{self.calls}",
                        "tool_dispatch",
                        {
                            "name": "mcp_demo__lookup",
                            "arguments": {"query": query},
                        },
                    )],
                )
            return LLMResponse(
                "第一轮完成" if self.calls == 3 else "第二轮完成"
            )

    target = HiddenTool()
    registry = ToolRegistry()
    registry.register(ToolSearchTool(registry), always_on=True)
    registry.register(ToolDispatchTool(registry), always_on=False)
    registry.register(target, always_on=False)
    provider = Provider()
    pipeline = _generic_pipeline(provider, registry, tmp_path)

    first = await pipeline.process(
        InboundMessage(
            "web",
            "u",
            "generic-react",
            "第一问",
            metadata={"model_route": {"lease_key": "generic-react"}},
        ),
        turn_id="generic-react-1",
    )
    second = await pipeline.process(
        InboundMessage(
            "web",
            "u",
            "generic-react",
            "第二问",
            metadata={"model_route": {"lease_key": "generic-react"}},
        ),
        turn_id="generic-react-2",
    )

    assert first.content == "第一轮完成"
    assert second.content == "第二轮完成"
    assert first.tools_used == ["tool_search", "mcp_demo__lookup"]
    assert second.tools_used == ["tool_search", "mcp_demo__lookup"]
    assert target.queries == ["第一轮", "第二轮"]
    assert provider.schema_names == [
        ["tool_search", "tool_dispatch"],
        ["tool_search", "tool_dispatch"],
        ["tool_search", "tool_dispatch"],
        ["tool_search", "tool_dispatch"],
        ["tool_search", "tool_dispatch"],
        ["tool_search", "tool_dispatch"],
    ]
    assert all(
        payload == provider.tool_payloads[0]
        for payload in provider.tool_payloads[1:]
    )
    for call_number, query in ((3, "第一轮"), (6, "第二轮")):
        tool_result = next(
            item
            for item in provider.messages[call_number - 1]
            if item.get("tool_call_id") == f"dispatch-{call_number - 1}"
        )
        content = str(tool_result["content"])
        assert content.startswith(f"结果:{query}:")
        assert "[已截断工具结果，省略 " in content
        assert len(content) <= 10_000


@pytest.mark.asyncio
async def test_explicit_tool_schema_epoch_is_monotonic_across_turns() -> None:
    class Provider:
        async def chat(self, messages, tools=None, **kwargs):
            self.plans.append(kwargs["tool_schema_plan"])
            return LLMResponse("完成")

    provider = Provider()
    provider.plans = []
    tools = ToolRegistry()
    tools.register(EchoTool())
    tools.register(ToolSearchTool(tools), always_on=True)
    pipeline = Pipeline(
        provider,
        tools,
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace="D:/workspace",
    )

    for turn, allowed in (
        ("tool-a", ["tool_search"]),
        ("tool-b", ["echo"]),
        ("tool-c", ["tool_search"]),
    ):
        await pipeline.process(
            InboundMessage(
                "web",
                "u",
                "schema-sequence",
                turn,
                metadata={"allowed_tools": allowed},
            ),
            turn_id=turn,
        )

    epochs = [plan.cache_epoch for plan in provider.plans]
    assert len(set(epochs)) == 3


@pytest.mark.asyncio
async def test_pipeline_only_exposes_current_project_mcp_tools() -> None:
    class ProjectATool(Tool):
        name = "mcp_project_a__lookup"
        description = "查询项目记录"
        parameters = {"type": "object", "properties": {}}

        async def execute(self, **kwargs):
            return "a"

    class ProjectBTool(ProjectATool):
        name = "mcp_project_b__lookup"

    class SearchProvider:
        def __init__(self) -> None:
            self.schema_names: list[list[str]] = []

        async def chat(self, messages, tools=None, **kwargs):
            names = [item["function"]["name"] for item in tools or []]
            self.schema_names.append(names)
            if len(self.schema_names) == 1:
                return LLMResponse(
                    None,
                    [ToolCall("search", "tool_search", {"query": "项目记录"})],
                )
            return LLMResponse("完成")

    registry = ToolRegistry()
    registry.register(ToolSearchTool(registry), always_on=True)
    registry.register(
        ProjectATool(),
        always_on=False,
        source_type="mcp",
        source_name="project:a:demo",
    )
    registry.register(
        ProjectBTool(),
        always_on=False,
        source_type="mcp",
        source_name="project:b:demo",
    )
    provider = SearchProvider()
    pipeline = Pipeline(
        provider,
        registry,
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace="D:/workspace",
        mcp_tool_names_loader=lambda _session_key: asyncio.sleep(
            0,
            result={"mcp_project_a__lookup"},
        ),
    )

    result = await pipeline.process(
        InboundMessage("web", "u", "a", "查询项目记录"),
        turn_id="turn-project-a",
    )

    assert result.content == "完成"
    assert provider.schema_names == [
        ["tool_search"],
        ["tool_search", "mcp_project_a__lookup"],
    ]


@pytest.mark.asyncio
async def test_allowed_tools_do_not_change_system_prompt(tmp_path: Path) -> None:
    class CapturingProvider:
        def __init__(self) -> None:
            self.messages: list[list[dict[str, object]]] = []
            self.schema_names: list[list[str]] = []

        async def chat(self, messages, tools=None, **kwargs):
            self.messages.append(messages)
            self.schema_names.append(
                [item["function"]["name"] for item in (tools or [])]
            )
            return LLMResponse("完成")

    tools = ToolRegistry()
    tools.register(EchoTool())
    tools.register(ToolSearchTool(tools), always_on=True)
    provider = CapturingProvider()
    pipeline = Pipeline(
        provider,
        tools,
        EventBus(),
        _assembler(tmp_path),
        workspace=str(tmp_path),
    )

    await pipeline.process(
        InboundMessage(
            channel="web",
            sender="u",
            chat_id="c",
            content="第一次",
            metadata={"allowed_tools": ["tool_search"]},
        ),
        turn_id="tools-first",
    )
    await pipeline.process(
        InboundMessage(
            channel="web",
            sender="u",
            chat_id="c",
            content="第二次",
            metadata={"allowed_tools": ["echo"]},
        ),
        turn_id="tools-second",
    )

    assert provider.messages[0][0]["content"] == provider.messages[1][0]["content"]
    assert provider.schema_names == [["tool_search"], ["echo"]]
    assert "tool_search" in str(provider.messages[0][-2]["content"])
    assert "echo" in str(provider.messages[1][-2]["content"])


@pytest.mark.asyncio
async def test_pipeline_uses_frozen_memory_prompt_snapshot(tmp_path: Path) -> None:
    class SnapshotMemory(Memory):
        def prompt_snapshot(self, session_key):
            return SimpleNamespace(
                generation=2,
                bean="# Bean\n快照人格",
                self_model="快照自我",
                long_term_memory="## Long-term Memory\n快照记忆",
            )

    class FinalProvider:
        def __init__(self) -> None:
            self.messages: list[dict[str, object]] = []

        async def chat(self, messages, tools=None, **kwargs):
            self.messages = messages
            return LLMResponse("完成")

    provider = FinalProvider()
    pipeline = Pipeline(
        provider,
        ToolRegistry(),
        EventBus(),
        _assembler(tmp_path),
        workspace=str(tmp_path),
        memory=SnapshotMemory(),
    )

    await pipeline.process(
        InboundMessage("web", "u", "snapshot", "你好"),
        turn_id="snapshot-turn",
    )

    system_prompt = str(provider.messages[0]["content"])
    assert "快照人格" in system_prompt
    assert "快照自我" in system_prompt
    assert "快照记忆" in system_prompt


@pytest.mark.asyncio
async def test_pipeline_injects_explicit_skill_mention_into_dynamic_frame(
    tmp_path: Path,
) -> None:
    skill_dir = tmp_path / "skills" / "review"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: review\ndescription: 审查代码\n---\n检查行为回归。\n",
        encoding="utf-8",
    )

    class FinalProvider:
        def __init__(self) -> None:
            self.messages = []

        async def chat(self, messages, tools=None, **kwargs):
            self.messages = messages
            return LLMResponse("完成")

    provider = FinalProvider()
    pipeline = Pipeline(
        provider,
        ToolRegistry(),
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace=str(tmp_path),
        skills=SkillsLoader(tmp_path),
    )

    await pipeline.process(
        InboundMessage("web", "u", "c", "$review 请检查"),
        turn_id="skill-turn",
    )

    assert "审查代码" in str(provider.messages[0]["content"])
    assert "检查行为回归" not in str(provider.messages[0]["content"])
    assert "检查行为回归" in str(provider.messages[-2]["content"])


@pytest.mark.asyncio
async def test_pipeline_keeps_session_skill_snapshot_until_explicit_refresh(tmp_path: Path) -> None:
    skill_file = tmp_path / "skills" / "review" / "SKILL.md"
    skill_file.parent.mkdir(parents=True)
    skill_file.write_text("---\nname: review\ndescription: 旧描述\n---\n旧正文\n", encoding="utf-8")

    class FinalProvider:
        def __init__(self) -> None:
            self.messages: list[list[dict[str, object]]] = []

        async def chat(self, messages, tools=None, **kwargs):
            self.messages.append(messages)
            return LLMResponse("完成")

    stored: dict[str, dict[str, object]] = {}

    async def load_snapshot(session_key: str):
        return stored.get(session_key)

    async def save_snapshot(session_key: str, snapshot: dict[str, object]):
        stored[session_key] = snapshot
        return snapshot

    history: list[dict[str, object]] = []

    async def load_history(
        session_key: str,
        limit: int | None,
    ) -> list[dict[str, object]]:
        return deepcopy(history)

    provider = FinalProvider()
    pipeline = Pipeline(
        provider,
        ToolRegistry(),
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace=str(tmp_path),
        history_loader=load_history,
        skills=SkillsLoader(tmp_path, builtin_skills_dir=None),
        skill_snapshot_loader=load_snapshot,
        skill_snapshot_writer=save_snapshot,
    )

    await pipeline.process(InboundMessage("web", "u", "c", "$review 第一次"), turn_id="snapshot-1")
    history.extend([
        *provider.messages[0][1:],
        {"role": "assistant", "content": "完成"},
    ])
    skill_file.write_text("---\nname: review\ndescription: 新描述\n---\n新正文\n", encoding="utf-8")
    await pipeline.process(InboundMessage("web", "u", "c", "$review 第二次"), turn_id="snapshot-2")

    assert "旧正文" in str(provider.messages[0][-2]["content"])
    assert provider.messages[1][:len(provider.messages[0])] == provider.messages[0]
    assert "旧正文" in str(provider.messages[1][1]["content"])
    assert "新正文" not in str(provider.messages[1][1]["content"])
    history.extend([
        *provider.messages[1][1:],
        {"role": "assistant", "content": "完成"},
    ])
    await pipeline.refresh_skill_snapshot("web:c")
    await pipeline.process(InboundMessage("web", "u", "c", "$review 第三次"), turn_id="snapshot-3")
    assert "新正文" in str(provider.messages[2][-2]["content"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prompt_tokens", "hit_tokens", "expected"),
    [
        (120, 90, "prompt_cache: session=web:c iteration=1 hit=90/120 rate=75.00%"),
        (None, None, ""),
    ],
)
async def test_pipeline_logs_cache_usage_only_when_provider_reports_it(
    caplog: pytest.LogCaptureFixture,
    prompt_tokens: int | None,
    hit_tokens: int | None,
    expected: str,
) -> None:
    class CacheProvider:
        async def chat(self, messages, tools=None, **kwargs):
            return LLMResponse(
                "完成",
                cache_prompt_tokens=prompt_tokens,
                cache_hit_tokens=hit_tokens,
            )

    pipeline = Pipeline(
        CacheProvider(),
        ToolRegistry(),
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace="D:/workspace",
    )

    with caplog.at_level(logging.INFO, logger="agent.pipeline"):
        await pipeline.process(
            InboundMessage("web", "u", "c", "测试缓存"),
            turn_id="cache-usage",
        )

    if expected:
        assert expected in caplog.text
    else:
        assert "prompt_cache:" not in caplog.text


@pytest.mark.asyncio
async def test_pipeline_persists_each_provider_cache_result_for_session(
    tmp_path: Path,
) -> None:
    class CacheProvider:
        def __init__(self) -> None:
            self.calls = 0

        async def chat(self, messages, tools=None, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(
                    None,
                    [ToolCall("cache-call", "echo", {"text": "x"})],
                    cache_prompt_tokens=100,
                    cache_hit_tokens=40,
                )
            return LLMResponse(
                "完成",
                cache_prompt_tokens=120,
                cache_hit_tokens=80,
            )

    tools = ToolRegistry()
    tools.register(EchoTool())
    pipeline = Pipeline(
        CacheProvider(),
        tools,
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace=str(tmp_path),
        prompt_cache_log=PromptCacheLogWriter(tmp_path),
    )

    await pipeline.process(
        InboundMessage("web", "u", "c", "测试缓存日志"),
        turn_id="cache-log-turn",
    )

    files = list((tmp_path / "logs" / "prompt-cache").glob("*.log"))
    assert len(files) == 1
    rows = [json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines()]
    assert [(row["iteration"], row["hit_tokens"]) for row in rows] == [
        (1, 40),
        (2, 80),
    ]
    assert all(len(str(row["canonical_hash"])) == 64 for row in rows)
    assert rows[0]["common_prefix_messages"] == 0
    assert rows[1]["common_prefix_messages"] >= 1
    assert all("测试缓存日志" not in json.dumps(row, ensure_ascii=False) for row in rows)


@pytest.mark.asyncio
async def test_pipeline_wire_api_change_starts_new_cache_epoch(
    tmp_path: Path,
) -> None:
    class WireProvider:
        wire_api = "chat_completions"
        model = "same-model"
        provider_name = "same-provider"
        context_window = 100_000
        max_tokens = 100

        async def chat(self, messages, tools=None, **kwargs):
            return LLMResponse(
                "完成",
                cache_prompt_tokens=100,
                cache_hit_tokens=0,
            )

    provider = WireProvider()
    pipeline = Pipeline(
        provider,
        ToolRegistry(),
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace=str(tmp_path),
        prompt_cache_log=PromptCacheLogWriter(tmp_path),
    )

    await pipeline.process(
        InboundMessage("web", "u", "c", "相同请求"),
        turn_id="wire-chat",
    )
    provider.wire_api = "responses"
    await pipeline.process(
        InboundMessage("web", "u", "c", "相同请求"),
        turn_id="wire-responses",
    )

    path = next((tmp_path / "logs" / "prompt-cache").glob("*.log"))
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    assert rows[0]["epoch_id"] != rows[1]["epoch_id"]
    assert rows[1]["common_prefix_messages"] == 0


@pytest.mark.asyncio
async def test_pipeline_forwards_frozen_cache_policy_and_changes_epoch(
    tmp_path: Path,
) -> None:
    class Provider:
        model = "cache-model"
        provider_name = "cache-provider"
        wire_api = "chat_completions"
        context_window = 100_000
        max_tokens = 100

        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        async def chat(self, messages, tools=None, **kwargs):
            self.calls.append(dict(kwargs))
            return LLMResponse(
                "完成",
                cache_prompt_tokens=100,
                cache_hit_tokens=0,
            )

    class Manager:
        def __init__(self, provider, policy) -> None:
            self.provider = provider
            self.policy = policy

        async def acquire(self, metadata):
            return SimpleNamespace(
                provider=self.provider,
                route=SimpleNamespace(prompt_cache_policy=self.policy),
            )

        async def release(self, lease):
            return None

    provider = Provider()
    manager = Manager(
        provider,
        ProviderCachePolicy(
            protocol="chat_completions",
            cache_key="key-a",
            request_fields={"prompt_cache_key": "key-a"},
        ),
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
        prompt_cache_log=PromptCacheLogWriter(tmp_path),
        provider_manager=manager,
    )
    message = InboundMessage(
        "web",
        "u",
        "c",
        "相同请求",
        metadata={"model_route": {"lease_key": "route-a"}},
    )

    await pipeline.process(message, turn_id="cache-policy-a")
    manager.policy = ProviderCachePolicy(
        protocol="chat_completions",
        cache_key="key-b",
        request_fields={"prompt_cache_key": "key-b"},
    )
    await pipeline.process(message, turn_id="cache-policy-b")

    assert provider.calls[0]["prompt_cache_policy"].cache_key == "key-a"
    assert provider.calls[1]["prompt_cache_policy"].cache_key == "key-b"
    path = next((tmp_path / "logs" / "prompt-cache").glob("*.log"))
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    assert rows[0]["epoch_id"] != rows[1]["epoch_id"]


@pytest.mark.asyncio
async def test_pipeline_runs_tool_loop_and_emits_lifecycle_events() -> None:
    tools = ToolRegistry()
    tools.register(EchoTool())
    events = EventBus()
    seen = []
    for event_type in (ToolCallStarted, ToolCallCompleted, StreamDeltaReady):
        events.on(event_type, lambda event: seen.append(event))
    provider = Provider()
    assembler = PromptAssembler(SystemPromptBuilder(default_prompt_blocks(), SectionCache()), MessageEnvelopeBuilder())
    pipeline = Pipeline(provider, tools, events, assembler, workspace="D:/workspace", memory=Memory(), history_loader=lambda key, limit: _history())

    result = await pipeline.process(InboundMessage(channel="web", sender="u", chat_id="c", content="执行"), turn_id="t1")

    assert result.content == "完成"
    # result.thinking 是整个 Turn 拼接版（前端展示用），含两轮。
    assert result.thinking == "工具前思考\n\n推理"
    # result.final_reasoning 只对应终答轮那一截思考，供下次历史重建使用，
    # 不携带工具决策思考，避免历史里工具思考重复占 token。
    assert result.final_reasoning == "推理"
    assert result.tools_used == ["echo"]
    assert result.tool_chain[0]["calls"][0]["result"] == "echo:hi:web:c"
    tool_call = result.tool_chain[0]["calls"][0]
    assert isinstance(tool_call["started_at"], str)
    assert isinstance(tool_call["ended_at"], str)
    assert isinstance(tool_call["duration_ms"], int)
    assert tool_call["duration_ms"] >= 0
    assert any(isinstance(event, ToolCallStarted) for event in seen)
    assert any(isinstance(event, ToolCallCompleted) for event in seen)
    completed_event = next(event for event in seen if isinstance(event, ToolCallCompleted))
    assert completed_event.started_at == tool_call["started_at"]
    assert completed_event.ended_at == tool_call["ended_at"]
    assert completed_event.duration_ms == tool_call["duration_ms"]
    assert any(isinstance(event, StreamDeltaReady) for event in seen)
    assert provider.messages[1][-1]["role"] == "tool"


@pytest.mark.asyncio
async def test_pipeline_snapshot_tracks_running_and_completed_tool_state() -> None:
    tool = BlockingEchoTool()
    tools = ToolRegistry()
    tools.register(tool)
    events = EventBus()
    pipeline = Pipeline(
        BlockingProvider(),
        tools,
        events,
        PromptAssembler(SystemPromptBuilder(default_prompt_blocks(), SectionCache()), MessageEnvelopeBuilder()),
        workspace="D:/workspace",
    )
    started_snapshot: list[dict] = []
    completed_snapshot: list[dict] = []

    async def on_started(event: ToolCallStarted) -> None:
        started_snapshot.extend(pipeline.snapshot_interrupt_state("turn-running-tool").get("tools", []))
        tool.release.set()

    async def on_completed(event: ToolCallCompleted) -> None:
        completed_snapshot.extend(pipeline.snapshot_interrupt_state("turn-running-tool").get("tools", []))

    events.on(ToolCallStarted, on_started)
    events.on(ToolCallCompleted, on_completed)

    result = await pipeline.process(
        InboundMessage(channel="web", sender="u", chat_id="c", content="run"),
        turn_id="turn-running-tool",
    )

    assert result.content == "done"
    assert len(started_snapshot) == 1
    assert started_snapshot[0]["call_id"] == "call-1"
    assert started_snapshot[0]["name"] == "blocking_echo"
    assert started_snapshot[0]["arguments"] == {"text": "hi"}
    assert started_snapshot[0]["status"] == "running"
    assert started_snapshot[0]["result_preview"] == ""
    assert isinstance(started_snapshot[0].get("started_at"), str)
    assert len(completed_snapshot) == 1
    assert completed_snapshot[0]["call_id"] == "call-1"
    assert completed_snapshot[0]["name"] == "blocking_echo"
    assert completed_snapshot[0]["arguments"] == {"text": "hi"}
    assert completed_snapshot[0]["status"] == "completed"
    assert completed_snapshot[0]["result_preview"] == "blocked:hi:web:c"
    assert isinstance(completed_snapshot[0].get("started_at"), str)
    assert isinstance(completed_snapshot[0].get("ended_at"), str)
    assert isinstance(completed_snapshot[0].get("duration_ms"), int)
    assert completed_snapshot[0]["duration_ms"] >= 0
    assert completed_snapshot[0]["result_kind"] == "text"
    assert completed_snapshot[0]["is_truncated"] is False


@pytest.mark.asyncio
async def test_pipeline_passes_current_user_source_ref_to_tools() -> None:
    class SourceTool(Tool):
        name = "source"
        description = "返回当前用户消息来源"
        parameters = {"type": "object", "properties": {}}

        async def execute(self, current_user_source_ref: str = "", **kwargs):
            return current_user_source_ref

    class SourceProvider:
        calls = 0

        async def chat(self, messages, tools=None, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(None, [ToolCall("source-1", "source", {})])
            return LLMResponse("完成")

    tools = ToolRegistry()
    tools.register(SourceTool())
    pipeline = Pipeline(
        SourceProvider(),
        tools,
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace="D:/workspace",
    )
    message = InboundMessage("web", "u", "c", "记住", metadata={
        "current_user_source_ref": "web:c:4",
    })

    result = await pipeline.process(message, turn_id="source-turn")

    assert result.tool_chain[0]["calls"][0]["result"] == "web:c:4"


@pytest.mark.asyncio
async def test_pipeline_keeps_full_tool_chain_while_model_receives_budgeted_result() -> None:
    full_result = "r" * 10_500

    class LongTool(Tool):
        name = "long_result"
        description = "返回长结果"
        parameters = {"type": "object", "properties": {}}

        async def execute(self, **kwargs):
            return full_result

    class LongProvider:
        def __init__(self) -> None:
            self.calls: list[list[dict[str, object]]] = []

        async def chat(self, messages, tools=None, **kwargs):
            self.calls.append(messages)
            if len(self.calls) == 1:
                return LLMResponse(None, [ToolCall("long-1", "long_result", {})])
            return LLMResponse("完成")

    tools = ToolRegistry()
    tools.register(LongTool())
    provider = LongProvider()
    pipeline = Pipeline(
        provider,
        tools,
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace="D:/workspace",
    )

    result = await pipeline.process(
        InboundMessage("web", "u", "c", "读取长结果"),
        turn_id="long-result",
    )

    assert result.tool_chain[0]["calls"][0]["result"] == full_result
    model_tool_result = str(provider.calls[1][-1]["content"])
    assert len(model_tool_result) <= 10_000
    assert "已截断工具结果，省略" in model_tool_result


@pytest.mark.asyncio
async def test_interrupt_snapshot_keeps_completed_calls_in_current_tool_group() -> None:
    class TwoCallProvider:
        async def chat(self, messages, tools=None, **kwargs):
            return LLMResponse(
                None,
                [
                    ToolCall("call-1", "echo", {"text": "first"}),
                    ToolCall("call-2", "echo", {"text": "block"}),
                ],
            )

    class BlockingSecondTool(EchoTool):
        def __init__(self) -> None:
            self.blocked = asyncio.Event()

        async def execute(self, text: str, **kwargs):
            if text == "block":
                self.blocked.set()
                await asyncio.Event().wait()
            return await super().execute(text, **kwargs)

    tool = BlockingSecondTool()
    tools = ToolRegistry()
    tools.register(tool)
    pipeline = Pipeline(
        TwoCallProvider(),
        tools,
        EventBus(),
        PromptAssembler(SystemPromptBuilder(default_prompt_blocks(), SectionCache()), MessageEnvelopeBuilder()),
        workspace="D:/workspace",
    )
    running = asyncio.create_task(
        pipeline.process(
            InboundMessage(channel="web", sender="u", chat_id="c", content="执行"),
            turn_id="interrupt-tools",
        )
    )
    await tool.blocked.wait()

    snapshot = pipeline.snapshot_interrupt_state("interrupt-tools")
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    assert snapshot["tools_used"] == ["echo"]
    assert snapshot["tool_chain_partial"][0]["calls"][0]["call_id"] == "call-1"


async def _history():
    return [{"role": "assistant", "content": "旧回答"}]


@pytest.mark.asyncio
async def test_pipeline_includes_text_and_image_attachments_in_current_turn(
    tmp_path: Path,
) -> None:
    class FinalProvider:
        def __init__(self) -> None:
            self.messages = []

        async def chat(self, messages, tools=None, **kwargs):
            self.messages = messages
            return LLMResponse("已读取")

    text_path = tmp_path / "notes.txt"
    text_path.write_text("附件中的关键内容", encoding="utf-8")
    image_path = tmp_path / "sample.png"
    buffer = BytesIO()
    Image.new("RGB", (3, 3), "#0f766e").save(buffer, format="PNG")
    image_path.write_bytes(buffer.getvalue())
    provider = FinalProvider()
    pipeline = Pipeline(
        provider,
        ToolRegistry(),
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace=str(tmp_path),
    )

    await pipeline.process(
        InboundMessage(
            channel="web",
            sender="u",
            chat_id="c",
            content="分析附件",
            media=[str(text_path), str(image_path)],
        ),
        turn_id="t-attachment",
    )

    current = provider.messages[-1]["content"]
    assert isinstance(current, list)
    assert current[0]["type"] == "image_url"
    assert current[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert str(text_path) in current[-1]["text"]
    assert "附件中的关键内容" not in current[-1]["text"]
    assert "分析附件" in current[-1]["text"]


@pytest.mark.asyncio
async def test_attachment_content_routes_local_image_to_independent_vl(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "sample.png"
    Image.new("RGB", (3, 3), "#0f766e").save(image_path)

    content = await build_current_user_content(
        "这是什么？",
        [str(image_path)],
        multimodal=False,
        vl_available=True,
    )

    assert isinstance(content, str)
    assert str(image_path) in content
    assert "read_image_vision" in content
    assert "当前主模型不能直接接收图片内容" in content
    assert "image_url" not in content


@pytest.mark.asyncio
async def test_attachment_content_references_html_for_text_only_main_model(
    tmp_path: Path,
) -> None:
    html_path = tmp_path / "page.html"
    html_path.write_text("<main>附件正文</main>", encoding="utf-8")

    content = await build_current_user_content(
        "请分析这个页面",
        [str(html_path)],
        multimodal=False,
        vl_available=False,
    )

    assert isinstance(content, str)
    assert "文件路径" in content
    assert str(html_path) in content
    assert "<main>附件正文</main>" not in content


@pytest.mark.asyncio
async def test_attachment_content_reports_missing_image_capability(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "sample.png"
    Image.new("RGB", (3, 3), "#0f766e").save(image_path)

    content = await build_current_user_content(
        "这是什么？",
        [str(image_path)],
        multimodal=False,
        vl_available=False,
    )

    assert isinstance(content, str)
    assert str(image_path) in content
    assert "未配置 VL 视觉模型" in content
    assert "read_image_vision" not in content
    assert "image_url" not in content


@pytest.mark.asyncio
async def test_pipeline_routes_image_to_independent_vl_tool_hint(
    tmp_path: Path,
) -> None:
    class FinalProvider:
        def __init__(self) -> None:
            self.messages: list[dict[str, object]] = []

        async def chat(self, messages, tools=None, **kwargs):
            self.messages = messages
            return LLMResponse("已识别")

    image_path = tmp_path / "sample.png"
    Image.new("RGB", (3, 3), "#0f766e").save(image_path)
    provider = FinalProvider()
    pipeline = Pipeline(
        provider,
        ToolRegistry(),
        EventBus(),
        _assembler(tmp_path),
        workspace=str(tmp_path),
        multimodal=False,
        vl_available=True,
    )

    await pipeline.process(
        InboundMessage("web", "u", "c", "这是什么？", [str(image_path)]),
        turn_id="t-vl",
    )

    current = provider.messages[-1]["content"]
    assert isinstance(current, str)
    assert str(image_path) in current
    assert "read_image_vision" in current
    assert "image_url" not in current


def _assembler(tmp_path: Path) -> PromptAssembler:
    return PromptAssembler(
        SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
        MessageEnvelopeBuilder(),
    )


@pytest.mark.asyncio
async def test_pipeline_emits_compaction_lifecycle_events(tmp_path: Path) -> None:
    class GateProvider:
        context_window = 100
        max_tokens = 10

        def __init__(self) -> None:
            self.compacted = False

        def estimate_context_tokens(self, messages, tools):
            return 10 if self.compacted else 80

        async def chat(self, messages, tools=None, **kwargs):
            return LLMResponse("完成")

    provider = GateProvider()
    event_bus = EventBus()
    lifecycle: list[str] = []
    event_bus.on(ContextCompactionStarted, lambda _event: lifecycle.append("started"))
    event_bus.on(ContextCompactionCompleted, lambda _event: lifecycle.append("completed"))

    async def compact(_session_key: str, **kwargs) -> bool:
        provider.compacted = True
        return True

    async def history(_session_key: str, _limit: int | None) -> list[dict[str, object]]:
        return []

    pipeline = Pipeline(
        provider,
        ToolRegistry(),
        event_bus,
        _assembler(tmp_path),
        workspace=str(tmp_path),
        history_loader=history,
        context_compactor=compact,
    )

    result = await pipeline.process(
        InboundMessage("web", "u", "c", "当前问题"),
        turn_id="compaction-events",
    )

    assert result.content == "完成"
    assert lifecycle == ["started", "completed"]


@pytest.mark.asyncio
async def test_pipeline_refreshes_memory_snapshot_after_compaction(
    tmp_path: Path,
) -> None:
    class GateProvider:
        context_window = 100
        max_tokens = 10

        def __init__(self) -> None:
            self.compacted = False
            self.messages: list[list[dict[str, object]]] = []

        def estimate_context_tokens(self, messages, tools):
            return 10 if self.compacted else 80

        async def chat(self, messages, tools=None, **kwargs):
            self.messages.append([dict(item) for item in messages])
            return LLMResponse("完成")

    class SnapshotMemory:
        def __init__(self) -> None:
            self.generation = 0

        async def retrieve_for_turn(self, message):
            return ""

        def prompt_snapshot(self, session_key):
            return SimpleNamespace(
                generation=self.generation,
                bean=f"第 {self.generation} 代人格",
                self_model="",
                long_term_memory="",
            )

    provider = GateProvider()
    memory = SnapshotMemory()

    async def compact(_session_key: str, **kwargs) -> bool:
        provider.compacted = True
        memory.generation += 1
        return True

    async def load_history(_session_key: str, _limit: int | None) -> list[dict[str, object]]:
        return []

    pipeline = Pipeline(
        provider,
        ToolRegistry(),
        EventBus(),
        _assembler(tmp_path),
        workspace=str(tmp_path),
        memory=memory,
        history_loader=load_history,
        context_compactor=compact,
    )

    await pipeline.process(
        InboundMessage("web", "u", "c", "当前问题"),
        turn_id="snapshot-compaction",
    )

    assert "第 1 代人格" in str(provider.messages[-1][0]["content"])


@pytest.mark.asyncio
async def test_surface_compaction_reload_does_not_duplicate_current_turn(
    tmp_path: Path,
) -> None:
    class GateProvider:
        context_window = 100
        max_tokens = 10

        def __init__(self) -> None:
            self.compacted = False
            self.messages: list[list[dict[str, object]]] = []

        def estimate_context_tokens(self, messages, tools):
            return 10 if self.compacted else 80

        async def chat(self, messages, tools=None, **kwargs):
            self.messages.append([dict(item) for item in messages])
            return LLMResponse("完成")

    sessions = SessionManager(tmp_path)
    provider = GateProvider()

    async def compact(_session_key: str, **kwargs) -> bool:
        provider.compacted = True
        return True

    pipeline = Pipeline(
        provider,
        ToolRegistry(),
        EventBus(),
        _assembler(tmp_path),
        workspace=str(tmp_path),
        surface_loader=sessions.load_surface,
        surface_appender=sessions.append_surface,
        context_compactor=compact,
    )
    try:
        await pipeline.process(
            InboundMessage("web", "u", "surface-compact", "当前问题"),
            turn_id="surface-compaction-turn",
        )
    finally:
        await sessions.close()

    request = provider.messages[-1]
    current_user = [
        item for item in request
        if item.get("role") == "user" and str(item.get("content", "")).endswith("当前问题")
    ]
    frames = [
        item for item in request
        if item.get("role") == "user"
        and str(item.get("content", "")).startswith(
            '<system-reminder data-system-context-frame="true">'
        )
    ]
    assert len(current_user) == 1
    # 没有工具、激活 Skill 或检索记忆时动态帧可以为空；关键是压缩重载不能复制当前 Turn。
    assert len(frames) <= 1


@pytest.mark.asyncio
async def test_pipeline_emits_complete_context_usage_breakdown(tmp_path: Path) -> None:
    class UsageProvider:
        context_window = 1000
        context_window_source = "explicit"
        max_tokens = 200

        async def chat(self, messages, tools=None, **kwargs):
            return LLMResponse("完成")

    events: list[ContextUsageUpdated] = []
    event_bus = EventBus()
    event_bus.on(ContextUsageUpdated, events.append)
    pipeline = Pipeline(
        UsageProvider(),
        ToolRegistry(),
        event_bus,
        _assembler(tmp_path),
        workspace=str(tmp_path),
    )

    await pipeline.process(
        InboundMessage("web", "u", "c", "当前问题"),
        turn_id="usage-turn",
    )

    assert len(events) == 1
    usage = events[0]
    assert usage.context_window == 1000
    assert usage.context_window_source == "explicit"
    assert usage.used_tokens > 0
    assert usage.soft_limit_tokens == 740
    assert usage.hard_input_tokens == 800
    assert sum(usage.breakdown.values()) == usage.used_tokens
    assert any(item["name"] == "behavior_rules" for item in usage.sections)


@pytest.mark.asyncio
async def test_pipeline_anchors_provider_pressure_and_persists_snapshot(tmp_path: Path) -> None:
    class UsageProvider:
        context_window = 1000
        context_window_source = "explicit"
        max_tokens = 200
        model = "meter-model"
        provider_name = "test"

        async def chat(self, messages, tools=None, **kwargs):
            return LLMResponse("完成", cache_prompt_tokens=120, cache_hit_tokens=80)

    events: list[ContextUsageUpdated] = []
    snapshots: list[dict[str, object]] = []
    event_bus = EventBus()
    event_bus.on(ContextUsageUpdated, events.append)

    async def write(_session_key: str, snapshot: dict[str, object]) -> None:
        snapshots.append(snapshot)

    pipeline = Pipeline(
        UsageProvider(),
        ToolRegistry(),
        event_bus,
        _assembler(tmp_path),
        workspace=str(tmp_path),
        context_usage_writer=write,
    )

    await pipeline.process(
        InboundMessage("web", "u", "c", "当前问题"),
        turn_id="provider-pressure",
    )

    assert events[-1].estimate_source == "provider_usage"
    assert events[-1].pressure_tokens == 120
    assert events[-1].projected_tokens == 120
    assert snapshots[-1]["pressure_tokens"] == 120
    assert snapshots[-1]["model_runtime_id"] == "test:meter-model:1000"


@pytest.mark.asyncio
async def test_pipeline_emits_compaction_failed_event(tmp_path: Path) -> None:
    class GateProvider:
        context_window = 100
        max_tokens = 10

        def estimate_context_tokens(self, messages, tools):
            return 80

        async def chat(self, messages, tools=None, **kwargs):
            raise AssertionError("压缩失败后不应调用业务模型")

    event_bus = EventBus()
    errors: list[str] = []
    event_bus.on(ContextCompactionFailed, lambda event: errors.append(event.error))

    async def compact(_session_key: str, **kwargs) -> bool:
        raise RuntimeError("checkpoint 失败")

    pipeline = Pipeline(
        GateProvider(),
        ToolRegistry(),
        event_bus,
        _assembler(tmp_path),
        workspace=str(tmp_path),
        context_compactor=compact,
    )

    with pytest.raises(RuntimeError, match="checkpoint 失败"):
        await pipeline.process(
            InboundMessage("web", "u", "c", "当前问题"),
            turn_id="compaction-failed",
        )

    assert errors == ["checkpoint 失败"]


@pytest.mark.asyncio
async def test_pipeline_does_not_trim_history_after_prompt_overflow(
    tmp_path: Path,
) -> None:
    class OverflowProvider:
        def __init__(self) -> None:
            self.messages: list[list[dict[str, object]]] = []

        async def chat(self, messages, tools=None, **kwargs):
            self.messages.append(messages)
            if len(self.messages) < 6:
                raise ContextLengthError("maximum context length exceeded")
            return LLMResponse("裁剪成功")

    class RichMemory(Memory):
        def get_memory_context(self): return "必须保留的长期记忆"

    async def history(_key: str, _limit: int) -> list[dict[str, object]]:
        return [
            {"role": "user", "content": "第一问"},
            {"role": "assistant", "content": "第一答"},
            {"role": "user", "content": "第二问"},
            {"role": "assistant", "content": "第二答"},
            {"role": "user", "content": "最近问题"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "history-call", "type": "function", "function": {"name": "echo", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "history-call", "content": "历史工具结果"},
            {"role": "assistant", "content": "最近回答"},
        ]

    provider = OverflowProvider()
    pipeline = Pipeline(
        provider,
        ToolRegistry(),
        EventBus(),
        _assembler(tmp_path),
        workspace=str(tmp_path),
        memory=RichMemory(),
        history_loader=history,
    )

    with pytest.raises(ContextLengthError, match="maximum context length exceeded"):
        await pipeline.process(
            InboundMessage(channel="web", sender="u", chat_id="c", content="当前问题"),
            turn_id="trim-history",
        )

    assert len(provider.messages) == 1
    assert "历史工具结果" in str(provider.messages[0])
    assert "当前问题" in str(provider.messages[0])


@pytest.mark.asyncio
async def test_pipeline_does_not_disable_prompt_sections_after_overflow(
    tmp_path: Path,
) -> None:
    class SectionProvider:
        def __init__(self) -> None:
            self.messages: list[list[dict[str, object]]] = []

        async def chat(self, messages, tools=None, **kwargs):
            self.messages.append(messages)
            if len(self.messages) < 4:
                raise ContextLengthError("too many tokens")
            return LLMResponse("降级成功")

    class SectionMemory(Memory):
        def read_self(self): return "可裁剪的自我认知"
        def get_memory_context(self): return "关键长期记忆"
        def read_recent_context(self): return "可裁剪的近期上下文"

    async def history(_key: str, _limit: int) -> list[dict[str, object]]:
        return [
            {"role": "user", "content": "最近问题"},
            {"role": "assistant", "content": "最近回答"},
        ]

    provider = SectionProvider()
    tools = ToolRegistry()
    tools.register(EchoTool())
    pipeline = Pipeline(
        provider,
        tools,
        EventBus(),
        _assembler(tmp_path),
        workspace=str(tmp_path),
        memory=SectionMemory(),
        history_loader=history,
    )

    with pytest.raises(ContextLengthError, match="too many tokens"):
        await pipeline.process(
            InboundMessage(channel="web", sender="u", chat_id="c", content="当前问题"),
            turn_id="trim-sections",
        )

    assert len(provider.messages) == 1
    final_payload = str(provider.messages[0])
    assert "关键长期记忆" in final_payload
    assert "可裁剪的自我认知" in final_payload


@pytest.mark.asyncio
async def test_pipeline_context_trimming_is_finite_and_reraises_original_error(
    tmp_path: Path,
) -> None:
    class AlwaysOverflowProvider:
        def __init__(self) -> None:
            self.calls = 0

        async def chat(self, messages, tools=None, **kwargs):
            self.calls += 1
            raise ContextLengthError("original overflow")

    provider = AlwaysOverflowProvider()
    pipeline = Pipeline(
        provider,
        ToolRegistry(),
        EventBus(),
        _assembler(tmp_path),
        workspace=str(tmp_path),
    )

    with pytest.raises(ContextLengthError, match="original overflow"):
        await pipeline.process(
            InboundMessage(channel="web", sender="u", chat_id="c", content="当前问题"),
            turn_id="trim-bottom",
        )

    assert provider.calls == 1


@pytest.mark.asyncio
async def test_pipeline_context_retry_after_tool_does_not_execute_tool_twice(
    tmp_path: Path,
) -> None:
    class ToolThenOverflowProvider:
        def __init__(self) -> None:
            self.calls = 0

        async def chat(self, messages, tools=None, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(None, [ToolCall("call-once", "echo", {"text": "once"})])
            if self.calls == 2:
                raise ContextLengthError("tool continuation overflow")
            return LLMResponse("工具续轮成功")

    class CountingEchoTool(EchoTool):
        def __init__(self) -> None:
            self.calls = 0

        async def execute(self, text: str, **kwargs):
            self.calls += 1
            return await super().execute(text, **kwargs)

    provider = ToolThenOverflowProvider()
    tool = CountingEchoTool()
    tools = ToolRegistry()
    tools.register(tool)
    pipeline = Pipeline(
        provider,
        tools,
        EventBus(),
        _assembler(tmp_path),
        workspace=str(tmp_path),
    )

    with pytest.raises(ContextLengthError, match="tool continuation overflow"):
        await pipeline.process(
            InboundMessage(channel="web", sender="u", chat_id="c", content="调用一次工具"),
            turn_id="trim-tool",
        )

    assert tool.calls == 1
    assert provider.calls == 2
