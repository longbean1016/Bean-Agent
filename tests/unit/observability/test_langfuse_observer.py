"""Langfuse 观察者与 Agent 生命周期事件的单元测试。"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import pytest

from agent.agent_loop import AgentLoop
from agent.event_bus import (
    EventBus,
    GenerationCompleted,
    GenerationStarted,
    SessionUsageUpdated,
    ToolCallCompleted,
    ToolCallStarted,
    TurnFinished,
    TurnStarted,
)
from agent.message_bus import InboundMessage, MessageBus, PipelineResult
from agent.pipeline import Pipeline
from agent.prompt_assembler import MessageEnvelopeBuilder, PromptAssembler
from agent.prompt_block import SectionCache, SystemPromptBuilder, default_prompt_blocks
from agent.provider import LLMResponse, ProviderUsage
from observability.langfuse_observer import (
    LangfuseObserver,
    LangfuseObserverSettings,
    create_langfuse_observer_from_env,
)
from session.manager import SessionManager
from tools.registry import ToolRegistry


class FakeObservation:
    def __init__(
        self,
        name: str,
        kwargs: dict[str, object],
        *,
        trace_id: str,
    ) -> None:
        self.name = name
        self.kwargs = kwargs
        self.trace_id = trace_id
        self.children: list[FakeObservation] = []
        self.updates: list[dict[str, object]] = []
        self.ended = False

    def start_observation(self, **kwargs: object) -> "FakeObservation":
        child = FakeObservation(str(kwargs["name"]), dict(kwargs), trace_id=self.trace_id)
        self.children.append(child)
        return child

    def update(self, **kwargs: object) -> None:
        self.updates.append(dict(kwargs))

    def end(self) -> None:
        self.ended = True


class FakeClient:
    def __init__(self) -> None:
        self.roots: list[FakeObservation] = []
        self.scores: list[dict[str, object]] = []
        self.flushed = False
        self.shutdown_called = False

    def start_observation(self, **kwargs: object) -> FakeObservation:
        trace_id = f"{len(self.roots) + 1:032x}"
        root = FakeObservation(str(kwargs["name"]), dict(kwargs), trace_id=trace_id)
        self.roots.append(root)
        return root

    def create_score(self, **kwargs: object) -> None:
        self.scores.append(dict(kwargs))

    def flush(self) -> None:
        self.flushed = True

    def shutdown(self) -> None:
        self.shutdown_called = True


@pytest.mark.asyncio
async def test_observer_builds_turn_generation_and_tool_tree() -> None:
    events = EventBus()
    client = FakeClient()
    observer = LangfuseObserver(
        client,
        propagate_attributes=lambda **_: nullcontext(),
        settings=LangfuseObserverSettings(capture_content=False),
    ).install(events)

    await events.emit(TurnStarted("web:test", "turn-1", "req-1", "用户问题"))
    await events.emit(GenerationStarted(
        "web:test", "turn-1", 1, "main", "deepseek", "deepseek-chat", "chat_completions", 3, 4,
        endpoint_host="api.deepseek.com", adapter="deepseek",
    ))
    await events.emit(GenerationCompleted(
        "web:test", "turn-1", 1, "main", "ok", 42,
        usage_available=True,
        output_text="不应默认上传", tool_names=("shell",),
        uncached_input_tokens=40,
        total_input_tokens=100, cache_read_tokens=60, output_tokens=12,
    ))
    await events.emit(ToolCallStarted("web:test", "turn-1", "call-1", "shell", {"cmd": "dir"}))
    await events.emit(ToolCallCompleted(
        "web:test", "turn-1", "call-1", "shell", "completed", "文件列表",
        duration_ms=10, result_kind="text", is_truncated=False,
    ))
    await events.emit(SessionUsageUpdated(
        "web:test", "turn-1", 40, 60, 0, 100, 0.6, 12,
    ))
    await events.emit(TurnFinished("web:test", "turn-1", "ok", duration_ms=88))

    assert len(client.roots) == 1
    root = client.roots[0]
    assert root.kwargs["name"] == "beanagent.turn"
    assert root.kwargs["as_type"] == "agent"
    assert root.kwargs["input"] is None
    assert [child.name for child in root.children] == ["llm.1.main", "tool.shell"]
    generation, tool = root.children
    assert generation.kwargs["as_type"] == "generation"
    assert generation.updates[-1]["output"] == {"tool_names": ["shell"]}
    assert generation.updates[-1]["usage_details"] == {
        "input": 40,
        "output": 12,
        "cache_read_input_tokens": 60,
        "cache_creation_input_tokens": 0,
    }
    assert tool.kwargs["as_type"] == "tool"
    assert tool.updates[-1]["output"]["status"] == "completed"
    metadata = root.updates[-1]["metadata"]
    assert metadata["total_uncached_input_tokens"] == 40
    assert metadata["total_cache_read_tokens"] == 60
    assert metadata["total_cache_write_tokens"] == 0
    assert metadata["total_input_tokens"] == 100
    assert metadata["total_output_tokens"] == 12
    assert metadata["cache_hit_rate"] == 0.6
    assert metadata["request_hit_rate"] == 1.0
    assert metadata["generation_count"] == 1
    assert metadata["tool_call_count"] == 1
    assert metadata["models"] == ["deepseek-chat"]
    assert metadata["providers"] == ["deepseek"]
    assert metadata["wire_apis"] == ["chat_completions"]
    assert metadata["endpoint_hosts"] == ["api.deepseek.com"]
    assert metadata["adapters"] == ["deepseek"]
    assert metadata["session_total_input_tokens"] == 100
    assert root.ended is True
    assert all(child.ended for child in root.children)

    await observer.close()
    assert client.flushed is True
    assert client.shutdown_called is True


@pytest.mark.asyncio
async def test_observer_attaches_eval_metadata_and_scores_trace() -> None:
    events = EventBus()
    client = FakeClient()
    propagated: list[dict[str, object]] = []

    def propagate(**kwargs: object) -> object:
        propagated.append(dict(kwargs))
        return nullcontext()

    observer = LangfuseObserver(
        client,
        propagate_attributes=propagate,
    ).install(events)
    observer.configure_next_trace(
        metadata={
            "case_id": "tool-list-dir-notes",
            "split": "development",
            "run_name": "tool-baseline-v1",
        },
        tags=["offline_eval", "variant:baseline"],
    )

    await events.emit(TurnStarted("web:test", "turn-1", "req-1", "问题"))
    await events.emit(TurnFinished("web:test", "turn-1", "ok", duration_ms=10))
    root = client.roots[0]

    assert propagated[0]["tags"] == ["offline_eval", "variant:baseline"]
    assert propagated[0]["metadata"]["case_id"] == "tool-list-dir-notes"
    assert root.kwargs["metadata"]["case_id"] == "tool-list-dir-notes"
    trace_id = observer.trace_id_for_turn("turn-1")
    assert trace_id == root.trace_id
    assert observer.score_trace(
        "turn-1",
        "tool_trajectory_pass",
        1.0,
        data_type="BOOLEAN",
        score_id="score-1",
        comment="passed",
        metadata={"case_id": "tool-list-dir-notes"},
    ) is True
    assert client.scores == [
        {
            "name": "tool_trajectory_pass",
            "value": 1.0,
            "trace_id": trace_id,
            "data_type": "BOOLEAN",
            "score_id": "score-1",
            "comment": "passed",
            "metadata": {"case_id": "tool-list-dir-notes"},
        }
    ]
    assert observer.score_trace("missing-turn", "score", 1.0) is False


@pytest.mark.asyncio
async def test_observer_can_capture_redacted_content_when_enabled() -> None:
    events = EventBus()
    client = FakeClient()
    LangfuseObserver(
        client,
        propagate_attributes=lambda **_: nullcontext(),
        settings=LangfuseObserverSettings(capture_content=True, max_text_length=4),
    ).install(events)

    await events.emit(TurnStarted("web:test", "turn-1", "req-1", "abcdef"))
    await events.emit(GenerationStarted(
        "web:test", "turn-1", 1, "main", "provider", "model", "chat_completions", 1, 0,
    ))
    await events.emit(GenerationCompleted(
        "web:test", "turn-1", 1, "main", "ok", 1, output_text="abcdef",
    ))
    await events.emit(ToolCallStarted(
        "web:test", "turn-1", "call-1", "list_dir", {"path": "notes"},
    ))
    await events.emit(ToolCallCompleted(
        "web:test", "turn-1", "call-1", "list_dir", "ok", "abcdef",
        duration_ms=1, result_kind="text", is_truncated=False,
    ))
    await events.emit(TurnFinished("web:test", "turn-1", "ok", duration_ms=2))

    root = client.roots[0]
    assert root.kwargs["input"] == {"message": "abcd...<truncated 2 chars>"}
    generation, tool = root.children
    assert generation.updates[-1]["output"]["text"] == "abcd...<truncated 2 chars>"
    assert tool.kwargs["input"] == {"path": "note...<truncated 1 chars>"}
    assert tool.updates[-1]["output"]["preview"] == "abcd...<truncated 2 chars>"
    assert root.updates[-1]["output"]["text"] == "abcd...<truncated 2 chars>"


@pytest.mark.asyncio
async def test_observer_close_ends_open_spans() -> None:
    events = EventBus()
    client = FakeClient()
    observer = LangfuseObserver(
        client,
        propagate_attributes=lambda **_: nullcontext(),
    ).install(events)

    await events.emit(TurnStarted("web:test", "turn-1", "req-1", "问题"))
    await events.emit(GenerationStarted(
        "web:test", "turn-1", 1, "main", "provider", "model", "chat_completions", 1, 0,
    ))
    await observer.close()

    root = client.roots[0]
    generation = root.children[0]
    assert generation.ended is True
    assert root.ended is True
    assert client.flushed is True
    assert client.shutdown_called is True


def test_factory_is_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGFUSE_ENABLED", raising=False)
    assert create_langfuse_observer_from_env(EventBus()) is None


@pytest.mark.asyncio
async def test_pipeline_emits_generation_events(tmp_path: Path) -> None:
    events = EventBus()
    seen: list[object] = []

    class Provider:
        provider_name = "test-provider"
        model = "test-model"
        wire_api = "chat_completions"

        async def chat(self, messages, tools=None, **kwargs):
            return LLMResponse(
                "回答",
                usage=ProviderUsage(
                    uncached_input_tokens=10,
                    cache_read_tokens=20,
                    cache_write_tokens=0,
                    output_tokens=5,
                    prompt_tokens_total=30,
                ),
            )

    events.on(GenerationStarted, lambda event: seen.append(event))
    events.on(GenerationCompleted, lambda event: seen.append(event))
    pipeline = Pipeline(
        Provider(),
        ToolRegistry(),
        events,
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace=str(tmp_path),
    )

    response = await pipeline._call_provider_observed(
        pipeline._provider,
        [{"role": "user", "content": "问题"}],
        [],
        session_key="web:test",
        turn_id="turn-1",
        iteration=1,
        attempt="main",
    )

    assert response.content == "回答"
    assert [type(event) for event in seen] == [GenerationStarted, GenerationCompleted]
    assert seen[1].uncached_input_tokens == 10
    assert seen[1].cache_read_tokens == 20
    assert seen[1].output_tokens == 5
    assert seen[1].usage_available is True


@pytest.mark.asyncio
async def test_agent_loop_emits_turn_finished(tmp_path: Path) -> None:
    class StubPipeline:
        async def process(self, message, *, turn_id):
            return PipelineResult("回答")

    bus = MessageBus()
    events = EventBus()
    sessions = SessionManager(tmp_path)
    finished: list[TurnFinished] = []
    events.on(TurnFinished, lambda event: finished.append(event))
    loop = AgentLoop(bus, events, StubPipeline(), sessions)
    try:
        await bus.publish_inbound(InboundMessage("web", "u", "c", "问题"))
        await loop.run_once()
        assert len(finished) == 1
        assert finished[0].status == "ok"
        assert finished[0].turn_id
    finally:
        await sessions.close()

@pytest.mark.asyncio
async def test_pipeline_uses_connection_name_when_provider_name_is_empty(tmp_path: Path) -> None:
    events = EventBus()
    seen: list[GenerationStarted] = []

    class Provider:
        provider_name = ""
        model = "proxied-model"
        wire_api = "chat_completions"

        async def chat(self, messages, tools=None, **kwargs):
            return LLMResponse("回答")

    events.on(GenerationStarted, lambda event: seen.append(event))
    pipeline = Pipeline(
        Provider(),
        ToolRegistry(),
        events,
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace=str(tmp_path),
    )

    await pipeline._call_provider_observed(
        pipeline._provider,
        [{"role": "user", "content": "问题"}],
        [],
        session_key="web:test",
        turn_id="turn-1",
        iteration=1,
        attempt="main",
        provider_label="opendesign",
    )

    assert seen[0].provider == "opendesign"
