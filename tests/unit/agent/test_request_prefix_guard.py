"""最终 Provider 请求前缀与结构化缓存失效原因测试。"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agent.event_bus import EventBus
from agent.message_bus import InboundMessage
from agent.pipeline import Pipeline
from agent.prompt_assembler import MessageEnvelopeBuilder, PromptAssembler
from agent.prompt_block import SectionCache, SystemPromptBuilder, default_prompt_blocks
from agent.prompt_cache_log import PromptCacheLogWriter
from agent.provider import LLMResponse, ProviderRequestSnapshot
from agent.provider_cache import ProviderCachePolicy
from tools.base import Tool
from tools.registry import ToolRegistry


class SnapshotProvider:
    provider_name = "fake"
    model = "cache-model"
    wire_api = "chat_completions"
    context_window = 100_000
    max_tokens = 100

    def __init__(self) -> None:
        self.requests: list[ProviderRequestSnapshot] = []

    async def chat(self, messages, tools=None, on_request=None, **kwargs):
        cache_policy = kwargs.get("prompt_cache_policy")
        request = ProviderRequestSnapshot(
            protocol=self.wire_api,
            messages=tuple(deepcopy(messages)),
            tools=tuple(deepcopy(tools or [])),
            properties={
                "model": self.model,
                "max_tokens": self.max_tokens,
                "tool_choice": kwargs.get("tool_choice", "auto"),
                **(
                    cache_policy.safe_request_fields
                    if cache_policy is not None
                    else {}
                ),
            },
        )
        self.requests.append(request)
        if on_request is not None:
            on_request(request)
        return LLMResponse(
            "回答",
            cache_prompt_tokens=100,
            cache_hit_tokens=0,
        )


class GuardMemory:
    def __init__(self) -> None:
        self.generation = 0
        self.bean = "稳定人格"

    async def retrieve_for_turn(self, message):
        return "动态记忆"

    def prompt_snapshot(self, session_key: str):
        return SimpleNamespace(
            generation=self.generation,
            bean=self.bean,
            self_model="",
            long_term_memory="",
        )


class EchoTool(Tool):
    name = "echo"
    description = "回显"
    parameters = {"type": "object", "properties": {}}

    async def execute(self, **kwargs):
        return "echo"


class CachePolicyManager:
    def __init__(self, policy: ProviderCachePolicy) -> None:
        self.policy = policy

    async def acquire(self, metadata):
        return SimpleNamespace(
            provider=metadata["provider"],
            route=SimpleNamespace(prompt_cache_policy=self.policy),
        )

    async def release(self, lease):
        return None


def _pipeline(
    provider: SnapshotProvider,
    tmp_path: Path,
    *,
    history: list[dict[str, Any]],
    registry: ToolRegistry | None = None,
    memory: GuardMemory | None = None,
    provider_manager=None,
    reference_context_loader=None,
    reference_context_writer=None,
) -> Pipeline:
    async def load_history(
        session_key: str,
        limit: int | None,
    ) -> list[dict[str, Any]]:
        return deepcopy(history)

    return Pipeline(
        provider,
        registry or ToolRegistry(),
        EventBus(),
        PromptAssembler(
            SystemPromptBuilder(default_prompt_blocks(), SectionCache()),
            MessageEnvelopeBuilder(),
        ),
        workspace=str(tmp_path),
        memory=memory,
        history_loader=load_history,
        prompt_cache_log=PromptCacheLogWriter(tmp_path),
        provider_manager=provider_manager,
        reference_context_loader=reference_context_loader,
        reference_context_writer=reference_context_writer,
    )


def _reason_rows(tmp_path: Path) -> list[tuple[object, object]]:
    path = next((tmp_path / "logs" / "prompt-cache").glob("*.log"))
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    return [
        (row.get("epoch_id"), row.get("cache_invalidation_reason"))
        for row in rows
    ]


def _advance_history(
    history: list[dict[str, Any]],
    request: ProviderRequestSnapshot,
    answer: str,
) -> None:
    history[:] = [
        *deepcopy(list(request.messages[1:])),
        {"role": "assistant", "content": answer},
    ]


@pytest.mark.asyncio
async def test_pipeline_logs_history_shortened_for_final_provider_prefix(
    tmp_path: Path,
) -> None:
    history = [
        {"role": "assistant", "content": "第一段"},
        {"role": "assistant", "content": "第二段"},
    ]
    storage: dict[str, dict[str, Any]] = {}

    async def save_reference(session_key: str, value: dict[str, Any]):
        storage[session_key] = deepcopy(value)
        return value

    provider = SnapshotProvider()
    pipeline = _pipeline(
        provider,
        tmp_path,
        history=history,
        memory=GuardMemory(),
        reference_context_writer=save_reference,
    )

    await pipeline.process(
        InboundMessage("web", "u", "prefix", "第一问"),
        turn_id="prefix-1",
    )
    history[:] = [history[0]]
    await pipeline.process(
        InboundMessage("web", "u", "prefix", "第二问"),
        turn_id="prefix-2",
    )

    assert len(provider.requests) == 3
    rebuilt_request = provider.requests[-1]
    assert len(provider.requests[0].messages) > len(rebuilt_request.messages)
    assert rebuilt_request.messages[:2] == provider.requests[0].messages[:2]
    second_frames = [
        item["content"]
        for item in rebuilt_request.messages
        if (
            item.get("role") == "user"
            and str(item.get("content") or "").startswith(
                '<system-reminder data-system-context-frame="true">'
            )
        )
    ]
    assert len(second_frames) == 1
    assert storage["web:prefix"]["history_prefix_count"] == (
        len(rebuilt_request.messages) - 1
    )
    first_epoch, first_reason = _reason_rows(tmp_path)[0]
    second_epoch, second_reason = _reason_rows(tmp_path)[1]
    assert first_reason == "initial"
    assert second_reason == "history_shortened"
    assert first_epoch != second_epoch


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("change", "expected_reason"),
    [
        ("model", "model_changed"),
        ("protocol", "protocol_changed"),
        ("tools", "tools_changed"),
        ("stable_prefix", "stable_prefix_changed"),
        ("generation", "generation_changed"),
        ("cache_policy", "cache_policy_changed"),
        ("options", "request_options_changed"),
        ("input", "input_mismatch"),
    ],
)
async def test_pipeline_classifies_final_request_domain_invalidation(
    tmp_path: Path,
    change: str,
    expected_reason: str,
) -> None:
    history = [{"role": "assistant", "content": "稳定历史"}]
    registry = ToolRegistry()
    memory = GuardMemory()
    provider = SnapshotProvider()
    policy = ProviderCachePolicy(
        protocol="chat_completions",
        cache_key="key-a",
        request_fields={"prompt_cache_key": "key-a"},
    )
    manager = CachePolicyManager(policy)
    pipeline = _pipeline(
        provider,
        tmp_path,
        history=history,
        registry=registry,
        memory=memory,
        provider_manager=manager,
    )
    message_metadata = {"model_route": {"provider": provider}}

    await pipeline.process(
        InboundMessage(
            "web",
            "u",
            f"domain-{change}",
            "第一问",
            metadata=message_metadata,
        ),
        turn_id=f"domain-{change}-1",
    )

    if change == "model":
        provider.model = "other-model"
    elif change == "protocol":
        provider.wire_api = "responses"
    elif change == "tools":
        registry.register(EchoTool(), always_on=True)
    elif change == "stable_prefix":
        memory.bean = "变更人格"
    elif change == "generation":
        memory.generation = 1
    elif change == "cache_policy":
        manager.policy = ProviderCachePolicy(
            protocol="chat_completions",
            cache_key="key-b",
            request_fields={"prompt_cache_key": "key-b"},
        )
    elif change == "options":
        provider.max_tokens = 120
    elif change == "input":
        history[0]["content"] = "被改写的历史"

    await pipeline.process(
        InboundMessage(
            "web",
            "u",
            f"domain-{change}",
            "第二问",
            metadata=message_metadata,
        ),
        turn_id=f"domain-{change}-2",
    )

    _, reason = _reason_rows(tmp_path)[1]
    assert reason == expected_reason
    assert len(provider.requests) == (
        3 if change in {"cache_policy", "options", "input"} else 2
    )


@pytest.mark.asyncio
async def test_pipeline_marks_missing_persisted_reference_as_baseline_missing(
    tmp_path: Path,
) -> None:
    history = [{"role": "assistant", "content": "稳定历史"}]
    provider = SnapshotProvider()

    async def load_reference(session_key: str):
        return None

    pipeline = _pipeline(
        provider,
        tmp_path,
        history=history,
        reference_context_loader=load_reference,
    )

    await pipeline.process(
        InboundMessage("web", "u", "reference-missing", "问题"),
        turn_id="reference-missing-1",
    )

    _, reason = _reason_rows(tmp_path)[0]
    assert reason == "reference_missing"


@pytest.mark.asyncio
async def test_restart_restores_final_request_prefix_guard_state(
    tmp_path: Path,
) -> None:
    storage: dict[str, dict[str, Any]] = {}
    history: list[dict[str, Any]] = []

    async def load_reference(session_key: str):
        value = storage.get(session_key)
        return deepcopy(value) if value is not None else None

    async def save_reference(session_key: str, value: dict[str, Any]):
        storage[session_key] = deepcopy(value)
        return value

    first_provider = SnapshotProvider()
    first_pipeline = _pipeline(
        first_provider,
        tmp_path,
        history=history,
        reference_context_loader=load_reference,
        reference_context_writer=save_reference,
    )
    await first_pipeline.process(
        InboundMessage("web", "u", "guard-restart", "第一问"),
        turn_id="guard-restart-1",
    )
    first_epoch, _ = _reason_rows(tmp_path)[0]
    assert storage["web:guard-restart"]["request_guard"]["epoch_id"] == first_epoch
    _advance_history(history, first_provider.requests[0], "回答")

    second_provider = SnapshotProvider()
    second_pipeline = _pipeline(
        second_provider,
        tmp_path,
        history=history,
        reference_context_loader=load_reference,
        reference_context_writer=save_reference,
    )
    await second_pipeline.process(
        InboundMessage("web", "u", "guard-restart", "第二问"),
        turn_id="guard-restart-2",
    )

    second_epoch, second_reason = _reason_rows(tmp_path)[1]
    assert second_reason is None
    assert second_epoch == first_epoch
    assert second_provider.requests[0].messages[:len(first_provider.requests[0].messages)] == (
        first_provider.requests[0].messages
    )
    request_guard = storage["web:guard-restart"]["request_guard"]
    assert all(
        len(fingerprint) == 64
        for fingerprint in request_guard["message_fingerprints"]
    )
    assert "第一问" not in json.dumps(request_guard, ensure_ascii=False)


@pytest.mark.asyncio
async def test_reference_without_request_guard_forces_full_snapshot(
    tmp_path: Path,
) -> None:
    storage: dict[str, dict[str, Any]] = {}
    history: list[dict[str, Any]] = []

    async def load_reference(session_key: str):
        value = storage.get(session_key)
        return deepcopy(value) if value is not None else None

    async def save_reference(session_key: str, value: dict[str, Any]):
        storage[session_key] = deepcopy(value)
        return value

    first_provider = SnapshotProvider()
    first_pipeline = _pipeline(
        first_provider,
        tmp_path,
        history=history,
        memory=GuardMemory(),
        reference_context_loader=load_reference,
        reference_context_writer=save_reference,
    )
    await first_pipeline.process(
        InboundMessage("web", "u", "guard-legacy", "第一问"),
        turn_id="guard-legacy-1",
    )
    storage["web:guard-legacy"].pop("request_guard")
    _advance_history(history, first_provider.requests[0], "回答")

    second_provider = SnapshotProvider()
    second_pipeline = _pipeline(
        second_provider,
        tmp_path,
        history=history,
        memory=GuardMemory(),
        reference_context_loader=load_reference,
        reference_context_writer=save_reference,
    )
    await second_pipeline.process(
        InboundMessage("web", "u", "guard-legacy", "第二问"),
        turn_id="guard-legacy-2",
    )

    _, reason = _reason_rows(tmp_path)[1]
    assert reason == "reference_missing"
    second_frames = [
        item
        for item in second_provider.requests[0].messages
        if (
            item.get("role") == "user"
            and str(item.get("content") or "").startswith(
                '<system-reminder data-system-context-frame="true">'
            )
        )
    ]
    assert len(second_frames) == 2


@pytest.mark.asyncio
async def test_pipeline_marks_expired_durable_prefix_as_cache_expired(
    tmp_path: Path,
) -> None:
    storage: dict[str, dict[str, Any]] = {}
    history: list[dict[str, Any]] = []
    policy = ProviderCachePolicy(
        protocol="chat_completions",
        retention="1h",
        request_fields={"prompt_cache_retention": "1h"},
    )

    async def load_reference(session_key: str):
        value = storage.get(session_key)
        return deepcopy(value) if value is not None else None

    async def save_reference(session_key: str, value: dict[str, Any]):
        storage[session_key] = deepcopy(value)
        return value

    first_provider = SnapshotProvider()
    first_pipeline = _pipeline(
        first_provider,
        tmp_path,
        history=history,
        provider_manager=CachePolicyManager(policy),
        reference_context_loader=load_reference,
        reference_context_writer=save_reference,
    )
    message_metadata = {"model_route": {"provider": first_provider}}
    await first_pipeline.process(
        InboundMessage(
            "web",
            "u",
            "guard-expired",
            "第一问",
            metadata=message_metadata,
        ),
        turn_id="guard-expired-1",
    )
    storage["web:guard-expired"]["request_guard"]["expires_at"] = 1.0
    _advance_history(history, first_provider.requests[0], "回答")

    second_provider = SnapshotProvider()
    second_pipeline = _pipeline(
        second_provider,
        tmp_path,
        history=history,
        provider_manager=CachePolicyManager(policy),
        reference_context_loader=load_reference,
        reference_context_writer=save_reference,
    )
    await second_pipeline.process(
        InboundMessage(
            "web",
            "u",
            "guard-expired",
            "第二问",
            metadata={"model_route": {"provider": second_provider}},
        ),
        turn_id="guard-expired-2",
    )

    _, reason = _reason_rows(tmp_path)[1]
    assert reason == "cache_expired"


@pytest.mark.asyncio
async def test_pipeline_rebuilds_when_provider_sequence_inserted_in_middle(
    tmp_path: Path,
) -> None:
    history = [{"role": "assistant", "content": "第一段"}]
    provider = SnapshotProvider()
    pipeline = _pipeline(
        provider,
        tmp_path,
        history=history,
        memory=GuardMemory(),
    )

    await pipeline.process(
        InboundMessage("web", "u", "guard-insert", "第一问"),
        turn_id="guard-insert-1",
    )
    history[:] = [
        {"role": "assistant", "content": "插入段"},
        {"role": "assistant", "content": "第一段"},
    ]
    await pipeline.process(
        InboundMessage("web", "u", "guard-insert", "第二问"),
        turn_id="guard-insert-2",
    )

    assert len(provider.requests) == 3
    _, reason = _reason_rows(tmp_path)[1]
    assert reason == "input_mismatch"
