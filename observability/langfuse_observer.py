"""Langfuse 可观测层：把 BeanAgent 生命周期事件映射为 Trace/Observation。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, Protocol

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

logger = logging.getLogger(__name__)


class Observation(Protocol):
    trace_id: str

    def start_observation(self, **kwargs: Any) -> "Observation": ...
    def update(self, **kwargs: Any) -> Any: ...
    def end(self) -> Any: ...


class LangfuseClient(Protocol):
    def start_observation(self, **kwargs: Any) -> Observation: ...
    def create_score(self, **kwargs: Any) -> None: ...
    def flush(self) -> None: ...
    def shutdown(self) -> None: ...


@dataclass(frozen=True, slots=True)
class LangfuseObserverSettings:
    capture_content: bool = False
    max_text_length: int = 2000
    environment: str | None = None
    release: str | None = None


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _session_id(session_key: str) -> str:
    # session_key 可能包含业务或用户信息，作为 Langfuse session_id 前先做稳定哈希。
    return "bean_" + hashlib.sha256(session_key.encode("utf-8")).hexdigest()[:32]


def _truncate(value: Any, limit: int) -> Any:
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + f"...<truncated {len(value) - limit} chars>"
    if isinstance(value, dict):
        return {str(key): _truncate(item, limit) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_truncate(item, limit) for item in value]
    return value


class LangfuseObserver:
    """监听 EventBus，并把一次 Turn 映射为一棵 Langfuse Trace。

    该观察者只做观测数据组装，不修改 Pipeline 的 Prompt、Session 或工具语义。
    观测失败由 EventBus 隔离，不能反向影响 Agent 主流程。
    """

    def __init__(
        self,
        client: LangfuseClient,
        *,
        propagate_attributes: Callable[..., Any] | None = None,
        settings: LangfuseObserverSettings | None = None,
    ) -> None:
        self._client = client
        self._propagate_attributes = propagate_attributes or (lambda **_: nullcontext())
        self._settings = settings or LangfuseObserverSettings()
        self._roots: dict[str, Observation] = {}
        self._generations: dict[tuple[str, int, str], Observation] = {}
        self._tools: dict[tuple[str, str], Observation] = {}
        self._usage: dict[str, dict[str, Any]] = {}
        self._turn_usage: dict[str, dict[str, int]] = {}
        self._turn_requests: dict[str, int] = {}
        self._turn_hits: dict[str, int] = {}
        self._turn_generation_count: dict[str, int] = {}
        self._turn_tool_ids: dict[str, set[str]] = {}
        self._turn_models: dict[str, set[str]] = {}
        self._turn_providers: dict[str, set[str]] = {}
        self._turn_wire_apis: dict[str, set[str]] = {}
        self._turn_endpoint_hosts: dict[str, set[str]] = {}
        self._turn_adapters: dict[str, set[str]] = {}
        self._turn_output_text: dict[str, str] = {}
        self._installed_handlers: list[tuple[type[object], Callable[[object], Any]]] = []
        # 评测 Runner 在 Turn 结束后需要按 turn_id 找到根 Trace；保留有限窗口，
        # 避免长期运行的服务因为历史映射无限增长。
        self._trace_ids: OrderedDict[str, str] = OrderedDict()
        self._next_trace_metadata: dict[str, Any] = {}
        self._next_trace_tags: list[str] = []
        self._closed = False

    def install(self, events: EventBus) -> "LangfuseObserver":
        subscriptions = (
            (TurnStarted, self.on_turn_started),
            (GenerationStarted, self.on_generation_started),
            (GenerationCompleted, self.on_generation_completed),
            (ToolCallStarted, self.on_tool_started),
            (ToolCallCompleted, self.on_tool_completed),
            (SessionUsageUpdated, self.on_usage_updated),
            (TurnFinished, self.on_turn_finished),
        )
        for event_type, handler in subscriptions:
            events.on(event_type, handler)
            self._installed_handlers.append((event_type, handler))
        return self

    def uninstall(self, events: EventBus) -> None:
        for event_type, handler in self._installed_handlers:
            events.off(event_type, handler)
        self._installed_handlers.clear()

    def configure_next_trace(
        self,
        *,
        metadata: Mapping[str, Any] | None = None,
        tags: Sequence[str] = (),
    ) -> None:
        """为下一次 Turn 注入评测维度和标签。

        Runner 在单条评测案例开始前调用；Turn 启动后立即消费，不污染后续调用。
        """

        self._next_trace_metadata = dict(metadata or {})
        self._next_trace_tags = [
            str(tag).strip() for tag in tags if str(tag).strip()
        ]

    def trace_id_for_turn(self, turn_id: str) -> str | None:
        """返回已创建 Trace 的 ID；未启用或尚未创建时返回空。"""

        return self._trace_ids.get(str(turn_id))

    def score_trace(
        self,
        turn_id: str,
        name: str,
        value: float | str,
        *,
        data_type: str | None = None,
        score_id: str | None = None,
        comment: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> bool:
        """把一条评测分数写到指定 Turn 的根 Trace。

        返回 False 表示当前 Turn 没有可用的 Trace ID；调用方应保留本地结果。
        """

        trace_id = self.trace_id_for_turn(turn_id)
        if trace_id is None:
            return False
        self._client.create_score(
            name=name,
            value=value,
            trace_id=trace_id,
            data_type=data_type,
            score_id=score_id,
            comment=comment,
            metadata=dict(metadata or {}),
        )
        return True

    def _remember_trace_id(self, turn_id: str, trace_id: object) -> None:
        value = str(trace_id or "").strip().lower()
        if len(value) != 32 or value == "0" * 32:
            return
        self._trace_ids[str(turn_id)] = value
        self._trace_ids.move_to_end(str(turn_id))
        while len(self._trace_ids) > 2048:
            self._trace_ids.popitem(last=False)

    def _trace_attributes(
        self,
        event: TurnStarted,
        *,
        metadata: Mapping[str, Any] | None = None,
        tags: Sequence[str] = (),
    ) -> Any:
        return self._propagate_attributes(
            session_id=_session_id(event.session_key),
            trace_name="beanagent.turn",
            metadata={
                "turn_id": event.turn_id,
                "request_id": event.request_id,
                **(dict(metadata or {})),
            },
            tags=list(tags) or None,
        )

    def _base_metadata(self, session_key: str, turn_id: str) -> dict[str, Any]:
        return {
            "session_id": _session_id(session_key),
            "turn_id": turn_id,
            "capture_content": self._settings.capture_content,
        }

    async def on_turn_started(self, event: TurnStarted) -> None:
        if self._closed:
            return
        input_data = None
        if self._settings.capture_content:
            input_data = {"message": _truncate(event.content, self._settings.max_text_length)}
        extra_metadata = self._next_trace_metadata
        extra_tags = self._next_trace_tags
        self._next_trace_metadata = {}
        self._next_trace_tags = []
        with self._trace_attributes(event, metadata=extra_metadata, tags=extra_tags):
            root = self._client.start_observation(
                name="beanagent.turn",
                as_type="agent",
                input=input_data,
                metadata={
                    **self._base_metadata(event.session_key, event.turn_id),
                    "request_id": event.request_id,
                    **extra_metadata,
                },
            )
        self._roots[event.turn_id] = root
        self._remember_trace_id(event.turn_id, getattr(root, "trace_id", ""))
        self._turn_usage[event.turn_id] = {
            "uncached": 0,
            "cache_read": 0,
            "cache_write": 0,
            "output": 0,
        }
        self._turn_requests[event.turn_id] = 0
        self._turn_hits[event.turn_id] = 0
        self._turn_generation_count[event.turn_id] = 0
        self._turn_tool_ids[event.turn_id] = set()
        self._turn_models[event.turn_id] = set()
        self._turn_providers[event.turn_id] = set()
        self._turn_wire_apis[event.turn_id] = set()
        self._turn_endpoint_hosts[event.turn_id] = set()
        self._turn_adapters[event.turn_id] = set()

    async def on_generation_started(self, event: GenerationStarted) -> None:
        root = self._roots.get(event.turn_id)
        if root is None:
            return
        self._turn_generation_count[event.turn_id] = (
            self._turn_generation_count.get(event.turn_id, 0) + 1
        )
        if event.model:
            self._turn_models.setdefault(event.turn_id, set()).add(event.model)
        if event.provider:
            self._turn_providers.setdefault(event.turn_id, set()).add(event.provider)
        if event.wire_api:
            self._turn_wire_apis.setdefault(event.turn_id, set()).add(event.wire_api)
        if event.endpoint_host:
            self._turn_endpoint_hosts.setdefault(event.turn_id, set()).add(event.endpoint_host)
        if event.adapter:
            self._turn_adapters.setdefault(event.turn_id, set()).add(event.adapter)
        generation = root.start_observation(
            name=f"llm.{event.iteration}.{event.attempt}",
            as_type="generation",
            model=event.model or None,
            metadata={
                **self._base_metadata(event.session_key, event.turn_id),
                "iteration": event.iteration,
                "attempt": event.attempt,
                "provider": event.provider,
                "wire_api": event.wire_api,
                "endpoint_host": event.endpoint_host,
                "adapter": event.adapter,
                "message_count": event.message_count,
                "tool_count": event.tool_count,
            },
        )
        self._generations[(event.turn_id, event.iteration, event.attempt)] = generation

    async def on_generation_completed(self, event: GenerationCompleted) -> None:
        generation = self._generations.pop((event.turn_id, event.iteration, event.attempt), None)
        if generation is None:
            return
        if event.usage_available and event.status == "ok":
            turn_usage = self._turn_usage.setdefault(event.turn_id, {
                "uncached": 0,
                "cache_read": 0,
                "cache_write": 0,
                "output": 0,
            })
            turn_usage["uncached"] += max(0, event.uncached_input_tokens)
            turn_usage["cache_read"] += max(0, event.cache_read_tokens)
            turn_usage["cache_write"] += max(0, event.cache_write_tokens)
            turn_usage["output"] += max(0, event.output_tokens)
            self._turn_requests[event.turn_id] = self._turn_requests.get(event.turn_id, 0) + 1
            if event.cache_read_tokens > 0:
                self._turn_hits[event.turn_id] = self._turn_hits.get(event.turn_id, 0) + 1
        output: dict[str, Any] = {"tool_names": list(event.tool_names)} if event.tool_names else {}
        if self._settings.capture_content and event.output_text:
            self._turn_output_text[event.turn_id] = event.output_text
            output["text"] = _truncate(event.output_text, self._settings.max_text_length)
        update: dict[str, Any] = {
            "output": output or None,
            "metadata": {
                **self._base_metadata(event.session_key, event.turn_id),
                "iteration": event.iteration,
                "attempt": event.attempt,
                "status": event.status,
                "duration_ms": event.duration_ms,
                **({"error": event.error} if event.error else {}),
            },
            "usage_details": {
                # Langfuse 把 cache read/write 作为独立 usage 桶；input 这里必须是
                # 未缓存输入，避免把 cache_read 同时算进 input 造成 total 重复。
                "input": event.uncached_input_tokens,
                "output": event.output_tokens,
                "cache_read_input_tokens": event.cache_read_tokens,
                "cache_creation_input_tokens": event.cache_write_tokens,
            },
        }
        if event.status != "ok":
            update["level"] = "ERROR"
        generation.update(**update)
        generation.end()

    async def on_tool_started(self, event: ToolCallStarted) -> None:
        root = self._roots.get(event.turn_id)
        if root is None:
            return
        self._turn_tool_ids.setdefault(event.turn_id, set()).add(event.call_id)
        input_data = None
        if self._settings.capture_content:
            input_data = _truncate(event.arguments, self._settings.max_text_length)
        tool = root.start_observation(
            name=f"tool.{event.tool_name}",
            as_type="tool",
            input=input_data,
            metadata={
                **self._base_metadata(event.session_key, event.turn_id),
                "call_id": event.call_id,
                "tool": event.tool_name,
            },
        )
        self._tools[(event.turn_id, event.call_id)] = tool

    async def on_tool_completed(self, event: ToolCallCompleted) -> None:
        tool = self._tools.pop((event.turn_id, event.call_id), None)
        if tool is None:
            return
        output: dict[str, Any] = {
            "status": event.status,
            "result_kind": event.result_kind,
            "is_truncated": event.is_truncated,
        }
        if self._settings.capture_content and event.result_preview:
            output["preview"] = _truncate(event.result_preview, self._settings.max_text_length)
        update: dict[str, Any] = {
            "output": output,
            "metadata": {
                **self._base_metadata(event.session_key, event.turn_id),
                "call_id": event.call_id,
                "tool": event.tool_name,
                "status": event.status,
                "duration_ms": event.duration_ms,
                "approval_wait_ms": event.approval_wait_ms,
                "execution_ms": event.execution_ms,
                **({"error_code": event.error_code} if event.error_code else {}),
            },
        }
        if event.status in {"error", "failed", "rejected", "cancelled"}:
            update["level"] = "ERROR"
        tool.update(**update)
        tool.end()

    async def on_usage_updated(self, event: SessionUsageUpdated) -> None:
        self._usage[event.turn_id] = {
            "total_uncached_input_tokens": event.total_uncached_input_tokens,
            "total_cache_read_tokens": event.total_cache_read_tokens,
            "total_cache_write_tokens": event.total_cache_write_tokens,
            "total_input_tokens": event.total_input_tokens,
            "total_output_tokens": event.total_output_tokens,
            "cache_hit_rate": event.cache_hit_rate,
            "request_hit_rate": event.request_hit_rate,
        }

    async def on_turn_finished(self, event: TurnFinished) -> None:
        root = self._roots.pop(event.turn_id, None)
        if root is None:
            return
        session_usage = self._usage.pop(event.turn_id, {})
        final_output_text = self._turn_output_text.pop(event.turn_id, "")
        turn_usage = self._turn_usage.pop(event.turn_id, {
            "uncached": 0,
            "cache_read": 0,
            "cache_write": 0,
            "output": 0,
        })
        total_input = (
            turn_usage["uncached"]
            + turn_usage["cache_read"]
            + turn_usage["cache_write"]
        )
        request_count = self._turn_requests.pop(event.turn_id, 0)
        hit_count = self._turn_hits.pop(event.turn_id, 0)
        generation_count = self._turn_generation_count.pop(event.turn_id, 0)
        tool_count = len(self._turn_tool_ids.pop(event.turn_id, set()))
        models = sorted(self._turn_models.pop(event.turn_id, set()))
        providers = sorted(self._turn_providers.pop(event.turn_id, set()))
        wire_apis = sorted(self._turn_wire_apis.pop(event.turn_id, set()))
        endpoint_hosts = sorted(self._turn_endpoint_hosts.pop(event.turn_id, set()))
        adapters = sorted(self._turn_adapters.pop(event.turn_id, set()))
        turn_metadata = {
            "total_uncached_input_tokens": turn_usage["uncached"],
            "total_cache_read_tokens": turn_usage["cache_read"],
            "total_cache_write_tokens": turn_usage["cache_write"],
            "total_input_tokens": total_input,
            "total_output_tokens": turn_usage["output"],
            "cache_hit_rate": (
                turn_usage["cache_read"] / total_input if total_input > 0 else None
            ),
            "request_hit_rate": (
                hit_count / request_count if request_count > 0 else None
            ),
            "generation_count": generation_count,
            "tool_call_count": tool_count,
            "models": models,
            "providers": providers,
            "wire_apis": wire_apis,
            "endpoint_hosts": endpoint_hosts,
            "adapters": adapters,
        }
        session_metadata = {
            "session_total_uncached_input_tokens": session_usage.get("total_uncached_input_tokens"),
            "session_total_cache_read_tokens": session_usage.get("total_cache_read_tokens"),
            "session_total_cache_write_tokens": session_usage.get("total_cache_write_tokens"),
            "session_total_input_tokens": session_usage.get("total_input_tokens"),
            "session_total_output_tokens": session_usage.get("total_output_tokens"),
            "session_cache_hit_rate": session_usage.get("cache_hit_rate"),
            "session_request_hit_rate": session_usage.get("request_hit_rate"),
        }
        root_output: dict[str, Any] = {
            "status": event.status,
            **({"reason": event.reason} if event.reason else {}),
        }
        if self._settings.capture_content and final_output_text:
            root_output["text"] = _truncate(final_output_text, self._settings.max_text_length)
        update: dict[str, Any] = {
            "output": root_output,
            "metadata": {
                **self._base_metadata(event.session_key, event.turn_id),
                "status": event.status,
                "duration_ms": event.duration_ms,
                **turn_metadata,
                **session_metadata,
            },
        }
        if event.status != "ok":
            update["level"] = "ERROR" if event.status == "error" else "WARNING"
        root.update(**update)
        root.end()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for (turn_id, iteration, attempt), generation in list(self._generations.items()):
            generation.update(
                metadata={
                    "status": "abandoned",
                    "turn_id": turn_id,
                    "iteration": iteration,
                    "attempt": attempt,
                },
                level="WARNING",
            )
            generation.end()
        self._generations.clear()
        for (turn_id, call_id), tool in list(self._tools.items()):
            tool.update(
                metadata={"status": "abandoned", "turn_id": turn_id, "call_id": call_id},
                level="WARNING",
            )
            tool.end()
        self._tools.clear()
        for turn_id, root in list(self._roots.items()):
            root.update(
                output={"status": "abandoned"},
                metadata={"turn_id": turn_id, "status": "abandoned"},
                level="WARNING",
            )
            root.end()
        self._roots.clear()
        self._usage.clear()
        self._turn_usage.clear()
        self._turn_requests.clear()
        self._turn_hits.clear()
        self._turn_generation_count.clear()
        self._turn_tool_ids.clear()
        self._turn_models.clear()
        self._turn_providers.clear()
        self._turn_wire_apis.clear()
        self._turn_endpoint_hosts.clear()
        self._turn_adapters.clear()
        self._turn_output_text.clear()
        await asyncio.to_thread(self._client.flush)
        await asyncio.to_thread(self._client.shutdown)


def create_langfuse_observer_from_env(events: EventBus) -> LangfuseObserver | None:
    """按环境变量创建并安装 Langfuse 观察者；默认完全关闭。"""

    if not _env_flag("LANGFUSE_ENABLED"):
        return None

    public_key = os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip()
    secret_key = os.environ.get("LANGFUSE_SECRET_KEY", "").strip()
    host = (
        os.environ.get("LANGFUSE_HOST", "").strip()
        or os.environ.get("LANGFUSE_BASE_URL", "").strip()
        or "http://localhost:3000"
    )
    if not public_key or not secret_key:
        logger.warning("Langfuse 已启用但缺少 LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY")
        return None

    from langfuse import Langfuse, propagate_attributes

    settings = LangfuseObserverSettings(
        capture_content=_env_flag("LANGFUSE_CAPTURE_CONTENT"),
        max_text_length=max(200, int(os.environ.get("LANGFUSE_MAX_TEXT_LENGTH", "2000"))),
        environment=os.environ.get("LANGFUSE_ENVIRONMENT", "").strip() or None,
        release=os.environ.get("LANGFUSE_RELEASE", "").strip() or None,
    )
    client = Langfuse(
        public_key=public_key,
        secret_key=secret_key,
        host=host,
        environment=settings.environment,
        release=settings.release,
    )
    observer = LangfuseObserver(
        client,
        propagate_attributes=propagate_attributes,
        settings=settings,
    ).install(events)
    logger.info("Langfuse 观测已启用 host=%s capture_content=%s", host, settings.capture_content)
    return observer


__all__ = [
    "LangfuseObserver",
    "LangfuseObserverSettings",
    "create_langfuse_observer_from_env",
]
