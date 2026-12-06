"""记忆检索、Prompt 组装、LLM ReAct 与工具执行流水线。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from copy import deepcopy
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any, Protocol
from zoneinfo import ZoneInfo

from agent.attachment_content import build_current_user_content
from agent.context_snapshot import (
    ContextSnapshot,
    ContextSnapshotTracker,
    ReferenceContext,
    decode_reference_context,
    encode_reference_context,
    reference_history_matches,
)
from agent.context_budget import (
    estimate_payload_breakdown,
    estimate_payload_tokens,
    hard_input_limit,
    should_compact,
    soft_limit_tokens,
)
from agent.event_bus import (
    ContextCompactionCompleted,
    ContextCompactionFailed,
    ContextCompactionStarted,
    ContextUsageUpdated,
    GenerationCompleted,
    GenerationStarted,
    EventBus,
    SessionUsageUpdated,
    StreamDeltaReady,
    TurnPresentationUpdated,
    ToolCallCompleted,
    ToolCallStarted,
)
from agent.message_bus import InboundMessage, PipelineResult
from agent.prompt_assembler import (
    PreparedPrompt,
    PromptAssembler,
    build_context_frame_content,
)
from agent.prompt_block import PromptSectionRender, TurnContext
from agent.prompt_cache_diagnostics import (
    CacheInvalidationReason,
    PromptCacheDiagnostics,
    PromptCacheRequestDiagnostics,
    RequestPrefixGuardInput,
    canonical_header_hash,
)
from agent.prompt_cache_log import PromptCacheLogWriter
from agent.provider import (
    ContextLengthError,
    LLMResponse,
    ProviderRequestSnapshot,
    ProviderUsage,
    RequestPrefixGuardRejected,
    WireProtocolError,
    WireTransportError,
)
from agent.provider_cache import ProviderCachePolicy
from agent.skills import SkillSnapshotView, SkillsLoader, collect_skill_mentions
from agent.tool_projection import (
    project_result_preview,
    project_tool_arguments,
    project_tool_chain,
)
from agent.tool_runtime import ToolRuntimeView
from agent.tool_schema_plan import (
    ToolSchemaMode,
    ToolSchemaPlan,
    ToolSchemaPlanner,
    ToolSchemaPolicy,
    serialize_tool_schemas,
)
from agent.turn_presentation import TurnPresentation
from sandbox.guard import SandboxGuard
from session.store import NewSessionEvent, NewSurfaceEvent
from tools.base import ToolResult, normalize_tool_result
from tools.registry import ToolRegistry
from tools.runtime import append_tool_result
from tools.tool_dispatch import (
    TOOL_DISPATCH_NAME,
    resolve_dispatch_arguments,
)


class ProviderApi(Protocol):
    async def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, **kwargs: Any) -> LLMResponse: ...


class ProviderLeaseApi(Protocol):
    provider: ProviderApi
    route: Any


class ProviderManagerApi(Protocol):
    async def acquire(self, metadata: dict[str, Any]) -> ProviderLeaseApi: ...
    async def release(self, lease: ProviderLeaseApi) -> None: ...


HistoryLoader = Callable[[str, int | None], Awaitable[list[dict[str, Any]]]]
SurfaceLoader = Callable[[str], Awaitable[list[dict[str, Any]]]]
SurfaceAppender = Callable[[NewSurfaceEvent], Awaitable[dict[str, Any]]]
SessionEventAppender = Callable[[NewSessionEvent], Awaitable[dict[str, Any]]]
ContextCompactor = Callable[..., Awaitable[bool]]
ContextUsageLoader = Callable[[str], Awaitable[dict[str, Any] | None]]
ContextUsageWriter = Callable[[str, dict[str, Any]], Awaitable[None]]
SessionUsageWriter = Callable[[str, str, int, dict[str, Any]], Awaitable[dict[str, Any]]]
WorkspaceLoader = Callable[[str], Awaitable[str | None]]
SkillSnapshotLoader = Callable[[str], Awaitable[dict[str, Any] | None]]
SkillSnapshotWriter = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any] | None]]
McpToolNamesLoader = Callable[[str], Awaitable[set[str]]]
ReferenceContextLoader = Callable[[str], Awaitable[dict[str, Any] | None]]
ReferenceContextWriter = Callable[[str, dict[str, Any]], Awaitable[Any]]

logger = logging.getLogger(__name__)

_LOCAL_TZ = ZoneInfo("Asia/Shanghai")
_SUMMARY_MAX_TOKENS = 512
_INCOMPLETE_SUMMARY_PROMPT = """当前任务需要先暂停继续调用工具，请直接输出给用户看的中文阶段性回复。
必须基于已有上下文，不要编造结果。
必须包含四点：
1) 已经使用了哪些工具或操作，以及拿到了什么关键信息；
2) 当前已经做到哪一步；
3) 还缺什么信息或步骤；
4) 如果继续，下一步会怎么做。
可以提到工具名称和关键结果，但不要暴露 tool_call_id、schema、内部 prompt 或原始参数 JSON。
禁止输出"已达到最大迭代次数"这类模板句；不要输出 JSON。"""


def _elapsed_monotonic_ms(started_monotonic: float) -> int:
    """用单调时钟计算工具耗时，避免系统时间回拨造成负数。"""

    return max(0, int(round((time.perf_counter() - started_monotonic) * 1000)))


def _duration_value(value: object) -> int | None:
    """归一化可选耗时字段；非法/负数不进入工具事件。"""

    if value is None or isinstance(value, bool):
        return None
    try:
        number = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None


def _classify_tool_result(
    result: ToolResult,
    *,
    restricted: bool = False,
) -> tuple[str, str | None, int | None]:
    """从统一结果摘要提取终态，避免把结构化错误当成成功。"""

    if restricted:
        return "error", "sandbox_mcp_restricted", None
    text = str(result.text or "").strip()
    error_code: str | None = None
    exit_code: int | None = None
    interrupted = False
    try:
        payload = json.loads(text) if text.startswith("{") else None
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict):
        raw_exit = payload.get("exit_code")
        try:
            exit_code = int(raw_exit) if raw_exit is not None else None
        except (TypeError, ValueError):
            exit_code = None
        interrupted = bool(payload.get("interrupted"))
        if payload.get("error") not in (None, ""):
            error_code = "tool_error"
        if exit_code not in (None, 0):
            error_code = error_code or "tool_exit_nonzero"
        if interrupted:
            error_code = error_code or "tool_interrupted"
    if error_code is None and text.startswith((
        "工具执行出错:", "工具执行出错：", "工具 '",
        "错误:", "错误：", "失败:", "失败：",
    )):
        error_code = "tool_error"
    if interrupted:
        return "interrupted", error_code, exit_code
    return ("error" if error_code else "ok"), error_code, exit_code


def _group_duration_ms(calls: object) -> int | None:
    """按最早开始到最晚结束计算并行工具组墙钟耗时。"""

    if not isinstance(calls, list):
        return None
    starts: list[datetime] = []
    ends: list[datetime] = []
    for call in calls:
        if not isinstance(call, dict):
            continue
        started = _parse_iso_datetime(call.get("started_at"))
        ended = _parse_iso_datetime(call.get("ended_at"))
        if started is not None:
            starts.append(started)
        if ended is not None:
            ends.append(ended)
    if not starts or not ends:
        return None
    # 旧历史可能没有时区，而新事件统一使用带时区的 ISO 时间。先归一化到
    # 同一时区再计算，避免 aware/naive 相减直接抛 TypeError 让 UI 组摘要失败。
    normalized_starts = [_as_local_datetime(value) for value in starts]
    normalized_ends = [_as_local_datetime(value) for value in ends]
    return max(0, int(round((max(normalized_ends) - min(normalized_starts)).total_seconds() * 1000)))


def _parse_iso_datetime(value: object) -> datetime | None:
    try:
        text = str(value or "").strip()
        return datetime.fromisoformat(text) if text else None
    except (TypeError, ValueError):
        return None


def _as_local_datetime(value: datetime) -> datetime:
    """把历史中的 naive 时间按本地时区解释，避免混合时区计算异常。"""

    if value.tzinfo is None:
        return value.replace(tzinfo=_LOCAL_TZ)
    return value.astimezone(_LOCAL_TZ)


class Pipeline:
    """执行单个 Turn 的纯推理部分，不负责 Session 持久化或最终出站。"""

    def __init__(
        self,
        provider: ProviderApi,
        tools: ToolRegistry,
        event_bus: EventBus,
        assembler: PromptAssembler,
        *,
        workspace: str,
        memory: Any | None = None,
        skills: SkillsLoader | None = None,
        prompt_cache_log: PromptCacheLogWriter | None = None,
        history_loader: HistoryLoader | None = None,
        surface_loader: SurfaceLoader | None = None,
        surface_appender: SurfaceAppender | None = None,
        event_appender: SessionEventAppender | None = None,
        context_compactor: ContextCompactor | None = None,
        context_usage_loader: ContextUsageLoader | None = None,
        context_usage_writer: ContextUsageWriter | None = None,
        session_usage_writer: SessionUsageWriter | None = None,
        max_iterations: int = 10,
        multimodal: bool = True,
        vl_available: bool = False,
        sandbox_guard: SandboxGuard | None = None,
        provider_manager: ProviderManagerApi | None = None,
        workspace_loader: WorkspaceLoader | None = None,
        skill_snapshot_loader: SkillSnapshotLoader | None = None,
        skill_snapshot_writer: SkillSnapshotWriter | None = None,
        mcp_tool_names_loader: McpToolNamesLoader | None = None,
        shell_environment_loader: Callable[[str], Awaitable[str]] | None = None,
        reference_context_loader: ReferenceContextLoader | None = None,
        reference_context_writer: ReferenceContextWriter | None = None,
    ) -> None:
        self._provider = provider
        self._tools = tools
        self._events = event_bus
        self._assembler = assembler
        self._workspace = workspace
        self._memory = memory
        self._skills = skills
        self._prompt_cache_log = prompt_cache_log
        # 诊断锚点按会话隔离；它只保存消息指纹，不保存 Prompt 正文。
        self._prompt_cache_diagnostics = PromptCacheDiagnostics()
        self._history_loader = history_loader
        self._surface_loader = surface_loader
        self._surface_appender = surface_appender
        self._event_appender = event_appender
        self._context_compactor = context_compactor
        self._context_usage_loader = context_usage_loader
        self._context_usage_writer = context_usage_writer
        self._session_usage_writer = session_usage_writer
        self._max_iterations = max(1, int(max_iterations))
        # 图片能力在应用组装时确定，Turn 内只读取这份稳定快照。纯文本主模型不能
        # 接收 image_url；独立 VL 可用时则由现有 ReAct 工具链负责真正读图。
        self._multimodal = bool(multimodal)
        self._vl_available = bool(vl_available)
        self._sandbox_guard = sandbox_guard
        self._provider_manager = provider_manager
        self._workspace_loader = workspace_loader
        self._skill_snapshot_loader = skill_snapshot_loader
        self._skill_snapshot_writer = skill_snapshot_writer
        self._mcp_tool_names_loader = mcp_tool_names_loader
        self._shell_environment_loader = shell_environment_loader
        self._reference_context_loader = reference_context_loader
        self._reference_context_writer = reference_context_writer
        # 中断快照只服务于当前进程内的停止/续跑语义，不进入 Session 或长期记忆。
        self._interrupt_snapshots: dict[str, dict[str, Any]] = {}
        # 工具起点的单调时钟只保存在进程内，用于取消/异常时补算终态耗时；
        # 不把不可序列化的时钟值泄漏到运行快照或历史消息。
        self._tool_monotonic_starts: dict[str, dict[str, float]] = {}
        # 只保存每个会话最近一次供应商 usage 锚点；完整快照由 SessionStore
        # 持久化，进程重启或 WebSocket 重连都不会依赖这份内存缓存。
        self._context_measurements: dict[str, dict[str, Any]] = {}
        self._tool_schema_epochs: dict[str, dict[str, Any]] = {}
        # compaction 后最多两个普通主请求仍归入恢复窗口，避免只标记首轮。
        self._post_compaction_recovery_remaining: dict[str, int] = {}
        # 同一 Provider 请求可能先由 usage 回调、再由响应重复上报；
        # 元数据只计算一次，避免恢复窗口被重复扣减。
        self._usage_trajectory_metadata_cache: dict[
            tuple[str, str, int, str],
            dict[str, Any],
        ] = {}
        self._usage_request_attempts: dict[
            tuple[str, str, int],
            int,
        ] = {}
        self._context_snapshots = ContextSnapshotTracker()
        self._shell_environment_baselines: dict[str, str] = {}

    async def refresh_skill_snapshot(self, session_key: str) -> dict[str, Any] | None:
        """按会话绑定项目立即生成新快照，供设置页主动刷新使用。"""

        loader = await self._resolve_workspace_skills(session_key)
        if loader is None or self._skill_snapshot_writer is None:
            return None
        snapshot = loader.create_snapshot()
        await self._skill_snapshot_writer(session_key, snapshot)
        return snapshot

    def _remember_tool_schema_plan(
        self,
        session_key: str,
        plan: ToolSchemaPlan,
    ) -> None:
        """在进程内延续 schema 代际，避免 A→B→A 复用同一 Epoch 标识。"""

        self._tool_schema_epochs[session_key] = {
            "protocol": plan.protocol,
            "schema_hash": plan.schema_hash,
            "schema_epoch": plan.schema_epoch,
            "cache_epoch_id": plan.cache_epoch_id,
        }

    def _prepare_context_projection(
        self,
        *,
        session_key: str,
        context: TurnContext,
    ) -> tuple[
        PreparedPrompt,
        int,
        list[PromptSectionRender],
        list[PromptSectionRender],
    ]:
        """统一计算待提交快照与本次需要发送的动态 section。"""

        prepared = self._assembler.prepare(turn_ctx=context)
        generation = int(
            getattr(context.memory_snapshot, "generation", 0) or 0
        )
        dynamic_sections = prepared.dynamic_sections
        delta = self._context_snapshots.resolve(
            session_key=session_key,
            generation=generation,
            sections=dynamic_sections,
        )
        return (
            prepared,
            generation,
            delta.prompt_sections(),
            dynamic_sections,
        )

    async def _load_valid_reference_context(
        self,
        *,
        session_key: str,
        generation: int,
        history: list[dict[str, Any]],
    ) -> tuple[ReferenceContext | None, CacheInvalidationReason | None]:
        """恢复前验证会话、generation 和 history 锚点，失败即清空增量基线。"""

        loader = self._reference_context_loader
        if loader is None:
            return None, None
        try:
            payload = await loader(session_key)
        except Exception as error:
            logger.warning(
                "读取 Reference Context 失败 session=%s error=%s",
                session_key,
                error,
            )
            self._context_snapshots.clear(session_key)
            self._prompt_cache_diagnostics.reset(session_key)
            return None, CacheInvalidationReason.REFERENCE_MISSING
        reference, reason = decode_reference_context(
            payload,
            session_key=session_key,
        )
        if reference is None:
            self._context_snapshots.clear(session_key)
            self._prompt_cache_diagnostics.reset(session_key)
            if payload is not None:
                logger.warning(
                    "Reference Context 不可用 session=%s reason=%s",
                    session_key,
                    reason,
                )
            return None, CacheInvalidationReason.REFERENCE_MISSING
        if reference.generation != generation:
            self._context_snapshots.clear(session_key)
            self._prompt_cache_diagnostics.reset(session_key)
            return None, CacheInvalidationReason.GENERATION_CHANGED
        matches, history_reason = reference_history_matches(
            reference,
            history,
        )
        if not matches:
            self._context_snapshots.clear(session_key)
            self._prompt_cache_diagnostics.reset(session_key)
            logger.info(
                "Reference Context 历史不可复用 session=%s reason=%s",
                session_key,
                history_reason,
            )
            return (
                None,
                (
                    CacheInvalidationReason.HISTORY_SHORTENED
                    if history_reason == "history_shortened"
                    else CacheInvalidationReason.INPUT_MISMATCH
                ),
            )
        guard_restored = self._prompt_cache_diagnostics.restore_state(
            session_key,
            reference.request_guard,
        )
        if not guard_restored:
            self._context_snapshots.clear(session_key)
            logger.warning(
                "Reference Context 缺少请求前缀锚点 session=%s",
                session_key,
            )
            return None, CacheInvalidationReason.REFERENCE_MISSING
        self._context_snapshots.restore(reference.snapshot)
        self._shell_environment_baselines[session_key] = (
            reference.shell_environment_baseline
        )
        return reference, None

    def _restore_reference_tool_schema(
        self,
        *,
        session_key: str,
        reference: ReferenceContext | None,
        planner: ToolSchemaPlanner,
    ) -> None:
        if reference is None or not reference.tool_schema:
            return
        saved = reference.tool_schema
        try:
            saved_epoch = max(0, int(saved.get("schema_epoch") or 0))
        except (TypeError, ValueError):
            return
        current = planner.current
        if (
            str(saved.get("protocol") or "") == current.protocol
            and str(saved.get("schema_hash") or "") == current.schema_hash
        ):
            # 协议和完整 schema 指纹一致时才能延续同一 Schema/Cache Epoch；
            # 任一变化都必须显式换代，不能继续复用旧缓存域。
            restored = planner.restore(
                schema_epoch=saved_epoch,
                cache_epoch_id=str(saved.get("cache_epoch") or ""),
            )
        else:
            restored = planner.restore(
                schema_epoch=saved_epoch + 1,
                cache_epoch_id="",
            )
        self._remember_tool_schema_plan(session_key, restored)

    def _context_cache_domain(
        self,
        *,
        provider: ProviderApi,
        prepared: PreparedPrompt,
        tool_schema_plan: ToolSchemaPlan | None = None,
    ) -> dict[str, Any]:
        stable_text = "\n\n---\n\n".join(
            section.content
            for section in prepared.stable_sections
        )
        return {
            "provider": str(getattr(provider, "provider_name", "") or ""),
            "model": str(getattr(provider, "model", "") or ""),
            "wire_api": str(getattr(provider, "wire_api", "") or ""),
            "stable_prefix_hash": hashlib.sha256(
                stable_text.encode("utf-8")
            ).hexdigest(),
            "tool_schema_hash": (
                tool_schema_plan.schema_hash
                if tool_schema_plan is not None
                else ""
            ),
        }

    async def _persist_reference_context(
        self,
        *,
        session_key: str,
        snapshot: ContextSnapshot,
        history_anchor: list[dict[str, Any]],
        shell_environment_baseline: str,
        tool_schema: dict[str, Any],
        cache_domain: dict[str, Any],
        request_guard: dict[str, Any],
    ) -> None:
        writer = self._reference_context_writer
        if writer is None:
            return
        payload = encode_reference_context(
            snapshot=snapshot,
            history_messages=history_anchor,
            shell_environment_baseline=shell_environment_baseline,
            tool_schema=tool_schema,
            cache_domain=cache_domain,
            request_guard=request_guard,
        )
        try:
            await writer(session_key, payload)
        except Exception as error:
            # 持久化失败只让下次恢复回退完整快照，不能破坏已经成功的请求。
            logger.warning(
                "写入 Reference Context 失败 session=%s error=%s",
                session_key,
                error,
            )

    async def _resolve_workspace_skills(self, session_key: str) -> SkillsLoader | None:
        if self._skills is None:
            return None
        workspace_path = None
        if self._workspace_loader is not None:
            workspace_path = await self._workspace_loader(session_key)
        if workspace_path:
            return self._skills.for_workspace(workspace_path)
        return self._skills

    async def _resolve_turn_skills(
        self,
        session_key: str,
    ) -> tuple[SkillsLoader | SkillSnapshotView | None, str]:
        """解析项目索引并固定会话快照；无快照回调时保持旧测试/调用方语义。"""

        loader = await self._resolve_workspace_skills(session_key)
        if loader is None:
            return None, self._workspace
        if self._skill_snapshot_loader is None or self._skill_snapshot_writer is None:
            return loader, str(loader.workspace)
        snapshot = await self._skill_snapshot_loader(session_key)
        if snapshot is None:
            snapshot = loader.create_snapshot()
            await self._skill_snapshot_writer(session_key, snapshot)
        return SkillsLoader.from_snapshot(snapshot), str(loader.workspace)

    async def process(self, message: InboundMessage, *, turn_id: str) -> PipelineResult:
        route = message.metadata.get("model_route")
        if self._provider_manager is None or not isinstance(route, dict):
            return await self._process_with_provider(message, turn_id=turn_id, provider=self._provider)
        lease = await self._provider_manager.acquire(route)
        try:
            lease_route = getattr(lease, "route", None)
            cache_policy = getattr(lease_route, "prompt_cache_policy", None)
            tool_schema_policy = getattr(lease_route, "tool_schema_policy", None)
            # 中转/聚合连接可能没有单独的 provider 标识；connection_name 仍然
            # 是稳定的观测维度，可作为 provider 缺失时的回退值。
            provider_label = str(getattr(lease_route, "connection_name", "") or "")
            return await self._process_with_provider(
                message,
                turn_id=turn_id,
                provider=lease.provider,
                prompt_cache_policy=cache_policy,
                tool_schema_policy=tool_schema_policy,
                provider_label=provider_label,
            )
        finally:
            await self._provider_manager.release(lease)

    async def _call_provider_observed(
        self,
        provider: ProviderApi,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        session_key: str,
        turn_id: str,
        iteration: int,
        attempt: str,
        provider_label: str = "",
        **kwargs: Any,
    ) -> LLMResponse:
        """包装一次 Provider 请求，并发出不阻塞主链的观测事件。"""

        await self._events.emit(GenerationStarted(
            session_key=session_key,
            turn_id=turn_id,
            iteration=iteration,
            attempt=attempt,
            provider=str(
                getattr(provider, "provider_label", "")
                or getattr(provider, "provider_name", "")
                or provider_label,
            ),
            model=str(getattr(provider, "model", "") or ""),
            wire_api=str(getattr(provider, "wire_api", "") or ""),
            message_count=len(messages),
            tool_count=len(tools or ()),
            endpoint_host=str(getattr(provider, "endpoint_host", "") or ""),
            adapter=str(getattr(provider, "adapter_name", "") or ""),
        ))
        started_monotonic = time.perf_counter()
        try:
            response = await provider.chat(messages, tools, **kwargs)
        except asyncio.CancelledError:
            await self._events.emit(GenerationCompleted(
                session_key=session_key,
                turn_id=turn_id,
                iteration=iteration,
                attempt=attempt,
                status="cancelled",
                duration_ms=_elapsed_monotonic_ms(started_monotonic),
            ))
            raise
        except Exception as error:
            await self._events.emit(GenerationCompleted(
                session_key=session_key,
                turn_id=turn_id,
                iteration=iteration,
                attempt=attempt,
                status="error",
                duration_ms=_elapsed_monotonic_ms(started_monotonic),
                error=type(error).__name__,
            ))
            raise

        usage = response.usage if isinstance(response.usage, ProviderUsage) else None
        await self._events.emit(GenerationCompleted(
            session_key=session_key,
            turn_id=turn_id,
            iteration=iteration,
            attempt=attempt,
            status="ok",
            duration_ms=_elapsed_monotonic_ms(started_monotonic),
            usage_available=usage is not None,
            output_text=str(response.content or ""),
            tool_names=tuple(call.name for call in response.tool_calls),
            uncached_input_tokens=(usage.uncached_input_tokens if usage else 0),
            cache_read_tokens=(usage.cache_read_tokens if usage else 0),
            cache_write_tokens=(usage.cache_write_tokens if usage else 0),
            output_tokens=(usage.output_tokens if usage else 0),
            total_input_tokens=(usage.prompt_tokens_total if usage else 0),
        ))
        return response

    async def _process_with_provider(
        self,
        message: InboundMessage,
        *,
        turn_id: str,
        provider: ProviderApi,
        prompt_cache_policy: ProviderCachePolicy | None = None,
        tool_schema_policy: ToolSchemaPolicy | None = None,
        provider_label: str = "",
    ) -> PipelineResult:
        turn_started_at = datetime.now(_LOCAL_TZ).isoformat()
        presentation = TurnPresentation(turn_started_at)
        turn_started_monotonic = time.perf_counter()
        self._interrupt_snapshots[turn_id] = {
            "partial_reply": "",
            "partial_thinking": "",
            "tools": [],
            "tools_used": [],
            "tool_chain_partial": [],
            "llm_surface_messages": [],
            "llm_user_content": None,
            "llm_context_frame": "",
            "llm_message_timestamp": "",
            "llm_epoch_id": "",
            "llm_surface_persisted": False,
            "turn_started_at": turn_started_at,
            "presentation": presentation.data,
        }
        self._tool_monotonic_starts[turn_id] = {}
        if self._event_appender is not None:
            await self._event_appender(NewSessionEvent(
                session_key=message.session_key,
                event_type="turn/start",
                turn_id=turn_id,
                step=0,
                data={
                    "channel": message.channel,
                    "chat_id": message.chat_id,
                    "started_at": turn_started_at,
                },
                operation_key=f"{turn_id}:turn-start",
            ))
        raw_allowed_tools = message.metadata.get("allowed_tools")
        allowed_tool_catalog: set[str] | None = None
        project_mcp_tools: set[str] = set()
        if self._mcp_tool_names_loader is not None:
            project_mcp_tools = await self._mcp_tool_names_loader(message.session_key)
            allowed_tool_catalog = _allowed_tool_names(self._tools, project_mcp_tools)
        allowed_tools = (
            [str(name) for name in raw_allowed_tools if str(name).strip()]
            if isinstance(raw_allowed_tools, (list, tuple, set))
            else None
        )
        resolved_tool_schema_policy = tool_schema_policy or ToolSchemaPolicy()
        dispatch_allowed_tool_catalog = allowed_tool_catalog
        if resolved_tool_schema_policy.mode is ToolSchemaMode.GENERIC_DISPATCHER:
            # 通用调度只把稳定控制入口暴露给模型；消息级允许集合仍需
            # 与项目目录取交集，防止搜索或调度越过既有工具权限边界。
            dispatch_allowed_tool_catalog = _generic_dispatcher_allowed_names(
                self._tools,
                allowed_tools,
                allowed_tool_catalog,
            )
        if resolved_tool_schema_policy.mode is ToolSchemaMode.GENERIC_DISPATCHER:
            if not self._tools.has_tool(TOOL_DISPATCH_NAME):
                raise ValueError(
                    "generic_dispatcher 模式需要注册 tool_dispatch"
                )
            # 顶层只保留搜索与调度控制面，目标工具变化不能改写缓存前缀。
            stable_names = {"tool_search", TOOL_DISPATCH_NAME}
            initial_tool_names = [
                name
                for name in self._tools.get_registered_order(
                    allowed_tool_catalog
                )
                if name in stable_names
            ]
        else:
            initial_tool_names = (
                [
                    name
                    for name in allowed_tools
                    if self._tools.has_tool(name)
                    and (
                        allowed_tool_catalog is None
                        or name in allowed_tool_catalog
                    )
                ]
                if allowed_tools is not None
                else [
                    name
                    for name in self._tools.get_always_on_order()
                    if (
                        allowed_tool_catalog is None
                        or name in allowed_tool_catalog
                    )
                ]
            )
        if resolved_tool_schema_policy.mode is ToolSchemaMode.GENERIC_DISPATCHER:
            searchable_tool_catalog = dispatch_allowed_tool_catalog
        else:
            # 调度入口只由 generic 能力发现；默认模式即使没有项目过滤，
            # 也必须从搜索目录中排除该隐藏工具。
            searchable_catalog_source = (
                allowed_tool_catalog
                if allowed_tool_catalog is not None
                else self._tools.get_registered_names()
            )
            searchable_tool_catalog = set(searchable_catalog_source) - {
                TOOL_DISPATCH_NAME
            }
        tool_view = ToolRuntimeView.create(
            channel=message.channel,
            chat_id=message.chat_id,
            session_key=message.session_key,
            current_user_source_ref=str(
                message.metadata.get("current_user_source_ref") or ""
            ),
            visible_names=initial_tool_names,
        )
        schema_catalog_order = (
            self._tools.get_registered_order(allowed_tool_catalog)
            if resolved_tool_schema_policy.mode is ToolSchemaMode.ALLOWED_TOOLS
            else initial_tool_names
        )
        tool_schema_planner = ToolSchemaPlanner.create(
            policy=resolved_tool_schema_policy,
            schema_order=schema_catalog_order,
            visible_order=initial_tool_names,
            schema_loader=lambda names: serialize_tool_schemas(
                self._tools.get_schemas(
                    visible_names=set(names),
                    visible_order=list(names),
                ),
                protocol=resolved_tool_schema_policy.protocol,
            ),
        )
        previous_schema_epoch = self._tool_schema_epochs.get(message.session_key)
        if (
            previous_schema_epoch is not None
            and previous_schema_epoch.get("protocol")
            == tool_schema_planner.current.protocol
            and previous_schema_epoch.get("schema_hash")
            == tool_schema_planner.current.schema_hash
        ):
            tool_schema_planner.restore(
                schema_epoch=int(previous_schema_epoch["schema_epoch"]),
                cache_epoch_id=str(previous_schema_epoch["cache_epoch_id"]),
            )
        elif previous_schema_epoch is not None:
            tool_schema_planner.restore(
                schema_epoch=int(previous_schema_epoch["schema_epoch"]) + 1,
                cache_epoch_id="",
            )
        self._remember_tool_schema_plan(
            message.session_key,
            tool_schema_planner.current,
        )
        # Scheduler soft Turn 与目标 Web 会话隔离；普通 Turn 不设置这些系统字段，
        # 因而继续使用原有历史、记忆、流式事件和工具可见性。
        skip_history = bool(message.metadata.get("skip_history"))
        skip_memory = bool(message.metadata.get("skip_memory_retrieval"))
        suppress_stream = bool(message.metadata.get("suppress_stream_events"))
        if self._surface_loader and not skip_history:
            # Provider 历史只从 durable surface 派生；语义消息由 AgentLoop 单独保存，
            # 不能在这里再次拼接，否则同一 Turn 会出现两份模型消息。
            history = await self._surface_loader(message.session_key)
        else:
            history = (
                await self._history_loader(message.session_key, None)
                if self._history_loader and not skip_history
                else []
            )
        measurement = await self._load_context_measurement(message.session_key)
        async def publish_presentation() -> None:
            if not suppress_stream:
                await self._events.emit(TurnPresentationUpdated(
                    message.session_key, turn_id, presentation.snapshot(),
                ))

        await publish_presentation()
        retrieved = ""
        if self._memory and not skip_memory:
            retrieval_started = time.perf_counter()
            retrieve_details = getattr(self._memory, "retrieve_for_turn_with_details", None)
            if callable(retrieve_details):
                retrieved, details = await retrieve_details(message)
                presentation.add_memory(details, _elapsed_monotonic_ms(retrieval_started))
                await publish_presentation()
            else:
                retrieved = await self._memory.retrieve_for_turn(message)
        names = list(tool_view.visible_order)
        turn_skills, turn_workspace = await self._resolve_turn_skills(message.session_key)
        available_skills = (
            [record.name for record in turn_skills.list_skill_records()]
            if turn_skills
            else []
        )
        active_skills = collect_skill_mentions(message.content, available_skills)
        deferred_hint = _build_deferred_tools_hint(
            self._tools,
            tool_view.visible_names,
            allowed_names=searchable_tool_catalog,
        )
        checkpoint_summary = ""
        memory_snapshot = None
        if self._memory and not skip_memory:
            read_checkpoint = getattr(self._memory, "read_checkpoint_summary", None)
            if callable(read_checkpoint) and self._surface_loader is None:
                checkpoint_summary = str(read_checkpoint(message.session_key) or "")
            read_snapshot = getattr(self._memory, "prompt_snapshot", None)
            if callable(read_snapshot):
                memory_snapshot = read_snapshot(message.session_key)
        reference_generation = int(
            getattr(memory_snapshot, "generation", 0) or 0
        )
        (
            restored_reference,
            guard_baseline_reason,
        ) = await self._load_valid_reference_context(
            session_key=message.session_key,
            generation=reference_generation,
            history=history,
        )
        self._restore_reference_tool_schema(
            session_key=message.session_key,
            reference=restored_reference,
            planner=tool_schema_planner,
        )
        current_shell_environment = (
            await self._shell_environment_loader(message.session_key)
            if self._shell_environment_loader is not None and "shell" in names
            else ""
        )
        shell_environment_baseline = self._shell_environment_baselines.get(
            message.session_key
        )
        pending_shell_environment_baseline: str | None = None
        if shell_environment_baseline is None:
            shell_environment_baseline = current_shell_environment
            pending_shell_environment_baseline = current_shell_environment
        environment_update = (
            current_shell_environment
            if current_shell_environment != shell_environment_baseline
            else ""
        )
        context = TurnContext(
            workspace=turn_workspace,
            channel=message.channel,
            chat_id=message.chat_id,
            memory=None if skip_memory else self._memory,
            memory_snapshot=memory_snapshot,
            retrieved_memory_block=retrieved,
            checkpoint_summary=checkpoint_summary,
            active_tool_names=names,
            skills=turn_skills,
            active_skill_names=active_skills,
            deferred_tools_hint=deferred_hint,
            shell_environment=shell_environment_baseline,
            environment_update=environment_update,
        )
        (
            prepared_prompt,
            context_generation,
            initial_dynamic_sections,
            pending_dynamic_sections,
        ) = self._prepare_context_projection(
            session_key=message.session_key,
            context=context,
        )
        current_cache_domain = self._context_cache_domain(
            provider=provider,
            prepared=prepared_prompt,
            tool_schema_plan=tool_schema_planner.current,
        )
        if (
            restored_reference is not None
            and restored_reference.cache_domain != current_cache_domain
        ):
            # 仅 history 连续不足以证明缓存前缀连续；Provider、模型、协议
            # 或稳定 system 前缀变化时必须丢弃旧基线并完整重建。
            self._context_snapshots.clear(message.session_key)
            rebuilt_delta = self._context_snapshots.resolve(
                session_key=message.session_key,
                generation=context_generation,
                sections=pending_dynamic_sections,
            )
            initial_dynamic_sections = rebuilt_delta.prompt_sections()
        current_content = await build_current_user_content(
            message.content,
            message.media,
            multimodal=self._multimodal,
            vl_available=self._vl_available,
        )
        message_timestamp = datetime.now(_LOCAL_TZ)
        # 记录最终模型消息中的用户包装和动态 frame；生产链路由 durable surface
        # 在 Provider 调用前增量落库，下一轮直接重放而不是重新生成时间戳或媒体 block。
        llm_user_content: object | None = None
        llm_context_frame = ""
        llm_surface_messages: list[dict[str, Any]] = []
        context_retry: dict[str, Any] = {
            "attempts": [],
            "selected_plan": "token_gate",
            "history_messages": len(history),
            # 保留诊断字段供旧观测端读取；新链路永远不按 section 退避。
            "disabled_sections": [],
        }
        react_messages: list[dict[str, Any]] = []
        tool_chain: list[dict[str, Any]] = []
        tools_used: list[str] = []
        thinking_parts: list[str] = []
        last_base_messages: list[dict[str, Any]] = []
        forced_compaction_attempted = False
        llm_epoch_id = ""
        surface_turn_initialized = False
        surface_persisted = False
        surface_tail_seq: int | None = None
        chunk_index: dict[int, int] = {}
        chunk_event_seqs: dict[int, list[int]] = {}

        async def append_session_event(
            event_type: str,
            *,
            iteration: int,
            data: dict[str, Any],
            operation_suffix: str,
            source_event_seqs: list[int] | None = None,
        ) -> dict[str, Any] | None:
            if self._event_appender is None:
                return None
            return await self._event_appender(NewSessionEvent(
                session_key=message.session_key,
                event_type=event_type,
                turn_id=turn_id,
                step=max(0, int(iteration)),
                data=deepcopy(data),
                operation_key=f"{turn_id}:{operation_suffix}",
                source_event_seqs=source_event_seqs,
            ))

        turn_end: dict[str, Any] | None = None

        async def append_turn_end(
            *,
            iteration: int,
            status: str,
            reason: str | None = None,
        ) -> dict[str, Any]:
            """记录一次幂等 Turn 结束，并把真实计时同步到中断快照。"""

            nonlocal turn_end
            if turn_end is not None:
                return turn_end
            ended_at = datetime.now(_LOCAL_TZ).isoformat()
            duration_ms = max(
                0,
                int(round((time.perf_counter() - turn_started_monotonic) * 1000)),
            )
            data: dict[str, Any] = {
                "status": status,
                "started_at": turn_started_at,
                "ended_at": ended_at,
                "duration_ms": duration_ms,
            }
            if reason:
                data["reason"] = reason
            await append_session_event(
                "turn/end",
                iteration=iteration,
                data=data,
                operation_suffix="turn-end",
            )
            turn_end = {
                "duration_ms": duration_ms,
                "turn_started_at": turn_started_at,
                "turn_ended_at": ended_at,
            }
            self._interrupt_snapshots[turn_id].update(turn_end)
            return turn_end

        async def append_surface_message(
            model_message: dict[str, Any],
            *,
            iteration: int,
            source_kind: str,
            operation_suffix: str,
            status: str = "committed",
            tool_timing: dict[str, Any] | None = None,
        ) -> None:
            """按 Provider 发送顺序写入 durable surface；无写入器时保留旧测试路径。"""

            nonlocal surface_persisted, surface_tail_seq
            role = str(model_message.get("role") or "").strip().lower()
            if self._surface_appender is not None:
                # 首轮 frame/user 在请求发出前没有诊断 epoch，沿用预计算值；后续
                # Provider 返回后优先使用实际请求 header 的 epoch，避免工具 schema
                # 或配置变化仍把新节点错误归入旧缓存域。
                epoch = str(llm_epoch_id or surface_epoch_id or "default")
                persisted = await self._surface_appender(NewSurfaceEvent(
                    session_key=message.session_key,
                    epoch_id=epoch,
                    turn_id=turn_id,
                    iteration=iteration,
                    role=role,
                    content=deepcopy(model_message),
                    source_kind=source_kind,
                    operation_key=f"{turn_id}:{iteration}:{operation_suffix}",
                    status=status,
                ))
                surface_persisted = True
                if isinstance(persisted, dict) and persisted.get("surface_seq") is not None:
                    surface_tail_seq = max(0, int(persisted["surface_seq"]))
            event_type = {
                "context_frame": "user/message",
                "context_delta": "user/message",
                "user_message": "user/message",
                "assistant_tool_call": "assistant/message",
                "assistant_empty": "assistant/message",
                "assistant_final": "assistant/message",
                "tool_result": "tool/result",
            }.get(source_kind)
            if event_type:
                event_data: dict[str, Any] = {"message": deepcopy(model_message)}
                # tool/result 事件与 surface 共用同一条持久化链；把计时放在
                # 事件数据而不是模型消息中，避免把 UI 元数据发送给 Provider。
                if event_type == "tool/result" and tool_timing:
                    event_data.update({
                        key: value
                        for key, value in tool_timing.items()
                        if key in {
                            "call_id",
                            "started_at",
                            "ended_at",
                            "duration_ms",
                            "approval_requested_at",
                            "approval_resolved_at",
                            "approval_wait_ms",
                            "execution_ms",
                            "group_duration_ms",
                            "result_kind",
                            "is_truncated",
                            "exit_code",
                            "error_code",
                        }
                        and value is not None
                    })
                await append_session_event(
                    event_type,
                    iteration=iteration,
                    data=event_data,
                    operation_suffix=f"{iteration}:{operation_suffix}:message",
                    source_event_seqs=(
                        list(chunk_event_seqs.get(iteration, []))
                        if event_type == "assistant/message" else None
                    ),
                )

        surface_epoch_id = ""

        def sync_surface_snapshot() -> None:
            """把已发送的模型侧前缀同步到中断/失败快照，供恢复时精确重放。"""

            snapshot = self._interrupt_snapshots.get(turn_id)
            if snapshot is None:
                return
            snapshot.update({
                "llm_surface_messages": deepcopy(llm_surface_messages),
                "llm_user_content": deepcopy(llm_user_content),
                "llm_context_frame": llm_context_frame,
                "llm_message_timestamp": message_timestamp.isoformat(),
                "llm_epoch_id": llm_epoch_id,
                "llm_surface_persisted": surface_persisted,
            })

        async def append_context_delta(iteration: int) -> bool:
            """把 Turn 内动态状态变化只追加到当前请求尾部。"""

            nonlocal pending_dynamic_sections
            current_prompt = self._assembler.prepare(turn_ctx=context)
            delta = self._context_snapshots.resolve(
                session_key=message.session_key,
                generation=context_generation,
                sections=current_prompt.dynamic_sections,
            )
            if not delta.has_changes:
                return False
            pending_dynamic_sections = current_prompt.dynamic_sections
            message_item = {
                "role": "user",
                "content": build_context_frame_content(
                    delta.prompt_sections()
                ),
            }
            react_messages.append(message_item)
            llm_surface_messages.append(deepcopy(message_item))
            await append_surface_message(
                message_item,
                iteration=iteration,
                source_kind="context_delta",
                operation_suffix=f"context-delta-{iteration}",
            )
            sync_surface_snapshot()
            return True

        async def compact_with_status(*, estimated_tokens: int, force: bool) -> bool:
            """等待当前 Turn 所需的 summary，同时把压缩阶段明确广播给前端。"""

            trigger = "context_overflow" if force else "soft_limit"
            await self._events.emit(ContextCompactionStarted(
                session_key=message.session_key,
                turn_id=turn_id,
                trigger=trigger,
                estimated_tokens=estimated_tokens,
            ))
            try:
                compacted = await self._context_compactor(
                    message.session_key,
                    estimated_tokens=estimated_tokens,
                    force=force,
                )
            except asyncio.CancelledError:
                raise
            except Exception as error:
                await self._events.emit(ContextCompactionFailed(
                    session_key=message.session_key,
                    turn_id=turn_id,
                    trigger=trigger,
                    estimated_tokens=estimated_tokens,
                    error=str(error),
                ))
                raise
            await self._events.emit(ContextCompactionCompleted(
                session_key=message.session_key,
                turn_id=turn_id,
                trigger=trigger,
                estimated_tokens=estimated_tokens,
                compacted=bool(compacted),
            ))
            return bool(compacted)

        def append_turn_thinking(value: str | None) -> None:
            text = str(value or "").strip()
            if not text:
                return
            # thinking 是整个 Turn 的过程信息；工具轮与最终轮都要保留，避免完成后缩水。
            if thinking_parts and thinking_parts[-1] == text:
                return
            thinking_parts.append(text)

        def merged_turn_thinking() -> str:
            return "\n\n".join(thinking_parts)

        async def on_delta(delta: dict[str, str]) -> None:
            iteration = max(0, int(self._interrupt_snapshots[turn_id].get("iteration") or 0))
            content_delta = str(delta.get("content_delta") or "")
            thinking_delta = str(delta.get("thinking_delta") or "")
            content_part_id = presentation.append_text(iteration, "text", content_delta) if content_delta else ""
            thinking_part_id = presentation.append_text(iteration, "thinking", thinking_delta) if thinking_delta else ""
            index = chunk_index.get(iteration, 0)
            chunk_index[iteration] = index + 1
            snapshot = self._interrupt_snapshots[turn_id]
            snapshot["partial_reply"] += str(delta.get("content_delta") or "")
            snapshot["partial_thinking"] += str(delta.get("thinking_delta") or "")
            event = await append_session_event(
                "assistant/chunk",
                iteration=iteration,
                data={
                    "content_delta": str(delta.get("content_delta") or ""),
                    "thinking_delta": str(delta.get("thinking_delta") or ""),
                    "index": index,
                },
                operation_suffix=f"{iteration}:assistant-chunk:{index}",
            )
            if event is not None and event.get("event_seq") is not None:
                chunk_event_seqs.setdefault(iteration, []).append(int(event["event_seq"]))
            if suppress_stream:
                return
            await self._events.emit(StreamDeltaReady(
                session_key=message.session_key,
                turn_id=turn_id,
                content_delta=str(delta.get("content_delta") or ""),
                thinking_delta=str(delta.get("thinking_delta") or ""),
                content_part_id=content_part_id,
                thinking_part_id=thinking_part_id,
            ))

        async def chat_with_context_retry() -> tuple[
            LLMResponse,
            PromptCacheRequestDiagnostics,
            str,
            bool,
        ]:
            nonlocal last_base_messages, history, forced_compaction_attempted, measurement
            nonlocal llm_user_content, llm_context_frame
            nonlocal surface_turn_initialized, surface_epoch_id
            nonlocal prepared_prompt, initial_dynamic_sections, context_generation
            nonlocal pending_dynamic_sections
            nonlocal pending_shell_environment_baseline
            guard_rebuild_attempted = False
            while True:
                current_usage_storage_suffix = ""
                usage_callback_seen = False
                history_for_attempt = history
                disabled_sections: set[str] = set()
                context_retry["attempts"].append(
                    {
                        "name": "token_gate",
                        "history_messages": len(history_for_attempt),
                    }
                )
                assembled = self._assembler.assemble_prepared(
                    prepared_prompt,
                    history=history_for_attempt,
                    current_message=current_content,
                    dynamic_sections=initial_dynamic_sections,
                    message_timestamp=message_timestamp,
                )
                if assembled.messages:
                    last_message = assembled.messages[-1]
                    if last_message.get("role") == "user":
                        llm_user_content = deepcopy(last_message.get("content"))
                    attempt_context_frame = ""
                    # 只在本轮 history 之后寻找新动态 frame；历史中的旧 frame
                    # 不能再次写入 surface，否则下一轮会重复注入并破坏前缀。
                    dynamic_window = assembled.messages[
                        1 + len(history_for_attempt):-1
                    ]
                    for candidate in reversed(dynamic_window):
                        content = candidate.get("content")
                        if (
                            candidate.get("role") == "user"
                            and isinstance(content, str)
                            and content.startswith("<system-reminder data-system-context-frame=\"true\">")
                        ):
                            attempt_context_frame = content
                            break
                    llm_context_frame = attempt_context_frame
                    if not llm_surface_messages:
                        if llm_context_frame:
                            llm_surface_messages.append({
                                "role": "user",
                                "content": llm_context_frame,
                            })
                        if llm_user_content is not None:
                            llm_surface_messages.append({
                                "role": "user",
                                "content": deepcopy(llm_user_content),
                            })
                        sync_surface_snapshot()
                tool_schema_plan = tool_schema_planner.current
                tool_schemas = deepcopy(list(tool_schema_plan.schemas))
                # ReAct 后缀可能包含已经执行过的工具结果。超限重试只重建基础
                # Prompt，原样保留该后缀，避免重复执行有副作用的工具。
                model_messages = [*assembled.messages, *react_messages]
                last_base_messages = assembled.messages
                estimate = (
                    provider.estimate_context_tokens(model_messages, tool_schemas)
                    if callable(getattr(provider, "estimate_context_tokens", None))
                    else estimate_payload_tokens(model_messages, tool_schemas)
                )
                provider_window = int(getattr(provider, "context_window", 0) or 0)
                provider_output = int(getattr(provider, "max_tokens", 0) or 0)
                provider_model = str(getattr(provider, "model", "") or "")
                provider_runtime_id = str(
                    getattr(provider, "runtime_id", "")
                    or f"{getattr(provider, 'provider_name', '')}:{provider_model}:{provider_window}"
                )
                soft_limit = soft_limit_tokens(provider_window) if provider_window > 0 else 0
                hard_limit = (
                    hard_input_limit(provider_window, provider_output)
                    if provider_window > 0 and 0 <= provider_output < provider_window
                    else 0
                )
                context_sections = tuple(
                    {
                        "name": item.name,
                        "estimated_tokens": item.est_tokens,
                        "static": item.is_static,
                        "cache_hit": item.cache_hit,
                    }
                    for item in assembled.debug_breakdown
                )
                breakdown = estimate_payload_breakdown(model_messages, tool_schemas)
                surface_tokens = int(breakdown.get("conversation_tokens", 0))
                active_measurement = measurement
                if active_measurement and active_measurement.get("model_runtime_id") != provider_runtime_id:
                    # 模型切换后旧模型的 pressure 不能与新容量拼接，等新模型
                    # 首次返回 usage 后再建立新的锚点。
                    active_measurement = None
                    measurement = None
                pressure_tokens = (
                    int(active_measurement["pressure_tokens"])
                    if active_measurement and active_measurement.get("pressure_tokens") is not None
                    else None
                )
                anchor_tokens = (
                    int(active_measurement["anchor_tokens"])
                    if active_measurement and active_measurement.get("anchor_tokens") is not None
                    else None
                )
                projected_tokens = (
                    max(0, pressure_tokens + estimate - anchor_tokens)
                    if pressure_tokens is not None and anchor_tokens is not None
                    else None
                )
                # 圆圈主指标只接受供应商 pressure；没有 usage 时 used_tokens
                # 仅作为旧观测端的 gate 估算，不得让界面误认为精确值。
                display_tokens = projected_tokens if projected_tokens is not None else estimate
                snapshot = {
                    "pressure_tokens": pressure_tokens,
                    "projected_tokens": projected_tokens,
                    "surface_tokens": surface_tokens,
                    "system_tokens": int(breakdown.get("system_prompt_tokens", 0)),
                    "tools_tokens": int(breakdown.get("tools_tokens", 0)),
                    "message_tokens": surface_tokens,
                    "as_of_seq": _context_as_of_seq(message),
                    "model_runtime_id": provider_runtime_id,
                    "model": provider_model,
                    "context_window": provider_window,
                    "context_window_source": str(
                        getattr(provider, "context_window_source", "unknown") or "unknown"
                    ),
                    "soft_limit_tokens": soft_limit,
                    "hard_input_tokens": hard_limit,
                    "anchor_tokens": anchor_tokens,
                }
                await self._persist_context_measurement(message.session_key, snapshot)
                await self._events.emit(ContextUsageUpdated(
                    session_key=message.session_key,
                    turn_id=turn_id,
                    used_tokens=display_tokens,
                    context_window=provider_window,
                    soft_limit_tokens=soft_limit,
                    hard_input_tokens=hard_limit,
                    context_window_source=str(
                        getattr(provider, "context_window_source", "unknown") or "unknown"
                    ),
                    estimate_source="provider_projected" if projected_tokens is not None else "heuristic",
                    breakdown=breakdown,
                    sections=context_sections,
                    pressure_tokens=pressure_tokens,
                    projected_tokens=projected_tokens,
                    surface_tokens=surface_tokens,
                    system_tokens=snapshot["system_tokens"],
                    tools_tokens=snapshot["tools_tokens"],
                    message_tokens=surface_tokens,
                    as_of_seq=snapshot["as_of_seq"],
                    model_runtime_id=provider_runtime_id,
                    model=provider_model,
                ))
                # 已有 Provider pressure 时，压缩门控必须使用校准后的投影；
                # 仅使用本地 heuristic 会在实际输入已越过阈值时漏触发压缩。
                gate_tokens = projected_tokens if projected_tokens is not None else estimate
                if (
                    not react_messages
                    and self._context_compactor is not None
                    and should_compact(
                        gate_tokens,
                        context_window=provider_window,
                        max_output_tokens=provider_output,
                    )
                ):
                    compacted = await compact_with_status(
                        estimated_tokens=gate_tokens,
                        force=False,
                    )
                    # 新一代 checkpoint 已提交，人格/长期记忆快照也要换代；
                    # 即使当前没有历史加载器，下一轮也不能继续用旧快照。
                    if compacted:
                        read_snapshot = getattr(self._memory, "prompt_snapshot", None)
                        if callable(read_snapshot):
                            context.memory_snapshot = read_snapshot(message.session_key)
                    if compacted and (self._surface_loader or self._history_loader) is not None:
                        history = (
                            await self._surface_loader(message.session_key)
                            if self._surface_loader
                            else await self._history_loader(message.session_key, None)
                        )
                        if self._surface_loader:
                            history = _drop_current_surface_suffix(
                                history,
                                context_frame=llm_context_frame,
                                user_content=llm_user_content,
                            )
                        read_checkpoint = getattr(self._memory, "read_checkpoint_summary", None)
                        if callable(read_checkpoint) and self._surface_loader is None:
                            context.checkpoint_summary = str(
                                read_checkpoint(message.session_key) or ""
                            )
                        # 压缩前只准备过旧 generation 的尾部，不能带入新基线。
                        llm_user_content = None
                        llm_context_frame = ""
                        llm_surface_messages.clear()
                        (
                            prepared_prompt,
                            context_generation,
                            initial_dynamic_sections,
                            pending_dynamic_sections,
                        ) = self._prepare_context_projection(
                            session_key=message.session_key,
                            context=context,
                        )
                        # checkpoint 改变了历史边界和动态摘要，必须重新组装完整 payload，
                        # 不能只替换已生成的 history 列表，否则 system 顺序和 cache key 会漂移。
                        continue
                if (
                    (self._surface_appender is not None or self._event_appender is not None)
                    and not surface_turn_initialized
                ):
                    # 先完成 compression 门控，再把本轮 frame/user 写入 surface；
                    # 否则压缩后的完整 Snapshot 会与已持久化的旧尾部错序。
                    surface_epoch_id = canonical_header_hash(
                        _request_header_identity(
                            provider,
                            assembled.messages,
                            tool_schemas,
                            tool_choice="auto",
                            prompt_cache_policy=prompt_cache_policy,
                            tool_schema_plan=tool_schema_plan,
                        )
                    )[:16]
                    if llm_context_frame:
                        frame_message = {
                            "role": "user",
                            "content": llm_context_frame,
                        }
                        await append_surface_message(
                            frame_message,
                            iteration=0,
                            source_kind="context_frame",
                            operation_suffix="frame",
                        )
                    if llm_user_content is not None:
                        user_message = {
                            "role": "user",
                            "content": deepcopy(llm_user_content),
                        }
                        await append_surface_message(
                            user_message,
                            iteration=0,
                            source_kind="user_message",
                            operation_suffix="user",
                        )
                    surface_turn_initialized = True
                    sync_surface_snapshot()
                try:
                    request_diagnostic: PromptCacheRequestDiagnostics | None = None

                    def on_request(
                        request_snapshot: ProviderRequestSnapshot,
                    ) -> None:
                        nonlocal request_diagnostic, llm_epoch_id
                        nonlocal guard_rebuild_attempted
                        nonlocal current_usage_storage_suffix
                        sent_messages = list(request_snapshot.messages)
                        sent_tools = list(request_snapshot.tools)
                        header = _request_header_identity(
                            provider,
                            sent_messages,
                            sent_tools,
                            tool_choice="auto",
                            prompt_cache_policy=prompt_cache_policy,
                            tool_schema_plan=tool_schema_plan,
                        )
                        guard_input = _request_guard_input(
                            snapshot=request_snapshot,
                            provider=provider,
                            header=header,
                            generation=context_generation,
                            baseline_reason=guard_baseline_reason,
                            prompt_cache_policy=prompt_cache_policy,
                        )
                        preview = self._prompt_cache_diagnostics.observe(
                            message.session_key,
                            sent_messages,
                            sent_tools,
                            header=header,
                            guard_input=guard_input,
                            surface_seq=surface_tail_seq,
                            commit=False,
                        )
                        _log_prompt_cache_guard(
                            session_key=message.session_key,
                            iteration=iteration,
                            epoch_id=preview.epoch_id,
                            reason=preview.invalidation_reason,
                        )
                        if (
                            not guard_rebuild_attempted
                            and preview.invalidation_reason in {
                                CacheInvalidationReason.HISTORY_SHORTENED,
                                CacheInvalidationReason.INPUT_MISMATCH,
                                CacheInvalidationReason.CACHE_POLICY_CHANGED,
                                CacheInvalidationReason.REQUEST_OPTIONS_CHANGED,
                            }
                        ):
                            guard_rebuild_attempted = True
                            raise RequestPrefixGuardRejected(
                                preview.invalidation_reason.value
                            )
                        request_diagnostic = self._prompt_cache_diagnostics.observe(
                            message.session_key,
                            sent_messages,
                            sent_tools,
                            header=header,
                            guard_input=guard_input,
                            surface_seq=surface_tail_seq,
                        )
                        current_usage_storage_suffix = (
                            self._next_usage_storage_suffix(
                                session_key=message.session_key,
                                turn_id=turn_id,
                                iteration=iteration,
                            )
                        )
                        llm_epoch_id = request_diagnostic.epoch_id
                        sync_surface_snapshot()

                    async def on_usage(usage: ProviderUsage) -> None:
                        nonlocal usage_callback_seen
                        usage_callback_seen = True
                        # 同一 iteration 的所有 usage 样本都写入同一幂等键；存储层
                        # 用最终样本覆盖早到样本，流中断时也保留已经收到的事实。
                        await self._record_session_usage_values(
                            message.session_key,
                            turn_id,
                            iteration,
                            usage,
                            request_diagnostic,
                            storage_suffix=current_usage_storage_suffix,
                        )

                    response = await self._call_provider_observed(
                        provider,
                        model_messages,
                        tool_schemas,
                        session_key=message.session_key,
                        turn_id=turn_id,
                        iteration=iteration,
                        attempt="main",
                        provider_label=provider_label,
                        tool_choice="auto",
                        on_content_delta=on_delta,
                        on_usage=on_usage,
                        on_request=on_request,
                        prompt_cache_policy=prompt_cache_policy,
                        tool_schema_plan=tool_schema_plan,
                    )
                    persisted_snapshot = self._context_snapshots.commit(
                        session_key=message.session_key,
                        generation=context_generation,
                        sections=pending_dynamic_sections,
                    )
                    if pending_shell_environment_baseline is not None:
                        self._shell_environment_baselines[
                            message.session_key
                        ] = pending_shell_environment_baseline
                        pending_shell_environment_baseline = None
                    if request_diagnostic is None:
                        # 测试 Provider 或旧适配器可能忽略诊断回调；仍以送入
                        # 适配器的完整数组建立基线，但不伪称已捕获最终规范化值。
                        fallback_snapshot = _fallback_request_snapshot(
                            provider=provider,
                            messages=model_messages,
                            tools=tool_schemas,
                            tool_choice="auto",
                            prompt_cache_policy=prompt_cache_policy,
                        )
                        fallback_header = _request_header_identity(
                            provider,
                            model_messages,
                            tool_schemas,
                            tool_choice="auto",
                            prompt_cache_policy=prompt_cache_policy,
                            tool_schema_plan=tool_schema_plan,
                        )
                        request_diagnostic = self._prompt_cache_diagnostics.observe(
                            message.session_key,
                            model_messages,
                            tool_schemas,
                            header=fallback_header,
                            guard_input=_request_guard_input(
                                snapshot=fallback_snapshot,
                                provider=provider,
                                header=fallback_header,
                                generation=context_generation,
                                baseline_reason=guard_baseline_reason,
                                prompt_cache_policy=prompt_cache_policy,
                            ),
                            surface_seq=surface_tail_seq,
                        )
                        llm_epoch_id = request_diagnostic.epoch_id
                        sync_surface_snapshot()
                    # 下一轮 history 必须完整延续上一请求的持久化前缀；
                    # 当前 Turn 的输入已包含初始 frame、Context Delta 和工具结果。
                    history_anchor = [
                        *deepcopy(history_for_attempt),
                        *deepcopy(llm_surface_messages),
                    ]
                    guard_state = self._prompt_cache_diagnostics.state(
                        message.session_key
                    )
                    await self._persist_reference_context(
                        session_key=message.session_key,
                        snapshot=persisted_snapshot,
                        history_anchor=history_anchor,
                        shell_environment_baseline=(
                            self._shell_environment_baselines.get(
                                message.session_key,
                                shell_environment_baseline,
                            )
                        ),
                        tool_schema=tool_schema_plan.cache_identity(),
                        cache_domain=self._context_cache_domain(
                            provider=provider,
                            prepared=prepared_prompt,
                            tool_schema_plan=tool_schema_plan,
                        ),
                        request_guard=(
                            guard_state.to_dict()
                            if guard_state is not None
                            else {}
                        ),
                    )
                    provider_pressure = _provider_pressure_tokens(response)
                    if provider_pressure is not None:
                        measurement = {
                            **snapshot,
                            "pressure_tokens": provider_pressure,
                            "projected_tokens": provider_pressure,
                            "anchor_tokens": estimate,
                        }
                        await self._persist_context_measurement(
                            message.session_key, measurement
                        )
                        await self._events.emit(ContextUsageUpdated(
                            session_key=message.session_key,
                            turn_id=turn_id,
                            used_tokens=provider_pressure,
                            context_window=provider_window,
                            soft_limit_tokens=soft_limit,
                            hard_input_tokens=hard_limit,
                            context_window_source=str(
                                getattr(provider, "context_window_source", "unknown") or "unknown"
                            ),
                            estimate_source="provider_usage",
                            breakdown=breakdown,
                            sections=context_sections,
                            pressure_tokens=provider_pressure,
                            projected_tokens=provider_pressure,
                            surface_tokens=surface_tokens,
                            system_tokens=snapshot["system_tokens"],
                            tools_tokens=snapshot["tools_tokens"],
                            message_tokens=surface_tokens,
                            as_of_seq=snapshot["as_of_seq"],
                            model_runtime_id=provider_runtime_id,
                            model=provider_model,
                        ))
                    context_retry["history_messages"] = len(history_for_attempt)
                    context_retry["disabled_sections"] = sorted(disabled_sections)
                    return (
                        response,
                        request_diagnostic,
                        current_usage_storage_suffix,
                        usage_callback_seen,
                    )
                except RequestPrefixGuardRejected:
                    # 最终前缀已断裂时，当前动态 frame 不能继续按旧 delta
                    # 复用；清空投影基线并重新生成一次完整 Snapshot。
                    if iteration == 1:
                        # 本 Turn 尚未产生模型/工具消息；同步重置进程内 surface
                        # 投影，避免 Reference Context 记录与最终 payload 不一致。
                        llm_user_content = None
                        llm_context_frame = ""
                        llm_surface_messages.clear()
                    self._context_snapshots.clear(message.session_key)
                    (
                        prepared_prompt,
                        context_generation,
                        initial_dynamic_sections,
                        pending_dynamic_sections,
                    ) = self._prepare_context_projection(
                        session_key=message.session_key,
                        context=context,
                    )
                    continue
                except (WireProtocolError, WireTransportError):
                    if not usage_callback_seen:
                        await self._record_session_usage_values(
                            message.session_key,
                            turn_id,
                            iteration,
                            None,
                            request_diagnostic,
                            storage_suffix=current_usage_storage_suffix,
                        )
                    if (
                        request_diagnostic is not None
                        and self._prompt_cache_log is not None
                    ):
                        try:
                            self._prompt_cache_log.write(
                                session_key=message.session_key,
                                turn_id=turn_id,
                                iteration=iteration,
                                prompt_tokens=None,
                                hit_tokens=None,
                                diagnostics=request_diagnostic,
                            )
                        except OSError as error:
                            logger.warning(
                                "Prompt Cache 失败请求日志写入失败: session=%s error=%s",
                                message.session_key,
                                error,
                            )
                    raise
                except ContextLengthError:
                    if not usage_callback_seen:
                        await self._record_session_usage_values(
                            message.session_key,
                            turn_id,
                            iteration,
                            None,
                            request_diagnostic,
                            storage_suffix=current_usage_storage_suffix,
                        )
                    if (
                        self._context_compactor is not None
                        and not forced_compaction_attempted
                        and not react_messages
                    ):
                        forced_compaction_attempted = True
                        compacted = await compact_with_status(
                            estimated_tokens=estimate,
                            force=True,
                        )
                        if compacted:
                            read_snapshot = getattr(self._memory, "prompt_snapshot", None)
                            if callable(read_snapshot):
                                context.memory_snapshot = read_snapshot(message.session_key)
                        if compacted and (self._surface_loader or self._history_loader) is not None:
                            history = (
                                await self._surface_loader(message.session_key)
                                if self._surface_loader
                                else await self._history_loader(message.session_key, None)
                            )
                            if self._surface_loader:
                                history = _drop_current_surface_suffix(
                                    history,
                                    context_frame=llm_context_frame,
                                    user_content=llm_user_content,
                                )
                            read_checkpoint = getattr(self._memory, "read_checkpoint_summary", None)
                            if callable(read_checkpoint) and self._surface_loader is None:
                                context.checkpoint_summary = str(
                                    read_checkpoint(message.session_key) or ""
                                )
                            continue
                    raise

        for iteration in range(1, self._max_iterations + 1):
            self._interrupt_snapshots[turn_id]["iteration"] = iteration
            await append_session_event(
                "step/start",
                iteration=iteration,
                data={"iteration": iteration},
                operation_suffix=f"{iteration}:step-start",
            )
            (
                response,
                request_diagnostic,
                usage_storage_suffix,
                usage_callback_seen,
            ) = await chat_with_context_retry()
            llm_epoch_id = request_diagnostic.epoch_id
            append_turn_thinking(response.thinking)
            if (
                not usage_callback_seen
                or not isinstance(response.usage, ProviderUsage)
            ):
                await self._record_session_usage(
                    message.session_key,
                    turn_id,
                    iteration,
                    response,
                    request_diagnostic,
                    storage_suffix=usage_storage_suffix,
                )
            _log_prompt_cache_usage(
                session_key=message.session_key,
                iteration=iteration,
                prompt_tokens=response.cache_prompt_tokens,
                hit_tokens=response.cache_hit_tokens,
            )
            if self._prompt_cache_log is not None:
                try:
                    self._prompt_cache_log.write(
                        session_key=message.session_key,
                        turn_id=turn_id,
                        iteration=iteration,
                        prompt_tokens=response.cache_prompt_tokens,
                        hit_tokens=response.cache_hit_tokens,
                        diagnostics=request_diagnostic,
                    )
                except OSError as error:
                    # 缓存观测是辅助能力，磁盘只读或空间不足不能中断用户对话。
                    logger.warning(
                        "Prompt Cache 日志写入失败: session=%s error=%s",
                        message.session_key,
                        error,
                    )
            if not response.tool_calls:
                presentation_iteration = iteration
                # 模型只输出了 thinking 但没有正文时，重试一次催出正式回复。
                content = str(response.content or "").strip()
                thinking = str(response.thinking or "")
                if not content and thinking:
                    presentation.resolve_response(iteration, "", thinking, final=False)
                    await publish_presentation()
                    logger.warning(
                        "空回复重试: session=%s iteration=%d content 为空但 thinking 非空",
                        message.session_key,
                        iteration,
                    )
                    empty_assistant = {"role": "assistant", "content": ""}
                    react_messages.append(empty_assistant)
                    llm_surface_messages.append(deepcopy(empty_assistant))
                    await append_surface_message(
                        empty_assistant,
                        iteration=iteration,
                        source_kind="assistant_empty",
                        operation_suffix="assistant-empty",
                    )
                    sync_surface_snapshot()
                    nudge_message = {
                        "role": "user",
                        "content": "你刚才只输出了思考过程，没有给出正式回复。请直接回复用户，不要重复思考。",
                    }
                    react_messages.append(nudge_message)
                    llm_surface_messages.append(deepcopy(nudge_message))
                    await append_surface_message(
                        nudge_message,
                        iteration=iteration,
                        source_kind="retry_nudge",
                        operation_suffix="retry-nudge",
                    )
                    sync_surface_snapshot()
                    retry_diagnostic: PromptCacheRequestDiagnostics | None = None
                    retry_tool_schema_plan = tool_schema_planner.current
                    retry_usage_storage_suffix = (
                        self._next_usage_storage_suffix(
                            session_key=message.session_key,
                            turn_id=turn_id,
                            iteration=iteration,
                        )
                    )
                    retry_usage_callback_seen = False

                    def on_retry_request(
                        request_snapshot: ProviderRequestSnapshot,
                    ) -> None:
                        nonlocal retry_diagnostic, llm_epoch_id
                        sent_messages = list(request_snapshot.messages)
                        sent_tools = list(request_snapshot.tools)
                        retry_header = _request_header_identity(
                            provider,
                            sent_messages,
                            sent_tools,
                            tool_choice="none",
                            max_tokens=_SUMMARY_MAX_TOKENS,
                            prompt_cache_policy=prompt_cache_policy,
                            tool_schema_plan=retry_tool_schema_plan,
                        )
                        retry_diagnostic = self._prompt_cache_diagnostics.observe(
                            message.session_key,
                            sent_messages,
                            sent_tools,
                            header=retry_header,
                            guard_input=_request_guard_input(
                                snapshot=request_snapshot,
                                provider=provider,
                                header=retry_header,
                                generation=context_generation,
                                baseline_reason=guard_baseline_reason,
                                prompt_cache_policy=prompt_cache_policy,
                            ),
                            surface_seq=surface_tail_seq,
                        )
                        llm_epoch_id = retry_diagnostic.epoch_id
                        sync_surface_snapshot()

                    async def on_retry_usage(usage: ProviderUsage) -> None:
                        nonlocal retry_usage_callback_seen
                        retry_usage_callback_seen = True
                        await self._record_session_usage_values(
                            message.session_key,
                            turn_id,
                            iteration,
                            usage,
                            retry_diagnostic,
                            storage_suffix=retry_usage_storage_suffix,
                        )

                    retry = await self._call_provider_observed(
                        provider,
                        [*last_base_messages, *react_messages],
                        [],
                        session_key=message.session_key,
                        turn_id=turn_id,
                        iteration=iteration,
                        attempt="empty_retry",
                        provider_label=provider_label,
                        tool_choice="none",
                        on_request=on_retry_request,
                        on_usage=on_retry_usage,
                        prompt_cache_policy=prompt_cache_policy,
                        tool_schema_plan=retry_tool_schema_plan,
                    )
                    if retry_diagnostic is not None:
                        request_diagnostic = retry_diagnostic
                    else:
                        retry_fallback = _fallback_request_snapshot(
                            provider=provider,
                            messages=[*last_base_messages, *react_messages],
                            tools=[],
                            tool_choice="none",
                            max_tokens=_SUMMARY_MAX_TOKENS,
                            prompt_cache_policy=prompt_cache_policy,
                        )
                        retry_header = _request_header_identity(
                            provider,
                            [*last_base_messages, *react_messages],
                            [],
                            tool_choice="none",
                            max_tokens=_SUMMARY_MAX_TOKENS,
                            prompt_cache_policy=prompt_cache_policy,
                            tool_schema_plan=retry_tool_schema_plan,
                        )
                        request_diagnostic = self._prompt_cache_diagnostics.observe(
                            message.session_key,
                            [*last_base_messages, *react_messages],
                            [],
                            header=retry_header,
                            guard_input=_request_guard_input(
                                snapshot=retry_fallback,
                                provider=provider,
                                header=retry_header,
                                generation=context_generation,
                                baseline_reason=guard_baseline_reason,
                                prompt_cache_policy=prompt_cache_policy,
                            ),
                            surface_seq=surface_tail_seq,
                        )
                        llm_epoch_id = request_diagnostic.epoch_id
                        sync_surface_snapshot()
                    if (
                        not retry_usage_callback_seen
                        or not isinstance(retry.usage, ProviderUsage)
                    ):
                        await self._record_session_usage(
                            message.session_key,
                            turn_id,
                            iteration,
                            retry,
                            request_diagnostic,
                            storage_suffix=retry_usage_storage_suffix,
                        )
                    if retry.content:
                        response = retry
                        # 补答是独立的一次模型响应，不能覆盖此前已经展示的思考。
                        presentation_iteration = -iteration
                        append_turn_thinking(response.thinking)
                        content = str(retry.content or "").strip()
                    else:
                        logger.warning("空回复重试仍为空: session=%s", message.session_key)
                final_model_message: dict[str, Any] = {
                    "role": "assistant",
                    "content": response.content or "",
                }
                final_model_message.update(dict(response.provider_fields))
                if response.thinking and "reasoning_content" not in final_model_message:
                    final_model_message["reasoning_content"] = response.thinking
                llm_surface_messages.append(final_model_message)
                await append_surface_message(
                    final_model_message,
                    iteration=iteration,
                    source_kind="assistant_final",
                    operation_suffix="assistant-final",
                )
                sync_surface_snapshot()
                await append_session_event(
                    "step/end",
                    iteration=iteration,
                    data={"status": "completed", "reason": "assistant_final"},
                    operation_suffix=f"{iteration}:step-end",
                )
                presentation.resolve_response(presentation_iteration, content, str(response.thinking or ""), final=True)
                await publish_presentation()
                timing = await append_turn_end(iteration=iteration, status="completed")
                return PipelineResult(
                    content=str(content or ""),
                    presentation=presentation.snapshot(),
                    thinking=merged_turn_thinking(),
                    # 终答轮思考：取当前 ``response.thinking``，可能来自原始终答 chat，
                    # 也可能来自上面"空回复重试"分支成功后的 retry chat。无论哪种情况，
                    # ``response`` 此刻都指向"最后一次 chat 调用"，其思考就是终答轮思考。
                    final_reasoning=str(response.thinking or ""),
                    tool_chain=tool_chain,
                    tools_used=list(dict.fromkeys(tools_used)),
                    context_retry=context_retry,
                    llm_user_content=deepcopy(llm_user_content),
                    llm_context_frame=llm_context_frame,
                    llm_message_timestamp=message_timestamp.isoformat(),
                    llm_epoch_id=llm_epoch_id,
                    llm_surface_messages=deepcopy(llm_surface_messages),
                    llm_surface_persisted=surface_persisted,
                    **timing,
                )

            # 工具调用 assistant 消息必须原样进入下一轮，尤其要保留 DeepSeek 的
            # reasoning_content；否则供应商会拒绝后续 tool 消息。
            assistant_message: dict[str, Any] = {
                "role": "assistant",
                "content": response.content or "",
                "tool_calls": [
                    {"id": call.id, "type": "function", "function": {"name": call.name, "arguments": json.dumps(call.arguments, ensure_ascii=False)}}
                    for call in response.tool_calls
                ],
                **response.provider_fields,
            }
            react_messages.append(assistant_message)
            llm_surface_messages.append(deepcopy(assistant_message))
            await append_surface_message(
                assistant_message,
                iteration=iteration,
                source_kind="assistant_tool_call",
                operation_suffix="assistant-tool-call",
            )
            sync_surface_snapshot()
            group: dict[str, Any] = {"iteration": iteration, "text": response.content or "", "calls": [], "provider_fields": dict(response.provider_fields)}
            presentation.resolve_response(iteration, str(response.content or ""), str(response.thinking or ""), final=False)
            for call in response.tool_calls:
                presentation.add_tool(call.id)
                await publish_presentation()
                # 起点必须在任何执行或授权等待之前记录；后续审批不会重置计时。
                tool_started_at = datetime.now(_LOCAL_TZ).isoformat()
                tool_started_monotonic = time.perf_counter()
                effective_tool_name = call.name
                if call.name == TOOL_DISPATCH_NAME:
                    dispatch_arguments = resolve_dispatch_arguments(
                        call.arguments
                    )
                    if dispatch_arguments is not None:
                        effective_tool_name = dispatch_arguments[0]
                direct_execution_error = ""
                direct_execution_error_code = ""
                if (
                    resolved_tool_schema_policy.mode
                    is ToolSchemaMode.GENERIC_DISPATCHER
                    and call.name not in {"tool_search", TOOL_DISPATCH_NAME}
                ):
                    # 通用调度模式必须保留统一入口的校验边界，不能因搜索解锁后
                    # 直接调用目标而绕过参数、风险和允许范围检查。
                    direct_execution_error = (
                        "错误：generic_dispatcher 模式必须通过 tool_dispatch "
                        f"调用工具 '{call.name}'"
                    )
                    direct_execution_error_code = "tool_dispatch_required"
                elif (
                    resolved_tool_schema_policy.mode
                    is not ToolSchemaMode.GENERIC_DISPATCHER
                    and call.name == TOOL_DISPATCH_NAME
                ):
                    # 通用调度入口只能由显式能力启用，不能被其他模式动态发现后复用。
                    direct_execution_error = (
                        "错误：通用调度工具未在当前 Provider 模式启用"
                    )
                    direct_execution_error_code = "tool_dispatch_unavailable"
                execution_error_code = (
                    direct_execution_error_code or "tool_not_visible"
                )
                if call.name not in tool_view.visible_names or direct_execution_error:
                    # 即使工具不在当前可见集合，也要发出完整生命周期；否则
                    # 前端只会看到模型返回后突然出现的错误结果，无法解释耗时。
                    await append_session_event(
                        "tool/call",
                        iteration=iteration,
                        data={
                            "call_id": call.id,
                            "name": call.name,
                            "arguments": project_tool_arguments(call.name, call.arguments),
                            "started_at": tool_started_at,
                        },
                        operation_suffix=f"{iteration}:tool-call:{call.id}",
                    )
                    self._upsert_interrupt_tool(
                        turn_id,
                        call_id=call.id,
                        name=call.name,
                        arguments=dict(call.arguments),
                        status="running",
                        result_preview="",
                        started_at=tool_started_at,
                    )
                    self._tool_monotonic_starts.setdefault(turn_id, {})[call.id] = (
                        tool_started_monotonic
                    )
                    if not suppress_stream:
                        await self._events.emit(ToolCallStarted(
                            message.session_key,
                            turn_id,
                            call.id,
                            call.name,
                            project_tool_arguments(call.name, call.arguments),
                            tool_started_at,
                        ))
                    result = normalize_tool_result(
                        direct_execution_error
                        or f"工具 '{call.name}' 未被当前执行上下文授权"
                    )
                    tool_ended_at = datetime.now(_LOCAL_TZ).isoformat()
                    tool_duration_ms = _elapsed_monotonic_ms(tool_started_monotonic)
                    raw_preview = result.preview()
                    preview = raw_preview[:500]
                    result_kind = "multimodal" if result.content_blocks else ("text" if result.text else "empty")
                    is_truncated = len(raw_preview) > len(preview)
                    before_tool_messages = len(react_messages)
                    append_tool_result(react_messages, tool_call_id=call.id, content=result, tool_name=call.name)
                    llm_surface_messages.extend(
                        deepcopy(react_messages[before_tool_messages:])
                    )
                    for offset, tool_message in enumerate(react_messages[before_tool_messages:]):
                        await append_surface_message(
                            tool_message,
                            iteration=iteration,
                            source_kind="tool_result",
                            operation_suffix=f"tool-result-{call.id}-{offset}",
                            tool_timing={
                                "call_id": call.id,
                                "started_at": tool_started_at,
                                "ended_at": tool_ended_at,
                                "duration_ms": tool_duration_ms,
                                "result_kind": result_kind,
                                "is_truncated": is_truncated,
                                "error_code": execution_error_code,
                            },
                        )
                    sync_surface_snapshot()
                    self._upsert_interrupt_tool(
                        turn_id,
                        call_id=call.id,
                        name=call.name,
                        arguments=dict(call.arguments),
                        status="error",
                        result_preview=preview,
                        started_at=tool_started_at,
                        ended_at=tool_ended_at,
                        duration_ms=tool_duration_ms,
                        timing={
                            "result_kind": result_kind,
                            "is_truncated": is_truncated,
                            "error_code": execution_error_code,
                        },
                    )
                    self._tool_monotonic_starts.get(turn_id, {}).pop(call.id, None)
                    if not suppress_stream:
                        await self._events.emit(ToolCallCompleted(
                            message.session_key,
                            turn_id,
                            call.id,
                            call.name,
                            "error",
                            project_result_preview(preview),
                            tool_started_at,
                            tool_ended_at,
                            tool_duration_ms,
                            result_kind=result_kind,
                            is_truncated=is_truncated,
                            error_code=execution_error_code,
                        ))
                    group["calls"].append({
                        "call_id": call.id,
                        "name": call.name,
                        "arguments": dict(call.arguments),
                        "result": result.text,
                        "content_blocks": deepcopy(result.content_blocks),
                        "status": "error",
                        "started_at": tool_started_at,
                        "ended_at": tool_ended_at,
                        "duration_ms": tool_duration_ms,
                        "result_kind": result_kind,
                        "is_truncated": is_truncated,
                        "error_code": execution_error_code,
                    })
                    tools_used.append(call.name)
                    continue
                await append_session_event(
                    "tool/call",
                    iteration=iteration,
                    data={
                        "call_id": call.id,
                        "name": call.name,
                        # session event 是展示/审计投影；模型侧 assistant surface
                        # 仍单独保留完整参数供下一轮推理，不从这里读取。
                        "arguments": project_tool_arguments(call.name, call.arguments),
                        "started_at": tool_started_at,
                    },
                    operation_suffix=f"{iteration}:tool-call:{call.id}",
                )
                # 先写入运行中快照，再发实时事件；刷新重连正好发生在事件前后时，
                # 订阅端都能恢复工具图标。即使 suppress_stream，也要保留历史快照。
                self._upsert_interrupt_tool(
                    turn_id,
                    call_id=call.id,
                    name=call.name,
                    arguments=dict(call.arguments),
                    status="running",
                    result_preview="",
                    started_at=tool_started_at,
                )
                self._tool_monotonic_starts.setdefault(turn_id, {})[call.id] = (
                    tool_started_monotonic
                )
                if not suppress_stream:
                    await self._events.emit(ToolCallStarted(
                        message.session_key,
                        turn_id,
                        call.id,
                        call.name,
                        project_tool_arguments(call.name, call.arguments),
                        tool_started_at,
                    ))
                execution_context: dict[str, Any] = tool_view.context
                execution_context.update({
                    "session_key": message.session_key,
                    "turn_id": turn_id,
                    "call_id": call.id,
                    "channel": message.channel,
                    "chat_id": message.chat_id,
                    "request_time": str(message.metadata.get("request_time") or message.metadata.get("received_at") or ""),
                })
                if turn_skills is not None:
                    # 仅在进程内把当前会话快照传给按需加载工具，不进入模型可伪造的参数面。
                    execution_context["_skills_view"] = turn_skills
                # 调度范围与可见性属于运行时快照，模型只能提供目标参数，
                # 不能借包装参数扩大工具集合或绕过当前会话风险边界。
                execution_context["_tool_dispatch_context"] = {
                    "allowed_tool_names": (
                        sorted(dispatch_allowed_tool_catalog)
                        if dispatch_allowed_tool_catalog is not None
                        else None
                    ),
                    "visible_tool_names": sorted(tool_view.visible_names),
                    "sandbox_mode": (
                        self._sandbox_guard.policy(message.session_key).mode
                        if self._sandbox_guard is not None
                        else ""
                    ),
                }
                execution_context["_generic_dispatch_mode"] = (
                    resolved_tool_schema_policy.mode
                    is ToolSchemaMode.GENERIC_DISPATCHER
                )
                if effective_tool_name == "tool_search":
                    # 搜索工具需要知道哪些 Schema 已在当前 Turn 可见，但不能
                    # 持有 View 本身，否则状态会重新泄漏到全局工具实例。
                    execution_context["excluded_names"] = set(tool_view.visible_names)
                    if searchable_tool_catalog is not None:
                        execution_context["allowed_tool_names"] = set(
                            searchable_tool_catalog
                        )
                tool_meta = self._tools.get_metadata(effective_tool_name)
                mcp_restricted = (
                    self._sandbox_guard is not None
                    and (
                        (
                            tool_meta is not None
                            and (
                                tool_meta.source_type == "mcp"
                                or tool_meta.risk == "external-side-effect"
                            )
                        )
                        or effective_tool_name == "mcp_add"
                    )
                    and self._sandbox_guard.policy(message.session_key).mode
                    != "danger-full-access"
                )
                target_scope = (
                    dispatch_allowed_tool_catalog
                    if (
                        resolved_tool_schema_policy.mode
                        is ToolSchemaMode.GENERIC_DISPATCHER
                        and call.name == TOOL_DISPATCH_NAME
                    )
                    else allowed_tool_catalog
                )
                tool_scope_restricted = (
                    target_scope is not None
                    and effective_tool_name
                    not in {"tool_search", TOOL_DISPATCH_NAME}
                    and effective_tool_name not in target_scope
                )
                if tool_scope_restricted:
                    raw_result = "错误：当前项目不能使用此工具"
                elif mcp_restricted:
                    if (
                        tool_meta is not None
                        and tool_meta.source_type == "mcp"
                    ) or effective_tool_name == "mcp_add":
                        raw_result = (
                            "错误：MCP 子进程属于受信任扩展，当前仅在经过风险确认的"
                            "完全访问会话中可用"
                        )
                    else:
                        raw_result = "错误：当前会话不能执行外部副作用工具"
                else:
                    raw_result = await self._tools.execute(
                        call.name,
                        call.arguments,
                        context=execution_context,
                    )
                if (
                    allowed_tool_catalog is not None
                    and effective_tool_name in {"mcp_add", "mcp_remove"}
                ):
                    # MCP 管理工具会在当前 Turn 内增删用户级工具，后续搜索必须
                    # 基于最新目录重新过滤，同时继续排除其他项目来源。
                    allowed_tool_catalog = _allowed_tool_names(
                        self._tools,
                        project_mcp_tools,
                    )
                    dispatch_allowed_tool_catalog = (
                        _generic_dispatcher_allowed_names(
                            self._tools,
                            allowed_tools,
                            allowed_tool_catalog,
                        )
                    )
                    if (
                        resolved_tool_schema_policy.mode
                        is ToolSchemaMode.GENERIC_DISPATCHER
                    ):
                        searchable_tool_catalog = dispatch_allowed_tool_catalog
                    else:
                        searchable_tool_catalog = set(
                            allowed_tool_catalog
                        ) - {TOOL_DISPATCH_NAME}
                    if (
                        resolved_tool_schema_policy.mode
                        is ToolSchemaMode.ALLOWED_TOOLS
                    ):
                        refreshed_plan = (
                            tool_schema_planner.ensure_schema_names(
                                self._tools.get_registered_order(
                                    allowed_tool_catalog
                                ),
                                reason="tool_catalog_changed",
                            )
                        )
                        self._remember_tool_schema_plan(
                            message.session_key,
                            refreshed_plan,
                        )
                result = normalize_tool_result(raw_result)
                if (
                    effective_tool_name == "recall_memory"
                    and presentation.complete_memory_tool(call.id, result.text)
                ):
                    await publish_presentation()
                if effective_tool_name == "tool_search":
                    try:
                        payload = json.loads(result.text)
                        unlocked = payload.get("unlocked", [])
                        if isinstance(unlocked, list):
                            allowed_unlocked = [
                                name
                                for name in unlocked
                                if (
                                    isinstance(name, str)
                                    and (
                                        searchable_tool_catalog is None
                                        or name in searchable_tool_catalog
                                    )
                                )
                            ]
                            added = tool_view.unlock(
                                allowed_unlocked
                            )
                            if added:
                                # 动态 section 必须立即反映新可见工具；顶层 schema
                                # 是否变化由 Tool Schema Plan 的显式模式决定。
                                context.active_tool_names = list(
                                    tool_view.visible_order
                                )
                                context.deferred_tools_hint = (
                                    _build_deferred_tools_hint(
                                        self._tools,
                                        tool_view.visible_names,
                                        allowed_names=searchable_tool_catalog,
                                    )
                                )
                                updated_plan = tool_schema_planner.update_visible_names(
                                    tool_view.visible_order,
                                    reason="tool_search_unlocked",
                                )
                                self._remember_tool_schema_plan(
                                    message.session_key,
                                    updated_plan,
                                )
                    except (json.JSONDecodeError, AttributeError):
                        # 搜索结果异常只表示本次没有解锁，原工具结果仍完整交给模型。
                        logger.warning("tool_search 返回了无法解析的结果")
                status, error_code, exit_code = _classify_tool_result(
                    result,
                    restricted=mcp_restricted or tool_scope_restricted,
                )
                tool_ended_at = datetime.now(_LOCAL_TZ).isoformat()
                tool_duration_ms = _elapsed_monotonic_ms(tool_started_monotonic)
                approval_timing = await self._approval_timing(
                    message.session_key,
                    turn_id,
                    call.id,
                )
                approval_wait_ms = _duration_value(approval_timing.get("approval_wait_ms"))
                execution_ms = (
                    max(0, tool_duration_ms - approval_wait_ms)
                    if approval_wait_ms is not None
                    else None
                )
                raw_preview = result.preview()
                preview = raw_preview[:500]
                result_kind = "multimodal" if result.content_blocks else ("text" if result.text else "empty")
                is_truncated = len(raw_preview) > len(preview)
                before_tool_messages = len(react_messages)
                append_tool_result(react_messages, tool_call_id=call.id, content=result, tool_name=call.name)
                llm_surface_messages.extend(
                    deepcopy(react_messages[before_tool_messages:])
                )
                for offset, tool_message in enumerate(react_messages[before_tool_messages:]):
                    await append_surface_message(
                        tool_message,
                        iteration=iteration,
                        source_kind="tool_result",
                        operation_suffix=f"tool-result-{call.id}-{offset}",
                        tool_timing={
                            "call_id": call.id,
                            "started_at": tool_started_at,
                            "ended_at": tool_ended_at,
                            "duration_ms": tool_duration_ms,
                            **approval_timing,
                            **({"execution_ms": execution_ms} if execution_ms is not None else {}),
                            "result_kind": result_kind,
                            "is_truncated": is_truncated,
                            "exit_code": exit_code,
                            **({"error_code": error_code} if error_code else {}),
                        },
                    )
                sync_surface_snapshot()
                # 完成态同样先落快照再发事件，避免刷新窗口里看到旧的 running 状态。
                self._upsert_interrupt_tool(
                    turn_id,
                    call_id=call.id,
                    name=call.name,
                    arguments=dict(call.arguments),
                    status="error" if status == "error" else "interrupted" if status == "interrupted" else "completed",
                    result_preview=preview,
                    started_at=tool_started_at,
                    ended_at=tool_ended_at,
                    duration_ms=tool_duration_ms,
                    timing={
                        **approval_timing,
                        **({"execution_ms": execution_ms} if execution_ms is not None else {}),
                        "result_kind": result_kind,
                        "is_truncated": is_truncated,
                        "exit_code": exit_code,
                        **({"error_code": error_code} if error_code else {}),
                    },
                )
                self._tool_monotonic_starts.get(turn_id, {}).pop(call.id, None)
                if not suppress_stream:
                    await self._events.emit(ToolCallCompleted(
                        message.session_key,
                        turn_id,
                        call.id,
                        call.name,
                        status,
                        project_result_preview(preview),
                        tool_started_at,
                        tool_ended_at,
                        tool_duration_ms,
                        approval_requested_at=approval_timing.get("approval_requested_at"),
                        approval_resolved_at=approval_timing.get("approval_resolved_at"),
                        approval_wait_ms=approval_wait_ms,
                        execution_ms=execution_ms,
                        result_kind=result_kind,
                        is_truncated=is_truncated,
                        exit_code=exit_code,
                        error_code=error_code,
                    ))
                group["calls"].append({
                    "call_id": call.id,
                    "name": call.name,
                    "arguments": dict(call.arguments),
                    "result": result.text,
                    "content_blocks": deepcopy(result.content_blocks),
                    "status": status,
                    "started_at": tool_started_at,
                    "ended_at": tool_ended_at,
                    "duration_ms": tool_duration_ms,
                    **approval_timing,
                    **({"execution_ms": execution_ms} if execution_ms is not None else {}),
                    "result_kind": result_kind,
                    "is_truncated": is_truncated,
                    "exit_code": exit_code,
                    **({"error_code": error_code} if error_code else {}),
                })
                tools_used.append(effective_tool_name)
                # 一组内后续工具也可能阻塞或被取消；每完成一个调用就刷新快照，避免丢失已完成结果。
                snapshot = self._interrupt_snapshots[turn_id]
                snapshot["tools_used"] = list(dict.fromkeys(tools_used))
                # 中断/重连快照对外只保存安全投影；原始链仅留在当前模型请求内存。
                snapshot["tool_chain_partial"] = project_tool_chain([*tool_chain, group])
            group_duration_ms = _group_duration_ms(group.get("calls"))
            if group_duration_ms is not None:
                group["group_duration_ms"] = group_duration_ms
                for call_item in group.get("calls", []):
                    if isinstance(call_item, dict):
                        call_item["group_duration_ms"] = group_duration_ms
                # 已完成调用的重连快照也带上并行组墙钟耗时；不把并行调用
                # 简单相加，避免 UI 误读为串行总时长。
                snapshot_tools = self._interrupt_snapshots.get(turn_id, {}).get("tools", [])
                for snapshot_tool in snapshot_tools:
                    if not isinstance(snapshot_tool, dict):
                        continue
                    if any(
                        str(item.get("call_id") or "") == str(snapshot_tool.get("call_id") or "")
                        for item in group.get("calls", [])
                        if isinstance(item, dict)
                    ):
                        snapshot_tool["group_duration_ms"] = group_duration_ms
                # group_duration 在当前 group 完成后才可计算；重新投影链，
                # 让重连收到的 tool_chain_partial 与 tools 快照保持同一口径。
                snapshot = self._interrupt_snapshots.get(turn_id)
                if snapshot is not None:
                    snapshot["tool_chain_partial"] = project_tool_chain([*tool_chain, group])
            tool_chain.append(group)
            await append_context_delta(iteration)
            await append_session_event(
                "step/end",
                iteration=iteration,
                data={"status": "completed", "reason": "tool_results"},
                operation_suffix=f"{iteration}:step-end",
            )
        # 达到最大迭代次数后生成阶段性进度总结，不直接崩溃。
        logger.warning(
            "ReAct 达到最大迭代次数: session=%s iteration=%d tools=%s",
            message.session_key,
            self._max_iterations,
            ", ".join(tools_used) if tools_used else "无",
        )
        summary = await self._summarize_incomplete_progress(
            last_base_messages, react_messages,
            provider=provider,
            reason="max_iterations",
            iteration=self._max_iterations,
            tools_used=tools_used,
        )
        presentation.resolve_response(self._max_iterations + 1, summary, "", final=True)
        await publish_presentation()
        timing = await append_turn_end(
            iteration=self._max_iterations,
            status="incomplete",
            reason="max_iterations",
        )
        return PipelineResult(
            content=summary,
            presentation=presentation.snapshot(),
            thinking=merged_turn_thinking(),
            # 达到最大迭代次数的 fallback 路径没有真正完成终答，没有单轮终答
            # 思考可记录。留空时持久化为空字符串，下次重建历史走 fallback 机制
            # 使用旧 ``reasoning_content`` 字段或请求 Profile 规则补齐 ``reasoning_content=""``。
            final_reasoning="",
            tool_chain=tool_chain,
            tools_used=list(dict.fromkeys(tools_used)),
            context_retry=context_retry,
            llm_user_content=deepcopy(llm_user_content),
            llm_context_frame=llm_context_frame,
            llm_message_timestamp=message_timestamp.isoformat(),
            llm_epoch_id=llm_epoch_id,
            llm_surface_messages=deepcopy(llm_surface_messages),
            llm_surface_persisted=surface_persisted,
            **timing,
        )

    def snapshot_interrupt_state(self, turn_id: str) -> dict[str, Any]:
        """返回当前 Turn 的隔离副本，避免取消后的清理影响中断状态。"""

        state = deepcopy(self._interrupt_snapshots.get(turn_id, {}))
        surface = state.get("llm_surface_messages")
        if not isinstance(surface, list):
            surface = []
            state["llm_surface_messages"] = surface
        partial_reply = str(state.get("partial_reply") or "")
        partial_thinking = str(state.get("partial_thinking") or "")
        if partial_reply or partial_thinking:
            # 流式取消时 Provider 尚未返回完整响应，仍保留已送达用户的模型前缀；
            # 未完成的工具调用继续由语义中断快照单独审计，不能伪造 tool result。
            if not surface or not isinstance(surface[-1], dict) or surface[-1].get("role") != "assistant":
                message: dict[str, Any] = {
                    "role": "assistant",
                    "content": partial_reply,
                }
                if partial_thinking:
                    message["reasoning_content"] = partial_thinking
                surface.append(message)
        return state

    def _upsert_interrupt_tool(
        self,
        turn_id: str,
        *,
        call_id: str,
        name: str,
        arguments: dict[str, Any],
        status: str,
        result_preview: str,
        started_at: str | None = None,
        ended_at: str | None = None,
        duration_ms: int | None = None,
        timing: dict[str, Any] | None = None,
    ) -> None:
        """维护当前进程内 running turn 的工具快照，供刷新/重连后补发 UI 状态。"""

        snapshot = self._interrupt_snapshots.get(turn_id)
        if snapshot is None:
            return
        tools = snapshot.setdefault("tools", [])
        item = {
            "call_id": call_id,
            "name": name,
            "arguments": project_tool_arguments(name, arguments),
            "status": status,
            "result_preview": project_result_preview(result_preview),
        }
        # 仅在已有值时写入可选字段，旧快照和测试夹具仍保持原有 JSON 形状。
        for key, value in (("started_at", started_at), ("ended_at", ended_at)):
            if value:
                item[key] = str(value)
        normalized_duration = _duration_value(duration_ms)
        if normalized_duration is not None:
            item["duration_ms"] = normalized_duration
        if isinstance(timing, dict):
            for key in (
                "approval_requested_at",
                "approval_resolved_at",
                "approval_wait_ms",
                "execution_ms",
                "group_duration_ms",
            ):
                value = timing.get(key)
                if key.endswith("_ms"):
                    number = _duration_value(value)
                    if number is not None:
                        item[key] = number
                elif value:
                    item[key] = str(value)
            # 结果诊断字段只接受有限标量，避免把完整结果、content blocks
            # 或供应商扩展对象意外带入重连快照。
            for key in ("result_kind", "error_code"):
                value = timing.get(key)
                if value is not None and str(value).strip():
                    item[key] = str(value).strip()[:80]
            if timing.get("is_truncated") is not None:
                item["is_truncated"] = bool(timing.get("is_truncated"))
            if timing.get("exit_code") is not None:
                try:
                    exit_code = int(timing.get("exit_code"))
                except (TypeError, ValueError):
                    exit_code = -1
                if exit_code != -1 or timing.get("exit_code") in (-1, "-1"):
                    item["exit_code"] = exit_code
        for index, existing in enumerate(tools):
            if existing.get("call_id") == call_id:
                tools[index] = item
                return
        tools.append(item)

    def discard_interrupt_snapshot(self, turn_id: str) -> None:
        """Turn 结束后幂等释放纯内存快照。"""

        self._interrupt_snapshots.pop(turn_id, None)
        self._tool_monotonic_starts.pop(turn_id, None)

    def interrupt_tool_durations(self, turn_id: str) -> dict[str, int]:
        """返回当前未结束工具截至此刻的单调耗时，供取消路径固定终态。"""

        now = time.perf_counter()
        return {
            call_id: max(0, int(round((now - started) * 1000)))
            for call_id, started in self._tool_monotonic_starts.get(turn_id, {}).items()
        }

    async def _approval_timing(
        self,
        session_key: str,
        turn_id: str,
        call_id: str,
    ) -> dict[str, Any]:
        """读取审批协调器的已记录时间；没有审批时保持空投影。"""

        guard = self._sandbox_guard
        reader = getattr(guard, "approval_timing", None) if guard is not None else None
        if not callable(reader):
            return {}
        try:
            value = await reader(session_key, turn_id, call_id)
        except Exception:
            logger.debug("读取工具审批计时失败", exc_info=True)
            return {}
        return dict(value) if isinstance(value, dict) else {}

    def _usage_trajectory_metadata(
        self,
        *,
        session_key: str,
        turn_id: str,
        iteration: int,
        diagnostic: PromptCacheRequestDiagnostics | None,
        storage_suffix: str,
    ) -> dict[str, Any]:
        """生成幂等请求元数据，并维护 compaction 后的有限恢复窗口。"""

        cache_key = (
            session_key,
            turn_id,
            iteration,
            storage_suffix,
        )
        cached = self._usage_trajectory_metadata_cache.get(cache_key)
        if cached is not None:
            return dict(cached)
        guard_state = diagnostic.guard_state if diagnostic is not None else None
        reason = (
            diagnostic.invalidation_reason
            if diagnostic is not None
            else None
        )
        if storage_suffix and iteration == 1:
            request_kind = "retry"
        elif storage_suffix:
            request_kind = "react_retry"
        elif iteration == 1:
            request_kind = "main"
        else:
            request_kind = "react"

        if reason is CacheInvalidationReason.CACHE_EXPIRED:
            request_type = "cache_expired"
        elif reason is CacheInvalidationReason.GENERATION_CHANGED:
            request_type = "post_compaction"
            self._post_compaction_recovery_remaining[session_key] = 2
        elif reason is not None or diagnostic is None:
            request_type = "cold_start"
        elif iteration > 1:
            request_type = "react"
        elif storage_suffix:
            request_type = "retry"
        elif self._post_compaction_recovery_remaining.get(session_key, 0) > 0:
            request_type = "post_compaction"
            remaining = self._post_compaction_recovery_remaining[session_key] - 1
            if remaining > 0:
                self._post_compaction_recovery_remaining[session_key] = remaining
            else:
                self._post_compaction_recovery_remaining.pop(session_key, None)
        else:
            request_type = "warm_main"

        metadata = {
            "turn_id": turn_id,
            "iteration": max(0, int(iteration)),
            "provider": guard_state.provider if guard_state is not None else "",
            "model": guard_state.model if guard_state is not None else "",
            "wire_api": (
                guard_state.protocol if guard_state is not None else ""
            ),
            "cache_epoch": (
                diagnostic.epoch_id if diagnostic is not None else ""
            ),
            "generation": (
                guard_state.generation if guard_state is not None else 0
            ),
            "request_type": request_type,
            "request_kind": request_kind,
            "cold_start": reason is not None,
            "cache_invalidation_reason": (
                reason.value if reason is not None else None
            ),
        }
        self._usage_trajectory_metadata_cache[cache_key] = dict(metadata)
        return metadata

    def _next_usage_storage_suffix(
        self,
        *,
        session_key: str,
        turn_id: str,
        iteration: int,
    ) -> str:
        """同一 Turn/iteration 的额外 Provider 请求使用稳定子键。"""

        key = (session_key, turn_id, max(1, int(iteration)))
        attempt = self._usage_request_attempts.get(key, 0) + 1
        self._usage_request_attempts[key] = attempt
        return "" if attempt == 1 else f":attempt-{attempt}"

    async def _record_session_usage(
        self,
        session_key: str,
        turn_id: str,
        iteration: int,
        response: LLMResponse,
        request_diagnostic: PromptCacheRequestDiagnostics,
        *,
        storage_suffix: str = "",
    ) -> None:
        usage = getattr(response, "usage", None)
        await self._record_session_usage_values(
            session_key,
            turn_id,
            iteration,
            usage if isinstance(usage, ProviderUsage) else None,
            request_diagnostic,
            storage_suffix=storage_suffix,
        )

    async def _record_session_usage_values(
        self,
        session_key: str,
        turn_id: str,
        iteration: int,
        usage: ProviderUsage | None,
        request_diagnostic: PromptCacheRequestDiagnostics | None,
        *,
        storage_suffix: str = "",
    ) -> None:
        """持久化一次模型调用的最新归一化 usage 样本。"""

        if self._session_usage_writer is None:
            return
        storage_turn_id = f"{turn_id}{storage_suffix}"
        values = {
            "usage_status": "available" if usage is not None else "unavailable",
            "uncached_input_tokens": (
                max(0, int(usage.uncached_input_tokens))
                if usage is not None else 0
            ),
            "cache_read_tokens": (
                max(0, int(usage.cache_read_tokens))
                if usage is not None else 0
            ),
            "cache_write_tokens": (
                max(0, int(usage.cache_write_tokens))
                if usage is not None else 0
            ),
            "output_tokens": (
                max(0, int(usage.output_tokens))
                if usage is not None else 0
            ),
            "metadata": self._usage_trajectory_metadata(
                session_key=session_key,
                turn_id=turn_id,
                iteration=iteration,
                diagnostic=request_diagnostic,
                storage_suffix=storage_suffix,
            ),
        }
        try:
            aggregate = await self._session_usage_writer(
                session_key, storage_turn_id, iteration, values
            )
        except Exception as error:
            # 用量是观测面，持久化故障不能让已经成功的模型响应失败。
            logger.warning("写入会话模型用量失败 session=%s error=%s", session_key, error)
            return
        if not isinstance(aggregate, dict):
            return
        try:
            await self._events.emit(SessionUsageUpdated(
                session_key=session_key,
                turn_id=turn_id,
                total_uncached_input_tokens=int(aggregate.get("total_uncached_input_tokens") or 0),
                total_cache_read_tokens=int(aggregate.get("total_cache_read_tokens") or 0),
                total_cache_write_tokens=int(aggregate.get("total_cache_write_tokens") or 0),
                total_input_tokens=int(aggregate.get("total_input_tokens") or 0),
                cache_hit_rate=(
                    float(aggregate["cache_hit_rate"])
                    if aggregate.get("cache_hit_rate") is not None else None
                ),
                total_output_tokens=int(aggregate.get("total_output_tokens") or 0),
                request_hit_rate=(
                    float(aggregate["request_hit_rate"])
                    if aggregate.get("request_hit_rate") is not None else None
                ),
                available_request_count=int(
                    aggregate.get("available_request_count") or 0
                ),
                unavailable_request_count=int(
                    aggregate.get("unavailable_request_count") or 0
                ),
                scenarios=dict(aggregate.get("scenarios") or {}),
            ))
        except Exception:
            logger.exception("广播会话模型用量失败 session=%s", session_key)

    async def _load_context_measurement(self, session_key: str) -> dict[str, Any] | None:
        cached = self._context_measurements.get(session_key)
        if cached is not None:
            return dict(cached)
        if self._context_usage_loader is None:
            return None
        try:
            loaded = await self._context_usage_loader(session_key)
        except Exception as error:
            logger.warning("读取上下文计量快照失败 session=%s error=%s", session_key, error)
            return None
        if not isinstance(loaded, dict):
            return None
        snapshot = dict(loaded)
        self._context_measurements[session_key] = snapshot
        return dict(snapshot)

    async def _persist_context_measurement(
        self,
        session_key: str,
        snapshot: dict[str, Any],
    ) -> None:
        self._context_measurements[session_key] = dict(snapshot)
        if self._context_usage_writer is None:
            return
        try:
            await self._context_usage_writer(session_key, dict(snapshot))
        except Exception as error:
            # 计量快照是观察面，写入失败不能让当前模型请求失败；下次请求
            # 仍会用内存锚点继续投影，后台日志保留故障定位线索。
            logger.warning("写入上下文计量快照失败 session=%s error=%s", session_key, error)

    async def _summarize_incomplete_progress(
        self,
        base_messages: list[dict[str, Any]],
        react_messages: list[dict[str, Any]],
        *,
        reason: str,
        iteration: int,
        tools_used: list[str],
        provider: ProviderApi | None = None,
    ) -> str:
        """ReAct 达到上限时调 LLM 生成用户可读的阶段性进度总结。"""

        summary_prompt = (
            f"[收尾原因] {reason}\n"
            f"[已执行轮次] {iteration}\n"
            f"[已调用工具] {', '.join(tools_used[-8:]) if tools_used else '无'}\n\n"
            + _INCOMPLETE_SUMMARY_PROMPT
        )
        try:
            response = await (provider or self._provider).chat(
                [*base_messages, *react_messages,
                 {"role": "user", "content": summary_prompt}],
                tools=[],
                max_tokens=_SUMMARY_MAX_TOKENS,
                tool_choice="none",
            )
            text = str(response.content or "").strip()
            if text:
                return text
        except Exception as error:
            logger.warning("生成进度收尾总结失败: %s", error)
        # 模型收尾失败时返回固定兜底文案。
        tool_text = "、".join(tools_used[-8:]) if tools_used else "无"
        done = f"已尝试 {iteration} 轮，调用工具 {len(tools_used)} 次（{tool_text}）。"
        return (
            f"这次任务还没完全收束。{done}"
            "我先停在当前进度，后续会继续基于已有工具结果补齐缺失信息并给你最终结论。"
        )


def _log_prompt_cache_usage(
    *,
    session_key: str,
    iteration: int,
    prompt_tokens: int | None,
    hit_tokens: int | None,
) -> None:
    """记录供应商返回的 Prompt Cache 指标，不用缺失值伪造命中率。"""

    if prompt_tokens is None or hit_tokens is None:
        return
    rate = (hit_tokens / prompt_tokens * 100.0) if prompt_tokens > 0 else 0.0
    logger.info(
        "prompt_cache: session=%s iteration=%d hit=%d/%d rate=%.2f%%",
        session_key,
        iteration,
        hit_tokens,
        prompt_tokens,
        rate,
    )


def _log_prompt_cache_guard(
    *,
    session_key: str,
    iteration: int,
    epoch_id: str,
    reason: CacheInvalidationReason | None,
) -> None:
    """在发送前留下无敏感 Guard 轨迹，传输失败时仍可定位缓存代际。"""

    logger.info(
        "prompt_cache_guard: session=%s iteration=%d epoch=%s reason=%s",
        session_key,
        iteration,
        epoch_id,
        reason.value if reason is not None else "none",
    )


def _provider_pressure_tokens(response: LLMResponse) -> int | None:
    """提取供应商 prompt-side usage；输出 token 不参与上下文压力。"""

    usage = getattr(response, "usage", None)
    if usage is not None:
        return max(0, int(usage.pressure_tokens))
    value = response.cache_prompt_tokens
    if value is None:
        return None
    return max(0, int(value))


def _drop_current_surface_suffix(
    history: list[dict[str, Any]],
    *,
    context_frame: str,
    user_content: object | None,
) -> list[dict[str, Any]]:
    """压缩重载 surface 后移除本轮已写入的尾部，避免组装器再次追加。"""

    current: list[dict[str, Any]] = []
    if context_frame:
        current.append({"role": "user", "content": context_frame})
    if user_content is not None:
        current.append({"role": "user", "content": deepcopy(user_content)})
    if not current or len(history) < len(current):
        return history
    if history[-len(current):] != current:
        return history
    return history[:-len(current)]


def _fallback_request_snapshot(
    *,
    provider: object,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    tool_choice: str,
    max_tokens: int | None = None,
    prompt_cache_policy: ProviderCachePolicy | None = None,
) -> ProviderRequestSnapshot:
    """为未实现观察回调的旧 Provider 构造等价请求域。"""

    extra_body = getattr(provider, "_extra_body", {})
    properties: dict[str, Any] = {
        "model": str(getattr(provider, "model", "") or ""),
        "max_tokens": (
            max_tokens
            if max_tokens is not None
            else getattr(provider, "max_tokens", None)
        ),
        "tool_choice": tool_choice,
    }
    if isinstance(extra_body, dict) and extra_body:
        properties["extra_body"] = dict(extra_body)
    if prompt_cache_policy is not None:
        properties.update(prompt_cache_policy.safe_request_fields)
    return ProviderRequestSnapshot(
        protocol=str(getattr(provider, "wire_api", "") or ""),
        messages=tuple(deepcopy(messages)),
        tools=tuple(deepcopy(tools)),
        properties=properties,
    )


def _request_guard_input(
    *,
    snapshot: ProviderRequestSnapshot,
    provider: object,
    header: dict[str, Any],
    generation: int,
    baseline_reason: CacheInvalidationReason | None,
    prompt_cache_policy: ProviderCachePolicy | None,
) -> RequestPrefixGuardInput:
    """把最终 Provider 快照与业务缓存域合并为 Guard 输入。"""

    cache_policy = (
        dict(prompt_cache_policy.safe_request_fields)
        if prompt_cache_policy is not None
        else {}
    )
    return RequestPrefixGuardInput(
        messages=snapshot.messages,
        tools=snapshot.tools,
        properties=dict(snapshot.properties),
        provider=str(getattr(provider, "provider_name", "") or ""),
        model=str(getattr(provider, "model", "") or ""),
        protocol=snapshot.protocol,
        cache_policy=cache_policy,
        stable_prefix_hash=str(header.get("stable_prefix_hash") or ""),
        generation=max(0, int(generation)),
        baseline_reason=baseline_reason,
        observed_at=datetime.now(_LOCAL_TZ),
    )


def _request_header_identity(
    provider: object,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    tool_choice: str,
    max_tokens: int | None = None,
    prompt_cache_policy: ProviderCachePolicy | None = None,
    tool_schema_plan: ToolSchemaPlan | None = None,
) -> dict[str, Any]:
    """提取影响缓存域的 header；正文仍只通过消息哈希诊断。"""

    system = messages[0].get("content") if messages and messages[0].get("role") == "system" else ""
    configured_max_tokens = max_tokens
    if configured_max_tokens is None:
        configured_max_tokens = getattr(provider, "max_tokens", None)
    extra_body = getattr(provider, "_extra_body", {})
    return {
        "provider": str(getattr(provider, "provider_name", "") or ""),
        "model": str(getattr(provider, "model", "") or ""),
        # Wire API 是缓存域的一部分；同一模型切换协议必须开启新的诊断 epoch。
        "wire_api": str(getattr(provider, "wire_api", "") or ""),
        "prompt_cache_policy": (
            prompt_cache_policy.safe_request_fields
            if prompt_cache_policy is not None
            else {}
        ),
        "tool_schema_plan": (
            tool_schema_plan.cache_identity()
            if tool_schema_plan is not None
            else {}
        ),
        "system": system,
        "stable_prefix_hash": canonical_header_hash({"system": system}),
        "tools": tools,
        "options": {
            "max_tokens": configured_max_tokens,
            "tool_choice": tool_choice,
            "extra_body": extra_body if isinstance(extra_body, dict) else {},
        },
    }


def _context_as_of_seq(message: InboundMessage) -> int | None:
    """从受控的当前用户 source_ref 推导快照所在消息序号。"""

    source_ref = str(message.metadata.get("current_user_source_ref") or "")
    try:
        return max(0, int(source_ref.rsplit(":", 1)[1]) - 1)
    except (IndexError, ValueError):
        return None


def _build_deferred_tools_hint(
    tools: Any,
    visible: set[str] | None = None,
    *,
    allowed_names: set[str] | None = None,
) -> str:
    """构建未加载工具目录，让模型在调用 tool_search 前知道有哪些工具可用。

    对齐 Akashic 的 build_deferred_tools_hint() 行为：列出当前 Turn 不可见
    但已注册的工具名，并说明通过 tool_search 的加载方式。
    """

    if tools is None:
        return ""
    try:
        registered = getattr(tools, "get_registered_names", None)
        if callable(registered):
            all_names = set(registered())
        else:
            all_names = set(getattr(tools, "_tools", {}).keys())
    except Exception:
        return ""
    if not all_names:
        return ""
    if allowed_names is not None:
        all_names.intersection_update(allowed_names)
    visible_set = visible or set()
    deferred = [name for name in sorted(all_names) if name not in visible_set]
    if not deferred:
        return ""
    lines = ["【未加载工具目录（知道名字但 schema 未暴露）】"]
    lines.append(f"内置: {', '.join(deferred)}")
    lines.append(
        f"\n共 {len(deferred)} 个。优先使用当前活跃工具；只有当任务需要工具但当前活跃工具无法完成、且未加载目录中可能存在合适工具时，才调用 tool_search。\n"
        "如果当前工具已足够或任务无需工具，则不要调用 tool_search。\n"
        "加载方式：\n"
        "- 已知工具名 → tool_search(query=\"select:工具名\")，支持逗号分隔多个\n"
        "- 描述功能   → tool_search(query=\"关键词\") 搜索匹配"
    )
    return "\n".join(lines) + "\n\n"


def _allowed_tool_names(tools: ToolRegistry, project_mcp_tools: set[str]) -> set[str]:
    """保留全局工具和当前项目 MCP，排除其他已加载项目的 MCP。"""

    return {
        name
        for name in tools.get_registered_names()
        if (
            (meta := tools.get_metadata(name)) is None
            or meta.source_type != "mcp"
            or not meta.source_name.startswith("project:")
            or name in project_mcp_tools
        )
    }


def _generic_dispatcher_allowed_names(
    tools: ToolRegistry,
    requested_names: list[str] | None,
    catalog: set[str] | None,
) -> set[str] | None:
    """重新计算消息级允许集合；目录变化不能扩大原始调用范围。"""

    if requested_names is None:
        return catalog
    source = catalog if catalog is not None else tools.get_registered_names()
    return set(requested_names) & source


__all__ = ["Pipeline"]
