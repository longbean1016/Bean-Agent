"""工具调用质量评测 Runner。

默认 dry-run，只检查数据集和 fixture，不调用模型。只有显式传入 ``--live``
才会创建 BeanAgent Runtime、执行真实模型请求，并把每条案例写入结果文件。
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import shutil
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from eval.tool_quality.tool_evaluator import ActualToolCall, evaluate_case

TOOL_QUALITY_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = TOOL_QUALITY_ROOT / "datasets" / "tool_usage_v1.jsonl"
DEFAULT_OUTPUT = TOOL_QUALITY_ROOT / "results" / "tool-baseline-v1.json"
RUN_SCHEMA_VERSION = "tool-eval-run-v1"
EVALUATOR_VERSION = "tool-evaluator-v1"
_SCORE_COMMENTS = {
    "tool_selection_correct": "实际工具序列是否与 expected_calls 的工具序列一致",
    "tool_arguments_correct": "expected_calls 的参数检查是否全部通过",
    "tool_status_correct": "每个预期工具调用的实际状态是否属于 allowed_statuses",
    "tool_success": "requires_tool_success=true 时，预期工具调用是否成功；不适用时不上传",
    "tool_efficiency_correct": "工具调用次数是否位于 min_tool_calls 与 max_tool_calls 之间",
    "no_unexpected_tool": "是否没有调用 forbidden_tools 中的工具",
    "no_tool_when_not_needed": "should_use_tools=false 时是否保持零工具调用；不适用时不上传",
    "tool_loop_detected": "是否出现相同工具加相同参数的重复调用",
    "tool_trajectory_pass": "工具选择、参数、状态、次数、禁用工具、循环和截断检查是否全部通过",
    "tool_call_count": "实际发生的工具调用次数",
    "latency_ms": "本轮端到端耗时，单位毫秒",
    "failure_type": "确定性工具轨迹失败类型",
}
_TRUNCATION_MARKERS = (
    "[已截断：",
    "[已截断",
    "只返回前一部分",
)


def load_cases(path: str | Path = DEFAULT_DATASET) -> list[dict[str, Any]]:
    """读取 JSONL 数据集；空行忽略，单行解析失败立即报错。"""

    dataset_path = Path(path)
    cases: list[dict[str, Any]] = []
    with dataset_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                value = json.loads(text)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"数据集第 {line_number} 行不是合法 JSON：{error}"
                ) from error
            if not isinstance(value, dict):
                raise ValueError(f"数据集第 {line_number} 行必须是 JSON 对象")
            cases.append(value)
    return cases


def select_cases(
    cases: Sequence[Mapping[str, Any]],
    *,
    split: str | None = None,
    case_ids: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """按 split 和 case ID 选择案例，保持数据集原始顺序。"""

    wanted_ids = {str(item) for item in case_ids}
    selected: list[dict[str, Any]] = []
    for case in cases:
        metadata = case.get("metadata")
        meta = metadata if isinstance(metadata, Mapping) else {}
        case_id = str(case.get("id") or "")
        if split and str(meta.get("split") or "") != split:
            continue
        if wanted_ids and case_id not in wanted_ids:
            continue
        selected.append(dict(case))
    return selected


def _dataset_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _fixture_source(case: Mapping[str, Any]) -> Path | None:
    metadata = case.get("metadata")
    meta = metadata if isinstance(metadata, Mapping) else {}
    fixture = meta.get("fixture")
    if not isinstance(fixture, Mapping):
        return None
    workspace = str(fixture.get("workspace") or "").strip()
    if not workspace:
        return None
    source = (TOOL_QUALITY_ROOT / workspace).resolve()
    try:
        source.relative_to(TOOL_QUALITY_ROOT.resolve())
    except ValueError as error:
        raise ValueError(f"fixture 越出 tool_quality 目录：{workspace}") from error
    return source


def _prepare_fixture(case: Mapping[str, Any], destination: Path) -> Path | None:
    source = _fixture_source(case)
    if source is None:
        return None
    if not source.is_dir():
        raise FileNotFoundError(f"fixture 不存在：{source}")
    shutil.copytree(source, destination)
    return destination


def dry_run_report(
    cases: Sequence[Mapping[str, Any]],
    *,
    dataset_path: Path,
    run_name: str,
) -> dict[str, Any]:
    """校验所选案例和 fixture，不构造 Runtime。"""

    planned: list[dict[str, Any]] = []
    for case in cases:
        case_id = str(case.get("id") or "")
        source = _fixture_source(case)
        fixture_ok = source is None or source.is_dir()
        planned.append(
            {
                "case_id": case_id,
                "question": str((case.get("input") or {}).get("question") or ""),
                "split": str((case.get("metadata") or {}).get("split") or ""),
                "fixture": str(source) if source is not None else None,
                "fixture_ok": fixture_ok,
            }
        )
    return {
        "schema_version": RUN_SCHEMA_VERSION,
        "mode": "dry_run",
        "run_name": run_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset_path.resolve()),
        "dataset_sha256": _dataset_sha256(dataset_path),
        "case_count": len(planned),
        "cases": planned,
    }


def _load_persisted_tool_calls(
    core: Any,
    session_key: str,
    turn_id: str,
) -> list[dict[str, Any]]:
    rows = core.sessions.store.fetch_session_messages(session_key)
    assistant = next(
        (
            row
            for row in reversed(rows)
            if row.get("role") == "assistant" and row.get("turn_id") == turn_id
        ),
        None,
    )
    if assistant is None:
        assistant = next(
            (row for row in reversed(rows) if row.get("role") == "assistant"),
            None,
        )
    chain = assistant.get("tool_chain") if isinstance(assistant, Mapping) else None
    if not isinstance(chain, list):
        return []
    calls: list[dict[str, Any]] = []
    for group in chain:
        if not isinstance(group, Mapping):
            continue
        group_calls = group.get("calls")
        if not isinstance(group_calls, list):
            continue
        calls.extend(
            dict(call) for call in group_calls if isinstance(call, Mapping)
        )
    return calls


def _looks_truncated(result_text: str) -> bool:
    return any(marker in result_text for marker in _TRUNCATION_MARKERS)


def _merge_actual_calls(
    started: Sequence[Any],
    completed: Sequence[Any],
    persisted: Sequence[Mapping[str, Any]],
) -> list[ActualToolCall]:
    persisted_by_id = {
        str(call.get("call_id") or ""): call
        for call in persisted
        if str(call.get("call_id") or "")
    }
    completed_by_id = {
        str(event.call_id): event for event in completed
    }
    merged: list[ActualToolCall] = []
    seen: set[str] = set()

    for event in started:
        call_id = str(event.call_id)
        seen.add(call_id)
        saved = persisted_by_id.get(call_id, {})
        completion = completed_by_id.get(call_id)
        arguments = saved.get("_model_arguments") or saved.get("arguments")
        if not isinstance(arguments, Mapping):
            arguments = event.arguments
        result_text = str(
            saved.get("_model_result")
            or saved.get("result")
            or (completion.result_preview if completion is not None else "")
            or ""
        )
        status = (
            completion.status
            if completion is not None
            else saved.get("status")
        )
        merged.append(
            ActualToolCall(
                call_id=call_id,
                tool=str(event.tool_name or saved.get("name") or ""),
                arguments=dict(arguments),
                status=str(status) if status is not None else None,
                result_preview=str(
                    (completion.result_preview if completion is not None else "")
                    or saved.get("result_preview")
                    or ""
                ),
                result_text=result_text,
                result_truncated=_looks_truncated(result_text),
                error_code=(
                    completion.error_code
                    if completion is not None
                    else saved.get("error_code")
                ),
                duration_ms=(
                    completion.duration_ms
                    if completion is not None
                    else saved.get("duration_ms")
                ),
            )
        )

    # 某些历史或异常路径可能没有 Started 事件，但持久化 tool_chain 仍完整；
    # 为保证评测不丢调用，按持久化顺序补齐。
    for call in persisted:
        call_id = str(call.get("call_id") or "")
        if not call_id or call_id in seen:
            continue
        arguments = call.get("_model_arguments") or call.get("arguments")
        result_text = str(call.get("_model_result") or call.get("result") or "")
        merged.append(
            ActualToolCall(
                call_id=call_id,
                tool=str(call.get("name") or ""),
                arguments=dict(arguments) if isinstance(arguments, Mapping) else {},
                status=str(call.get("status")) if call.get("status") is not None else None,
                result_preview=str(call.get("result_preview") or ""),
                result_text=result_text,
                result_truncated=_looks_truncated(result_text),
                error_code=str(call["error_code"]) if call.get("error_code") else None,
                duration_ms=(
                    int(call["duration_ms"])
                    if call.get("duration_ms") is not None
                    else None
                ),
            )
        )
    return merged


def _usage_summary(generations: Sequence[Any]) -> dict[str, Any]:
    available = [event for event in generations if bool(event.usage_available)]
    uncached = sum(int(event.uncached_input_tokens or 0) for event in available)
    cache_read = sum(int(event.cache_read_tokens or 0) for event in available)
    cache_write = sum(int(event.cache_write_tokens or 0) for event in available)
    output = sum(int(event.output_tokens or 0) for event in available)
    total_input = sum(int(event.total_input_tokens or 0) for event in available)
    total_input = total_input or (uncached + cache_read + cache_write)
    return {
        "available": bool(available),
        "uncached_input_tokens": uncached,
        "cache_read_tokens": cache_read,
        "cache_write_tokens": cache_write,
        "output_tokens": output,
        "total_input_tokens": total_input,
        "cache_hit_rate": (
            cache_read / total_input if total_input > 0 else None
        ),
    }


def _score_value(value: object) -> tuple[float | str, str]:
    if isinstance(value, bool):
        return (1.0 if value else 0.0), "BOOLEAN"
    if isinstance(value, (int, float)):
        return float(value), "NUMERIC"
    return str(value), "CATEGORICAL"


def _score_id(trace_id: str, name: str, index: int = 0) -> str:
    seed = f"{trace_id}:{name}:{index}"
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:32]


def _format_tool_sequence(value: object) -> str:
    if not isinstance(value, list) or not value:
        return "无工具"
    return " -> ".join(str(item) for item in value)


def _score_comment(
    name: str,
    *,
    value: object,
    evaluation: Mapping[str, Any],
    case: Mapping[str, Any],
) -> str:
    """把指标含义和本次实际结果合成为一条可读注释。"""

    base = _SCORE_COMMENTS.get(name, name)
    metadata = case.get("metadata")
    meta = metadata if isinstance(metadata, Mapping) else {}
    expected_tools = _format_tool_sequence(evaluation.get("expected_tools"))
    actual_tools = _format_tool_sequence(evaluation.get("actual_tools"))
    actual_count = evaluation.get("tool_call_count")
    argument_failures = list(evaluation.get("argument_failures") or [])
    status_failures = list(evaluation.get("status_failures") or [])
    failure_types = list(evaluation.get("failure_types") or [])

    if name == "tool_selection_correct":
        return f"{base}。期望：{expected_tools}；实际：{actual_tools}"
    if name == "tool_arguments_correct":
        detail = "失败参数：" + ", ".join(argument_failures) if argument_failures else "参数检查全部通过"
        return f"{base}。{detail}"
    if name == "tool_status_correct":
        detail = "异常状态：" + ", ".join(status_failures) if status_failures else "工具状态符合预期"
        return f"{base}。{detail}"
    if name == "tool_success":
        detail = "异常状态：" + ", ".join(status_failures) if status_failures else "预期工具调用成功"
        return f"{base}。{detail}"
    if name in {"tool_efficiency_correct", "tool_call_count"}:
        try:
            minimum = int(meta.get("min_tool_calls", 0))
            maximum = int(meta.get("max_tool_calls", 0))
            expected_range = str(minimum) if minimum == maximum else f"{minimum}～{maximum}"
        except (TypeError, ValueError):
            expected_range = "未知"
        return f"{base}。期望 {expected_range} 次；实际 {actual_count} 次"
    if name == "no_unexpected_tool":
        forbidden = {str(item) for item in (meta.get("forbidden_tools") or [])}
        violations = [str(item) for item in (evaluation.get("actual_tools") or []) if str(item) in forbidden]
        detail = "调用了禁止工具：" + ", ".join(violations) if violations else "未调用禁止工具"
        return f"{base}。{detail}"
    if name == "no_tool_when_not_needed":
        return f"{base}。本案例无需工具；实际调用 {actual_count} 次"
    if name == "tool_loop_detected":
        detail = "检测到重复工具调用" if value else "未检测到重复工具调用"
        return f"{base}。{detail}"
    if name == "tool_trajectory_pass":
        detail = "失败类型：" + ", ".join(failure_types) if failure_types else "全部检查通过"
        return f"{base}。{detail}"
    if name == "latency_ms":
        return f"{base}。实际耗时 {value} ms"
    if name == "failure_type":
        return f"{base}：{value}"
    return base


def _upload_evaluation_scores(
    observer: Any | None,
    *,
    turn_id: str,
    trace_id: str,
    evaluation: Mapping[str, Any],
    score_metadata: Mapping[str, Any],
    latency_ms: int | None,
    case: Mapping[str, Any],
) -> dict[str, Any]:
    """把确定性评测结果写成 Langfuse Trace Scores。

    本地 JSON 始终是评测结果的权威来源；这里只做可选的展示层回写，
    单条 Score 上传失败不能中断其余 Score 或离线评测。
    """

    if observer is None:
        return {"status": "disabled", "reason": "Langfuse Observer 未启用", "uploaded": [], "errors": []}
    if not turn_id or not trace_id:
        return {"status": "trace_missing", "reason": "没有可用的 turn_id/trace_id", "uploaded": [], "errors": []}

    values: list[tuple[str, object]] = [
        ("tool_selection_correct", evaluation.get("tool_selection_correct")),
        ("tool_arguments_correct", evaluation.get("tool_arguments_correct")),
        ("tool_status_correct", evaluation.get("tool_status_correct")),
        ("tool_success", evaluation.get("tool_success")),
        ("tool_efficiency_correct", evaluation.get("tool_efficiency_correct")),
        ("no_unexpected_tool", evaluation.get("no_unexpected_tool")),
        ("no_tool_when_not_needed", evaluation.get("no_tool_when_not_needed")),
        ("tool_loop_detected", evaluation.get("tool_loop_detected")),
        ("tool_trajectory_pass", evaluation.get("tool_trajectory_pass")),
        ("tool_call_count", evaluation.get("tool_call_count")),
        ("latency_ms", latency_ms),
    ]
    uploaded: list[str] = []
    errors: list[str] = []
    for name, value in values:
        if value is None:
            continue
        score_value, data_type = _score_value(value)
        try:
            ok = observer.score_trace(
                turn_id,
                name,
                score_value,
                data_type=data_type,
                score_id=_score_id(trace_id, name),
                comment=_score_comment(name, value=value, evaluation=evaluation, case=case),
                metadata=dict(score_metadata),
            )
        except Exception as error:
            errors.append(f"{name}: {type(error).__name__}: {error}")
            continue
        if ok:
            uploaded.append(name)
        else:
            errors.append(f"{name}: score_trace 未找到 Trace")

    for index, failure in enumerate(evaluation.get("failure_types") or []):
        name = "failure_type"
        try:
            ok = observer.score_trace(
                turn_id,
                name,
                str(failure),
                data_type="CATEGORICAL",
                score_id=_score_id(trace_id, name, index),
                comment=_score_comment(name, value=failure, evaluation=evaluation, case=case),
                metadata=dict(score_metadata),
            )
        except Exception as error:
            errors.append(f"{name}[{index}]: {type(error).__name__}: {error}")
            continue
        if ok:
            uploaded.append(f"{name}:{failure}")
        else:
            errors.append(f"{name}[{index}]: score_trace 未找到 Trace")

    return {
        "status": "ok" if not errors else ("partial" if uploaded else "error"),
        "uploaded": uploaded,
        "errors": errors,
    }


async def _run_live_case(
    case: Mapping[str, Any],
    *,
    config_path: Path | None = None,
    timeout_s: float,
    config_override: Any | None = None,
    provider_override: Any | None = None,
    run_name: str = "",
    dataset_hash: str = "",
    variant: str = "baseline",
    upload_langfuse: bool = False,
    langfuse_observer_override: Any | None = None,
    enable_langfuse: bool = True,
    close_langfuse_observer: bool = True,
) -> dict[str, Any]:
    # 延迟导入，使 dry-run 和 Evaluator 单测不依赖完整 Web/Provider 装配。
    from agent.config_models import Config
    from agent.event_bus import (
        GenerationCompleted,
        GenerationStarted,
        ToolCallCompleted,
        ToolCallStarted,
        TurnFinished,
    )
    from agent.message_bus import InboundMessage
    from bootstrap.app import AppRuntime, build_core_runtime

    case_id = str(case.get("id") or "")
    case_root = Path(tempfile.mkdtemp(prefix=f"beanagent-eval-{case_id}-"))
    fixture_workspace = case_root / "workspace"
    runtime_root = case_root / "runtime"
    core: Any | None = None
    runtime: Any | None = None
    started = time.perf_counter()
    turn_finished: list[Any] = []
    tool_started: list[Any] = []
    tool_completed: list[Any] = []
    generations: list[Any] = []
    generation_started: list[Any] = []
    outbound: list[Any] = []

    try:
        _prepare_fixture(case, fixture_workspace)
        # no_tool 案例没有 fixture，也必须有一个空的临时工作区才能绑定 Session。
        fixture_workspace.mkdir(parents=True, exist_ok=True)
        config = config_override or Config.load(config_path)
        # 工具评测默认关闭长期记忆，并固定单 Turn 执行，避免跨案例污染。
        config.memory.enabled = False
        config.agent.max_concurrent_turns = 1
        config.agent.max_queued_turns = 0

        core = build_core_runtime(
            config,
            runtime_root,
            provider=provider_override,
            enable_langfuse=enable_langfuse,
        )
        runtime = AppRuntime(core)
        if langfuse_observer_override is not None:
            core.langfuse_observer = langfuse_observer_override
            install = getattr(langfuse_observer_override, "install", None)
            if callable(install):
                install(core.event_bus)
        metadata = case.get("metadata")
        meta = metadata if isinstance(metadata, Mapping) else {}
        trace_metadata = {
            "eval_environment": "offline_eval",
            "case_id": case_id,
            "split": str(meta.get("split") or ""),
            "category": str(meta.get("category") or ""),
            "difficulty": str(meta.get("difficulty") or ""),
            "expected_tools": list(meta.get("expected_tools") or []),
            "expected_call_count": len(meta.get("expected_calls") or []),
            "run_name": run_name,
            "dataset_hash": dataset_hash,
            "variant": variant,
            "evaluator_version": EVALUATOR_VERSION,
        }
        if core.langfuse_observer is not None:
            core.langfuse_observer.configure_next_trace(
                metadata=trace_metadata,
                tags=[
                    "offline_eval",
                    "tool_quality",
                    f"split:{trace_metadata['split']}",
                    f"variant:{variant}",
                ],
            )
        # 当前数据集明确是离线评测；直接移除会访问外部网络的工具，
        # 防止模型误调用真实搜索/抓取而产生不可复现的副作用。
        if not bool(meta.get("network_required", False)):
            for tool_name in ("web_search", "web_fetch"):
                core.tools.unregister(tool_name)
        core.event_bus.on(ToolCallStarted, tool_started.append)
        core.event_bus.on(ToolCallCompleted, tool_completed.append)
        core.event_bus.on(GenerationStarted, generation_started.append)
        core.event_bus.on(GenerationCompleted, generations.append)
        core.event_bus.on(TurnFinished, turn_finished.append)

        workspace_record = core.sessions.store.create_workspace(
            str(fixture_workspace.resolve()),
            title=case_id,
        )
        chat_id = f"{case_id}:{uuid4().hex}"
        session_key = f"eval:{chat_id}"
        await core.sessions.get_or_create(
            session_key,
            workspace_id=str(workspace_record["id"]),
            sandbox_mode="workspace-write",
        )
        core.message_bus.subscribe_outbound("eval", outbound.append)
        request_id = uuid4().hex
        await core.message_bus.publish_inbound(
            InboundMessage(
                channel="eval",
                sender="tool-eval-runner",
                chat_id=chat_id,
                content=str((case.get("input") or {}).get("question") or ""),
                metadata={"request_id": request_id},
            )
        )
        await asyncio.wait_for(core.agent_loop.run_once(), timeout=timeout_s)

        final_message = outbound[-1] if outbound else None
        finished = turn_finished[-1] if turn_finished else None
        turn_id = str(
            (final_message.metadata.get("turn_id") if final_message is not None else "")
            or (finished.turn_id if finished is not None else "")
        )
        trace_id = (
            core.langfuse_observer.trace_id_for_turn(turn_id)
            if core.langfuse_observer is not None and turn_id
            else None
        )
        persisted = _load_persisted_tool_calls(core, session_key, turn_id)
        actual_calls = _merge_actual_calls(tool_started, tool_completed, persisted)
        final_answer = str(final_message.content if final_message is not None else "")
        if not final_answer:
            rows = core.sessions.store.fetch_session_messages(session_key)
            assistant = next(
                (row for row in reversed(rows) if row.get("role") == "assistant"),
                None,
            )
            if assistant is not None:
                final_answer = str(assistant.get("content") or "")
        evaluation = evaluate_case(
            case,
            actual_calls,
            final_answer,
            workspace=fixture_workspace,
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000)
        latency_ms = (
            final_message.metadata.get("duration_ms")
            if final_message is not None
            else None
        )
        route = generation_started[0] if generation_started else None
        status = str(
            (final_message.metadata.get("status") if final_message is not None else "")
            or (finished.status if finished is not None else "unknown")
        )
        score_metadata = {
            "case_id": case_id,
            "split": str(meta.get("split") or ""),
            "run_name": run_name,
            "dataset_hash": dataset_hash,
            "variant": variant,
            "evaluator_version": EVALUATOR_VERSION,
        }
        langfuse_upload = _upload_evaluation_scores(
            core.langfuse_observer,
            turn_id=turn_id,
            trace_id=trace_id or "",
            evaluation=evaluation.to_dict(),
            score_metadata=score_metadata,
            latency_ms=int(latency_ms) if latency_ms is not None else elapsed_ms,
            case=case,
        ) if upload_langfuse else {"status": "not_requested", "uploaded": [], "errors": []}
        return {
            "case_id": case_id,
            "status": status,
            "turn_id": turn_id,
            "trace_id": trace_id,
            "final_answer": final_answer,
            "actual_calls": [
                {
                    **asdict(call),
                    "arguments": dict(call.arguments),
                }
                for call in actual_calls
            ],
            "evaluation": evaluation.to_dict(),
            "route": {
                "provider": str(getattr(route, "provider", "") or ""),
                "model": str(getattr(route, "model", "") or ""),
                "wire_api": str(getattr(route, "wire_api", "") or ""),
                "endpoint_host": str(getattr(route, "endpoint_host", "") or ""),
                "adapter": str(getattr(route, "adapter", "") or ""),
            },
            "latency_ms": int(latency_ms) if latency_ms is not None else elapsed_ms,
            "usage": _usage_summary(generations),
            "generation_count": len(generations),
            "langfuse_upload": langfuse_upload,
        }
    except Exception as error:
        elapsed_ms = round((time.perf_counter() - started) * 1000)
        empty_evaluation = evaluate_case(
            case,
            [],
            "",
            workspace=fixture_workspace if fixture_workspace.exists() else None,
        ).to_dict()
        # Runner 本身失败不能被无工具案例的“空轨迹”误判为通过。
        empty_evaluation["tool_trajectory_pass"] = False
        empty_evaluation["failure_types"] = [
            "runner_error",
            *empty_evaluation.get("failure_types", []),
        ]
        return {
            "case_id": case_id,
            "status": "runner_error",
            "final_answer": "",
            "actual_calls": [],
            "evaluation": empty_evaluation,
            "route": {},
            "latency_ms": elapsed_ms,
            "usage": _usage_summary(generations),
            "generation_count": len(generations),
            "langfuse_upload": {"status": "skipped", "reason": "runner_error", "uploaded": [], "errors": []},
            "error": f"{type(error).__name__}: {error}",
        }
    finally:
        if runtime is not None:
            if core is not None and not close_langfuse_observer:
                # 共享 Observer 由 run_live_cases 在全部案例结束后统一关闭。
                core.langfuse_observer = None
            await runtime.shutdown()
        shutil.rmtree(case_root, ignore_errors=True)


def _summarize(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = len(records)
    passed = sum(
        1
        for record in records
        if bool((record.get("evaluation") or {}).get("tool_trajectory_pass"))
    )
    runner_errors = sum(1 for record in records if record.get("status") == "runner_error")
    upload_ok = sum(
        1
        for record in records
        if (record.get("langfuse_upload") or {}).get("status") == "ok"
    )
    upload_errors = sum(
        1
        for record in records
        if (record.get("langfuse_upload") or {}).get("status") in {"partial", "error"}
    )
    failures: dict[str, int] = {}
    for record in records:
        evaluation = record.get("evaluation") or {}
        for failure in evaluation.get("failure_types") or []:
            failures[str(failure)] = failures.get(str(failure), 0) + 1
    return {
        "case_count": total,
        "tool_trajectory_pass": passed,
        "tool_trajectory_pass_rate": (passed / total) if total else None,
        "runner_error_count": runner_errors,
        "langfuse_upload_ok_count": upload_ok,
        "langfuse_upload_error_count": upload_errors,
        "failure_type_counts": dict(sorted(failures.items())),
    }


async def run_live_cases(
    cases: Sequence[Mapping[str, Any]],
    *,
    config_path: Path,
    timeout_s: float,
    run_name: str,
    dataset_path: Path,
    variant: str,
    upload_langfuse: bool,
) -> dict[str, Any]:
    """顺序执行真实案例；每条案例使用独立 Runtime 和临时 workspace。"""

    records: list[dict[str, Any]] = []
    dataset_hash = _dataset_sha256(dataset_path)
    shared_observer: Any | None = None
    try:
        from agent.event_bus import EventBus
        from observability.langfuse_observer import create_langfuse_observer_from_env

        shared_observer = create_langfuse_observer_from_env(EventBus())
    except Exception as error:
        print(
            f"Langfuse 共享 Observer 初始化失败，将仅保留本地评分：{type(error).__name__}: {error}",
            file=sys.stderr,
            flush=True,
        )
    try:
        for index, case in enumerate(cases, start=1):
            print(
                f"[{index}/{len(cases)}] 运行 {case.get('id')}",
                file=sys.stderr,
                flush=True,
            )
            record = await _run_live_case(
                case,
                config_path=config_path,
                timeout_s=timeout_s,
                run_name=run_name,
                dataset_hash=dataset_hash,
                variant=variant,
                upload_langfuse=upload_langfuse,
                langfuse_observer_override=shared_observer,
                enable_langfuse=False,
                close_langfuse_observer=False,
            )
            records.append(record)
            evaluation = record.get("evaluation") or {}
            upload = record.get("langfuse_upload") or {}
            print(
                f"  status={record.get('status')} "
                f"trajectory_pass={evaluation.get('tool_trajectory_pass')} "
                f"calls={evaluation.get('tool_call_count')} "
                f"langfuse_upload={upload.get('status', 'not_requested')}",
                file=sys.stderr,
                flush=True,
            )
    finally:
        if shared_observer is not None:
            try:
                await shared_observer.close()
            except Exception as error:
                print(
                    f"Langfuse 共享 Observer 关闭失败：{type(error).__name__}: {error}",
                    file=sys.stderr,
                    flush=True,
                )
    return {
        "schema_version": RUN_SCHEMA_VERSION,
        "mode": "live",
        "run_name": run_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset_path.resolve()),
        "dataset_sha256": dataset_hash,
        "case_count": len(records),
        "variant": variant,
        "langfuse_upload_enabled": upload_langfuse,
        "summary": _summarize(records),
        "cases": records,
    }


def _write_report(report: Mapping[str, Any], output: Path | None) -> None:
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if output is None:
        print(text)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text + "\n", encoding="utf-8")
    print(f"结果已写入：{output.resolve()}")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行 BeanAgent 工具调用质量评测")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="只验证数据集和 fixture，不调用模型（默认）",
    )
    mode.add_argument(
        "--live",
        action="store_true",
        help="调用真实模型执行评测，会产生 Provider 费用",
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="JSONL 数据集路径")
    parser.add_argument(
        "--split",
        default="development",
        choices=("development", "validation", "blind_test", "all"),
        help="选择数据 split",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        default=[],
        help="只运行指定案例，可重复传入",
    )
    parser.add_argument(
        "--config",
        default="config.toml",
        help="BeanAgent TOML 配置路径；live 模式使用",
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=180.0,
        help="单条案例的超时秒数",
    )
    parser.add_argument("--run-name", default="tool-baseline-v1", help="运行名称")
    parser.add_argument(
        "--variant",
        default="baseline",
        help="版本标识，例如 baseline / candidate",
    )
    parser.add_argument(
        "--upload-langfuse",
        action="store_true",
        help="将 Evaluator Scores 回写到对应 Langfuse Trace（仅 live）",
    )
    parser.add_argument("--output", default=None, help="JSON 结果路径；live 默认写入 results/tool-baseline-v1.json")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    dataset_path = Path(args.dataset).resolve()
    try:
        cases = load_cases(dataset_path)
    except (FileNotFoundError, ValueError) as error:
        print(f"读取数据集失败：{error}", file=sys.stderr)
        return 2

    split = None if args.split == "all" else args.split
    selected = select_cases(cases, split=split, case_ids=args.case_id)
    if not selected:
        print("没有匹配的评测案例。", file=sys.stderr)
        return 2

    if args.upload_langfuse and not args.live:
        print("--upload-langfuse 只能与 --live 一起使用。", file=sys.stderr)
        return 2

    output = Path(args.output) if args.output else (DEFAULT_OUTPUT if args.live else None)
    if not args.live:
        report = dry_run_report(selected, dataset_path=dataset_path, run_name=args.run_name)
        _write_report(report, output)
        return 0

    config_path = Path(args.config).resolve()
    if not config_path.is_file():
        print(f"配置文件不存在：{config_path}", file=sys.stderr)
        return 2
    report = asyncio.run(
        run_live_cases(
            selected,
            config_path=config_path,
            timeout_s=args.timeout_s,
            run_name=args.run_name,
            dataset_path=dataset_path,
            variant=args.variant,
            upload_langfuse=args.upload_langfuse,
        )
    )
    _write_report(report, output)
    return 0 if report["summary"]["runner_error_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
