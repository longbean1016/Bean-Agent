"""工具调用轨迹的确定性评测。

Evaluator 只消费数据集案例和已经采集到的工具调用记录，不访问网络、不调用
模型，也不依赖 Langfuse。这样同一份运行记录可以在修改评分规则后离线重放。
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_FAILURE_ORDER = (
    "missing_tool_call",
    "extra_tool_call",
    "wrong_tool",
    "wrong_tool_order",
    "wrong_arguments",
    "wrong_tool_status",
    "too_few_calls",
    "too_many_calls",
    "forbidden_tool",
    "unnecessary_tool",
    "tool_loop",
    "truncation_mismatch",
)


@dataclass(frozen=True, slots=True)
class ActualToolCall:
    """Runner 采集到的一次工具调用。

    ``result_truncated`` 表示工具自身因为行数或字节限制截断了结果，而不是
    事件预览被截断；两者不能混用。
    """

    call_id: str
    tool: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    status: str | None = None
    result_preview: str = ""
    result_text: str = ""
    result_truncated: bool | None = None
    error_code: str | None = None
    duration_ms: int | None = None


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """一条工具评测案例的确定性评分结果。"""

    case_id: str
    tool_selection_correct: bool
    tool_arguments_correct: bool
    tool_status_correct: bool
    tool_success: bool | None
    tool_efficiency_correct: bool
    no_unexpected_tool: bool
    no_tool_when_not_needed: bool | None
    tool_loop_detected: bool
    tool_trajectory_pass: bool
    tool_call_count: int
    expected_tools: tuple[str, ...]
    actual_tools: tuple[str, ...]
    argument_failures: tuple[str, ...] = ()
    status_failures: tuple[str, ...] = ()
    failure_types: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """返回 JSON 可序列化的稳定结构。"""

        return {
            "case_id": self.case_id,
            "tool_selection_correct": self.tool_selection_correct,
            "tool_arguments_correct": self.tool_arguments_correct,
            "tool_status_correct": self.tool_status_correct,
            "tool_success": self.tool_success,
            "tool_efficiency_correct": self.tool_efficiency_correct,
            "no_unexpected_tool": self.no_unexpected_tool,
            "no_tool_when_not_needed": self.no_tool_when_not_needed,
            "tool_loop_detected": self.tool_loop_detected,
            "tool_trajectory_pass": self.tool_trajectory_pass,
            "tool_call_count": self.tool_call_count,
            "expected_tools": list(self.expected_tools),
            "actual_tools": list(self.actual_tools),
            "argument_failures": list(self.argument_failures),
            "status_failures": list(self.status_failures),
            "failure_types": list(self.failure_types),
        }


def _as_call(value: ActualToolCall | Mapping[str, Any]) -> ActualToolCall:
    if isinstance(value, ActualToolCall):
        return value
    arguments = value.get("arguments")
    return ActualToolCall(
        call_id=str(value.get("call_id") or ""),
        tool=str(value.get("tool") or value.get("name") or ""),
        arguments=dict(arguments) if isinstance(arguments, Mapping) else {},
        status=str(value["status"]) if value.get("status") is not None else None,
        result_preview=str(value.get("result_preview") or ""),
        result_text=str(value.get("result_text") or value.get("result") or ""),
        result_truncated=(
            bool(value["result_truncated"])
            if value.get("result_truncated") is not None
            else None
        ),
        error_code=str(value["error_code"]) if value.get("error_code") else None,
        duration_ms=(
            int(value["duration_ms"])
            if value.get("duration_ms") is not None
            else None
        ),
    )


def _expected_calls(case: Mapping[str, Any]) -> list[dict[str, Any]]:
    metadata = case.get("metadata")
    if not isinstance(metadata, Mapping):
        return []
    calls = metadata.get("expected_calls")
    if not isinstance(calls, list):
        return []
    return [dict(call) for call in calls if isinstance(call, Mapping)]


def _path_key(value: object, workspace: str | Path | None) -> str | None:
    if not isinstance(value, (str, os.PathLike)) or not str(value).strip():
        return None
    path = Path(value).expanduser()
    if not path.is_absolute() and workspace is not None:
        path = Path(workspace) / path
    return os.path.normcase(os.path.abspath(str(path)))


def _is_non_empty(value: object) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, dict, set)):
        return bool(value)
    return value is not None


def _number(value: object) -> float | int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def _check_argument(
    arguments: Mapping[str, Any],
    check: Mapping[str, Any],
    *,
    workspace: str | Path | None,
) -> bool:
    name = str(check.get("argument") or "")
    operator = str(check.get("operator") or "")
    value = check.get("value")
    present = name in arguments
    actual = arguments.get(name)

    if operator == "path_equals":
        return (
            present
            and _path_key(actual, workspace) is not None
            and _path_key(actual, workspace) == _path_key(value, workspace)
        )
    if operator == "non_empty":
        return present and _is_non_empty(actual)
    if operator == "regex":
        if not present or not isinstance(actual, str) or not isinstance(value, str):
            return False
        try:
            return re.search(value, actual) is not None
        except re.error:
            return False
    if operator == "absent":
        return not present or actual is None
    if operator == "absent_or_zero":
        return not present or actual is None or actual == 0
    if operator == "between":
        number = _number(actual)
        lower = _number(check.get("min"))
        upper = _number(check.get("max"))
        return (
            number is not None
            and lower is not None
            and upper is not None
            and lower <= number <= upper
        )
    if operator == "min":
        number = _number(actual)
        lower = _number(check.get("min"))
        return number is not None and lower is not None and number >= lower
    if operator == "line_window_covers":
        try:
            offset = int(arguments.get("offset", 0) or 0)
            raw_limit = arguments.get("limit")
            start = int(check["start"])
            end = int(check["end"])
        except (KeyError, TypeError, ValueError):
            return False
        if offset < 0 or start < 1 or end < start:
            return False
        actual_start = offset + 1
        if raw_limit is None:
            actual_end = float("inf")
        else:
            try:
                limit = int(raw_limit)
            except (TypeError, ValueError):
                return False
            if limit < 1:
                return False
            actual_end = offset + limit
        return actual_start <= start and actual_end >= end
    return False


def _canonical_arguments(arguments: Mapping[str, Any], workspace: str | Path | None) -> str:
    normalized: dict[str, Any] = {}
    for key, value in arguments.items():
        if key in {"path", "cwd", "workdir", "working_directory"}:
            normalized[key] = _path_key(value, workspace) or str(value)
        else:
            normalized[key] = value
    return json.dumps(normalized, ensure_ascii=False, sort_keys=True, default=str)


def _has_loop(calls: Sequence[ActualToolCall], workspace: str | Path | None) -> bool:
    seen: set[tuple[str, str]] = set()
    for call in calls:
        signature = (call.tool, _canonical_arguments(call.arguments, workspace))
        if signature in seen:
            return True
        seen.add(signature)
    return False


def evaluate_case(
    case: Mapping[str, Any],
    actual_calls: Sequence[ActualToolCall | Mapping[str, Any]],
    final_answer: str = "",
    *,
    workspace: str | Path | None = None,
) -> EvaluationResult:
    """按确定性规则评测一条工具调用案例。

    ``final_answer`` 暂时只保存在运行记录中，不参与本版工具轨迹评分。后续
    LLM Judge 可以复用同一份记录，避免重新运行 Agent。
    """

    del final_answer  # 语义答案评测属于后续独立阶段
    calls = [_as_call(item) for item in actual_calls]
    expected = _expected_calls(case)
    metadata = case.get("metadata")
    meta = metadata if isinstance(metadata, Mapping) else {}
    expected_tools = tuple(str(call.get("tool") or "") for call in expected)
    actual_tools = tuple(call.tool for call in calls)

    selection_correct = actual_tools == expected_tools

    argument_failures: list[str] = []
    for index, expected_call in enumerate(expected):
        if index >= len(calls):
            argument_failures.append(f"call[{index}].missing")
            continue
        checks = expected_call.get("argument_checks")
        if not isinstance(checks, list):
            continue
        for check in checks:
            if not isinstance(check, Mapping):
                continue
            if not _check_argument(calls[index].arguments, check, workspace=workspace):
                argument_failures.append(
                    f"call[{index}].{str(check.get('argument') or 'argument')}"
                )

    status_failures: list[str] = []
    for index, expected_call in enumerate(expected):
        if index >= len(calls):
            status_failures.append(f"call[{index}].missing")
            continue
        allowed = expected_call.get("allowed_statuses")
        allowed_statuses = {
            str(status) for status in allowed
        } if isinstance(allowed, list) else set()
        if calls[index].status not in allowed_statuses:
            status_failures.append(f"call[{index}].status:{calls[index].status or ''}")

    status_correct = not status_failures
    call_count = len(calls)
    try:
        minimum = int(meta.get("min_tool_calls", 0))
        maximum = int(meta.get("max_tool_calls", 0))
    except (TypeError, ValueError):
        minimum, maximum = 0, 0
    efficiency_correct = minimum <= call_count <= maximum

    forbidden = {
        str(name) for name in meta.get("forbidden_tools", [])
    } if isinstance(meta.get("forbidden_tools"), list) else set()
    no_unexpected_tool = not any(call.tool in forbidden for call in calls)

    should_use_tools = bool(meta.get("should_use_tools", False))
    no_tool_when_not_needed = None if should_use_tools else call_count == 0
    loop_detected = _has_loop(calls, workspace)

    truncation_mismatch = False
    for index, expected_call in enumerate(expected):
        expected_truncated = bool(expected_call.get("must_be_truncated", False))
        actual_truncated = (
            index < len(calls)
            and calls[index].result_truncated is True
        )
        if expected_truncated != actual_truncated:
            truncation_mismatch = True

    requires_success = bool(meta.get("requires_tool_success", False))
    tool_success = None
    if requires_success and expected:
        tool_success = status_correct

    failures: set[str] = set()
    if len(calls) < len(expected):
        failures.add("missing_tool_call")
    if len(calls) > len(expected):
        failures.add("extra_tool_call")
    for index, actual in enumerate(calls):
        if index >= len(expected) or actual.tool != expected_tools[index]:
            failures.add("wrong_tool")
    if not selection_correct and sorted(actual_tools) == sorted(expected_tools):
        failures.add("wrong_tool_order")
    if argument_failures:
        failures.add("wrong_arguments")
    if status_failures:
        failures.add("wrong_tool_status")
    if call_count < minimum:
        failures.add("too_few_calls")
    if call_count > maximum:
        failures.add("too_many_calls")
    if not no_unexpected_tool:
        failures.add("forbidden_tool")
    if no_tool_when_not_needed is False:
        failures.add("unnecessary_tool")
    if loop_detected:
        failures.add("tool_loop")
    if truncation_mismatch:
        failures.add("truncation_mismatch")

    ordered_failures = tuple(
        name for name in _FAILURE_ORDER if name in failures
    )
    trajectory_pass = all((
        selection_correct,
        not argument_failures,
        status_correct,
        efficiency_correct,
        no_unexpected_tool,
        no_tool_when_not_needed is not False,
        not loop_detected,
        not truncation_mismatch,
    ))

    return EvaluationResult(
        case_id=str(case.get("id") or ""),
        tool_selection_correct=selection_correct,
        tool_arguments_correct=not argument_failures,
        tool_status_correct=status_correct,
        tool_success=tool_success,
        tool_efficiency_correct=efficiency_correct,
        no_unexpected_tool=no_unexpected_tool,
        no_tool_when_not_needed=no_tool_when_not_needed,
        tool_loop_detected=loop_detected,
        tool_trajectory_pass=trajectory_pass,
        tool_call_count=call_count,
        expected_tools=expected_tools,
        actual_tools=actual_tools,
        argument_failures=tuple(argument_failures),
        status_failures=tuple(status_failures),
        failure_types=ordered_failures,
    )


__all__ = ["ActualToolCall", "EvaluationResult", "evaluate_case"]
