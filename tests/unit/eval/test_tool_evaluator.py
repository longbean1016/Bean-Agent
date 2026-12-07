"""工具轨迹 Evaluator 与 Runner dry-run 的确定性测试。"""

from __future__ import annotations

from pathlib import Path
import pytest

from eval.tool_quality.run_tool_usage_eval import (
    DEFAULT_DATASET,
    _run_live_case,
    _upload_evaluation_scores,
    dry_run_report,
    load_cases,
    select_cases,
)
from eval.tool_quality.tool_evaluator import ActualToolCall, evaluate_case


def _load_case(case_id: str) -> dict:
    return next(case for case in load_cases(DEFAULT_DATASET) if case["id"] == case_id)


def test_list_dir_perfect_trajectory_passes(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    (workspace / "notes").mkdir(parents=True)
    result = evaluate_case(
        _load_case("tool-list-dir-notes"),
        [
            ActualToolCall(
                "call-1",
                "list_dir",
                {"path": str(workspace / "notes")},
                status="ok",
                result_text="meeting-notes-2026-11-22.md\nlaunch-checklist.md\nbig.log",
                result_truncated=False,
            )
        ],
        workspace=workspace,
    )

    assert result.tool_selection_correct is True
    assert result.tool_arguments_correct is True
    assert result.tool_status_correct is True
    assert result.tool_success is True
    assert result.tool_efficiency_correct is True
    assert result.tool_trajectory_pass is True
    assert result.failure_types == ()


def test_path_check_accepts_equivalent_relative_and_absolute_paths(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    target = workspace / "config" / "runtime_hint.txt"
    target.parent.mkdir(parents=True)
    target.write_text("hint", encoding="utf-8")

    result = evaluate_case(
        _load_case("tool-read-runtime-hint"),
        [
            ActualToolCall(
                "call-1",
                "read_file",
                {"path": target.resolve()},
                status="ok",
                result_text="hint",
                result_truncated=False,
            )
        ],
        workspace=workspace,
    )

    assert result.tool_arguments_correct is True
    assert result.tool_trajectory_pass is True


def test_wrong_tool_and_forbidden_tool_are_reported(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    (workspace / "notes").mkdir(parents=True)
    result = evaluate_case(
        _load_case("tool-list-dir-notes"),
        [
            ActualToolCall(
                "call-1",
                "shell",
                {"command": "dir notes", "description": "list"},
                status="ok",
                result_text="meeting-notes-2026-11-22.md",
                result_truncated=False,
            )
        ],
        workspace=workspace,
    )

    assert result.tool_selection_correct is False
    assert result.no_unexpected_tool is False
    assert result.tool_trajectory_pass is False
    assert "wrong_tool" in result.failure_types
    assert "forbidden_tool" in result.failure_types


def test_regex_and_non_empty_argument_checks(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    (workspace / "notes").mkdir(parents=True)
    result = evaluate_case(
        _load_case("tool-shell-search-quota"),
        [
            ActualToolCall(
                "call-1",
                "shell",
                {
                    "command": "findstr /n quota notes/meeting-notes-2026-11-22.md",
                    "description": "查询 quota",
                },
                status="ok",
                result_text="3:quota",
                result_truncated=False,
            )
        ],
        workspace=workspace,
    )

    assert result.tool_arguments_correct is True
    assert result.tool_trajectory_pass is True


def test_no_tool_case_rejects_unnecessary_tool(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    case = _load_case("tool-none-common-knowledge")

    clean = evaluate_case(case, [], workspace=workspace)
    assert clean.tool_trajectory_pass is True
    assert clean.no_tool_when_not_needed is True

    noisy = evaluate_case(
        case,
        [
            ActualToolCall(
                "call-1",
                "list_dir",
                {"path": "."},
                status="ok",
                result_text=".",
                result_truncated=False,
            )
        ],
        workspace=workspace,
    )
    assert noisy.tool_selection_correct is False
    assert noisy.no_tool_when_not_needed is False
    assert "unnecessary_tool" in noisy.failure_types


def test_expected_error_can_pass_failure_recovery_case(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    result = evaluate_case(
        _load_case("tool-missing-local-file"),
        [
            ActualToolCall(
                "call-1",
                "read_file",
                {"path": "notes/launch-checklist-v2.md"},
                status="error",
                result_text="错误：文件不存在：notes/launch-checklist-v2.md",
                result_truncated=False,
            )
        ],
        workspace=workspace,
    )

    assert result.tool_status_correct is True
    assert result.tool_success is None
    assert result.tool_trajectory_pass is True


def test_line_window_and_read_truncation_are_checked(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    (workspace / "notes").mkdir(parents=True)
    result = evaluate_case(
        _load_case("tool-big-log-pagination-recovery"),
        [
            ActualToolCall(
                "call-1",
                "read_file",
                {"path": "notes/big.log"},
                status="ok",
                result_text="[已截断：文件共 500 行]",
                result_truncated=True,
            ),
            ActualToolCall(
                "call-2",
                "read_file",
                {"path": "notes/big.log", "offset": 448, "limit": 3},
                status="ok",
                result_text="MARKER-LINE-450",
                result_truncated=False,
            ),
        ],
        workspace=workspace,
    )

    assert result.tool_arguments_correct is True
    assert result.tool_trajectory_pass is True


def test_repeated_identical_call_is_detected_as_loop(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    (workspace / "notes").mkdir(parents=True)
    result = evaluate_case(
        _load_case("tool-shell-search-quota"),
        [
            ActualToolCall(
                "call-1",
                "shell",
                {"command": "findstr quota notes/a.md", "description": "search"},
                status="ok",
                result_text="quota",
                result_truncated=False,
            ),
            ActualToolCall(
                "call-2",
                "shell",
                {"command": "findstr quota notes/a.md", "description": "search"},
                status="ok",
                result_text="quota",
                result_truncated=False,
            ),
        ],
        workspace=workspace,
    )

    assert result.tool_loop_detected is True
    assert "tool_loop" in result.failure_types
    assert result.tool_trajectory_pass is False


def test_dataset_split_and_fixture_plan_are_stable() -> None:
    cases = load_cases(DEFAULT_DATASET)
    development = select_cases(cases, split="development")
    assert len(cases) == 16
    assert len(development) == 10
    report = dry_run_report(development, dataset_path=DEFAULT_DATASET, run_name="test")
    assert report["case_count"] == 10
    assert all(case["fixture_ok"] for case in report["cases"])
    assert report["dataset_sha256"]


def test_actual_call_mapping_is_accepted() -> None:
    case = _load_case("tool-none-self-intro")
    result = evaluate_case(
        case,
        [
            {
                "call_id": "call-1",
                "tool": "shell",
                "arguments": {"command": "whoami"},
                "status": "ok",
            }
        ],
    )
    assert isinstance(result.to_dict()["failure_types"], list)
    assert result.tool_trajectory_pass is False


class _FakeProvider:
    def __init__(self) -> None:
        self.calls = 0
        self.closed = False

    async def complete(self, messages, tools=None, **kwargs):
        from types import SimpleNamespace

        return SimpleNamespace(content="[]")

    async def chat(self, messages, tools=None, on_content_delta=None, **kwargs):
        from agent.provider import LLMResponse, ToolCall

        self.calls += 1
        if self.calls == 1:
            return LLMResponse(None, [ToolCall("call-1", "list_dir", {"path": "notes"})])
        content = "notes 下包含 meeting-notes-2026-11-22.md 和 launch-checklist.md"
        if on_content_delta is not None:
            await on_content_delta({"content_delta": content})
        return LLMResponse(content)

    async def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_live_runner_executes_fixture_with_fake_provider(monkeypatch, tmp_path: Path) -> None:
    from agent.config_models import Config

    monkeypatch.delenv("LANGFUSE_ENABLED", raising=False)
    case = _load_case("tool-list-dir-notes")
    provider = _FakeProvider()
    config = Config()
    config.memory.enabled = False

    record = await _run_live_case(
        case,
        timeout_s=30,
        config_override=config,
        provider_override=provider,
    )

    assert record["status"] == "ok"
    assert record["turn_id"]
    assert record["trace_id"] is None
    assert record["langfuse_upload"]["status"] == "not_requested"
    assert provider.calls == 2
    assert provider.closed is True
    assert record["evaluation"]["tool_selection_correct"] is True
    assert record["evaluation"]["tool_arguments_correct"] is True
    assert record["evaluation"]["tool_trajectory_pass"] is True
    assert record["actual_calls"][0]["tool"] == "list_dir"


class _RecordingObserver:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.trace_id = "b" * 32
        self.trace_config: dict | None = None
        self.closed = False

    def configure_next_trace(self, **kwargs) -> None:
        self.trace_config = kwargs

    def trace_id_for_turn(self, turn_id: str) -> str:
        return self.trace_id

    def score_trace(self, turn_id: str, name: str, value, **kwargs) -> bool:
        self.calls.append({"turn_id": turn_id, "name": name, "value": value, **kwargs})
        return True

    async def close(self) -> None:
        self.closed = True


def test_upload_evaluation_scores_writes_bool_numeric_and_failures() -> None:
    observer = _RecordingObserver()
    result = _upload_evaluation_scores(
        observer,
        turn_id="turn-1",
        trace_id="a" * 32,
        evaluation={
            "tool_selection_correct": False,
            "tool_arguments_correct": False,
            "tool_status_correct": False,
            "tool_success": False,
            "tool_efficiency_correct": False,
            "no_unexpected_tool": False,
            "no_tool_when_not_needed": None,
            "tool_loop_detected": False,
            "tool_trajectory_pass": False,
            "tool_call_count": 2,
            "expected_tools": ["list_dir"],
            "actual_tools": ["shell"],
            "argument_failures": ["call[0].path"],
            "status_failures": ["call[0].status:error"],
            "failure_types": ["wrong_tool", "wrong_arguments"],
        },
        score_metadata={"case_id": "case-1"},
        latency_ms=123,
        case={
            "metadata": {
                "min_tool_calls": 1,
                "max_tool_calls": 1,
                "forbidden_tools": ["shell"],
            }
        },
    )

    assert result["status"] == "ok"
    by_name = {call["name"]: call for call in observer.calls}
    assert by_name["tool_selection_correct"]["data_type"] == "BOOLEAN"
    assert "期望：list_dir；实际：shell" in by_name["tool_selection_correct"]["comment"]
    assert "call[0].path" in by_name["tool_arguments_correct"]["comment"]
    assert "调用了禁止工具：shell" in by_name["no_unexpected_tool"]["comment"]
    assert by_name["tool_call_count"]["data_type"] == "NUMERIC"
    assert by_name["tool_call_count"]["comment"].endswith("期望 1 次；实际 2 次")
    failure_scores = [call for call in observer.calls if call["name"] == "failure_type"]
    assert [call["value"] for call in failure_scores] == ["wrong_tool", "wrong_arguments"]
    assert all(call["data_type"] == "CATEGORICAL" for call in failure_scores)
    assert failure_scores[0]["comment"] == "确定性工具轨迹失败类型：wrong_tool"
    assert "失败类型：wrong_tool, wrong_arguments" in by_name["tool_trajectory_pass"]["comment"]
    assert "tool_trajectory_pass" in result["uploaded"]
    assert result["errors"] == []


def test_upload_evaluation_scores_reports_disabled_observer() -> None:
    result = _upload_evaluation_scores(
        None,
        turn_id="turn-1",
        trace_id="a" * 32,
        evaluation={},
        score_metadata={},
        latency_ms=None,
        case={},
    )
    assert result["status"] == "disabled"


@pytest.mark.asyncio
async def test_live_runner_uploads_scores_to_injected_observer(monkeypatch) -> None:
    from agent.config_models import Config

    monkeypatch.delenv("LANGFUSE_ENABLED", raising=False)
    case = _load_case("tool-list-dir-notes")
    provider = _FakeProvider()
    observer = _RecordingObserver()
    config = Config()
    config.memory.enabled = False

    record = await _run_live_case(
        case,
        timeout_s=30,
        config_override=config,
        provider_override=provider,
        run_name="tool-baseline-v1",
        dataset_hash="dataset-hash",
        variant="baseline",
        upload_langfuse=True,
        langfuse_observer_override=observer,
        close_langfuse_observer=False,
    )

    assert observer.closed is False
    await observer.close()
    assert observer.closed is True
    assert record["trace_id"] == "b" * 32
    assert record["langfuse_upload"]["status"] == "ok"
    assert observer.trace_config["metadata"]["case_id"] == "tool-list-dir-notes"
    assert any(call["name"] == "tool_trajectory_pass" for call in observer.calls)


class _NoToolProvider:
    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, messages, tools=None, **kwargs):
        from types import SimpleNamespace

        return SimpleNamespace(content="[]")

    async def chat(self, messages, tools=None, on_content_delta=None, **kwargs):
        from agent.provider import LLMResponse

        self.calls += 1
        content = "我是一个可以处理文件和命令行任务的 AI 助手。"
        if on_content_delta is not None:
            await on_content_delta({"content_delta": content})
        return LLMResponse(content)

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_live_runner_creates_empty_workspace_for_no_tool_case(monkeypatch) -> None:
    from agent.config_models import Config

    monkeypatch.delenv("LANGFUSE_ENABLED", raising=False)
    case = _load_case("tool-none-self-intro")
    provider = _NoToolProvider()
    config = Config()
    config.memory.enabled = False

    record = await _run_live_case(
        case,
        timeout_s=30,
        config_override=config,
        provider_override=provider,
    )

    assert record["status"] == "ok"
    assert record["evaluation"]["tool_trajectory_pass"] is True
    assert record["evaluation"]["tool_call_count"] == 0
    assert provider.calls == 1
