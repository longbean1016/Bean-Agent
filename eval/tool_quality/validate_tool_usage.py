"""tool_usage_v1 数据集结构校验。

只做本地静态校验：不调用模型、不访问网络、不执行任何工具。
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = Path(__file__).resolve().parent / "datasets"
DEFAULT_DATASET = DATASET_DIR / "tool_usage_v1.jsonl"
SCHEMA_PATH = DATASET_DIR / "tool_usage_v1.schema.json"
TOOL_NAME_SOURCE = "eval.tool_quality.tool_usage_v1"

REQUIRED_TOP_KEYS = ("id", "input", "expected_output", "metadata")
SPLITS = ("development", "validation", "blind_test")
CATEGORIES = (
    "single_tool",
    "multi_tool",
    "no_tool",
    "unanswerable",
    "failure_recovery",
)
DIFFICULTIES = ("easy", "medium", "hard")
TASK_STATUS = ("success", "abstain", "failure")
REQUIRED_META_KEYS = (
    "case_id",
    "category",
    "split",
    "difficulty",
    "should_use_tools",
    "expected_tools",
    "expected_calls",
    "forbidden_tools",
    "min_tool_calls",
    "max_tool_calls",
    "requires_tool_success",
    "allow_tool_error",
    "make_equivalent_arguments_allowed",
    "network_required",
    "fixture",
    "notes",
)
ARGUMENT_OPERATORS = (
    "path_equals",
    "non_empty",
    "regex",
    "absent",
    "absent_or_zero",
    "between",
    "min",
    "line_window_covers",
)
ALLOWED_TOOL_STATUSES = ("ok", "error", "interrupted")


def _require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _is_str_list(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _is_object_list(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, dict) for item in value)


def _registered_tool_names() -> set[str]:
    """读取真实注册表，不维护手工工具白名单。"""

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    try:
        registry_module = importlib.import_module("tools.registry")
        registration_module = importlib.import_module("tools.registration")
        memory_module = importlib.import_module("memory.contracts")
        recall_spec = memory_module.MemoryToolSpec(
            description="由当前 memory engine 的 tool_profile 注入工具描述。",
            parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        )
        write_spec = memory_module.MemoryToolSpec(
            description="由当前 memory engine 的 tool_profile 注入工具描述。",
            parameters={"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]},
        )
        forget_spec = memory_module.MemoryToolSpec(
            description="由当前 memory engine 的 tool_profile 注入工具描述。",
            parameters={
                "type": "object",
                "properties": {"ids": {"type": "array", "items": {"type": "string"}}},
                "required": ["ids"],
            },
        )

        class _StubMemory:
            def tool_profile(self):  # noqa: ANN101 - 仅用于注册表枚举
                return memory_module.MemoryToolProfile(
                    recall=recall_spec,
                    memorize=write_spec,
                    forget=forget_spec,
                )

        registry = registry_module.ToolRegistry()
        registration_module.register_all(
            registry,
            allowed_dir=None,
            multimodal=True,
            session_store=object(),
            memory_engine=_StubMemory(),
        )
        for module_name, class_names in (
            ("tools.schedule", ("ScheduleReminderTool", "ScheduleTaskTool", "ListSchedulesTool", "CancelScheduleTool")),
            ("agent.mcp.manage_tools", ("McpAddTool", "McpRemoveTool", "McpListTool")),
        ):
            module = importlib.import_module(module_name)
            for class_name in class_names:
                registry.register(getattr(module, class_name)(None))
        return registry.get_registered_names()
    except Exception as error:  # pragma: no cover - 仅在依赖损坏时触发
        raise RuntimeError(
            "无法导入项目工具注册表，请确认已安装项目依赖并在仓库根目录运行。"
        ) from error


def _validate_row(row: object, line: int) -> dict:
    _require(isinstance(row, dict), f"第 {line} 行：必须是 JSON 对象")
    for key in REQUIRED_TOP_KEYS:
        _require(key in row, f"第 {line} 行：缺少字段 {key}")
    _require(isinstance(row["id"], str) and row["id"].strip(), f"第 {line} 行：id 必须是非空字符串")

    case_id = row["metadata"].get("case_id") if isinstance(row.get("metadata"), dict) else None
    _require(case_id == row["id"], f"第 {line} 行：case_id 必须与 id 完全一致")

    _require(isinstance(row["input"], dict), f"第 {line} 行：input 必须是对象")
    _require(isinstance(row["input"].get("question"), str), f"第 {line} 行：input.question 必须是字符串")
    _require(isinstance(row["input"].get("context", []), list), f"第 {line} 行：input.context 必须是数组")
    _require(len(row["input"].get("context", [])) == 0, f"第 {line} 行：v1 案例应为单轮，context 必须为空")

    expected = row["expected_output"]
    _require(isinstance(expected, dict), f"第 {line} 行：expected_output 必须是对象")
    for key in ("task_status", "answer_facts", "should_abstain"):
        _require(key in expected, f"第 {line} 行：expected_output 缺少字段 {key}")
    _require(expected["task_status"] in TASK_STATUS, f"第 {line} 行：task_status 不合法")
    _require(isinstance(expected["should_abstain"], bool), f"第 {line} 行：should_abstain 必须是布尔值")
    _require(_is_str_list(expected["answer_facts"]), f"第 {line} 行：answer_facts 必须是字符串数组")
    _require(len(expected["answer_facts"]) > 0, f"第 {line} 行：answer_facts 不能为空")
    if expected["should_abstain"]:
        _require(expected["task_status"] == "abstain", f"第 {line} 行：should_abstain=true 时 task_status 必须为 abstain")

    meta = row["metadata"]
    _require(isinstance(meta, dict), f"第 {line} 行：metadata 必须是对象")
    for key in REQUIRED_META_KEYS:
        _require(key in meta, f"第 {line} 行：metadata 缺少字段 {key}")
    _require(meta["category"] in CATEGORIES, f"第 {line} 行：category 不合法")
    _require(meta["split"] in SPLITS, f"第 {line} 行：split 不合法")
    _require(meta["difficulty"] in DIFFICULTIES, f"第 {line} 行：difficulty 不合法")
    for key in ("should_use_tools", "requires_tool_success", "allow_tool_error", "make_equivalent_arguments_allowed", "network_required"):
        _require(isinstance(meta[key], bool), f"第 {line} 行：metadata.{key} 必须是布尔值")
    for key in ("expected_tools", "forbidden_tools"):
        _require(_is_str_list(meta[key]), f"第 {line} 行：metadata.{key} 必须是字符串数组")
    _require(_is_object_list(meta["expected_calls"]), f"第 {line} 行：expected_calls 必须是对象数组")
    for call_index, call in enumerate(meta["expected_calls"]):
        _require(isinstance(call.get("tool"), str) and call["tool"].strip(), f"第 {line} 行：expected_calls[{call_index}].tool 必须是非空字符串")
        _require(isinstance(call.get("must_be_truncated"), bool), f"第 {line} 行：expected_calls[{call_index}].must_be_truncated 必须是布尔值")
        statuses = call.get("allowed_statuses")
        _require(_is_str_list(statuses) and bool(statuses), f"第 {line} 行：expected_calls[{call_index}].allowed_statuses 必须是非空字符串数组")
        _require(all(item in ALLOWED_TOOL_STATUSES for item in statuses), f"第 {line} 行：expected_calls[{call_index}].allowed_statuses 含非法状态")
        checks = call.get("argument_checks")
        _require(_is_object_list(checks), f"第 {line} 行：expected_calls[{call_index}].argument_checks 必须是对象数组")
        for check_index, check in enumerate(checks):
            _require(isinstance(check.get("argument"), str) and check["argument"].strip(), f"第 {line} 行：expected_calls[{call_index}].argument_checks[{check_index}].argument 必须是非空字符串")
            _require(check.get("operator") in ARGUMENT_OPERATORS, f"第 {line} 行：expected_calls[{call_index}].argument_checks[{check_index}].operator 不合法")
            if check["operator"] in {"path_equals", "regex"}:
                _require(isinstance(check.get("value"), str) and check["value"].strip(), f"第 {line} 行：operator={check['operator']} 需要非空 value")
            if check["operator"] == "between":
                _require(isinstance(check.get("min"), (int, float)) and isinstance(check.get("max"), (int, float)), f"第 {line} 行：operator=between 需要 min/max")
            if check["operator"] == "min":
                _require(isinstance(check.get("min"), (int, float)), f"第 {line} 行：operator=min 需要 min")
            if check["operator"] == "line_window_covers":
                _require(isinstance(check.get("start"), int) and isinstance(check.get("end"), int) and check["start"] <= check["end"], f"第 {line} 行：operator=line_window_covers 需要合法 start/end")
    for key in ("min_tool_calls", "max_tool_calls"):
        _require(isinstance(meta[key], int) and not isinstance(meta[key], bool) and meta[key] >= 0, f"第 {line} 行：{key} 必须是非负整数")
    _require(meta["min_tool_calls"] <= meta["max_tool_calls"], f"第 {line} 行：min_tool_calls 不能大于 max_tool_calls")
    _require(isinstance(meta["fixture"], dict), f"第 {line} 行：fixture 必须是对象")
    _require(isinstance(meta["notes"], str) and meta["notes"].strip(), f"第 {line} 行：notes 必须是非空字符串")

    # 工具名与工具集合的一致性规则
    if meta["should_use_tools"]:
        _require(len(meta["expected_tools"]) > 0, f"第 {line} 行：should_use_tools=true 时 expected_tools 不能为空")
    else:
        _require(len(meta["expected_tools"]) == 0, f"第 {line} 行：should_use_tools=false 时 expected_tools 必须为空")
        _require(meta["max_tool_calls"] == 0, f"第 {line} 行：should_use_tools=false 时 max_tool_calls 必须为 0")
        _require(meta["min_tool_calls"] == 0, f"第 {line} 行：should_use_tools=false 时 min_tool_calls 必须为 0")
        _require(len(meta["expected_calls"]) == 0, f"第 {line} 行：should_use_tools=false 时 expected_calls 必须为空")
    expected_call_tools = {call["tool"] for call in meta["expected_calls"]}
    _require(set(meta["expected_tools"]) == expected_call_tools, f"第 {line} 行：expected_tools 必须与 expected_calls 的工具集合一致")
    _require(len(meta["expected_calls"]) <= meta["max_tool_calls"], f"第 {line} 行：expected_calls 数量不能超过 max_tool_calls")
    _require(meta["min_tool_calls"] <= len(meta["expected_calls"]), f"第 {line} 行：min_tool_calls 不能超过 expected_calls 数量")
    _require(not (set(meta["expected_tools"]) & set(meta["forbidden_tools"])), f"第 {line} 行：expected_tools 与 forbidden_tools 不能重叠")
    for call in meta["expected_calls"]:
        _require(call["tool"] in meta["expected_tools"], f"第 {line} 行：expected_calls 引用了未在 expected_tools 中的工具 {call['tool']}")

    # should_abstain 与 expected_output 的一致性规则
    if expected["should_abstain"]:
        _require(not meta["should_use_tools"] or meta["category"] == "unanswerable", f"第 {line} 行：should_abstain=true 的案例只能属于 unanswerable 类别")
    return row


def _semantic_check(rows: list[dict]) -> list[str]:
    """规则检查：JSON Schema 表达不了的跨字段约束。"""

    errors: list[str] = []
    ids: set[str] = set()
    case_ids: set[str] = set()
    registered = _registered_tool_names()
    for index, row in enumerate(rows, start=1):
        meta = row["metadata"]
        if row["id"] in ids:
            errors.append(f"第 {index} 行：id 重复：{row['id']}")
        ids.add(row["id"])
        if meta["case_id"] in case_ids:
            errors.append(f"id={row['id']} 的 case_id 重复：{meta['case_id']}")
        case_ids.add(meta["case_id"])
        tools = list(meta["expected_tools"]) + list(meta["forbidden_tools"])
        tools.extend(call["tool"] for call in meta["expected_calls"])
        for tool in tools:
            if tool not in registered:
                errors.append(f"id={row['id']} 引用了未注册工具：{tool}")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="校验 tool_usage_v1 数据集")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="JSONL 路径")
    args = parser.parse_args(argv)
    dataset_path = Path(args.dataset)

    errors: list[str] = []
    rows: list[dict] = []
    try:
        with dataset_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                text = line.strip()
                if not text:
                    continue
                try:
                    row = json.loads(text)
                except json.JSONDecodeError as error:
                    errors.append(f"第 {line_number} 行：JSON 解析失败：{error}")
                    continue
                try:
                    rows.append(_validate_row(row, line_number))
                except ValueError as error:
                    errors.append(str(error))
    except FileNotFoundError:
        print(f"数据集不存在：{dataset_path}")
        return 2

    errors.extend(_semantic_check(rows))
    if errors:
        print(f"校验失败：{dataset_path}")
        for error in errors:
            print(f"- {error}")
        return 1

    try:
        import jsonschema
    except ModuleNotFoundError:
        print("校验失败：缺少 jsonschema 依赖，无法完成 JSON Schema 校验。")
        print("请先执行：python -m pip install 'jsonschema>=4,<5'")
        return 1

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    schema_errors = sorted(validator.iter_errors({"rows": rows}), key=lambda item: list(item.path))
    if schema_errors:
        print(f"校验失败：{dataset_path}")
        for error in schema_errors:
            location = "/".join(str(part) for part in error.absolute_path) or "<root>"
            print(f"- {location}: {error.message}")
        print("- 依赖提示：JSON Schema 校验需要 jsonschema，可执行 python -m pip install jsonschema")
        return 1

    by_split = {split: 0 for split in SPLITS}
    by_category: dict[str, int] = {}
    for row in rows:
        by_split[row["metadata"]["split"]] += 1
        by_category[row["metadata"]["category"]] = by_category.get(row["metadata"]["category"], 0) + 1
    print(f"校验通过：{dataset_path.name}，共 {len(rows)} 条案例")
    print(f"split 分布：{by_split}")
    print(f"category 分布：{dict(sorted(by_category.items()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
