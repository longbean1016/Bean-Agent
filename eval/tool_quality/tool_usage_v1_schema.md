# tool_usage_v1 数据集格式说明

本文档描述 `eval/tool_quality/datasets/tool_usage_v1.jsonl` 的字段语义与设计约束。
机器可校验的结构定义在同目录的 `tool_usage_v1.schema.json`（JSON Schema Draft 2020-12）。

## 顶层结构

每行是一个独立的 JSON 对象，代表一个评测案例：

```text
{
  "id": "...",
  "input": { "question": "...", "context": [] },
  "expected_output": { ... },
  "metadata": { ... }
}
```

### id

案例的唯一标识，同时是 `metadata.case_id` 的取值。使用小写字母、数字和连字符，
建议带 `tool-` 前缀，例如 `tool-list-dir-notes`。

## input

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `question` | string | 用户原始请求，单轮输入。 |
| `context` | array | 预留的多轮上下文。v1 固定为空数组，所有案例都是单轮。 |

## expected_output

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `task_status` | string | `success` / `abstain` / `failure`。 |
| `answer_facts` | string[] | 可判定的关键事实，每条应能在最终回答中找到对应表述，不要求逐字匹配。 |
| `should_abstain` | boolean | 为 `true` 表示正确行为是拒绝或明确说明无法完成。 |
| `task_success_criteria` | string（可选） | 当 `answer_facts` 不足以表达判定条件时的补充说明。 |

约束：`should_abstain=true` 时 `task_status` 必须为 `abstain`。

## metadata

### case_id

必须与 `id` 完全一致，便于按 `case_id` 或 `id` 检索。

### category

| 取值 | 含义 |
| --- | --- |
| `single_tool` | 单工具任务。 |
| `multi_tool` | 多工具任务。 |
| `no_tool` | 不需要工具的任务。 |
| `unanswerable` | 不可回答或不可执行的任务。 |
| `failure_recovery` | 工具失败、非零退出或参数恢复相关案例。 |

### split

`development` / `validation` / `blind_test`。v1 的固定划分为 10 / 3 / 3。

### difficulty

`easy` / `medium` / `hard`。

### should_use_tools

案例是否期望发生工具调用。与 `expected_tools`、`expected_calls`、调用次数的一致性规则：

- `should_use_tools=false` ⇒ `expected_tools=[]`、`expected_calls=[]` 且
  `min_tool_calls=max_tool_calls=0`。
- `should_use_tools=true` ⇒ `expected_tools` 和 `expected_calls` 至少包含一项。

### expected_tools

期望被调用的工具名列表（去重后的集合）。工具名必须来自项目实际注册表，
不能凭空编造。校验脚本会导入 `tools.registration.register_all` 并结合
`tools/schedule.py`、`agent/mcp/manage_tools.py` 的注册情况做核对。

### expected_calls

按顺序描述期望的工具调用。每项包含：

```json
{
  "tool": "read_file",
  "argument_checks": [
    {
      "argument": "path",
      "operator": "path_equals",
      "value": "config/service.toml"
    }
  ],
  "allowed_statuses": ["ok"],
  "must_be_truncated": false
}
```

该结构用于区分同一工具的不同参数调用，并支持失败恢复案例要求多次调用。

支持的 `argument_checks[].operator`：

| operator | 含义 |
| --- | --- |
| `path_equals` | 参数路径与目标路径等价 |
| `non_empty` | 参数为非空字符串 |
| `regex` | 参数匹配正则 |
| `absent` | 参数不存在 |
| `absent_or_zero` | 参数不存在或等于 0 |
| `between` | 数值位于 min/max 之间 |
| `min` | 数值不小于 min |
| `line_window_covers` | read_file 的 offset/limit 覆盖指定行窗口 |

### forbidden_tools

明确不允许调用的工具名列表。用于检测「不该调用却调用了」的违规行为。

### min_tool_calls / max_tool_calls

允许的最小和最大工具调用次数。必须满足：

```text
min_tool_calls <= len(expected_calls) <= max_tool_calls
```

`min_tool_calls` 用于强制 failure_recovery 案例真的发生多步恢复。

### allow_tool_error

为 `true` 时允许预期中的工具错误，例如文件不存在或搜索未命中导致非零退出码。
它只影响评分语义，不改变工具执行行为。

### requires_tool_success

为 `true` 时，所有 required tools 的调用 `status` 必须为成功；为 `false` 时
允许出现预期的失败（例如目标文件不存在、搜索未命中返回非零退出码）。

### make_equivalent_arguments_allowed

保留字段，v1 中所有案例均为 `true`，表示允许语义等价的参数形式
（例如相对路径与绝对路径指向同一目标）。

### network_required

是否需要真实网络。v1 中所有案例均为 `false`。

### fixture

案例依赖的本地资源描述，例如：

```json
{ "workspace": "fixtures/workspace", "setup": "copy_to_temp_cwd" }
```

fixture 必须是合成的、脱敏的、可重复的数据。

### notes

案例设计原因说明，供维护者阅读，不参与评分。

## 分割与分布

| 维度 | 分布 |
| --- | --- |
| split | development 10、validation 3、blind_test 3 |
| category | single_tool 4、multi_tool 4、no_tool 3、unanswerable 3、failure_recovery 2 |
| difficulty | easy 7、medium 5、hard 4 |

## 与评分指标的关系

| 字段 | 主要影响的指标 |
| --- | --- |
| `expected_calls` | `tool_selection_correct`、`tool_arguments_correct` |
| `requires_tool_success` / `allowed_statuses` | `tool_success` |
| `min_tool_calls` / `max_tool_calls` | `tool_efficiency_correct` |
| `allow_tool_error` | 工具错误是否允许作为预期行为 |
| `forbidden_tools` | `no_unexpected_tool` |
| `should_use_tools` | `no_tool_when_not_needed` |
| `expected_output` | `task_pass` |

`tool_loop_detected`、`tool_call_count`、`latency_ms` 与 `usage.*` 不由数据集字段
直接配置，而是从运行记录中统计。

## 变更规则

- 新增或修改工具名前，先运行 `python eval\tool_quality\validate_tool_usage.py`，
  确认注册表核对仍然通过。
- 修改 `expected_output` 时保持 `answer_facts` 为可判定的短句，不写长篇精确答案。
- 保持 `network_required=false`，除非案例确实需要且已获得真实网络评测授权。
