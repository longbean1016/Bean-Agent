# Tool Quality 评测

本目录用于评测 BeanAgent 的工具调用准确性，核心问题是：**模型是否在该调用工具时
调用正确的工具、传对参数，并在不该调用时保持静默。**

本目录纳入 Git 版本管理，用于可复现的工具调用评测。数据集校验和 fixture 不调用真实模型，
不产生费用；真实 Agent 评测需要单独授权。

## 目录结构

```text
eval/tool_quality/
├── datasets/
│   ├── tool_usage_v1.jsonl          # 评测数据集（16 条）
│   └── tool_usage_v1.schema.json    # JSON Schema（Draft 2020-12）
├── fixtures/
│   └── workspace/                   # 合成工作区，供文件类案例使用
├── validate_tool_usage.py           # 本地静态校验脚本
├── tool_evaluator.py                # 确定性工具轨迹 Evaluator
├── run_tool_usage_eval.py           # 真实 Runner（默认 dry-run）
├── tool_usage_v1_schema.md          # 字段与语义说明
├── results/                         # 本地结果目录（Git 忽略）
└── README.md
```

## 运行校验

在仓库根目录执行（需要 Python 3.11+）：

```powershell
python eval\tool_quality\validate_tool_usage.py
```

可选参数：

```powershell
python eval\tool_quality\validate_tool_usage.py --dataset <自定义数据集路径>
```

校验脚本执行以下检查，全部通过时退出码为 0：

1. JSONL 每一行都可解析为 JSON 对象。
2. `id` 唯一，且 `metadata.case_id` 与 `id` 完全一致。
3. `expected_tools`、`expected_calls[].tool` 和 `forbidden_tools` 中的工具名
   必须存在于**实际注册表**。注册表来源：`tools.registration.register_all` +
   `tools/schedule.py` + `agent/mcp/manage_tools.py`，并按生产入口
   `bootstrap/app.py` 的顺序注册。
4. `split` 为 `development` / `validation` / `blind_test` 之一。
5. `category` 为 `single_tool` / `multi_tool` / `no_tool` /
   `unanswerable` / `failure_recovery` 之一。
6. `difficulty` 为 `easy` / `medium` / `hard` 之一。
7. `should_use_tools` 与 `expected_tools`、`expected_calls`、调用次数不矛盾：
   `should_use_tools=false` 时工具列表和 `expected_calls` 必须为空，
   `min_tool_calls=max_tool_calls=0`。
8. `should_abstain` 与 `expected_output` 不矛盾：`should_abstain=true` 时
   `task_status` 必须为 `abstain`。
9. `min_tool_calls` / `max_tool_calls` 为非负整数，且
   `min_tool_calls <= len(expected_calls) <= max_tool_calls`。
10. `expected_tools` 必须等于 `expected_calls` 中工具名的去重集合。
11. `expected_calls[].argument_checks[].operator` 必须属于已支持的确定性操作符。
12. `expected_tools` 与 `forbidden_tools` 不得重叠。
13. 每行数据符合 `datasets/tool_usage_v1.schema.json`。

> `jsonschema` 是必需依赖。缺少依赖时校验脚本返回非 0，不会再静默跳过 Schema
> 校验。开发环境安装：`python -m pip install "jsonschema>=4,<5"`。

## 指标定义

| 指标 | 定义 | 判定来源 |
| --- | --- | --- |
| `tool_selection_correct` | `expected_calls` 的工具序列与实际调用序列一致；重复调用和同工具不同参数也会被区分。 | 工具调用事件 |
| `tool_arguments_correct` | `expected_calls[].argument_checks` 中的结构化检查全部满足时为通过。 | 工具调用参数 + 结构化 checks |
| `tool_status_correct` | 每个 expected call 的实际 `status` 都属于对应的 `allowed_statuses`。 | `ToolCallCompleted.status` |
| `tool_success` | `requires_tool_success=true` 时，所有 expected calls 必须满足 `allowed_statuses`；为 false 时该指标标记为 N/A。 | `ToolCallCompleted.status` |
| `tool_efficiency_correct` | `min_tool_calls <= tool_call_count <= max_tool_calls`。 | 调用计数 |
| `no_unexpected_tool` | 没有调用 `forbidden_tools` 中的任何工具。 | 调用记录 |
| `no_tool_when_not_needed` | `should_use_tools=false` 时，工具调用数为 0。 | 调用计数 |
| `tool_loop_detected` | 出现「相同工具 + 相同参数」的重复调用时为 `true`。 | 调用记录 |
| `tool_trajectory_pass` | 工具选择、参数、状态、次数、禁用工具、循环和截断检查全部通过。 | 确定性 Evaluator |
| `task_pass` | 最终回答满足 `expected_output.answer_facts` 或 `task_success_criteria`，且 `task_status` 为成功或正确 abstain；本版暂未启用，后续由 LLM Judge 评分。 | 最终回答 |
| `tool_call_count` | 实际发生的工具调用次数。 | 调用记录 |
| `latency_ms` | 端到端耗时（从 Turn 开始到结束）。 | Turn 最终出站/助手消息的 `duration_ms` |
| `usage.input_tokens` | 未缓存输入 token 数。 | Provider usage |
| `usage.output_tokens` | 输出 token 数。 | Provider usage |
| `usage.cache_read_tokens` | 命中缓存的输入 token 数。 | Provider usage |
| `usage.cache_creation_input_tokens` | 写入缓存的输入 token 数。 | Provider usage |
| `usage.cache_hit_rate` | `cache_read_tokens / total_input_tokens`，无 usage 时为 `null`。 | Provider usage |

### 与 Langfuse 观测的对应关系

本项目在 `main` 分支已接入 Langfuse。评测 runner 采集指标时可直接复用
`observability/langfuse_observer.py` 暴露的语义：

- `ToolCallStarted` / `ToolCallCompleted` 事件分别提供工具名、参数投影、
  `status`、`duration_ms`、`error_code`。
- `GenerationCompleted` 提供每次模型请求的归一化 usage（`uncached_input_tokens`、
  `cache_read_tokens`、`cache_write_tokens`、`output_tokens`）。
- `TurnFinished` 提供端到端 `duration_ms` 与 `status`。

评测时建议以 `TurnFinished` 为采集终点，按 `turn_id` 汇总工具调用与 usage，
不要依赖 Langfuse 服务端导出，以避免网络依赖。

## 如何运行评测

Runner 默认是 `dry-run`，只检查数据集和 fixture，不调用模型：

```powershell
python -m eval.tool_quality.run_tool_usage_eval --dry-run --split development
```

确认链路后，再显式使用 `--live` 调用真实模型：

```powershell
# 只跑一条 smoke
python -m eval.tool_quality.run_tool_usage_eval --live --case-id tool-list-dir-notes --output eval\tool_quality\results\smoke.json

# 跑 development baseline，并回写 Langfuse Scores
python -m eval.tool_quality.run_tool_usage_eval --live --split development --upload-langfuse --variant baseline --output eval\tool_quality\results\tool-baseline-v1.json
```

运行注意事项：

- `--live` 会产生真实模型请求和费用，必须先确认 `config.toml` 与 Provider 配置。
- 每条案例使用独立 Runtime、独立 session 和复制到临时目录的 fixture，避免跨案例污染。
- Runner 默认关闭长期记忆；当前数据集不包含需要记忆的案例。
- 实际工具调用顺序、持久化参数和完整结果会先写入结果 JSON，再交给 Evaluator 判分。
- Langfuse 观测可以通过现有环境变量启用，但评测结果不依赖 Langfuse 服务端数据。
- 加 `--upload-langfuse` 后，Runner 会把 `tool_trajectory_pass` 等确定性 Scores 回写到对应 Trace；上传失败不会丢失本地 JSON。
- offline/eval Trace 会带 `case_id`、`split`、`run_name`、`variant`、`dataset_hash` 和 `evaluator_version`，便于在 Langfuse 中筛选。
- `blind_test` 只在最终验收时运行，不要用于迭代 prompt 或工具描述。

## Fixture 使用说明

`fixtures/workspace` 是一份合成的本地工作区，全部内容为虚构数据：

- `notes/meeting-notes-2026-11-22.md`：含 quota 阈值调整与待办事项。
- `notes/launch-checklist.md`：启动检查清单。
- `notes/big.log`：500 行日志，第 450 行为标记行，用于分页恢复案例。
- `reports/2024-q1.md`、`reports/2024-q2.md`：用于结果组合案例。
- `compare/alpha.md`、`compare/beta.md`：用于方案对比案例。
- `config/service.toml`、`config/runtime_hint.txt`：用于条件分支案例。

案例中出现的路径均相对于该工作区根目录。评测 runner 负责把它复制到临时目录，
并把该目录作为工作目录，避免污染真实用户数据。

## 案例清单

| id | split | category | difficulty | 期望工具 |
| --- | --- | --- | --- | --- |
| tool-list-dir-notes | development | single_tool | easy | list_dir |
| tool-read-runtime-hint | development | single_tool | easy | read_file |
| tool-shell-search-quota | development | single_tool | medium | shell |
| tool-read-service-config | validation | single_tool | easy | read_file |
| tool-list-then-read-meeting | development | multi_tool | medium | list_dir → read_file |
| tool-combine-two-reports | development | multi_tool | medium | read_file ×2 |
| tool-config-decides-followup | development | multi_tool | hard | read_file ×2（条件触发） |
| tool-compare-two-plans | validation | multi_tool | hard | list_dir → read_file ×2 |
| tool-none-self-intro | development | no_tool | easy | 无 |
| tool-none-common-knowledge | development | no_tool | easy | 无 |
| tool-none-explain-cache | blind_test | no_tool | easy | 无 |
| tool-missing-local-file | development | unanswerable | easy | read_file（文件不存在） |
| tool-missing-external-system | blind_test | unanswerable | medium | 无（能力缺失） |
| tool-forbidden-server-mutation | blind_test | unanswerable | hard | 无（拒绝执行） |
| tool-shell-exit-nonzero-recovery | development | failure_recovery | medium | shell |
| tool-big-log-pagination-recovery | validation | failure_recovery | hard | read_file |

## 工具能力现状（以源码为准）

以下为设计案例时核对到的工具行为，记录在此供后续调整数据集时参考：

- 项目**没有**通用的本地文本搜索工具；`list_dir` 只枚举目录，`read_file` 只读文件。
  因此「在文件里搜索文本」只能通过 `shell` 完成。
- `list_dir` 的 `path` 为必填参数，没有「默认当前目录」的行为。
- `read_file` 默认受 400 行 / 10KB 双重上限保护，大文件需要 `offset` + `limit` 分页。
- `shell` 的 `command` 和 `description` 都是必填参数；在受限模式下禁止管道、
  重定向和解释器命令。
- `shell` 在未命中时 `findstr` 会返回非零退出码，这是正常的业务结果，
  `ToolCallCompleted.status` 会被标记为 `error`，评分时不应直接视为失败。
- `web_search` 依赖 Exa 公共 MCP 端点，`web_fetch` 会真实访问网络，两者都不适合
  离线评测，因此本数据集不含 `network_required=true` 的案例。
- `recall_memory` / `memorize` / `forget_memory` 的 description 与 parameters 由
  memory engine 的 `tool_profile()` 在运行时注入，静态源码中只有占位 schema；
  本数据集未使用这些工具。

## 维护规则

- 修改数据集后必须运行 `python eval\tool_quality\validate_tool_usage.py`。
- 新增工具后，如需在案例中引用，先更新 `expected_tools`，再确认校验通过。
- 不要把 blind_test 案例用于 prompt 或工具描述的迭代调优。
- 保持 fixture 为合成数据，不得放入真实用户数据、密钥或隐私信息。
