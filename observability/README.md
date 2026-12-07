# Langfuse 可观测性

该目录提供 BeanAgent 的可选 Langfuse 接入。默认关闭；未设置
`LANGFUSE_ENABLED=true` 时不会导入或初始化 Langfuse SDK。

## 环境变量

```text
LANGFUSE_ENABLED=true
LANGFUSE_HOST=http://localhost:3000
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
```

可选：

```text
LANGFUSE_CAPTURE_CONTENT=false
LANGFUSE_MAX_TEXT_LENGTH=2000
LANGFUSE_ENVIRONMENT=local
LANGFUSE_RELEASE=beanagent-dev
```

`LANGFUSE_CAPTURE_CONTENT` 默认关闭。开启后只上传截断后的用户消息、
工具参数/结果预览和模型输出；仍不得把 API Key、完整 Prompt 或完整个人记忆
发送到 Langfuse。

## Trace 映射

```text
TurnStarted       -> Trace / agent observation: beanagent.turn
GenerationStarted -> Generation: llm.<iteration>.<attempt>
ToolCallStarted   -> Tool observation: tool.<name>
TurnFinished      -> 结束根 Trace
```

模型请求只记录模型名、Provider、Wire API、消息数、工具数、耗时和归一化
Token usage。`LANGFUSE_CAPTURE_CONTENT=false` 时不记录 Prompt 和回答正文。

## 运行

```powershell
docker compose -f D:\learn-agent-eval\langfuse\docker-compose.yml up -d
$env:LANGFUSE_ENABLED = "true"
$env:LANGFUSE_HOST = "http://localhost:3000"
$env:LANGFUSE_PUBLIC_KEY = "pk-lf-..."
$env:LANGFUSE_SECRET_KEY = "sk-lf-..."
python main.py
```

应用关闭时会结束未完成 Span，并调用 Langfuse `flush()` / `shutdown()`。

## 离线评测 Scores

工具质量 Runner 可以通过 `--upload-langfuse` 把确定性评测结果写入对应
Trace。Runner 会注入以下 Trace 维度：

```text
case_id
split
category
difficulty
expected_tools
run_name
variant
dataset_hash
evaluator_version
```

回写的 Score 包括：

```text
tool_selection_correct
tool_arguments_correct
tool_status_correct
tool_success
tool_efficiency_correct
no_unexpected_tool
no_tool_when_not_needed
tool_loop_detected
tool_trajectory_pass
tool_call_count
latency_ms
failure_type
```

每个 Score 会附带中文 `comment`，同时说明指标含义和本次实际/预期结果；
失败类型还会作为独立的 Categorical Score 写入。

本地评测 JSON 始终是权威结果；Langfuse 上传是可选展示层，上传失败不会回滚
本地评分。
