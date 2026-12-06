"""统一的模型 Wire API 调用层。

统一处理 Chat Completions、Responses、Anthropic Messages 的普通回复、
流式增量、工具调用、请求重试和 Prompt Cache 指标，使 Agent 核心循环
不依赖具体模型供应商的 SDK 返回结构。
"""

from __future__ import annotations

import asyncio
import itertools
import json
import httpx
import logging
import os
import re
import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit, urlunsplit

from openai import AsyncOpenAI

from agent.config_models import LLMConfig, VisionConfig
from agent.context_budget import estimate_payload_tokens, estimate_tokens
from agent.model_capabilities import resolve_context_window
from agent.provider_cache import ProviderCachePolicy
from wire_api import WIRE_APIS
from agent.provider_profile import RequestProfileDefinition
from agent.tool_schema_plan import (
    ToolSchemaPlan,
    ToolSchemaMode,
    serialize_tool_schemas,
)

logger = logging.getLogger(__name__)

# 请求快照可能包含完整对话和记忆，默认必须关闭，只允许受控调试显式开启。
_LLM_PAYLOAD_SNAPSHOT_ENABLED = False
_LAST_PAYLOAD_PATH = Path(tempfile.gettempdir()) / "beanagent-last-llm-payload.json"
_PAYLOAD_SNAPSHOT_DIR = Path(tempfile.gettempdir()) / "beanagent-llm-payloads"
_PAYLOAD_SNAPSHOT_SEQ = itertools.count(1)

StreamDelta = dict[str, str]
StreamCallback = Callable[[StreamDelta], Awaitable[None]]
UsageCallback = Callable[["ProviderUsage"], Awaitable[None]]
RequestObserver = Callable[["ProviderRequestSnapshot"], None]

# 不同 OpenAI 兼容服务返回的错误类型并不统一，因此上下文超限不能只看
# status_code。这里集中维护已知文本特征，后续 Pipeline 可据此触发历史裁剪。
_CONTEXT_LENGTH_KEYWORDS = (
    "range of input length",
    "context_length_exceeded",
    "maximum context length",
    "context window exceeds limit",
    "string too long",
    "reduce the length",
    "too many tokens",
)

# 只重试“相同请求稍后可能成功”的错误：限流、服务端故障和网关故障。
# 400/401/403 等请求或鉴权错误必须立即暴露，重试不会改变结果。
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504, 529}
_RETRYABLE_KEYWORDS = (
    "429",
    "timeout",
    "timed out",
    "connect",
    "connection",
    "temporarily unavailable",
    "server error",
    "502",
    "503",
    "504",
    "rate limit",
    "too many requests",
    "超时",
    "连接失败",
    "无法连接",
)

_SAFETY_ERROR_CODES = {
    "data_inspection_failed",
    "content_filter",
    "content_policy_violation",
}

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


@dataclass
class ToolCall:
    """Provider 交给工具注册表执行的统一工具调用。"""

    id: str  # 本轮工具调用标识，工具结果需要用它与 assistant 消息关联
    name: str  # ToolRegistry 中注册的工具名称
    arguments: dict[str, Any]  # 模型返回的 JSON 参数，解析后再交给工具校验

@dataclass
class LLMResponse:
    """一次完整模型调用的归一化结果。"""

    content: str | None  # 最终文本；纯工具调用时通常为 None
    tool_calls: list[ToolCall] = field(default_factory=list)  # 待执行工具列表
    thinking: str | None = None  # 供应商返回的 reasoning_content
    cache_prompt_tokens: int | None = None  # 本次输入的总 Prompt token
    cache_hit_tokens: int | None = None  # 其中由 Prompt Cache 命中的 token
    # DeepSeek 工具续轮必须把 reasoning_content 原样放回 assistant 消息。
    # 该字典让未来 Pipeline 无需了解供应商字段，也不会把它混入用户正文。
    provider_fields: dict[str, Any] = field(default_factory=dict)
    usage: "ProviderUsage | None" = None


@dataclass(frozen=True, slots=True)
class ProviderUsage:
    """供应商一次模型调用的非重叠用量桶。

    Provider 原始字段只在适配层解析；Pipeline 只消费这些明确含义的字段，
    避免把历史 ``cache_prompt_tokens`` 误当成缓存命中量或累计用量。
    """

    uncached_input_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    output_tokens: int
    prompt_tokens_total: int

    @property
    def pressure_tokens(self) -> int:
        """输入上下文压力包含未命中、命中和写入缓存的 token。"""

        return (
            self.uncached_input_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
        )


class ContextLengthError(Exception):
    """模型因输入超过上下文窗口而拒绝请求。"""


class ContentSafetyError(Exception):
    """模型供应商因内容安全策略拒绝请求。"""


class WireProtocolError(RuntimeError):
    """Provider 响应无法按选定 Wire API 解释。"""


class WireTransportError(RuntimeError):
    """Provider 传输失败在统一调用边界上的归一化错误。"""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class RequestPrefixGuardRejected(RuntimeError):
    """最终请求未延续旧前缀，调用方应先重建完整上下文。"""

    def __init__(self, reason: str) -> None:
        super().__init__(f"Request Prefix Guard 拒绝: {reason}")
        self.reason = reason


class ProviderStrategy:
    """OpenAI 兼容 Provider 的基础策略。

    新供应商只需继承并覆盖存在差异的步骤，LLMProvider 的请求、重试和
    流式聚合无需修改。
    """

    def normalize_messages(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """规范通用消息，并移除非 DeepSeek 请求中的 reasoning 字段。"""

        return _strip_chat_provider_fields(_normalize_chat_messages(messages))

    def prepare_request(
        self,
        request: dict[str, Any],
        extra_body: dict[str, Any],
        *,
        disable_thinking: bool,
    ) -> None:
        """把通用扩展参数加入请求。"""

        if disable_thinking:
            _drop_thinking_keys(extra_body)
        if extra_body:
            request["extra_body"] = extra_body

    def normalize_effort(self, model_id: str, requested_effort: str | None) -> str | None:
        """将内部统一推理档位转换为该协议可发送的档位。"""

        value = str(requested_effort or "").strip().lower()
        return value or None

    def apply_protocol_body(
        self,
        protocol: str,
        body: dict[str, Any],
        *,
        source_extra_body: dict[str, Any],
        model_id: str,
        disable_thinking: bool,
    ) -> dict[str, Any]:
        """允许模型 Profile 在协议主体构造后应用声明式参数映射。"""

        return body

    def build_request(
        self,
        request: dict[str, Any],
        extra_body: dict[str, Any] | None = None,
        *,
        model_id: str = "",
        disable_thinking: bool = False,
    ) -> dict[str, Any]:
        """构造最终供应商请求，供探测器和运行时复用。"""

        built = dict(request)
        existing_body = built.pop("extra_body", {}) or {}
        body = dict(existing_body)
        body.update(extra_body or {})
        effort = self.normalize_effort(model_id, body.get("reasoning_effort"))
        if effort is not None:
            body["reasoning_effort"] = effort
        self.prepare_request(built, body, disable_thinking=disable_thinking)
        return built

    def extract_message(
        self,
        message: Any,
        content: str | None,
    ) -> tuple[str | None, str | None, dict[str, Any]]:
        """兼容把推理内容包在 ``<think>`` 中的普通接口。"""

        thinking: str | None = None
        if content:
            match = _THINK_RE.search(content)
            if match:
                thinking = match.group(1).strip()
                content = _THINK_RE.sub("", content).strip() or None
        if thinking is None:
            thinking = _reasoning_details_text(_get_field(message, "reasoning_details"))
        fields = {"reasoning_content": thinking} if thinking else {}
        return content, thinking, fields

    def extract_response(
        self,
        message: Any,
        content: str | None,
    ) -> tuple[str | None, str | None, dict[str, Any]]:
        """统一响应提取入口，保留旧 extract_message 兼容性。"""

        return self.extract_message(message, content)

    def extract_protocol_reasoning(self, protocol: str, payload: Any) -> str | None:
        """按模型 Profile 从非 Chat 协议的原始响应中提取思考文本。"""

        return None

    def probe(self, model_id: str, requested_effort: str | None = None) -> dict[str, Any]:
        """返回协议静态能力，真实支持情况由 capability probe 覆盖。"""

        return {
            "model_id": model_id,
            "protocol": "chat_completions",
            "requested_effort": requested_effort,
            "status": "unverified",
        }

    def provider_fields_for_tool_call(
        self,
        fields: dict[str, Any],
        request: dict[str, Any],
    ) -> dict[str, Any]:
        """返回工具续轮需要保留的供应商字段。"""

        return fields

    def prepare_stream_request(
        self, request: dict[str, Any]
    ) -> dict[str, Any]:
        """创建通用流式请求。"""

        return {**request, "stream": True}


class DeepSeekStrategy(ProviderStrategy):
    """处理 DeepSeek 的请求与响应协议差异。

    Strategy 只处理 DeepSeek 特有差异；重试、流式消费和 Cache 指标仍由
    ``LLMProvider`` 统一负责。
    """

    def normalize_messages(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """复制并规范消息，同时移除 DeepSeek 文本接口不支持的图片块。"""

        # 不为工具调用编造说明文本，只规范空 content；真实信息保留在 tool_calls。
        normalized = _normalize_chat_messages(
            messages, fill_tool_call_content=False
        )
        # DeepSeek 需要保留自身 reasoning_content，但 Anthropic 私有 block
        # 只属于另一条协议链，不能透传给 Chat Completions 端点。
        return _strip_chat_provider_fields(
            _strip_image_url_blocks(normalized),
            keep_reasoning_content=True,
        )

    def normalize_effort(self, model_id: str, requested_effort: str | None) -> str | None:
        value = super().normalize_effort(model_id, requested_effort)
        if value == "medium":
            return "high"
        if value == "xhigh":
            return "max"
        return value

    def probe(self, model_id: str, requested_effort: str | None = None) -> dict[str, Any]:
        return {
            "model_id": model_id,
            "protocol": "chat_completions",
            "requested_effort": requested_effort,
            "status": "unverified",
            "reasoning": {
                "mode": "effort",
                "native": ["none", "low", "high", "max"],
                "aliases": {"medium": "high", "xhigh": "max"},
                "response_field": "reasoning_content",
            },
        }

    def prepare_request(
        self,
        request: dict[str, Any],
        extra_body: dict[str, Any],
        *,
        disable_thinking: bool,
    ) -> None:
        """映射 thinking 配置，并原地补充最终 DeepSeek 请求参数。"""

        # enable_thinking 是配置层的友好别名，DeepSeek 实际接受的是
        # extra_body.thinking.type；pop 可避免把非协议字段继续发送给服务端。
        thinking_enabled = extra_body.pop("enable_thinking", None)
        reasoning_effort = extra_body.pop("reasoning_effort", None)
        normalized_effort = str(reasoning_effort or "").strip().lower()
        if normalized_effort == "none":
            extra_body["thinking"] = {"type": "disabled"}
            reasoning_effort = None
        elif normalized_effort == "enabled":
            extra_body["thinking"] = {"type": "enabled"}
            reasoning_effort = None
        thinking_requested = bool(thinking_enabled) or bool(reasoning_effort)
        if _deepseek_thinking_enabled(extra_body):
            thinking_requested = True

        # 单次禁用拥有最高优先级：覆盖全局 enabled，同时禁止发送推理强度。
        if disable_thinking:
            extra_body["thinking"] = {"type": "disabled"}
            reasoning_effort = None
            thinking_requested = False
        elif thinking_enabled is not None and "thinking" not in extra_body:
            extra_body["thinking"] = {
                "type": "enabled" if bool(thinking_enabled) else "disabled"
            }
            thinking_requested = bool(thinking_enabled)

        # 将通用等级 xhigh 映射为 DeepSeek 接受的 max；thinking 被
        # 明确关闭时不能继续发送 reasoning_effort，否则请求语义互相冲突。
        if reasoning_effort and not _deepseek_thinking_disabled(extra_body):
            # DeepSeek 新模型只有同时收到 thinking=enabled 与 reasoning_effort
            # 才会稳定返回 reasoning 内容；仅传 effort 会被部分网关忽略。
            extra_body.setdefault("thinking", {"type": "enabled"})
            request["reasoning_effort"] = self.normalize_effort(
                request.get("model", ""), str(reasoning_effort)
            )

        # Thinking 多轮协议要求 assistant 历史含 reasoning_content。只在
        # 确实请求 thinking 时修复，且每条消息都复制，绝不污染 Session 原数据。
        if thinking_requested and not _deepseek_thinking_disabled(extra_body):
            messages = request.get("messages")
            if isinstance(messages, list):
                request["messages"] = _ensure_deepseek_reasoning_content(messages)

        if extra_body:
            request["extra_body"] = extra_body

    def extract_message(
        self,
        message: Any,
        content: str | None,
    ) -> tuple[str | None, str | None, dict[str, Any]]:
        """提取 DeepSeek reasoning，并保留工具续轮需要的原始字段。"""

        reasoning = _get_field(message, "reasoning_content")
        if reasoning is None:
            reasoning = _get_field(message, "reasoning")
        if reasoning is None:
            reasoning = _get_field(message, "thinking_content")
        if reasoning is None:
            reasoning = _reasoning_details_text(_get_field(message, "reasoning_details"))
        if reasoning is None:
            return content, None, {}
        text = str(reasoning)
        return content, text, {"reasoning_content": text}

    def provider_fields_for_tool_call(
        self,
        fields: dict[str, Any],
        request: dict[str, Any],
    ) -> dict[str, Any]:
        """确保 thinking 工具调用的下一轮 assistant 消息字段完整。"""

        # 明确关闭 thinking 时无需 reasoning_content；否则即使服务端没有返回
        # 推理文本，也要补空字符串以满足 DeepSeek 工具续轮消息协议。
        if _deepseek_thinking_disabled(dict(request.get("extra_body") or {})):
            return fields
        if "reasoning_content" in fields:
            return fields
        return {**fields, "reasoning_content": ""}

    def prepare_stream_request(
        self, request: dict[str, Any]
    ) -> dict[str, Any]:
        """创建流式请求，并要求末尾返回 usage 供 Prompt Cache 观测。"""

        stream_request = {**request, "stream": True}
        stream_options = dict(stream_request.get("stream_options") or {})
        stream_options["include_usage"] = True
        stream_request["stream_options"] = stream_options
        return stream_request


class DashScopeStrategy(ProviderStrategy):
    """适配 DashScope/Qwen 兼容接口的 thinking 关闭语义。"""

    def prepare_request(
        self,
        request: dict[str, Any],
        extra_body: dict[str, Any],
        *,
        disable_thinking: bool,
    ) -> None:
        """单次禁用时清理其他推理字段，并发送 DashScope 专属开关。"""

        effort = str(extra_body.pop("reasoning_effort", "") or "").strip().lower()
        if disable_thinking or effort == "none":
            _drop_thinking_keys(extra_body)
            extra_body["enable_thinking"] = False
        elif effort == "enabled":
            extra_body.pop("thinking", None)
            extra_body["enable_thinking"] = True
        elif effort:
            # 新版 DashScope reasoning 模型接受明确等级；enable_thinking 仍负责
            # 打开 hybrid 模型的思考模式，两者表达不同维度，不能降级丢失等级。
            extra_body.pop("thinking", None)
            extra_body["enable_thinking"] = True
            request["reasoning_effort"] = effort
        if extra_body:
            request["extra_body"] = extra_body

    def extract_message(
        self,
        message: Any,
        content: str | None,
    ) -> tuple[str | None, str | None, dict[str, Any]]:
        reasoning = _get_field(message, "reasoning_content")
        if reasoning is None:
            return super().extract_message(message, content)
        text = str(reasoning)
        return content, text, {"reasoning_content": text}

    def probe(self, model_id: str, requested_effort: str | None = None) -> dict[str, Any]:
        return {
            "model_id": model_id,
            "protocol": "chat_completions",
            "requested_effort": requested_effort,
            "status": "unverified",
            "reasoning": {
                "mode": "effort",
                "native": ["none", "enabled", "low", "medium", "high", "max"],
                "response_field": "reasoning_content",
            },
        }


class OpenAIReasoningStrategy(ProviderStrategy):
    """适配 OpenAI reasoning Chat Completions 的顶层参数。"""

    def prepare_request(
        self,
        request: dict[str, Any],
        extra_body: dict[str, Any],
        *,
        disable_thinking: bool,
    ) -> None:
        effort = extra_body.pop("reasoning_effort", None)
        _drop_thinking_keys(extra_body)
        if disable_thinking:
            effort = "none"
        elif effort == "enabled":
            # 开启但不指定等级等价于使用 OpenAI 模型自身的默认强度。
            effort = None
        if effort:
            request["reasoning_effort"] = str(effort)
        # 新 reasoning 模型使用 max_completion_tokens；保留这一差异在适配器内。
        max_tokens = request.pop("max_tokens", None)
        if max_tokens is not None:
            request["max_completion_tokens"] = max_tokens
        if extra_body:
            request["extra_body"] = extra_body

    def extract_message(
        self,
        message: Any,
        content: str | None,
    ) -> tuple[str | None, str | None, dict[str, Any]]:
        for field in ("reasoning_content", "reasoning", "thinking_content"):
            reasoning = _get_field(message, field)
            if reasoning is not None:
                text = str(reasoning)
                return content, text, {field: text}
        return super().extract_message(message, content)


class ConfiguredRequestProfileStrategy(ProviderStrategy):
    """直接执行声明式 Profile，不依赖厂商策略类或适配器注册表。"""

    def __init__(self, definition: RequestProfileDefinition) -> None:
        self.definition = definition

    def normalize_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        normalized = _normalize_chat_messages(
            messages,
            fill_tool_call_content=self.definition.fill_tool_call_content,
        )
        if self.definition.strip_image_blocks:
            normalized = _strip_image_url_blocks(normalized)
        return _strip_chat_provider_fields(
            normalized,
            keep_reasoning_content=self.definition.keep_reasoning_content,
        )

    def normalize_effort(self, model_id: str, requested_effort: str | None) -> str | None:
        value = super().normalize_effort(model_id, requested_effort)
        if value is None:
            return None
        return self.definition.normalize_effort_map.get(value, value)

    def build_request(
        self,
        request: dict[str, Any],
        extra_body: dict[str, Any] | None = None,
        *,
        model_id: str = "",
        disable_thinking: bool = False,
    ) -> dict[str, Any]:
        source_body = dict(request.get("extra_body") or {})
        source_body.update(extra_body or {})
        built = super().build_request(
            request,
            extra_body,
            model_id=model_id,
            disable_thinking=disable_thinking,
        )
        body = dict(built.pop("extra_body", {}) or {})
        effort = self._canonical_effort(source_body, disable_thinking=disable_thinking)

        # Profile 声明的输入别名只在归一化阶段读取；最终请求只保留规范字段，
        # 避免同一请求同时携带 enable_thinking、thinking 和 reasoning_effort。
        for key in self.definition.drop_extra_body_keys:
            body.pop(key, None)
        if self.definition.thinking_parameter and effort is not None:
            _set_path(
                body,
                self.definition.thinking_parameter,
                self.definition.thinking_disabled_value
                if effort == "none"
                else self.definition.thinking_enabled_value,
            )
        self._apply_effort(built, body, effort)
        for key, value in self.definition.extra_body.items():
            body.setdefault(key, value)
        if body:
            built["extra_body"] = body

        # token 上限字段名是模型协议差异，不能在 Wire API 层硬编码；仅在
        # Profile 明确要求改名时移动，未配置的通用请求保持 max_tokens。
        token_parameter = self.definition.token_limit_parameter
        if token_parameter != "max_tokens" and "max_tokens" in built:
            max_tokens = built.pop("max_tokens")
            built[token_parameter] = max_tokens

        # 思考历史需要协议要求时，在发送前补齐 assistant 字段；只复制当前请求，
        # 不能污染 Session 中保存的原始历史。明确关闭思考时不补齐。
        thinking_requested = effort not in {None, "none"} and (
            self.definition.thinking_requested_when_effort_present
            or self.definition.ensure_tool_reasoning_content
        )
        if (
            thinking_requested
            and not disable_thinking
            and isinstance(built.get("messages"), list)
        ):
            built["messages"] = _ensure_deepseek_reasoning_content(built["messages"])
        return built

    def apply_protocol_body(
        self,
        protocol: str,
        body: dict[str, Any],
        *,
        source_extra_body: dict[str, Any],
        model_id: str,
        disable_thinking: bool,
    ) -> dict[str, Any]:
        if disable_thinking:
            return body
        effort = self._canonical_effort(source_extra_body, disable_thinking=False)
        if self.definition.thinking_parameter and effort is not None:
            if self.definition.thinking_parameter != "thinking.type":
                body.pop("thinking", None)
            _set_path(
                body,
                self.definition.thinking_parameter,
                self.definition.thinking_disabled_value
                if effort == "none"
                else self.definition.thinking_enabled_value,
            )
        if self.definition.reasoning_effort_parameter and effort is not None:
            if self.definition.reasoning_effort_parameter != "reasoning.effort":
                body.pop("reasoning", None)
            self._write_effort(body, effort)
        for key, value in self.definition.extra_body.items():
            body.setdefault(key, value)
        return body

    def extract_protocol_reasoning(self, protocol: str, payload: Any) -> str | None:
        return self._reasoning_from_paths(payload)

    def extract_message(
        self,
        message: Any,
        content: str | None,
    ) -> tuple[str | None, str | None, dict[str, Any]]:
        extracted_content, thinking, fields = super().extract_message(message, content)
        if thinking is None:
            thinking = self._reasoning_from_paths(message)
            if thinking is not None:
                fields = {self.definition.tool_reasoning_field: thinking}
        return extracted_content, thinking, fields

    def provider_fields_for_tool_call(
        self,
        fields: dict[str, Any],
        request: dict[str, Any],
    ) -> dict[str, Any]:
        if not self.definition.ensure_tool_reasoning_content:
            return fields
        # 工具续轮是否补字段必须复用同一套思考归一化逻辑，避免 disable 与
        # enabled 两种表示在请求体和续轮字段之间出现分叉。
        effort = self._canonical_effort(
            dict(request.get("extra_body") or {}), disable_thinking=False
        )
        if effort == "none":
            return fields
        field = self.definition.tool_reasoning_field
        if field in fields:
            return fields
        return {**fields, field: ""}

    def prepare_stream_request(self, request: dict[str, Any]) -> dict[str, Any]:
        stream_request = super().prepare_stream_request(request)
        if self.definition.stream_include_usage:
            stream_options = dict(stream_request.get("stream_options") or {})
            stream_options["include_usage"] = True
            stream_request["stream_options"] = stream_options
        return stream_request

    def _canonical_effort(
        self, source_body: dict[str, Any], *, disable_thinking: bool
    ) -> str | None:
        # 单次禁用优先于持久化配置；其次使用显式 effort，最后才兼容旧的
        # enable_thinking/thinking 开关。这个顺序保证请求只产生一个规范档位。
        if disable_thinking:
            return "none"
        raw_effort = source_body.get("reasoning_effort")
        if raw_effort is not None:
            return self.normalize_effort("", str(raw_effort))
        if "enable_thinking" in source_body:
            return "enabled" if bool(source_body.get("enable_thinking")) else "none"
        thinking = source_body.get("thinking")
        if isinstance(thinking, dict):
            thinking_type = str(thinking.get("type", "") or "").lower()
            if thinking_type == "enabled":
                return "enabled"
            if thinking_type == "disabled":
                return "none"
        return None

    def _apply_effort(
        self, request: dict[str, Any], body: dict[str, Any], effort: str | None
    ) -> None:
        # enabled 表示使用模型默认强度，不应伪造成具体等级；none 只有 Profile
        # 声明可发送时才保留。其余档位按声明位置写入，防止两套字段同时出现。
        if effort is None:
            return
        if effort == "enabled" or (
            effort == "none" and not self.definition.send_reasoning_effort_none
        ):
            return
        parameter = self.definition.reasoning_effort_parameter
        if not parameter:
            return
        if (
            self.definition.reasoning_effort_location == "request"
            or parameter != "reasoning_effort"
        ):
            body.pop("reasoning_effort", None)
        target = (
            request
            if self.definition.reasoning_effort_location == "request"
            else body
        )
        self._write_effort(target, effort)

    def _write_effort(self, target: dict[str, Any], effort: str) -> None:
        parameter = self.definition.reasoning_effort_parameter
        if not parameter:
            return
        mapped = self.definition.reasoning_effort_map.get(effort, effort)
        _set_path(target, parameter, mapped)

    def _reasoning_from_paths(self, payload: Any) -> str | None:
        # reasoning_details 是列表结构，必须先转成可展示文本；其他路径按
        # 点号读取普通字段，保持 Profile 对响应形态的声明能力。
        for path in self.definition.response_reasoning_paths:
            value = _get_path(payload, path)
            if path == "reasoning_details" or path.endswith(".reasoning_details"):
                value = _reasoning_details_text(value)
            if value is None or not str(value).strip():
                continue
            return str(value)
        return None

@dataclass(frozen=True, slots=True)
class ProviderRequestSnapshot:
    """协议归一化后的最终请求域，供发送前 Guard 检查。"""

    protocol: str
    messages: tuple[dict[str, Any], ...]
    tools: tuple[dict[str, Any], ...]
    properties: dict[str, Any]


@dataclass(frozen=True, slots=True)
class WireAPIRequest:
    """协议 adapter 接收的供应商无关调用请求。"""

    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None
    model: str
    max_tokens: int
    tool_choice: str | dict[str, Any]
    extra_body: dict[str, Any]
    disable_thinking: bool
    system_prompt: str
    prompt_cache_policy: ProviderCachePolicy | None
    tool_schema_plan: ToolSchemaPlan | None
    api_key: str = ""


@dataclass(frozen=True, slots=True)
class WireRuntimeOptions:
    """一次 Wire API 调用共享的传输与诊断边界。"""

    base_url: str
    request_timeout_s: float
    stream_idle_timeout_s: float
    max_retries: int
    payload_snapshot_enabled: bool


class WireAPIAdapter(Protocol):
    """统一 Wire API 的调用边界。"""

    protocol: str

    async def send(
        self,
        *,
        client: Any,
        strategy: ProviderStrategy,
        request: WireAPIRequest,
        runtime: WireRuntimeOptions,
        on_content_delta: StreamCallback | None,
        on_usage: UsageCallback | None,
        on_request: RequestObserver | None,
    ) -> LLMResponse: ...


class ChatCompletionsWireAdapter:
    """把统一调用转换为 Chat Completions 请求并归一化响应。"""

    protocol = "chat_completions"

    async def send(
        self,
        *,
        client: Any,
        strategy: ProviderStrategy,
        request: WireAPIRequest,
        runtime: WireRuntimeOptions,
        on_content_delta: StreamCallback | None,
        on_usage: UsageCallback | None,
        on_request: RequestObserver | None,
    ) -> LLMResponse:
        # 只复制外层消息列表；供应商策略会逐条复制，避免污染 Session 历史。
        full_messages = list(request.messages)
        already_has_system = bool(
            full_messages and full_messages[0].get("role") == "system"
        )
        if request.system_prompt and not already_has_system:
            full_messages = [
                {"role": "system", "content": request.system_prompt},
                *full_messages,
            ]

        # 供应商看到的前缀从 system 合并和消息规范化之后开始。
        full_messages = _merge_leading_system_messages(full_messages)
        full_messages = strategy.normalize_messages(full_messages)

        wire_request: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_tokens,
            "messages": full_messages,
        }
        if request.tools:
            wire_request["tools"] = request.tools
            wire_request["tool_choice"] = request.tool_choice

        wire_request = strategy.build_request(
            wire_request,
            # 缓存字段只能由能力策略生成；配置里的同名字段不能绕过能力门控。
            _without_provider_cache_fields(request.extra_body),
            model_id=request.model,
            disable_thinking=request.disable_thinking,
        )
        if request.prompt_cache_policy is not None:
            wire_request.update(
                request.prompt_cache_policy.safe_request_fields
            )
        if (
            request.tool_schema_plan is not None
            and request.tool_schema_plan.mode is ToolSchemaMode.ALLOWED_TOOLS
            and request.tool_schema_plan.allowed_tools_field == "allowed_tools"
        ):
            extra_body = dict(wire_request.get("extra_body") or {})
            extra_body["allowed_tools"] = list(
                request.tool_schema_plan.allowed_names
            )
            wire_request["extra_body"] = extra_body
        final_request = (
            strategy.prepare_stream_request(wire_request)
            if on_content_delta is not None
            else wire_request
        )
        if on_request is not None:
            try:
                # 该观察点必须位于全部协议归一化之后，Guard 才能检查真实 payload。
                on_request(ProviderRequestSnapshot(
                    protocol=self.protocol,
                    messages=tuple(final_request["messages"]),
                    tools=tuple(final_request.get("tools") or []),
                    properties={
                        key: value
                        for key, value in final_request.items()
                        if key not in {"messages", "tools"}
                    },
                ))
            except RequestPrefixGuardRejected:
                raise
            except Exception as error:
                # 诊断回调不能改变模型请求结果。
                logger.warning("LLM 请求诊断回调失败 error=%s", error)

        if on_content_delta is not None:
            return await self._chat_streaming(
                client=client,
                request=final_request,
                strategy=strategy,
                runtime=runtime,
                on_content_delta=on_content_delta,
                on_usage=on_usage,
            )
        return await self._chat_non_streaming(
            client=client,
            request=final_request,
            strategy=strategy,
            runtime=runtime,
            on_usage=on_usage,
        )

    async def _chat_non_streaming(
        self,
        *,
        client: Any,
        request: dict[str, Any],
        strategy: ProviderStrategy,
        runtime: WireRuntimeOptions,
        on_usage: UsageCallback | None,
    ) -> LLMResponse:
        """请求并解析单个 Chat Completion 响应。"""

        response = await self._create_with_retry(
            client=client,
            request=request,
            runtime=runtime,
        )
        usage = _extract_provider_usage(_get_field(response, "usage"))
        await self._notify_usage(on_usage, usage)

        choices = _get_field(response, "choices") or []
        if not choices:
            raise WireProtocolError("LLM 响应不包含 choices")
        message = _get_field(choices[0], "message")
        if message is None:
            raise WireProtocolError("LLM 响应不包含 message")

        tool_calls = _parse_tool_calls(_get_field(message, "tool_calls") or [])
        content, thinking, provider_fields = strategy.extract_message(
            message,
            _optional_text(_get_field(message, "content")),
        )
        if tool_calls:
            provider_fields = strategy.provider_fields_for_tool_call(
                provider_fields, request
            )
        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            thinking=thinking,
            cache_prompt_tokens=(usage.prompt_tokens_total if usage else None),
            cache_hit_tokens=(usage.cache_read_tokens if usage else None),
            usage=usage,
            provider_fields=provider_fields,
        )

    async def _chat_streaming(
        self,
        *,
        client: Any,
        request: dict[str, Any],
        strategy: ProviderStrategy,
        runtime: WireRuntimeOptions,
        on_content_delta: StreamCallback,
        on_usage: UsageCallback | None,
    ) -> LLMResponse:
        """消费流式 chunk，并聚合为与非流式路径一致的结果。"""

        stream = await self._create_with_retry(
            client=client,
            request=request,
            runtime=runtime,
        )
        stream_iterator = aiter(stream)
        content_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_call_chunks: dict[int, dict[str, str]] = {}
        tool_call_seen = False
        usage: ProviderUsage | None = None

        while True:
            try:
                chunk = await asyncio.wait_for(
                    anext(stream_iterator), timeout=runtime.stream_idle_timeout_s
                )
            except StopAsyncIteration:
                break

            chunk_usage = _extract_provider_usage(_get_field(chunk, "usage"))
            if chunk_usage is not None:
                usage = chunk_usage
                await self._notify_usage(on_usage, chunk_usage)

            choices = _get_field(chunk, "choices") or []
            if not choices:
                continue
            delta = _get_field(choices[0], "delta")
            if delta is None:
                continue

            thinking_piece = _optional_text(_get_field(delta, "reasoning_content"))
            if not thinking_piece:
                # 部分 OpenAI-compatible 网关把推理增量命名为 reasoning；
                # 该字段与 reasoning_content 语义相同，必须进入同一条展示链路。
                thinking_piece = _optional_text(_get_field(delta, "reasoning"))
            if not thinking_piece:
                thinking_piece = _optional_text(_get_field(delta, "thinking_content"))
            if not thinking_piece:
                thinking_piece = _reasoning_details_text(_get_field(delta, "reasoning_details"))
            if thinking_piece:
                thinking_parts.append(thinking_piece)
                if not tool_call_seen:
                    await on_content_delta({"thinking_delta": thinking_piece})

            for tool_delta in _iter_tool_call_deltas(delta):
                tool_call_seen = True
                index = int(tool_delta["index"])
                slot = tool_call_chunks.setdefault(index, {})
                for key in ("id", "name", "arguments"):
                    piece = str(tool_delta[key])
                    if piece:
                        slot[key] = slot.get(key, "") + piece

            content_piece = _optional_text(_get_field(delta, "content"))
            if content_piece:
                content_parts.append(content_piece)
                if not tool_call_seen:
                    await on_content_delta({"content_delta": content_piece})

        tool_calls = [
            ToolCall(
                id=item.get("id", ""),
                name=item.get("name", ""),
                arguments=_parse_arguments(item.get("arguments", "") or "{}"),
            )
            for index in sorted(tool_call_chunks)
            for item in [tool_call_chunks[index]]
        ]
        content = "".join(content_parts).strip() or None
        thinking = "".join(thinking_parts).strip() or None
        content, parsed_thinking, provider_fields = strategy.extract_message(
            {"reasoning_content": thinking} if thinking is not None else {},
            content,
        )
        thinking = parsed_thinking if parsed_thinking is not None else thinking
        if tool_calls:
            provider_fields = strategy.provider_fields_for_tool_call(
                provider_fields, request
            )
        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            thinking=thinking,
            cache_prompt_tokens=(usage.prompt_tokens_total if usage else None),
            cache_hit_tokens=(usage.cache_read_tokens if usage else None),
            usage=usage,
            provider_fields=provider_fields,
        )

    @staticmethod
    async def _notify_usage(
        callback: UsageCallback | None,
        usage: ProviderUsage | None,
    ) -> None:
        if callback is None or usage is None:
            return
        try:
            await callback(usage)
        except Exception as error:
            logger.warning("Provider usage 观察回调失败 error=%s", error)

    async def _create_with_retry(
        self,
        *,
        client: Any,
        request: dict[str, Any],
        runtime: WireRuntimeOptions,
    ) -> Any:
        return await _create_response_with_retry(
            request=request,
            runtime=runtime,
            create=lambda: client.chat.completions.create(**request),
        )


class ResponsesWireAdapter:
    """使用完整类型化 input 调用 Responses，不依赖服务端响应延续。"""

    protocol = "responses"

    async def send(
        self,
        *,
        client: Any,
        strategy: ProviderStrategy,
        request: WireAPIRequest,
        runtime: WireRuntimeOptions,
        on_content_delta: StreamCallback | None,
        on_usage: UsageCallback | None,
        on_request: RequestObserver | None,
    ) -> LLMResponse:
        # 首期始终发送完整 input；本地持久化历史是恢复事实源，服务端响应延续默认关闭。
        merged_messages = list(request.messages)
        if request.system_prompt and not (
            merged_messages and merged_messages[0].get("role") == "system"
        ):
            merged_messages.insert(
                0,
                {"role": "system", "content": request.system_prompt},
            )
        merged_messages = _merge_leading_system_messages(merged_messages)
        instructions, input_items = _responses_input_items(merged_messages)
        converted_tools = _responses_tools(request.tools or [])

        body = _responses_extra_body(
            strategy,
            request.extra_body,
            model_id=request.model,
            disable_thinking=request.disable_thinking,
        )
        body.update({
            "model": request.model,
            "input": input_items,
            "max_output_tokens": request.max_tokens,
        })
        if instructions:
            body["instructions"] = instructions
        if converted_tools:
            body["tools"] = converted_tools
            body["tool_choice"] = _responses_tool_choice(request.tool_choice)
        body = strategy.apply_protocol_body(
            self.protocol,
            body,
            source_extra_body=request.extra_body,
            model_id=request.model,
            disable_thinking=request.disable_thinking,
        )
        if request.prompt_cache_policy is not None:
            body.update(request.prompt_cache_policy.safe_request_fields)
        if (
            request.tool_schema_plan is not None
            and request.tool_schema_plan.mode is ToolSchemaMode.ALLOWED_TOOLS
            and request.tool_schema_plan.allowed_tools_field == "allowed_tools"
        ):
            extra_body = dict(body.get("extra_body") or {})
            extra_body["allowed_tools"] = list(
                request.tool_schema_plan.allowed_names
            )
            body["extra_body"] = extra_body

        final_body = (
            {**body, "stream": True}
            if on_content_delta is not None
            else body
        )
        if on_request is not None:
            try:
                observed = (
                    [{"role": "system", "content": instructions}]
                    if instructions else []
                )
                observed.extend(input_items)
                on_request(ProviderRequestSnapshot(
                    protocol=self.protocol,
                    messages=tuple(observed),
                    tools=tuple(converted_tools),
                    properties={
                        key: value
                        for key, value in final_body.items()
                        if key not in {"instructions", "input", "tools"}
                    },
                ))
            except RequestPrefixGuardRejected:
                raise
            except Exception as error:
                # 诊断失败不能改变真实模型请求。
                logger.warning("LLM 请求诊断回调失败 error=%s", error)

        if on_content_delta is not None:
            return await self._stream(
                client=client,
                strategy=strategy,
                body=final_body,
                runtime=runtime,
                on_content_delta=on_content_delta,
                on_usage=on_usage,
            )
        response = await _create_response_with_retry(
            request=final_body,
            runtime=runtime,
            create=lambda: client.responses.create(**final_body),
        )
        usage = _extract_responses_usage(_get_field(response, "usage"))
        await ChatCompletionsWireAdapter._notify_usage(on_usage, usage)
        status = str(_get_field(response, "status") or "")
        if status == "failed":
            raise _responses_response_error(response)
        if status == "incomplete":
            raise _responses_incomplete_error(response)
        output = _get_field(response, "output")
        if not isinstance(output, list):
            raise WireProtocolError("Responses 响应不包含 output 列表")
        parsed = _parse_responses_output(output, usage)
        return _apply_protocol_reasoning(
            parsed, strategy, self.protocol, response
        )

    async def _stream(
        self,
        *,
        client: Any,
        strategy: ProviderStrategy,
        body: dict[str, Any],
        runtime: WireRuntimeOptions,
        on_content_delta: StreamCallback,
        on_usage: UsageCallback | None,
    ) -> LLMResponse:
        stream = await _create_response_with_retry(
            request=body,
            runtime=runtime,
            create=lambda: client.responses.create(**body),
        )
        iterator = aiter(stream)
        content_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_arguments: dict[str, str] = {}
        completed_items: list[Any] = []
        usage: ProviderUsage | None = None
        completed_output: list[Any] | None = None
        completed = False

        while True:
            try:
                event = await asyncio.wait_for(
                    anext(iterator),
                    timeout=runtime.stream_idle_timeout_s,
                )
            except StopAsyncIteration:
                break

            event_type = str(_get_field(event, "type") or "")
            if event_type in {"error", "response.failed"}:
                raise _responses_event_error(event)
            if event_type in {
                "response.output_text.delta",
                "response.refusal.delta",
            }:
                delta = _optional_text(_get_field(event, "delta")) or ""
                if delta:
                    content_parts.append(delta)
                    await on_content_delta({"content_delta": delta})
                continue
            if event_type in {
                "response.reasoning_summary_text.delta",
                "response.reasoning_text.delta",
            }:
                delta = _optional_text(_get_field(event, "delta")) or ""
                if delta:
                    thinking_parts.append(delta)
                    await on_content_delta({"thinking_delta": delta})
                continue
            if event_type == "response.function_call_arguments.delta":
                item_id = str(_get_field(event, "item_id") or "")
                piece = str(_get_field(event, "delta") or "")
                if item_id and piece:
                    tool_arguments[item_id] = (
                        tool_arguments.get(item_id, "") + piece
                    )
                continue
            if event_type == "response.output_item.done":
                item = _get_field(event, "item")
                if item is not None:
                    completed_items.append(item)
                continue
            if event_type == "response.completed":
                completed = True
                response = _get_field(event, "response")
                usage = _extract_responses_usage(_get_field(response, "usage"))
                await ChatCompletionsWireAdapter._notify_usage(on_usage, usage)
                output = _get_field(response, "output")
                if isinstance(output, list):
                    completed_output = output
                continue
            if event_type == "response.incomplete":
                response = _get_field(event, "response")
                usage = _extract_responses_usage(_get_field(response, "usage"))
                await ChatCompletionsWireAdapter._notify_usage(on_usage, usage)
                raise _responses_incomplete_error(response)

        if not completed:
            # 只有 completed 事件能证明完整响应；连接提前结束不能触发工具副作用。
            raise WireProtocolError("Responses 流在 completed 事件前结束")

        if completed_output is not None:
            parsed = _parse_responses_output(completed_output, usage)
            if not parsed.content and content_parts:
                parsed.content = "".join(content_parts).strip() or None
            return _apply_protocol_reasoning(
                parsed, strategy, self.protocol, {"output": completed_output}
            )

        tool_calls: list[ToolCall] = []
        for item in completed_items:
            if str(_get_field(item, "type") or "") != "function_call":
                continue
            item_id = str(_get_field(item, "id") or "")
            tool_calls.append(_parse_responses_function_call(
                item,
                fallback_arguments=tool_arguments.get(item_id, "{}"),
            ))

        content = "".join(content_parts).strip() or None
        thinking = "".join(thinking_parts).strip() or None
        if content is None and thinking is None and not tool_calls:
            raise WireProtocolError("Responses 流未返回可用输出")
        result = LLMResponse(
            content=content,
            tool_calls=tool_calls,
            thinking=thinking,
            cache_prompt_tokens=(usage.prompt_tokens_total if usage else None),
            cache_hit_tokens=(usage.cache_read_tokens if usage else None),
            usage=usage,
        )
        return _apply_protocol_reasoning(
            result, strategy, self.protocol, {"output": completed_items}
        )


def _responses_input_items(
    messages: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """把统一消息投影为 Responses 的完整 input item 序列。"""

    instructions: list[str] = []
    items: list[dict[str, Any]] = []
    # 只有开头的稳定 system/developer 内容可提升到 instructions；后续 developer
    # 更新必须保留在原位置，避免把追加内容搬到最前方并重写旧前缀。
    leading = True
    for message in messages:
        role = str(message.get("role") or "")
        content = message.get("content")
        if (
            leading
            and role in {"system", "developer"}
            and isinstance(content, str)
        ):
            instructions.append(content)
            continue
        leading = False
        if role in {"user", "developer"}:
            items.append({
                "role": role,
                "content": _responses_message_content(content),
            })
            continue
        if role == "assistant":
            text = _optional_text(content)
            if text:
                items.append({"role": "assistant", "content": text})
            for call in message.get("tool_calls") or []:
                function = dict(_get_field(call, "function") or {})
                items.append({
                    "type": "function_call",
                    "call_id": str(
                        _get_field(call, "id")
                        or _get_field(call, "call_id")
                        or ""
                    ),
                    "name": str(function.get("name") or ""),
                    "arguments": str(function.get("arguments") or "{}"),
                })
            continue
        if role == "tool":
            items.append({
                "type": "function_call_output",
                "call_id": str(message.get("tool_call_id") or ""),
                "output": str(content or ""),
            })
            continue
        raise WireProtocolError(f"Responses 不支持消息 role: {role or '<empty>'}")
    return "\n\n".join(part for part in instructions if part), items


def _responses_message_content(content: object) -> str | list[dict[str, Any]]:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content or "")
    converted: list[dict[str, Any]] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        block_type = str(block.get("type") or "")
        if block_type in {"text", "input_text"}:
            converted.append({
                "type": "input_text",
                "text": str(block.get("text") or ""),
            })
            continue
        if block_type in {"image_url", "input_image"}:
            # detail 参与请求序列和 Provider 缓存域，必须保留而不是补默认值覆盖。
            image = block.get("image_url")
            image_url = image.get("url") if isinstance(image, dict) else image
            detail = (
                image.get("detail")
                if isinstance(image, dict)
                else block.get("detail")
            )
            converted.append({
                "type": "input_image",
                "image_url": str(image_url or ""),
                "detail": str(detail or "auto"),
            })
            continue
        raise WireProtocolError(f"Responses 不支持内容类型: {block_type}")
    return converted


def _responses_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return serialize_tool_schemas(tools, protocol="responses")


def _responses_tool_choice(
    tool_choice: str | dict[str, Any],
) -> str | dict[str, Any]:
    """把 Chat Completions 的命名函数选择转换为 Responses 顶层形式。"""

    if not isinstance(tool_choice, dict):
        return tool_choice
    function = tool_choice.get("function")
    if isinstance(function, dict):
        return {
            "type": "function",
            "name": str(function.get("name") or ""),
        }
    return dict(tool_choice)


def _responses_extra_body(
    strategy: ProviderStrategy,
    extra_body: dict[str, Any],
    *,
    model_id: str,
    disable_thinking: bool,
) -> dict[str, Any]:
    body = _without_provider_cache_fields(extra_body)
    effort = body.pop("reasoning_effort", None)
    _drop_thinking_keys(body)
    # 服务端响应延续是独立能力位；首期始终依赖完整本地 input。
    body.pop("previous_response_id", None)
    if not disable_thinking and effort:
        normalized = strategy.normalize_effort(model_id, str(effort))
        if normalized:
            body["reasoning"] = {"effort": normalized}
    return body


def _without_provider_cache_fields(fields: dict[str, Any]) -> dict[str, Any]:
    """剥离未受能力策略批准的缓存字段，避免兼容参数静默进入协议。"""

    return {
        key: value
        for key, value in fields.items()
        if key not in {
            "prompt_cache_key",
            "prompt_cache_retention",
            "cache_control",
            "allowed_tools",
            "previous_response_id",
        }
    }


def _extract_responses_usage(usage: Any) -> ProviderUsage | None:
    """Responses 的 cached/write token 是 input token 的明细子集。"""

    if usage is None:
        return None
    input_tokens = _coerce_int(_get_field(usage, "input_tokens"))
    details = _get_field(usage, "input_tokens_details")
    read = _coerce_int(_get_field(details, "cached_tokens")) or 0
    write = _coerce_int(_get_field(details, "cache_write_tokens")) or 0
    output = _coerce_int(_get_field(usage, "output_tokens")) or 0
    if input_tokens is None:
        return None
    total = max(0, input_tokens)
    return ProviderUsage(
        uncached_input_tokens=max(0, total - read - write),
        cache_read_tokens=max(0, read),
        cache_write_tokens=max(0, write),
        output_tokens=max(0, output),
        prompt_tokens_total=total,
    )


def _parse_responses_output(
    output: list[Any],
    usage: ProviderUsage | None,
) -> LLMResponse:
    """按 item 类型合并文本、推理和函数调用，未知 item 不算成功输出。"""

    content_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    recognized = False
    for item in output:
        item_type = str(_get_field(item, "type") or "")
        if item_type == "message":
            recognized = True
            for block in _get_field(item, "content") or []:
                block_type = str(_get_field(block, "type") or "")
                text = _get_field(block, "text")
                if block_type == "output_text" and text is not None:
                    content_parts.append(str(text))
                elif block_type == "refusal":
                    refusal = _get_field(block, "refusal")
                    if refusal is not None:
                        content_parts.append(str(refusal))
            continue
        if item_type == "function_call":
            recognized = True
            tool_calls.append(_parse_responses_function_call(item))
            continue
        if item_type == "reasoning":
            recognized = True
            for part in _get_field(item, "summary") or []:
                text = _get_field(part, "text")
                if text is not None:
                    thinking_parts.append(str(text))
            for part in _get_field(item, "content") or []:
                text = _get_field(part, "text")
                if text is not None:
                    thinking_parts.append(str(text))
    if not recognized:
        raise WireProtocolError("Responses 响应不包含可用 output item")
    return LLMResponse(
        content="".join(content_parts).strip() or None,
        tool_calls=tool_calls,
        thinking="".join(thinking_parts).strip() or None,
        cache_prompt_tokens=(usage.prompt_tokens_total if usage else None),
        cache_hit_tokens=(usage.cache_read_tokens if usage else None),
        usage=usage,
    )


def _responses_event_error(event: Any) -> Exception:
    error = _get_field(event, "error")
    if error is None:
        error = _get_field(_get_field(event, "response"), "error")
    code = str(_get_field(error, "code") or "")
    message = str(_get_field(error, "message") or "")
    return _responses_error(
        code=code,
        message=message,
        fallback="Responses 请求失败",
    )


def _responses_response_error(response: Any) -> Exception:
    error = _get_field(response, "error")
    return _responses_error(
        code=str(_get_field(error, "code") or ""),
        message=str(_get_field(error, "message") or ""),
        fallback="Responses 请求失败",
    )


def _responses_incomplete_error(response: Any) -> Exception:
    details = _get_field(response, "incomplete_details")
    reason = str(_get_field(details, "reason") or "")
    if reason == "content_filter":
        return ContentSafetyError(reason)
    return WireProtocolError(f"Responses 响应未完整生成: {reason or 'unknown'}")


def _responses_error(
    *,
    code: str,
    message: str,
    fallback: str,
) -> Exception:
    text = f"{code} {message}".strip() or fallback
    lowered = text.lower()
    if any(keyword in lowered for keyword in _CONTEXT_LENGTH_KEYWORDS):
        return ContextLengthError(message or text)
    if any(item in text for item in _SAFETY_ERROR_CODES):
        return ContentSafetyError(message or text)
    return WireProtocolError(text)


def _parse_responses_function_call(
    item: Any,
    *,
    fallback_arguments: str = "{}",
) -> ToolCall:
    arguments = _optional_text(_get_field(item, "arguments"))
    return ToolCall(
        id=str(_get_field(item, "call_id") or ""),
        name=str(_get_field(item, "name") or ""),
        arguments=_parse_arguments(arguments or fallback_arguments),
    )


async def _create_response_with_retry(
    *,
    request: dict[str, Any],
    runtime: WireRuntimeOptions,
    create: Callable[[], Awaitable[Any]],
) -> Any:
    """在同一 Wire API 内有限重试，错误结果绝不触发协议切换。"""

    _save_llm_payload_snapshot(
        request,
        enabled=runtime.payload_snapshot_enabled,
    )
    last_error: Exception | None = None
    for attempt in range(runtime.max_retries + 1):
        try:
            return await asyncio.wait_for(
                create(),
                timeout=runtime.request_timeout_s,
            )
        except Exception as error:
            last_error = error
            logger.warning(
                "LLM 请求失败 model=%s stream=%s base_url=%s tools=%d error=%s",
                request.get("model"),
                bool(request.get("stream")),
                runtime.base_url,
                len(request.get("tools") or []),
                type(error).__name__,
            )
            if _is_safety_error(error):
                raise ContentSafetyError(str(error)) from error
            if _is_context_length_error(error):
                raise ContextLengthError(str(error)) from error
            exhausted = attempt >= runtime.max_retries
            if exhausted or not _is_retryable(error):
                raise WireTransportError(
                    str(error),
                    status_code=getattr(error, "status_code", None),
                ) from error
            wait_seconds = min(8.0, 1.0 * (2**attempt))
            logger.warning(
                "LLM 请求暂时失败，将重试 attempt=%d/%d wait=%.1fs error=%s",
                attempt + 1,
                runtime.max_retries + 1,
                wait_seconds,
                type(error).__name__,
            )
            await asyncio.sleep(wait_seconds)
    raise RuntimeError("LLM 请求在未返回结果的情况下结束") from last_error


def _is_context_length_error(error: Exception) -> bool:
    text = str(error).lower()
    return any(keyword in text for keyword in _CONTEXT_LENGTH_KEYWORDS)


def _is_safety_error(error: Exception) -> bool:
    text = str(error)
    return any(code in text for code in _SAFETY_ERROR_CODES)


def _is_retryable(error: Exception) -> bool:
    if isinstance(error, (TimeoutError, asyncio.TimeoutError)):
        return True
    if getattr(error, "status_code", None) in _RETRYABLE_STATUS_CODES:
        return True
    text = str(error).lower()
    return any(keyword in text for keyword in _RETRYABLE_KEYWORDS)


_ANTHROPIC_VERSION = "2023-06-01"
_ANTHROPIC_REASONING_BUDGETS = {
    "enabled": 2048,
    "minimal": 1024,
    "low": 2048,
    "medium": 4096,
    "high": 8192,
    "xhigh": 16384,
    "max": 32000,
}


class AnthropicMessagesWireAdapter:
    """使用 Anthropic Messages 原生请求与 SSE 事件，保持统一响应边界。"""

    protocol = "anthropic_messages"

    async def send(
        self,
        *,
        client: Any,
        strategy: ProviderStrategy,
        request: WireAPIRequest,
        runtime: WireRuntimeOptions,
        on_content_delta: StreamCallback | None,
        on_usage: UsageCallback | None,
        on_request: RequestObserver | None,
    ) -> LLMResponse:
        system, messages = _anthropic_messages(request.messages, request.system_prompt)
        tools = _anthropic_tools(request.tools or [])
        body: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_tokens,
            "messages": messages,
        }
        if system:
            body["system"] = system
        if tools:
            body["tools"] = tools
            body["tool_choice"] = _anthropic_tool_choice(request.tool_choice)
        body.update(_anthropic_extra_body(
            request.extra_body,
            max_tokens=request.max_tokens,
            disable_thinking=request.disable_thinking,
        ))
        body = strategy.apply_protocol_body(
            self.protocol,
            body,
            source_extra_body=request.extra_body,
            model_id=request.model,
            disable_thinking=request.disable_thinking,
        )
        if on_request is not None:
            try:
                observed_messages = (
                    [{"role": "system", "content": system}] if system else []
                ) + messages
                on_request(ProviderRequestSnapshot(
                    protocol=self.protocol,
                    messages=tuple(observed_messages),
                    tools=tuple(tools),
                    properties={
                        key: value
                        for key, value in body.items()
                        if key not in {"system", "messages", "tools"}
                    },
                ))
            except RequestPrefixGuardRejected:
                raise
            except Exception as error:
                logger.warning("LLM 请求诊断回调失败 error=%s", error)

        url = _anthropic_messages_url(runtime.base_url)
        headers = {
            "x-api-key": request.api_key,
            "anthropic-version": _ANTHROPIC_VERSION,
            "content-type": "application/json",
        }
        if on_content_delta is not None:
            return await self._stream(
                client=client,
                strategy=strategy,
                url=url,
                headers=headers,
                body={**body, "stream": True},
                runtime=runtime,
                on_content_delta=on_content_delta,
                on_usage=on_usage,
            )
        response = await _create_response_with_retry(
            request=body,
            runtime=runtime,
            create=lambda: _anthropic_post(client, url, headers, body, runtime),
        )
        payload = _anthropic_json(response)
        usage = _extract_provider_usage(_get_field(payload, "usage"))
        await ChatCompletionsWireAdapter._notify_usage(on_usage, usage)
        result = _parse_anthropic_message(payload, usage)
        return _apply_protocol_reasoning(result, strategy, self.protocol, payload)

    async def _stream(
        self,
        *,
        client: Any,
        strategy: ProviderStrategy,
        url: str,
        headers: dict[str, str],
        body: dict[str, Any],
        runtime: WireRuntimeOptions,
        on_content_delta: StreamCallback,
        on_usage: UsageCallback | None,
    ) -> LLMResponse:
        for attempt in range(runtime.max_retries + 1):
            # 只有尚未收到任何 SSE 事件时才允许重试，避免重复输出或重复工具副作用。
            state = {"committed": False}
            try:
                return await self._stream_once(
                    client=client,
                    strategy=strategy,
                    url=url,
                    headers=headers,
                    body=body,
                    runtime=runtime,
                    on_content_delta=on_content_delta,
                    on_usage=on_usage,
                    state=state,
                )
            except WireTransportError as error:
                if state["committed"] or not _is_retryable(error) or attempt >= runtime.max_retries:
                    raise
                wait_seconds = min(4.0, 0.5 * (2 ** attempt))
                logger.warning(
                    "Anthropic Messages 流式请求重试 attempt=%d error=%s",
                    attempt + 1,
                    error,
                )
                await asyncio.sleep(wait_seconds)
        raise RuntimeError("Anthropic Messages 流式请求在未返回结果的情况下结束")

    async def _stream_once(
        self,
        *,
        client: Any,
        strategy: ProviderStrategy,
        url: str,
        headers: dict[str, str],
        body: dict[str, Any],
        runtime: WireRuntimeOptions,
        on_content_delta: StreamCallback,
        on_usage: UsageCallback | None,
        state: dict[str, bool],
    ) -> LLMResponse:
        # Anthropic SSE 以 block index 聚合增量；必须在收到完整事件后再消费，
        # 且工具块出现后不再转发临时文本，避免 UI 展示已被模型撤回的片段。
        blocks: dict[int, dict[str, Any]] = {}
        usage_payload: dict[str, Any] = {}
        usage: ProviderUsage | None = None
        tool_seen = False
        completed = False
        try:
            async with client.stream(
                "POST", url, headers=headers, json=body, timeout=runtime.request_timeout_s
            ) as response:
                if not (200 <= int(response.status_code) < 300):
                    await response.aread()
                    raise WireTransportError(
                        f"Anthropic Messages 请求失败（HTTP {response.status_code}）",
                        status_code=int(response.status_code),
                    )
                async for event in _anthropic_sse_events(
                    response,
                    idle_timeout_s=runtime.stream_idle_timeout_s,
                ):
                    state["committed"] = True
                    event_type = str(event.get("type") or "")
                    if event_type == "message_start":
                        message = event.get("message")
                        raw_usage = _get_field(message, "usage")
                        if isinstance(raw_usage, dict):
                            usage_payload.update(raw_usage)
                            usage = _extract_provider_usage(usage_payload)
                            await ChatCompletionsWireAdapter._notify_usage(on_usage, usage)
                        continue
                    if event_type == "content_block_start":
                        index = int(event.get("index") or 0)
                        block = dict(event.get("content_block") or {})
                        block_type = str(block.get("type") or "")
                        block["_input_json"] = ""
                        if block_type == "text":
                            block["text"] = str(block.get("text") or "")
                        elif block_type == "thinking":
                            block["thinking"] = str(block.get("thinking") or "")
                            block["signature"] = str(block.get("signature") or "")
                        elif block_type == "tool_use":
                            tool_seen = True
                            block["input"] = dict(block.get("input") or {})
                        blocks[index] = block
                        continue
                    if event_type == "content_block_delta":
                        index = int(event.get("index") or 0)
                        block = blocks.setdefault(index, {"type": "", "_input_json": ""})
                        delta = dict(event.get("delta") or {})
                        delta_type = str(delta.get("type") or "")
                        if delta_type == "text_delta":
                            piece = str(delta.get("text") or "")
                            if piece:
                                block["text"] = str(block.get("text") or "") + piece
                                if not tool_seen:
                                    await on_content_delta({"content_delta": piece})
                        elif delta_type == "thinking_delta":
                            piece = str(delta.get("thinking") or "")
                            if piece:
                                block["thinking"] = str(block.get("thinking") or "") + piece
                                if not tool_seen:
                                    await on_content_delta({"thinking_delta": piece})
                        elif delta_type == "signature_delta":
                            block["signature"] = str(block.get("signature") or "") + str(delta.get("signature") or "")
                        elif delta_type == "input_json_delta":
                            block["_input_json"] = str(block.get("_input_json") or "") + str(delta.get("partial_json") or "")
                        continue
                    if event_type == "content_block_stop":
                        index = int(event.get("index") or 0)
                        block = blocks.get(index)
                        if block and block.get("type") == "tool_use":
                            raw_input = str(block.pop("_input_json", "") or "")
                            if raw_input:
                                block["input"] = _parse_arguments(raw_input)
                        continue
                    if event_type == "message_delta":
                        raw_usage = event.get("usage")
                        if isinstance(raw_usage, dict):
                            usage_payload.update(raw_usage)
                            usage = _extract_provider_usage(usage_payload)
                            await ChatCompletionsWireAdapter._notify_usage(on_usage, usage)
                        continue
                    if event_type == "message_stop":
                        completed = True
                        break
                    if event_type == "error":
                        error = event.get("error")
                        raise WireProtocolError(
                            f"Anthropic Messages 流式错误: {_get_field(error, 'message') or 'unknown'}"
                        )
        except asyncio.TimeoutError as error:
            raise WireTransportError("Anthropic Messages 流式请求超时") from error
        except httpx.TimeoutException as error:
            raise WireTransportError("Anthropic Messages 流式请求超时") from error
        except httpx.HTTPError as error:
            raise WireTransportError("Anthropic Messages 流式连接失败") from error
        if not completed:
            raise WireProtocolError("Anthropic Messages 流在 message_stop 前结束")
        content_blocks = [
            _clean_anthropic_block(blocks[index])
            for index in sorted(blocks)
            if blocks[index].get("type")
        ]
        result = _parse_anthropic_content(content_blocks, usage)
        if result.content is None and result.thinking is None and not result.tool_calls:
            raise WireProtocolError("Anthropic Messages 流未返回可用输出")
        return _apply_protocol_reasoning(
            result, strategy, self.protocol, {"content": content_blocks}
        )

def _anthropic_messages_url(base_url: str) -> str:
    # 网关通常提供 /anthropic 根路径，Anthropic 兼容层再追加 /v1/messages；
    # 已填写 /v1 的地址保持原样，避免产生 /v1/v1。
    parsed = urlsplit((base_url or "").strip())
    path = parsed.path.rstrip("/")
    if path.endswith("/messages"):
        return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))
    if not path.endswith("/v1"):
        path = f"{path}/v1" if path else "/v1"
    return urlunsplit((parsed.scheme, parsed.netloc, f"{path}/messages", "", ""))


def _anthropic_post(
    client: Any,
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    runtime: WireRuntimeOptions,
) -> Awaitable[Any]:
    async def request() -> Any:
        try:
            response = await client.post(
                url,
                headers=headers,
                json=body,
                timeout=runtime.request_timeout_s,
            )
        except httpx.TimeoutException as error:
            raise WireTransportError("Anthropic Messages 请求超时") from error
        except httpx.HTTPError as error:
            raise WireTransportError("Anthropic Messages 连接失败") from error
        if not (200 <= int(response.status_code) < 300):
            text = str(getattr(response, "text", "") or "")
            raise WireTransportError(
                f"Anthropic Messages 请求失败（HTTP {response.status_code}）{text[:300]}",
                status_code=int(response.status_code),
            )
        return response
    return request()


def _anthropic_json(response: Any) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError as error:
        raise WireProtocolError("Anthropic Messages 响应不是有效 JSON") from error
    if not isinstance(payload, dict):
        raise WireProtocolError("Anthropic Messages 响应必须是 JSON 对象")
    if str(payload.get("type") or "") == "error":
        error = payload.get("error")
        raise WireProtocolError(f"Anthropic Messages 返回错误: {_get_field(error, 'message') or 'unknown'}")
    return payload


def _anthropic_messages(
    messages: list[dict[str, Any]],
    system_prompt: str,
) -> tuple[str, list[dict[str, Any]]]:
    # Anthropic 只接受顶层 system 和 user/assistant 消息；工具结果必须回填为
    # user content block，否则下一轮工具调用无法与原 tool_use id 关联。
    full_messages = list(messages)
    if system_prompt and not full_messages:
        full_messages = [{"role": "system", "content": system_prompt}]
    elif system_prompt and not (
        full_messages and full_messages[0].get("role") == "system"
    ):
        full_messages.insert(0, {"role": "system", "content": system_prompt})
    merged = _merge_leading_system_messages(full_messages)
    system_parts: list[str] = []
    converted: list[dict[str, Any]] = []
    leading = True
    for message in merged:
        role = str(message.get("role") or "")
        content = message.get("content")
        if leading and role in {"system", "developer"}:
            text = _optional_text(content)
            if text:
                system_parts.append(text)
            continue
        leading = False
        if role in {"system", "developer"}:
            role = "user"
            content = f"System update:\n{content}"
        if role == "user":
            blocks = _anthropic_content_blocks(content)
            if blocks:
                _append_anthropic_message(converted, "user", blocks)
            continue
        if role == "assistant":
            blocks: list[dict[str, Any]] = []
            raw_blocks = message.get("anthropic_content")
            # 已保存的 Anthropic blocks 才是完整事实源；再次按 tool_calls 生成会重复 tool_use。
            # 原始 blocks 同时包含 thinking signature 和 tool_use；优先重放它，
            # 再从 tool_calls 生成会重复工具块并破坏后续请求。
            if isinstance(raw_blocks, list):
                blocks.extend(dict(block) for block in raw_blocks if isinstance(block, dict))
            else:
                text = _optional_text(content)
                if text:
                    blocks.append({"type": "text", "text": text})
                for call in message.get("tool_calls") or []:
                    function = dict(_get_field(call, "function") or {})
                    blocks.append({
                        "type": "tool_use",
                        "id": str(_get_field(call, "id") or ""),
                        "name": str(function.get("name") or ""),
                        "input": _parse_arguments(str(function.get("arguments") or "{}")),
                    })
            if blocks:
                _append_anthropic_message(converted, "assistant", blocks)
            continue
        if role == "tool":
            _append_anthropic_message(converted, "user", [{
                "type": "tool_result",
                "tool_use_id": str(message.get("tool_call_id") or ""),
                "content": str(content or ""),
            }])
    return "\n\n".join(system_parts), converted


def _append_anthropic_message(
    messages: list[dict[str, Any]],
    role: str,
    blocks: list[dict[str, Any]],
) -> None:
    if messages and messages[-1].get("role") == role:
        messages[-1]["content"].extend(blocks)
    else:
        messages.append({"role": role, "content": blocks})


def _anthropic_content_blocks(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    if not isinstance(content, list):
        text = _optional_text(content)
        return [{"type": "text", "text": text}] if text else []
    blocks: list[dict[str, Any]] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        item_type = str(item.get("type") or "")
        if item_type in {"text", "input_text"}:
            text = str(item.get("text") or "")
            if text:
                blocks.append({"type": "text", "text": text})
            continue
        if item_type in {"image_url", "input_image"}:
            image = item.get("image_url")
            url = str(image.get("url") if isinstance(image, dict) else image or item.get("url") or "")
            if url.startswith("data:"):
                header, _, data = url.partition(",")
                media_type = header.removeprefix("data:").split(";", 1)[0] or "image/png"
                blocks.append({"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}})
            elif url:
                blocks.append({"type": "image", "source": {"type": "url", "url": url}})
    return blocks


def _anthropic_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for tool in tools:
        function = _get_field(tool, "function")
        if not isinstance(function, dict):
            continue
        item: dict[str, Any] = {
            "name": str(function.get("name") or ""),
            "description": str(function.get("description") or ""),
            "input_schema": dict(function.get("parameters") or {"type": "object"}),
        }
        if "strict" in function:
            item["strict"] = bool(function["strict"])
        converted.append(item)
    return converted


def _anthropic_tool_choice(choice: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(choice, dict):
        function = _get_field(choice, "function")
        name = str(_get_field(function, "name") or _get_field(choice, "name") or "")
        if name:
            return {"type": "tool", "name": name}
        choice = str(_get_field(choice, "type") or "auto")
    value = str(choice or "auto").strip().lower()
    if value in {"required", "any"}:
        return {"type": "any"}
    if value == "none":
        return {"type": "none"}
    return {"type": "auto"}


def _anthropic_extra_body(
    extra_body: dict[str, Any],
    *,
    max_tokens: int,
    disable_thinking: bool,
) -> dict[str, Any]:
    # Anthropic 缓存字段位于内容 block，不是顶层请求字段；未知缓存能力必须安全省略。
    allowed = {"temperature", "top_p", "top_k", "stop_sequences", "metadata", "thinking"}
    body = {key: value for key, value in extra_body.items() if key in allowed}
    if disable_thinking:
        body.pop("thinking", None)
        return body
    effort = str(extra_body.get("reasoning_effort") or "").strip().lower()
    if effort and effort != "none" and "thinking" not in body:
        budget = _ANTHROPIC_REASONING_BUDGETS.get(effort)
        if budget is not None and max_tokens > 1024:
            body["thinking"] = {
                "type": "enabled",
                "budget_tokens": min(budget, max_tokens - 1),
            }
    thinking = body.get("thinking")
    if (
        isinstance(thinking, dict)
        and str(thinking.get("type") or "").lower() == "enabled"
    ):
        # Anthropic extended thinking 要求采样参数保持默认值；继续发送
        # temperature/top_p/top_k 会被原生端点拒绝。
        for key in ("temperature", "top_p", "top_k"):
            body.pop(key, None)
    return body


def _parse_anthropic_message(
    payload: dict[str, Any],
    usage: ProviderUsage | None,
) -> LLMResponse:
    blocks = payload.get("content")
    if not isinstance(blocks, list):
        raise WireProtocolError("Anthropic Messages 响应不包含 content 列表")
    return _parse_anthropic_content(blocks, usage)


def _parse_anthropic_content(
    blocks: list[Any],
    usage: ProviderUsage | None,
) -> LLMResponse:
    content_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    normalized_blocks: list[dict[str, Any]] = []
    for raw in blocks:
        if not isinstance(raw, dict):
            continue
        block = dict(raw)
        normalized_blocks.append(block)
        block_type = str(block.get("type") or "")
        if block_type == "text":
            text = str(block.get("text") or "")
            if text:
                content_parts.append(text)
        elif block_type == "thinking":
            thinking = str(block.get("thinking") or "")
            if thinking:
                thinking_parts.append(thinking)
        elif block_type == "tool_use":
            tool_calls.append(ToolCall(
                id=str(block.get("id") or ""),
                name=str(block.get("name") or ""),
                arguments=dict(block.get("input") or {}),
            ))
    content = "".join(content_parts).strip() or None
    thinking = "".join(thinking_parts).strip() or None
    return LLMResponse(
        content=content,
        tool_calls=tool_calls,
        thinking=thinking,
        cache_prompt_tokens=(usage.prompt_tokens_total if usage else None),
        cache_hit_tokens=(usage.cache_read_tokens if usage else None),
        usage=usage,
        provider_fields={"anthropic_content": normalized_blocks},
    )


def _clean_anthropic_block(block: dict[str, Any]) -> dict[str, Any]:
    cleaned = {key: value for key, value in block.items() if not key.startswith("_")}
    if cleaned.get("type") == "thinking" and not cleaned.get("signature"):
        cleaned.pop("signature", None)
    return cleaned


async def _anthropic_sse_events(
    response: Any,
    *,
    idle_timeout_s: float,
) -> AsyncIterator[dict[str, Any]]:
    data_lines: list[str] = []
    lines = aiter(response.aiter_lines())
    while True:
        try:
            line = await asyncio.wait_for(anext(lines), timeout=idle_timeout_s)
        except StopAsyncIteration:
            break
        if line == "":
            if data_lines:
                raw = "\n".join(data_lines)
                data_lines = []
                try:
                    payload = json.loads(raw)
                except ValueError as error:
                    raise WireProtocolError("Anthropic Messages SSE data 不是有效 JSON") from error
                if isinstance(payload, dict):
                    yield payload
            continue
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    if data_lines:
        try:
            payload = json.loads("\n".join(data_lines))
        except ValueError as error:
            raise WireProtocolError("Anthropic Messages SSE data 不是有效 JSON") from error
        if isinstance(payload, dict):
            yield payload




_WIRE_ADAPTERS: dict[str, type[WireAPIAdapter]] = {
    ChatCompletionsWireAdapter.protocol: ChatCompletionsWireAdapter,
    ResponsesWireAdapter.protocol: ResponsesWireAdapter,
    AnthropicMessagesWireAdapter.protocol: AnthropicMessagesWireAdapter,
}
if frozenset(_WIRE_ADAPTERS) != WIRE_APIS:
    raise RuntimeError("Wire API 设置白名单与 Provider 适配器注册表不一致")


def supported_wire_apis() -> tuple[str, ...]:
    """返回当前运行时明确支持的 Wire API，不做名称或 URL 推断。"""

    return tuple(_WIRE_ADAPTERS)


class LLMProvider:
    """封装多种 Wire API，并向 Agent 核心暴露统一调用边界。

    Provider 是 SDK 与业务之间的适配层：上游只使用 BeanAgent 自己的
    ``LLMResponse`` 和 ``ToolCall``，不直接依赖 OpenAI SDK 的对象类型。
    """

    def __init__(
        self,
        config: LLMConfig,
        *,
        strategy: ProviderStrategy | None = None,
        runtime_id: str | None = None,
        stream_idle_timeout_s: float | None = None,
        max_retries: int = 1,
        force_disable_thinking: bool = False,
        payload_snapshot_enabled: bool | None = None,
        wire_api: str = "chat_completions",
        provider_label: str | None = None,
        adapter_name: str | None = None,
    ) -> None:
        """使用注入的配置创建客户端，不在模块内读取 TOML 或环境变量。"""

        normalized_base_url = _normalize_openai_base_url(config.base_url)
        self._wire_api = str(wire_api or "").strip()
        # Anthropic 使用独立 HTTP transport，不应为它创建未使用的 OpenAI 客户端。
        self._client: Any = (
            None
            if self._wire_api == AnthropicMessagesWireAdapter.protocol
            else AsyncOpenAI(
                api_key=config.api_key,
                base_url=normalized_base_url,
            )
        )
        self._base_url = normalized_base_url or ""
        self._provider_name = config.provider
        self._provider_label = str(provider_label or config.provider or "")
        self._adapter_name = str(adapter_name or "")
        self._model = config.model
        self._max_tokens = config.max_tokens
        context_resolution = resolve_context_window(
            provider=config.provider,
            model=config.model,
            configured=config.context_window,
            configured_source=config.context_window_source,
        )
        self._context_window = context_resolution.context_window
        self._context_window_source = context_resolution.source
        self._system_prompt = config.system_prompt
        self._extra_body = dict(config.extra_body)
        self._strategy = strategy
        self._api_key = config.api_key
        self._http_client: httpx.AsyncClient | None = None
        self._runtime_id_override = str(runtime_id or "")
        adapter_type = _WIRE_ADAPTERS.get(self._wire_api)
        self._wire_adapter: WireAPIAdapter | None = (
            adapter_type() if adapter_type is not None else None
        )

        # request_timeout 限制“创建请求/获取响应”的等待时间；stream idle
        # timeout 限制流建立后相邻两个 chunk 之间的等待时间，两者含义不同。
        self._request_timeout_s = max(1.0, float(config.request_timeout_s))
        self._stream_idle_timeout_s = max(
            0.001,
            float(
                config.request_timeout_s
                if stream_idle_timeout_s is None
                else stream_idle_timeout_s
            ),
        )
        # max_retries 表示首次请求之外允许追加的次数，默认 1 即最多请求两次。
        self._max_retries = max(0, int(max_retries))
        self._force_disable_thinking = bool(force_disable_thinking)
        self._payload_snapshot_enabled = (
            _LLM_PAYLOAD_SNAPSHOT_ENABLED
            if payload_snapshot_enabled is None
            else bool(payload_snapshot_enabled)
        )
        self._closed = False

    @property
    def model(self) -> str:
        return self._model

    @property
    def provider_name(self) -> str:
        """返回启动时冻结的服务商标识，供会话计量隔离模型路由。"""

        return self._provider_name

    @property
    def provider_label(self) -> str:
        """返回用于观测的 Provider 标签，可回退到连接名或 URL 映射。"""

        return self._provider_label

    @property
    def endpoint_host(self) -> str:
        """返回实际请求端点的 hostname，不包含路径或凭据。"""

        try:
            return (urlsplit(self._base_url).hostname or "").lower()
        except ValueError:
            return ""

    @property
    def adapter_name(self) -> str:
        """返回模型适配器名称，例如 deepseek、generic_openai。"""

        return self._adapter_name

    @property
    def runtime_id(self) -> str:
        """返回模型、服务商和容量组成的稳定计量身份。"""

        return self._runtime_id_override or f"{self._provider_name}:{self._model}:{self._context_window}"

    @property
    def wire_api(self) -> str:
        """返回启动时冻结的 Wire API 选择。"""

        return self._wire_api

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    @property
    def context_window(self) -> int:
        """返回模型上下文窗口；0 表示配置未提供可靠容量。"""

        return self._context_window

    @property
    def system_prompt(self) -> str:
        """返回每次请求都会注入的 Provider 级系统提示。"""

        return self._system_prompt

    @property
    def context_window_source(self) -> str:
        """返回上下文容量来源，供 gate 诊断和前端提示使用。"""

        return self._context_window_source

    def estimate_context_tokens(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> int:
        """估算完整输入 payload，供 compaction gate 在请求前使用。"""

        return estimate_payload_tokens(messages, tools)

    def estimate_appended_message_tokens(
        self,
        messages: list[dict[str, Any]],
    ) -> int:
        """估算追加消息的 token，供未来 usage delta 校准复用。"""

        return estimate_tokens(messages) + len(messages) * 4

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        tool_choice: str | dict[str, Any] = "auto",
        extra_body: dict[str, Any] | None = None,
        disable_thinking: bool = False,
        on_content_delta: StreamCallback | None = None,
        on_usage: UsageCallback | None = None,
        on_request: RequestObserver | None = None,
        prompt_cache_policy: ProviderCachePolicy | None = None,
        tool_schema_plan: ToolSchemaPlan | None = None,
    ) -> LLMResponse:
        """调用模型；传入增量回调时使用流式接口，否则返回普通响应。

        ``model`` 和 ``max_tokens`` 允许记忆整理等内部任务复用同一 Provider，
        未覆盖时使用 ``LLMConfig`` 中的主模型参数。
        """

        selected_model = model or self._model
        strategy = self._strategy or _select_provider_strategy(
            provider_name=self._provider_name,
            base_url=self._base_url,
            model=selected_model,
        )
        merged_extra_body = dict(self._extra_body)
        if extra_body:
            merged_extra_body.update(extra_body)
        adapter = self._wire_adapter
        if adapter is None:
            raise ValueError(f"不支持的 Wire API: {self._wire_api or '<empty>'}")
        adapter_client: Any = self._client
        if self._wire_api == AnthropicMessagesWireAdapter.protocol:
            # Anthropic Messages 不是 OpenAI SDK 的请求形态，使用独立 HTTP 客户端保持协议边界。
            if self._http_client is None:
                self._http_client = httpx.AsyncClient()
            adapter_client = self._http_client
        if (
            prompt_cache_policy is not None
            and prompt_cache_policy.protocol
            and prompt_cache_policy.protocol != self._wire_api
        ):
            raise ValueError("Provider Cache Policy 与 Wire API 不匹配")
        return await adapter.send(
            client=adapter_client,
            strategy=strategy,
            request=WireAPIRequest(
                messages=list(messages),
                tools=tools,
                model=selected_model,
                max_tokens=(
                    max_tokens if max_tokens is not None else self._max_tokens
                ),
                tool_choice=tool_choice,
                extra_body=merged_extra_body,
                disable_thinking=(
                    self._force_disable_thinking or disable_thinking
                ),
                system_prompt=self._system_prompt,
                prompt_cache_policy=prompt_cache_policy,
                tool_schema_plan=tool_schema_plan,
                api_key=self._api_key,
            ),
            runtime=WireRuntimeOptions(
                base_url=self._base_url,
                request_timeout_s=self._request_timeout_s,
                stream_idle_timeout_s=self._stream_idle_timeout_s,
                max_retries=self._max_retries,
                payload_snapshot_enabled=self._payload_snapshot_enabled,
            ),
            on_content_delta=on_content_delta,
            on_usage=on_usage,
            on_request=on_request,
        )

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        tool_choice: str | dict[str, Any] = "auto",
        extra_body: dict[str, Any] | None = None,
        disable_thinking: bool = False,
        prompt_cache_policy: ProviderCachePolicy | None = None,
        tool_schema_plan: ToolSchemaPlan | None = None,
    ) -> LLMResponse:
        """执行一次明确的非流式调用。

        这是 QueryRewriter、记忆提取等后台任务的便捷入口，内部仍复用
        ``chat()`` 的请求组装逻辑，避免两条路径产生不同的默认参数。
        """

        return await self.chat(
            messages,
            tools,
            model=model,
            max_tokens=max_tokens,
            tool_choice=tool_choice,
            extra_body=extra_body,
            disable_thinking=disable_thinking,
            prompt_cache_policy=prompt_cache_policy,
            tool_schema_plan=tool_schema_plan,
        )

    async def close(self) -> None:
        """幂等关闭底层 HTTP 客户端。

        只有关闭成功后才记录 ``_closed``；如果底层关闭失败，调用方仍可在
        shutdown 清理流程中再次尝试，而不是误以为资源已经释放。
        """

        if self._closed:
            return
        errors: list[Exception] = []
        if self._client is not None:
            try:
                await self._client.close()
            except Exception as error:
                errors.append(error)
        if self._http_client is not None:
            try:
                await self._http_client.aclose()
            except Exception as error:
                errors.append(error)
        if errors:
            raise errors[0]
        self._closed = True

def _merge_leading_system_messages(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """合并开头连续的 system 消息，其他消息及顺序保持不变。"""

    system_contents: list[str] = []
    index = 0
    while index < len(messages) and messages[index].get("role") == "system":
        content = messages[index].get("content")
        if isinstance(content, str) and content:
            system_contents.append(content)
        index += 1

    merged: list[dict[str, Any]] = []
    if system_contents:
        merged.append({"role": "system", "content": "\n\n".join(system_contents)})
    merged.extend(messages[index:])
    return merged if merged else list(messages)


def _normalize_openai_base_url(base_url: str | None) -> str | None:
    """把误填的具体 completion 端点裁剪为 SDK 所需的 API 根地址。"""

    text = (base_url or "").strip()
    if not text:
        return None
    parsed = urlsplit(text)
    path = parsed.path.rstrip("/")
    for suffix in ("/chat/completions", "/completions", "/responses", "/messages"):
        if path.endswith(suffix):
            path = path[: -len(suffix)].rstrip("/")
            break
    return urlunsplit(
        (parsed.scheme, parsed.netloc, path, parsed.query, parsed.fragment)
    )


def _select_provider_strategy(
    *,
    provider_name: str,
    base_url: str,
    model: str,
) -> ProviderStrategy:
    """根据配置特征选择策略，兼容 provider 名称缺失的旧配置。"""

    provider_text = f"{provider_name} {base_url} {model}".lower()
    if "deepseek" in provider_text:
        return DeepSeekStrategy()
    if (
        "dashscope.aliyuncs.com" in provider_text
        or "dashscope" in provider_text
        or "xiaomimimo.com" in provider_text
    ):
        return DashScopeStrategy()
    return ProviderStrategy()


def _drop_thinking_keys(extra_body: dict[str, Any]) -> None:
    """删除通用接口不应收到的 thinking 扩展参数。"""

    for key in ("enable_thinking", "thinking", "reasoning_effort"):
        extra_body.pop(key, None)


def _strip_chat_provider_fields(
    messages: list[dict[str, Any]],
    *,
    keep_reasoning_content: bool = False,
) -> list[dict[str, Any]]:
    """移除仅属于其他 Wire API 的消息字段。

    Anthropic 的 ``anthropic_content`` 是原生 block 的完整事实源，但
    Chat Completions 供应商会把它当未知字段并拒绝请求。DeepSeek 仍需
    ``reasoning_content`` 续接工具轮次，因此只在非 DeepSeek 链删除该字段。
    """

    private_fields = {"anthropic_content"}
    if not keep_reasoning_content:
        private_fields.add("reasoning_content")
    return [
        {key: value for key, value in message.items() if key not in private_fields}
        for message in messages
    ]


def _deepseek_thinking_disabled(extra_body: dict[str, Any]) -> bool:
    """判断 DeepSeek 原生 thinking 配置是否明确关闭。"""

    thinking = extra_body.get("thinking")
    if not isinstance(thinking, dict):
        return False
    return str(thinking.get("type", "") or "").lower() == "disabled"


def _deepseek_thinking_enabled(extra_body: dict[str, Any]) -> bool:
    """判断 DeepSeek 原生 thinking 配置是否明确开启。"""

    thinking = extra_body.get("thinking")
    if not isinstance(thinking, dict):
        return False
    return str(thinking.get("type", "") or "").lower() == "enabled"


def _normalize_deepseek_effort(value: str) -> str:
    """把通用推理强度名称转换为 DeepSeek 接受的名称。"""

    effort = value.strip().lower()
    return "max" if effort == "xhigh" else effort


def _ensure_deepseek_reasoning_content(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """为 thinking 历史中的 assistant 消息补齐 reasoning_content。

    Session 中可能存在启用 thinking 之前保存的旧消息。DeepSeek 要求推理
    多轮中的 assistant 消息具有该字段，因此缺失时补空字符串；已有内容
    原样保留。函数总是复制消息，调用方持有的历史不会被修改。
    """

    normalized: list[dict[str, Any]] = []
    for message in messages:
        item = dict(message)
        if item.get("role") == "assistant" and "reasoning_content" not in item:
            item["reasoning_content"] = ""
        normalized.append(item)
    return normalized


def _normalize_chat_messages(
    messages: list[dict[str, Any]],
    *,
    fill_tool_call_content: bool = True,
) -> list[dict[str, Any]]:
    """复制消息并把用户、助手、工具角色的 None content 规范为字符串。

    参数保留通用策略行为。DeepSeekStrategy 传 False，不为工具
    调用伪造说明文本；未来如果加入其他 Provider，可复用默认 True 行为。
    """

    normalized: list[dict[str, Any]] = []
    for message in messages:
        item = dict(message)
        role = str(item.get("role", "") or "")
        content = item.get("content")

        if fill_tool_call_content and role == "assistant" and item.get("tool_calls"):
            if content is None or (isinstance(content, str) and not content.strip()):
                tool_calls = item.get("tool_calls") or []
                first = tool_calls[0] if isinstance(tool_calls, list) and tool_calls else {}
                function = first.get("function") if isinstance(first, dict) else {}
                tool_name = ""
                if isinstance(function, dict):
                    tool_name = str(function.get("name", "") or "")
                item["content"] = f"调用工具 {tool_name}" if tool_name else "调用工具"
        elif role in {"user", "assistant", "tool"} and content is None:
            item["content"] = ""

        normalized.append(item)
    return normalized


def _strip_image_url_blocks(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """移除 DeepSeek 文本接口不支持的 image_url，同时保留文本块。

    不静默丢弃图片：追加中文占位说明，让模型知道用户原消息包含图片，
    也方便日志和历史回放定位能力边界。
    """

    normalized: list[dict[str, Any]] = []
    for message in messages:
        item = dict(message)
        content = item.get("content")
        if isinstance(content, list):
            text_parts: list[str] = []
            image_count = 0
            for block in content:
                if not isinstance(block, dict):
                    continue
                block_type = block.get("type")
                if block_type == "text":
                    text = block.get("text")
                    if isinstance(text, str) and text:
                        text_parts.append(text)
                elif block_type == "image_url":
                    image_count += 1
            if image_count:
                text_parts.append(
                    f"[已移除 {image_count} 个 image_url 图片块："
                    "DeepSeek 当前接口只接受文本消息。]"
                )
            item["content"] = "\n".join(text_parts)
        normalized.append(item)
    return normalized


def _apply_protocol_reasoning(
    response: LLMResponse,
    strategy: ProviderStrategy,
    protocol: str,
    payload: Any,
) -> LLMResponse:
    if response.thinking:
        return response
    thinking = strategy.extract_protocol_reasoning(protocol, payload)
    if thinking:
        response.thinking = thinking
        response.provider_fields = {
            **response.provider_fields,
            "reasoning_content": thinking,
        }
    return response


def _get_field(value: Any, name: str) -> Any:
    """同时读取 SDK 对象属性和兼容服务返回的字典字段。

    正式 OpenAI SDK 通常返回 Pydantic 对象，而单元测试和部分兼容网关可能
    返回普通字典。集中兼容可避免解析流程到处出现 isinstance 分支。
    """

    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)


def _set_path(value: dict[str, Any], path: str, assigned: Any) -> None:
    """按点号路径写入请求字段，先覆盖旧协议字段再建立新字段。"""

    if assigned is None or not path:
        return
    current = value
    parts = path.split(".")
    for part in parts[:-1]:
        child = current.get(part)
        if not isinstance(child, dict):
            child = {}
            current[part] = child
        current = child
    current[parts[-1]] = assigned


def _get_path(value: Any, path: str) -> Any:
    """按点号路径读取普通对象或列表，缺失时返回 None。"""

    current = value
    for part in path.split("."):
        if isinstance(current, dict):
            current = current.get(part)
        elif isinstance(current, (list, tuple)) and part.isdigit():
            index = int(part)
            current = current[index] if index < len(current) else None
        else:
            current = getattr(current, part, None)
        if current is None:
            return None
    return current

def _reasoning_details_text(value: Any) -> str | None:
    """提取 reasoning_details 中可展示的摘要，忽略加密 reasoning。"""

    if not isinstance(value, list):
        return None
    parts: list[str] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        item_type = str(item.get("type") or "").casefold()
        if item_type != "reasoning.summary":
            continue
        text = str(item.get("summary") or item.get("text") or "").strip()
        if text:
            parts.append(text)
    return "\n".join(parts) or None


def _optional_text(value: Any) -> str | None:
    """只接受非空字符串，过滤 SDK 可能返回的空值或其他类型。"""

    return value if isinstance(value, str) and value else None


def _parse_arguments(raw_arguments: Any) -> dict[str, Any]:
    """把工具参数 JSON 转为字典，并拒绝不符合工具协议的顶层类型。"""

    # 空参数按空对象处理；非法 JSON 不静默吞掉，否则工具可能在错误参数下
    # 执行。解析异常会终止当前模型响应并由上层记录。
    parsed = json.loads(str(raw_arguments or "{}"))
    if not isinstance(parsed, dict):
        raise ValueError("工具调用 arguments 必须是 JSON 对象")
    return parsed


def _parse_tool_calls(raw_tool_calls: list[Any]) -> list[ToolCall]:
    """解析非流式响应中的完整工具调用列表。"""

    # 保留 API 返回顺序，Pipeline 将按该顺序发布 ToolCallStarted 并执行工具。
    result: list[ToolCall] = []
    for item in raw_tool_calls:
        function = _get_field(item, "function")
        result.append(
            ToolCall(
                id=str(_get_field(item, "id") or ""),
                name=str(_get_field(function, "name") or ""),
                arguments=_parse_arguments(_get_field(function, "arguments")),
            )
        )
    return result


def _iter_tool_call_deltas(delta: Any) -> list[dict[str, str | int]]:
    """把对象或字典形式的流式工具片段规范成统一结构。"""

    result: list[dict[str, str | int]] = []
    for fallback_index, item in enumerate(_get_field(delta, "tool_calls") or []):
        function = _get_field(item, "function")
        # 不能写成 ``raw_index or fallback_index``：合法 index=0 是假值，
        # 在同一 chunk 的非首项中会被错误替换，导致两个工具片段串到一起。
        raw_index = _get_field(item, "index")
        result.append(
            {
                "index": int(fallback_index if raw_index is None else raw_index),
                "id": str(_get_field(item, "id") or ""),
                "name": str(_get_field(function, "name") or ""),
                "arguments": str(_get_field(function, "arguments") or ""),
            }
        )
    return result


def _coerce_int(value: Any) -> int | None:
    """把 usage 中可能为字符串的 token 数安全转换为整数。"""

    # bool 是 int 的子类，但 True/False 不是合法 token 数，需要显式排除。
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _save_llm_payload_snapshot(
    request: dict[str, Any],
    *,
    enabled: bool | None = None,
) -> Path | None:
    """按显式开关把请求写入临时目录，供本地协议调试。

    快照包含完整 messages、tools 和扩展参数，可能涉及隐私。默认关闭，
    启用方负责临时目录权限、使用范围和清理策略。
    """

    snapshot_enabled = (
        _LLM_PAYLOAD_SNAPSHOT_ENABLED if enabled is None else bool(enabled)
    )
    if not snapshot_enabled:
        return None

    try:
        payload = json.dumps(request, ensure_ascii=False, indent=2, default=str)
        _PAYLOAD_SNAPSHOT_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
        sequence = next(_PAYLOAD_SNAPSHOT_SEQ)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        path = _PAYLOAD_SNAPSHOT_DIR / (
            f"{timestamp}-{os.getpid()}-{sequence:06d}.json"
        )
        path.write_text(payload, encoding="utf-8")
        _LAST_PAYLOAD_PATH.write_text(payload, encoding="utf-8")
        logger.info("LLM 请求快照已保存 path=%s", path)
        return path
    except Exception as error:
        # 调试能力不能影响主请求；失败时仅留日志供开发者定位。
        logger.warning("LLM 请求快照保存失败 error=%s", error)
        return None


def _extract_provider_usage(usage: Any) -> ProviderUsage | None:
    """把不同兼容接口的 usage 归一化为四个非重叠桶。"""

    if usage is None:
        return None

    # 部分 OpenAI 兼容层直接使用 DSH 风格的 input/cache 字段；这些字段
    # 已经按不重叠桶表达，合计后即可作为 prompt-side pressure。
    input_tokens = _coerce_int(_get_field(usage, "input_tokens"))
    cache_read_tokens = _coerce_int(
        _get_field(usage, "cache_read_input_tokens")
        if _get_field(usage, "cache_read_input_tokens") is not None
        else _get_field(usage, "cache_read_tokens")
    )
    # Anthropic 使用 cache_creation_input_tokens 表示写入缓存的输入 token。
    cache_write_tokens = _coerce_int(
        _get_field(usage, "cache_write_input_tokens")
        if _get_field(usage, "cache_write_input_tokens") is not None
        else _get_field(usage, "cache_creation_input_tokens")
        if _get_field(usage, "cache_creation_input_tokens") is not None
        else _get_field(usage, "cache_write_tokens")
    )
    output_tokens = _coerce_int(
        _get_field(usage, "output_tokens")
        if _get_field(usage, "output_tokens") is not None
        else _get_field(usage, "completion_tokens")
    )
    if input_tokens is not None or cache_read_tokens is not None or cache_write_tokens is not None:
        uncached = max(0, input_tokens or 0)
        read = max(0, cache_read_tokens or 0)
        write = max(0, cache_write_tokens or 0)
        return ProviderUsage(uncached, read, write, max(0, output_tokens or 0), uncached + read + write)

    # 第一种格式直接提供缓存命中与未命中量，总 Prompt token 由两者相加。
    hit_tokens = _coerce_int(_get_field(usage, "prompt_cache_hit_tokens"))
    miss_tokens = _coerce_int(_get_field(usage, "prompt_cache_miss_tokens"))
    if hit_tokens is not None or miss_tokens is not None:
        hit = hit_tokens or 0
        miss = miss_tokens or 0
        output = max(0, output_tokens or 0)
        return ProviderUsage(max(0, miss), max(0, hit), 0, output, max(0, hit + miss))

    # 第二种是 OpenAI 格式：总量在 prompt_tokens，命中量位于 details。
    # details 缺失不代表没有 prompt usage；命中量按 0 处理，pressure 仍可
    # 使用供应商给出的总输入量。
    prompt_tokens = _coerce_int(_get_field(usage, "prompt_tokens"))
    details = _get_field(usage, "prompt_tokens_details")
    cached_tokens = _coerce_int(_get_field(details, "cached_tokens"))
    if prompt_tokens is None:
        return None
    cached = max(0, cached_tokens or 0)
    total = max(0, prompt_tokens)
    output = max(0, output_tokens or 0)
    return ProviderUsage(max(0, total - cached), cached, 0, output, total)


def _extract_cache_usage(usage: Any) -> tuple[int | None, int | None]:
    """兼容旧诊断日志的总 Prompt 与缓存读取量返回值。"""

    normalized = _extract_provider_usage(usage)
    if normalized is None:
        return None, None
    return normalized.prompt_tokens_total, normalized.cache_read_tokens


def create_vision_provider(config: VisionConfig | None) -> LLMProvider | None:
    """为独立 VL 配置创建专用 Provider；未配置模型时不启用视觉工具。"""

    if config is None or not config.model.strip():
        return None
    # VL 使用独立客户端，避免视觉模型的地址、密钥和超时污染主对话模型。
    # system_prompt 留空且 extra_body 独立，视觉工具每次通过 prompt 明确任务。
    return LLMProvider(
        LLMConfig(
            provider=config.provider,
            model=config.model,
            api_key=config.api_key,
            base_url=config.base_url,
            max_tokens=config.max_tokens,
            request_timeout_s=config.request_timeout_s,
        )
    )


__all__ = [
    "ConfiguredRequestProfileStrategy",
    "ContentSafetyError",
    "ContextLengthError",
    "DashScopeStrategy",
    "DeepSeekStrategy",
    "LLMProvider",
    "OpenAIReasoningStrategy",
    "LLMResponse",
    "ProviderRequestSnapshot",
    "RequestPrefixGuardRejected",
    "ProviderStrategy",
    "ToolCall",
    "WireProtocolError",
    "WireTransportError",
    "create_vision_provider",
    "supported_wire_apis",
]
