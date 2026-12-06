"""根据连接元数据解析内部模型适配器。"""

from __future__ import annotations


def resolve_default_adapter(provider: str, base_url: str, wire_api: str) -> str:
    """根据供应商、端点和协议选择内部适配器，不把实现细节交给用户。"""

    text = f"{provider} {base_url}".lower()
    if wire_api == "chat_completions" and "deepseek" in text:
        return "deepseek"
    if wire_api == "chat_completions" and any(
        token in text for token in ("qwen", "dashscope", "alibaba")
    ):
        return "qwen_dashscope"
    if "openai" in text and wire_api == "responses":
        return "openai_reasoning"
    return "generic_openai"


__all__ = ["resolve_default_adapter"]
