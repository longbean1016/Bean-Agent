"""设置层与 Provider 运行时共享的 Wire API 协议标识。"""

from __future__ import annotations


WIRE_APIS = frozenset({"chat_completions", "responses", "anthropic_messages"})
