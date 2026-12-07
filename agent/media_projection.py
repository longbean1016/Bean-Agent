"""按模型视觉能力投影 Provider 可见消息。"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

_IMAGE_BLOCK_TYPES = frozenset({"image_url", "input_image", "image"})
_IMAGE_OMITTED_TEXT = "[图片已省略：当前模型不支持视觉输入，图片未发送给模型]"


def is_image_content_block(block: Any) -> bool:
    """判断内容块是否是 Provider 可见图片，供能力投影和错误诊断共用。"""

    return isinstance(block, dict) and block.get("type") in _IMAGE_BLOCK_TYPES


def messages_contain_image(messages: list[dict[str, Any]]) -> bool:
    """检查请求副本是否仍包含图片，不改变任何消息内容。"""

    for message in messages:
        content = message.get("content")
        if isinstance(content, list) and any(is_image_content_block(block) for block in content):
            return True
    return False


def project_messages_for_vision(
    messages: list[dict[str, Any]],
    *,
    supports_vision: bool,
) -> list[dict[str, Any]]:
    """复制消息并按当前模型视觉能力替换图片内容。

    历史消息仍然保留原始图片事实；这里只构造发送给 Provider 的副本。
    当消息只剩文本块时恢复为字符串，避免兼容协议收到不必要的数组内容。
    """

    if supports_vision:
        return list(messages)

    projected: list[dict[str, Any]] = []
    for message in messages:
        item = dict(message)
        content = item.get("content")
        if isinstance(content, list):
            next_blocks: list[dict[str, Any]] = []
            changed = False
            for block in content:
                if is_image_content_block(block):
                    changed = True
                    next_blocks.append({"type": "text", "text": _IMAGE_OMITTED_TEXT})
                else:
                    next_blocks.append(deepcopy(block))
            if changed:
                if all(isinstance(block, dict) and block.get("type") == "text" for block in next_blocks):
                    item["content"] = "\n".join(
                        str(block.get("text") or "") for block in next_blocks
                    )
                else:
                    item["content"] = next_blocks
        projected.append(item)
    return projected


__all__ = ["is_image_content_block", "messages_contain_image", "project_messages_for_vision"]
