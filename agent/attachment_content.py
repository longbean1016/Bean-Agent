"""把已通过 WebChannel 校验的附件转换为模型用户内容。"""

from __future__ import annotations

import asyncio
import base64
import mimetypes
from pathlib import Path
from typing import Any


async def build_current_user_content(
    text: str,
    media_paths: list[str],
) -> str | list[dict[str, Any]]:
    """按原始附件事实构造用户内容，视觉能力由 Provider 请求边界投影。"""

    if not media_paths:
        return text
    return await asyncio.to_thread(_build_current_user_content_sync, text, media_paths)


def _build_current_user_content_sync(
    text: str,
    media_paths: list[str],
) -> str | list[dict[str, Any]]:
    images: list[dict[str, Any]] = []
    file_refs: list[str] = []
    for raw_path in media_paths:
        path = Path(raw_path)
        mime, _ = mimetypes.guess_type(path.name)
        if mime and mime.startswith("image/") and path.is_file():
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            images.append({
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{encoded}"},
            })
            continue
        file_refs.append(f"- 文件路径: {raw_path}")

    combined = text.strip()
    if file_refs:
        combined = "\n".join([combined, "", "[附加媒体]", *file_refs]).strip()
    if not images:
        return combined
    return [*images, {"type": "text", "text": combined}]


__all__ = ["build_current_user_content"]
