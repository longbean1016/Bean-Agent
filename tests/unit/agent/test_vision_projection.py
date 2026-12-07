from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from agent.config_models import LLMConfig
from agent.provider import LLMProvider, WireTransportError
from tools.base import ToolResult
from tools.runtime import serialize_tool_result_messages


def _response() -> object:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="完成", reasoning_content=None, tool_calls=[])
            )
        ],
        usage=None,
    )


class _Client:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> object:
        self.calls.append(kwargs)
        return _response()


async def _call_provider(*, multimodal: bool) -> dict[str, Any]:
    client = _Client()
    provider = LLMProvider(
        LLMConfig(api_key="test", model="test-model", multimodal=multimodal)
    )
    provider._client = client
    await provider.complete([
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AAAA"},
                },
                {"type": "text", "text": "看一下这张图片"},
            ],
        }
    ])
    return client.calls[-1]


@pytest.mark.asyncio
async def test_non_vision_model_receives_placeholder_instead_of_image() -> None:
    request = await _call_provider(multimodal=False)
    messages = request["messages"]

    assert "image_url" not in json.dumps(messages, ensure_ascii=False)
    assert "当前模型不支持视觉输入" in json.dumps(messages, ensure_ascii=False)


@pytest.mark.asyncio
async def test_vision_model_keeps_image_content_block() -> None:
    request = await _call_provider(multimodal=True)
    messages = request["messages"]

    assert messages[0]["content"][0]["type"] == "image_url"
    assert messages[0]["content"][0]["image_url"]["url"].startswith(
        "data:image/png;base64,"
    )


@pytest.mark.asyncio
async def test_non_vision_model_projects_tool_result_images() -> None:
    client = _Client()
    provider = LLMProvider(
        LLMConfig(api_key="test", model="test-model", multimodal=False)
    )
    provider._client = client
    messages = serialize_tool_result_messages(
        tool_call_id="call-1",
        content=ToolResult(
            text="图片已读取",
            content_blocks=[{
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64,AAAA"},
            }],
        ),
        tool_name="read_file",
    )

    await provider.complete(messages)

    sent = json.dumps(client.calls[-1]["messages"], ensure_ascii=False)
    assert "image_url" not in sent
    assert "当前模型不支持视觉输入" in sent


@pytest.mark.asyncio
async def test_image_capability_error_explains_settings_mismatch() -> None:
    class FailingClient:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        async def _create(self, **_kwargs: Any) -> object:
            raise RuntimeError("400 image_url is not supported by this model")

    provider = LLMProvider(
        LLMConfig(api_key="test", model="test-model", multimodal=True)
    )
    provider._client = FailingClient()

    with pytest.raises(WireTransportError, match="支持视觉"):
        await provider.complete([{
            "role": "user",
            "content": [{
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64,AAAA"},
            }],
        }])
