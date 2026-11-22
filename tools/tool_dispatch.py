"""通过稳定入口调度当前 Turn 已加载的工具。"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from tools.base import Tool, ToolResult
from tools.registry import ToolRegistry

TOOL_DISPATCH_NAME = "tool_dispatch"


def _parse_dispatch_command(
    name: object,
    arguments: object,
) -> tuple[str, dict[str, Any], str]:
    target_name = str(name or "").strip()
    if not target_name:
        return "", {}, "缺少目标工具名称"
    if arguments is None:
        target_arguments: dict[str, Any] = {}
    elif isinstance(arguments, dict):
        target_arguments = arguments
    else:
        return "", {}, "目标工具参数必须是 JSON 对象"
    return target_name, target_arguments, ""


def resolve_dispatch_arguments(
    arguments: dict[str, Any],
) -> tuple[str, dict[str, Any]] | None:
    """解析调度包装参数；非法形状留给调度工具返回稳定错误。"""

    target_name, target_arguments, error = _parse_dispatch_command(
        arguments.get("name"),
        arguments.get("arguments"),
    )
    if error:
        return None
    return target_name, target_arguments


class ToolDispatchTool(Tool):
    """把动态目标工具折叠到单个稳定工具定义之后。"""

    name = TOOL_DISPATCH_NAME
    description = (
        "调用当前 Turn 已加载的工具。先用 tool_search 加载目标工具，"
        "再通过 name 指定工具名、arguments 传入目标工具参数。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "已加载的目标工具名称",
            },
            "arguments": {
                "type": "object",
                "description": "目标工具的完整参数对象",
            },
        },
        "required": ["name"],
    }

    def __init__(self, registry: ToolRegistry) -> None:
        self._registry = registry

    async def execute(
        self,
        name: str = "",
        arguments: dict[str, Any] | None = None,
        *,
        _tool_dispatch_context: dict[str, Any] | None = None,
        **context: Any,
    ) -> str | ToolResult:
        target_name, target_arguments, argument_error = (
            _parse_dispatch_command(name, arguments)
        )
        if argument_error:
            return self._error(argument_error)
        if target_name == self.name:
            return self._error("通用调度工具不能递归调用自身")

        dispatch_context = (
            _tool_dispatch_context
            if isinstance(_tool_dispatch_context, dict)
            else {}
        )
        allowed_names = self._name_set(
            dispatch_context.get("allowed_tool_names")
        )
        visible_names = self._name_set(
            dispatch_context.get("visible_tool_names")
        )
        if allowed_names is not None and target_name not in allowed_names:
            return self._error(f"工具 '{target_name}' 不在当前项目允许范围内")

        target = self._registry.get_tool(target_name)
        metadata = self._registry.get_metadata(target_name)
        if target is None or metadata is None:
            return self._error(f"工具 '{target_name}' 不存在")
        if visible_names is not None and target_name not in visible_names:
            return self._error(f"工具 '{target_name}' 尚未在当前 Turn 加载")

        sandbox_mode = str(dispatch_context.get("sandbox_mode") or "").strip()
        if (
            sandbox_mode
            and sandbox_mode != "danger-full-access"
            and (
                metadata.source_type == "mcp"
                or metadata.risk == "external-side-effect"
            )
        ):
            return self._error(
                f"工具 '{target_name}' 的风险级别 "
                f"'{metadata.risk}' 需要完全访问会话"
            )

        errors = target.validate_params(target_arguments)
        if errors:
            return self._error(
                f"工具 '{target_name}' 参数无效：{'；'.join(errors)}"
            )

        target_context = {
            key: value
            for key, value in context.items()
            if key != "_tool_dispatch_context"
        }
        return await self._registry.execute(
            target_name,
            target_arguments,
            context=target_context,
        )

    @staticmethod
    def _name_set(value: object) -> set[str] | None:
        if not isinstance(value, Iterable) or isinstance(value, (str, bytes)):
            return None
        return {str(item) for item in value}

    @staticmethod
    def _error(message: str) -> str:
        return f"错误：{message}"


__all__ = [
    "TOOL_DISPATCH_NAME",
    "ToolDispatchTool",
    "resolve_dispatch_arguments",
]
