"""Prompt 稳定前缀、动态 reminder 与消息封装测试。"""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from agent.prompt_assembler import MessageEnvelopeBuilder, PromptAssembler
from agent.prompt_block import (
    PromptChangeScope,
    PromptPlacement,
    SectionCache,
    SystemPromptBuilder,
    TurnContext,
    default_prompt_blocks,
)


class Memory:
    def read_bean(self) -> str: return "# Bean\n你是 BeanAgent。"
    def read_self(self) -> str: return "保持直接"
    def get_memory_context(self) -> str: return "用户是开发者"


class Skills:
    def build_skills_summary(self) -> str:
        return '<skills><skill name="review"><description>代码审查</description></skill></skills>'

    def get_always_skills(self) -> list[str]:
        return ["base"]

    def load_skills_for_context(self, names: list[str]) -> str:
        bodies = {"base": "始终遵循基础流程", "review": "检查行为回归"}
        return "\n".join(bodies[name] for name in names if name in bodies)


class PlacementBlock:
    def __init__(
        self,
        *,
        label: str,
        content: str,
        placement: PromptPlacement,
        change_scope: PromptChangeScope,
        priority: int,
    ) -> None:
        self.label = label
        self._content = content
        self.placement = placement
        self.change_scope = change_scope
        self.priority = priority
        self.is_static = False

    def render(
        self,
        ctx: TurnContext,
        cached_signature: str | None = None,
    ) -> str:
        return self._content

    def cache_signature(self, ctx: TurnContext) -> str | None:
        return None


def test_placement_controls_request_layers_without_a_name_whitelist() -> None:
    assembler = PromptAssembler(
        SystemPromptBuilder([
            PlacementBlock(
                label="new_dynamic",
                content="本轮动态内容",
                placement=PromptPlacement.TURN_DYNAMIC,
                change_scope=PromptChangeScope.TURN,
                priority=-100,
            ),
            PlacementBlock(
                label="release",
                content="全局稳定内容",
                placement=PromptPlacement.GLOBAL_STABLE,
                change_scope=PromptChangeScope.RELEASE,
                priority=100,
            ),
            PlacementBlock(
                label="generation",
                content="代际稳定内容",
                placement=PromptPlacement.GENERATION_STABLE,
                change_scope=PromptChangeScope.GENERATION,
                priority=10,
            ),
            PlacementBlock(
                label="session",
                content="会话稳定内容",
                placement=PromptPlacement.SESSION_STABLE,
                change_scope=PromptChangeScope.SESSION,
                priority=20,
            ),
            PlacementBlock(
                label="stable_tail",
                content="稳定层末尾",
                placement=PromptPlacement.STABLE_TAIL,
                change_scope=PromptChangeScope.SESSION,
                priority=5,
            ),
        ]),
        MessageEnvelopeBuilder(),
    )

    result = assembler.assemble(
        turn_ctx=TurnContext(
            workspace="D:/workspace",
            channel="web",
            chat_id="c",
        ),
        history=[{"role": "assistant", "content": "保留历史"}],
        current_message="当前问题",
    )

    system = str(result.messages[0]["content"])
    assert system.index("全局稳定内容") < system.index("会话稳定内容")
    assert system.index("会话稳定内容") < system.index("代际稳定内容")
    assert system.index("代际稳定内容") < system.index("稳定层末尾")
    assert "本轮动态内容" not in system
    assert result.messages[1] == {"role": "assistant", "content": "保留历史"}
    assert "本轮动态内容" in str(result.messages[2]["content"])
    assert result.messages[-1]["role"] == "user"
    assert "当前问题" in str(result.messages[-1]["content"])
    assert [item.name for item in result.debug_breakdown[:5]] == [
        "release",
        "session",
        "generation",
        "stable_tail",
        "new_dynamic",
    ]


def test_invalid_placement_and_change_scope_fail_closed() -> None:
    block = PlacementBlock(
        label="invalid",
        content="不允许的层级组合",
        placement=PromptPlacement.GLOBAL_STABLE,
        change_scope=PromptChangeScope.TURN,
        priority=0,
    )

    with pytest.raises(ValueError, match="change_scope"):
        SystemPromptBuilder([block])


def test_checkpoint_is_generation_stable_before_stable_tail_and_history() -> None:
    assembler = PromptAssembler(
        SystemPromptBuilder(default_prompt_blocks(), cache=SectionCache()),
        MessageEnvelopeBuilder(),
    )
    result = assembler.assemble(
        turn_ctx=TurnContext(
            workspace="D:/workspace",
            channel="web",
            chat_id="c",
            checkpoint_summary="## Progress\n已完成第一步",
        ),
        history=[{"role": "assistant", "content": "保留历史"}],
        current_message="当前问题",
    )

    system = str(result.messages[0]["content"])
    assert "已完成第一步" in system
    assert system.index("已完成第一步") < system.index("## 会话环境")
    assert result.messages[1] == {"role": "assistant", "content": "保留历史"}
    assert result.messages[-1]["role"] == "user"


def test_static_prefix_cache_and_dynamic_context_frame_are_separated() -> None:
    builder = SystemPromptBuilder(default_prompt_blocks(), cache=SectionCache())
    assembler = PromptAssembler(builder, MessageEnvelopeBuilder())
    context = TurnContext(
        workspace="D:/workspace", channel="web", chat_id="c", memory=Memory(),
        retrieved_memory_block="用户偏好中文",
        active_tool_names=["read_file"],
    )

    first = assembler.assemble(turn_ctx=context, history=[], current_message="你好")
    second = assembler.assemble(turn_ctx=context, history=[], current_message="继续")

    assert first.messages[0]["role"] == "system"
    assert first.messages[0]["content"] == second.messages[0]["content"]
    system_prompt = str(first.messages[0]["content"])
    assert "你是 BeanAgent" in system_prompt
    assert "保持直接" in system_prompt
    assert "用户是开发者" in system_prompt
    assert "## 会话环境" in system_prompt
    assert "会话近期摘要" not in system_prompt
    assert {item.name for item in second.debug_breakdown if item.cache_hit} == {
        "behavior_rules", "process_communication"
    }
    reminder = first.messages[-2]["content"]
    assert reminder.startswith('<system-reminder data-system-context-frame="true">')
    assert "你是 BeanAgent" not in str(reminder)
    assert "保持直接" not in str(reminder)
    assert "用户是开发者" not in str(reminder)
    assert "## 会话环境" not in str(reminder)
    assert "用户偏好中文" in reminder
    assert "read_file" in reminder
    assert "项目开发" not in reminder
    assert "重复消息" not in reminder


def test_memory_prompt_snapshot_overrides_live_markdown_readers() -> None:
    assembler = PromptAssembler(
        SystemPromptBuilder(default_prompt_blocks(), cache=SectionCache()),
        MessageEnvelopeBuilder(),
    )
    snapshot = SimpleNamespace(
        generation=7,
        bean="# Bean\n快照人格",
        self_model="快照自我",
        long_term_memory="## Long-term Memory\n快照长期记忆",
    )
    result = assembler.assemble(
        turn_ctx=TurnContext(
            workspace="D:/workspace",
            channel="web",
            chat_id="c",
            memory=Memory(),
            memory_snapshot=snapshot,
        ),
        history=[],
        current_message="你好",
    )

    system_prompt = str(result.messages[0]["content"])
    assert "快照人格" in system_prompt
    assert "快照自我" in system_prompt
    assert "快照长期记忆" in system_prompt
    assert "你是 BeanAgent" not in system_prompt
    assert "保持直接" not in system_prompt
    assert "用户是开发者" not in system_prompt


def test_visible_tools_only_change_dynamic_frame_not_system_prompt() -> None:
    assembler = PromptAssembler(
        SystemPromptBuilder(default_prompt_blocks(), cache=SectionCache()),
        MessageEnvelopeBuilder(),
    )
    first = assembler.assemble(
        turn_ctx=TurnContext(
            workspace="D:/workspace",
            channel="web",
            chat_id="c",
            active_tool_names=["tool_search"],
        ),
        history=[],
        current_message="第一次",
    )
    second = assembler.assemble(
        turn_ctx=TurnContext(
            workspace="D:/workspace",
            channel="web",
            chat_id="c",
            active_tool_names=["tool_search", "mcp_demo__lookup"],
        ),
        history=[],
        current_message="第二次",
    )

    assert first.messages[0]["content"] == second.messages[0]["content"]
    assert "tool_search" in str(first.messages[-2]["content"])
    assert "mcp_demo__lookup" not in str(first.messages[-2]["content"])
    assert "mcp_demo__lookup" in str(second.messages[-2]["content"])
    assert "可用工具目录" not in str(second.messages[0]["content"])


def test_envelope_order_is_system_history_reminder_current_message() -> None:
    envelope = MessageEnvelopeBuilder().build(
        history=[{"role": "assistant", "content": "旧回答"}],
        current_message="当前问题",
        system_prompt="稳定系统提示",
        context_frame="<system-reminder>动态上下文</system-reminder>",
        message_timestamp=datetime(2026, 7, 16, 1, 2, 3, tzinfo=timezone.utc),
    )

    assert [item["role"] for item in envelope] == ["system", "assistant", "user", "user"]
    assert envelope[-1]["content"] == (
        "[当前消息时间: 2026-07-16T09:02:03+08:00]\n"
        "[当前时区: Asia/Shanghai]\n"
        "[语言要求: 默认用简体中文完成最终回复和可见思考过程；用户明确要求其他语言时遵循用户要求。]\n"
        "当前问题"
    )


def test_checkpoint_summary_is_the_only_compaction_context_before_history() -> None:
    assembler = PromptAssembler(
        SystemPromptBuilder(default_prompt_blocks(), cache=SectionCache()),
        MessageEnvelopeBuilder(),
    )
    result = assembler.assemble(
        turn_ctx=TurnContext(
            workspace="D:/workspace",
            channel="web",
            chat_id="c",
            memory=Memory(),
            checkpoint_summary="## Progress\n已完成第一步",
        ),
        history=[{"role": "assistant", "content": "旧回答"}],
        current_message="当前问题",
    )

    assert result.messages[0]["role"] == "system"
    assert "会话近期摘要" not in str(result.messages[0]["content"])
    assert "已完成第一步" in str(result.messages[0]["content"])
    assert result.messages[1] == {"role": "assistant", "content": "旧回答"}


def test_stable_behavior_rules_request_chinese_answer_and_reasoning() -> None:
    assembler = PromptAssembler(
        SystemPromptBuilder(default_prompt_blocks(), cache=SectionCache()),
        MessageEnvelopeBuilder(),
    )
    result = assembler.assemble(
        turn_ctx=TurnContext(workspace="D:/workspace", channel="web", chat_id="c"),
        history=[],
        current_message="请分析问题",
    )

    system_prompt = str(result.messages[0]["content"])
    assert "最终回复与思考过程使用简体中文" in system_prompt


def test_stable_process_communication_rules_request_real_tool_preambles() -> None:
    assembler = PromptAssembler(
        SystemPromptBuilder(default_prompt_blocks(), cache=SectionCache()),
        MessageEnvelopeBuilder(),
    )
    result = assembler.assemble(
        turn_ctx=TurnContext(workspace="D:/workspace", channel="web", chat_id="c"),
        history=[],
        current_message="请查询最新天气",
    )

    system_prompt = str(result.messages[0]["content"])
    assert "在首次工具调用前" in system_prompt
    assert "连续执行同一目的的工具时不要重复说明" in system_prompt
    assert "不展示内部推理" in system_prompt
    assert "必须提供独立、完整的最终回答" in system_prompt


def test_skill_catalog_is_stable_while_active_skill_body_stays_in_frame() -> None:
    assembler = PromptAssembler(
        SystemPromptBuilder(default_prompt_blocks(), cache=SectionCache()),
        MessageEnvelopeBuilder(),
    )
    base = TurnContext(
        workspace="D:/workspace",
        channel="web",
        chat_id="c",
        skills=Skills(),
        active_skill_names=[],
    )
    active = TurnContext(
        workspace="D:/workspace",
        channel="web",
        chat_id="c",
        skills=Skills(),
        active_skill_names=["review"],
    )

    first = assembler.assemble(
        turn_ctx=base,
        history=[],
        current_message="普通问题",
    )
    second = assembler.assemble(
        turn_ctx=active,
        history=[],
        current_message="$review 检查代码",
    )

    assert first.messages[0]["content"] == second.messages[0]["content"]
    assert "代码审查" in str(first.messages[0]["content"])
    assert "始终遵循基础流程" not in str(first.messages[0]["content"])
    assert "始终遵循基础流程" in str(first.messages[-2]["content"])
    assert "检查行为回归" not in str(first.messages[-2]["content"])
    assert "检查行为回归" in str(second.messages[-2]["content"])


def test_system_prefix_is_byte_identical_when_all_turn_dynamic_inputs_change() -> None:
    assembler = PromptAssembler(
        SystemPromptBuilder(default_prompt_blocks(), cache=SectionCache()),
        MessageEnvelopeBuilder(),
    )
    first = assembler.assemble(
        turn_ctx=TurnContext(
            workspace="D:/workspace",
            channel="web",
            chat_id="c",
            memory=Memory(),
            retrieved_memory_block="第一条语义记忆",
            skills=Skills(),
            active_skill_names=[],
        ),
        history=[{"role": "assistant", "content": "第一段历史"}],
        current_message="第一条问题",
        message_timestamp=datetime(2026, 7, 18, 1, 0, tzinfo=timezone.utc),
    )
    second = assembler.assemble(
        turn_ctx=TurnContext(
            workspace="D:/workspace",
            channel="web",
            chat_id="c",
            memory=Memory(),
            retrieved_memory_block="完全不同的语义记忆",
            skills=Skills(),
            active_skill_names=["review"],
        ),
        history=[{"role": "assistant", "content": "另一段历史"}],
        current_message="$review 第二条问题",
        message_timestamp=datetime(2026, 7, 18, 2, 0, tzinfo=timezone.utc),
    )

    first_prefix = str(first.messages[0]["content"]).encode("utf-8")
    second_prefix = str(second.messages[0]["content"]).encode("utf-8")
    assert first_prefix == second_prefix
    assert first.messages[1:] != second.messages[1:]
