"""动态上下文快照、差分与固定 section 顺序。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any

from agent.prompt_block import (
    PromptChangeScope,
    PromptPlacement,
    PromptSectionRender,
)

@dataclass(frozen=True, slots=True)
class ContextSectionState:
    name: str
    content: str
    fingerprint: str
    order: int


@dataclass(frozen=True, slots=True)
class ContextSnapshot:
    session_key: str
    generation: int
    sections: tuple[ContextSectionState, ...]


@dataclass(frozen=True, slots=True)
class ContextSectionDelta:
    name: str
    content: str
    operation: "ContextDeltaOperation"
    fingerprint: str
    order: int


class ContextDeltaOperation(str, Enum):
    SNAPSHOT = "snapshot"
    ADD = "add"
    REPLACE = "replace"
    REMOVE = "remove"


@dataclass(frozen=True, slots=True)
class ContextDelta:
    session_key: str
    from_generation: int | None
    to_generation: int
    sections: tuple[ContextSectionDelta, ...]
    is_full_snapshot: bool
    reason: str

    @property
    def has_changes(self) -> bool:
        return bool(self.sections)

    def prompt_sections(self) -> list[PromptSectionRender]:
        """把状态差分转换成最终动态 frame 使用的外部 render 形状。"""

        rendered: list[PromptSectionRender] = []
        for section in self.sections:
            content = (
                "[本节已移除]"
                if section.operation is ContextDeltaOperation.REMOVE
                else section.content
            )
            rendered.append(PromptSectionRender(
                section.name,
                content,
                PromptPlacement.TURN_DYNAMIC,
                PromptChangeScope.TURN,
                False,
                False,
                section.order,
            ))
        return rendered


class ContextSnapshotTracker:
    """按会话维护动态状态基线；持久化由上层引用同一快照契约实现。"""

    def __init__(self) -> None:
        self._snapshots: dict[str, ContextSnapshot] = {}

    def snapshot(self, session_key: str) -> ContextSnapshot | None:
        return self._snapshots.get(session_key)

    def restore(self, snapshot: ContextSnapshot) -> None:
        self._snapshots[snapshot.session_key] = snapshot

    def clear(self, session_key: str) -> None:
        self._snapshots.pop(session_key, None)

    def resolve(
        self,
        *,
        session_key: str,
        generation: int,
        sections: list[PromptSectionRender],
    ) -> ContextDelta:
        current = _section_states(sections)
        previous = self._snapshots.get(session_key)
        # generation 切换意味着旧动态状态不再属于当前上下文边界，
        # 必须用完整快照重建，不能把新代内容当作旧代 delta 追加。
        full_snapshot = (
            previous is None
            or previous.generation != generation
        )
        if full_snapshot:
            changes = tuple(
                ContextSectionDelta(
                    section.name,
                    section.content,
                    ContextDeltaOperation.SNAPSHOT,
                    section.fingerprint,
                    section.order,
                )
                for section in current
            )
            reason = (
                "initial"
                if previous is None
                else "generation_changed"
            )
        else:
            changes = _diff_sections(previous.sections, current)
            reason = "delta" if changes else "unchanged"
        return ContextDelta(
            session_key=session_key,
            from_generation=(
                previous.generation if previous is not None else None
            ),
            to_generation=generation,
            sections=changes,
            is_full_snapshot=full_snapshot,
            reason=reason,
        )

    def commit(
        self,
        *,
        session_key: str,
        generation: int,
        sections: list[PromptSectionRender],
    ) -> ContextSnapshot:
        """只在请求或对应 context frame 已安全建立后推进基线。"""

        snapshot = ContextSnapshot(
            session_key=session_key,
            generation=generation,
            sections=_section_states(sections),
        )
        self._snapshots[session_key] = snapshot
        return snapshot


def _section_states(
    sections: list[PromptSectionRender],
) -> tuple[ContextSectionState, ...]:
    states = [
        ContextSectionState(
            section.name,
            section.content,
            _fingerprint(section.name, section.content),
            section.order,
        )
        for section in sections
        if section.content.strip()
    ]
    return tuple(sorted(
        states,
        key=lambda state: (state.order, state.name),
    ))


def _diff_sections(
    previous: tuple[ContextSectionState, ...],
    current: tuple[ContextSectionState, ...],
) -> tuple[ContextSectionDelta, ...]:
    previous_by_name = {section.name: section for section in previous}
    current_by_name = {section.name: section for section in current}
    names = sorted(
        set(previous_by_name) | set(current_by_name),
        key=lambda name: (
            (
                current_by_name[name].order
                if name in current_by_name
                else previous_by_name[name].order
            ),
            name,
        ),
    )
    changes: list[ContextSectionDelta] = []
    for name in names:
        old = previous_by_name.get(name)
        new = current_by_name.get(name)
        old_fingerprint = old.fingerprint if old is not None else ""
        new_fingerprint = new.fingerprint if new is not None else ""
        if old_fingerprint == new_fingerprint:
            continue
        if new is None:
            changes.append(ContextSectionDelta(
                name,
                "",
                ContextDeltaOperation.REMOVE,
                "",
                old.order if old is not None else 0,
            ))
        else:
            changes.append(ContextSectionDelta(
                name,
                new.content,
                (
                    ContextDeltaOperation.ADD
                    if old is None
                    else ContextDeltaOperation.REPLACE
                ),
                new.fingerprint,
                new.order,
            ))
    return tuple(changes)


def _fingerprint(name: str, content: str) -> str:
    return hashlib.sha256(
        f"{name}\0{content}".encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class ReferenceContext:
    session_key: str
    generation: int
    snapshot: ContextSnapshot
    history_prefix_count: int
    history_prefix_hash: str
    shell_environment_baseline: str
    tool_schema: dict[str, Any]
    cache_domain: dict[str, Any]
    request_guard: dict[str, Any]


def encode_reference_context(
    *,
    snapshot: ContextSnapshot,
    history_messages: list[dict[str, Any]],
    shell_environment_baseline: str,
    tool_schema: dict[str, Any],
    cache_domain: dict[str, Any],
    request_guard: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """生成可持久化 Reference Context，包含恢复所需的动态 section 文本。"""

    return {
        "version": 1,
        "session_key": snapshot.session_key,
        "generation": snapshot.generation,
        "history_prefix_count": len(history_messages),
        "history_prefix_hash": history_prefix_hash(history_messages),
        "shell_environment_baseline": str(shell_environment_baseline or ""),
        "tool_schema": dict(tool_schema),
        "cache_domain": dict(cache_domain),
        "request_guard": dict(request_guard or {}),
        "sections": [
            {
                "name": section.name,
                "content": section.content,
                "fingerprint": section.fingerprint,
                "order": section.order,
            }
            for section in snapshot.sections
        ],
    }


def decode_reference_context(
    payload: object,
    *,
    session_key: str,
) -> tuple[ReferenceContext | None, str]:
    """严格校验持久化基线；任何字段漂移都要求调用方回退完整快照。"""

    if not isinstance(payload, dict):
        return None, "reference_missing"
    try:
        version = int(payload.get("version") or 0)
    except (TypeError, ValueError):
        return None, "reference_corrupt"
    if version != 1:
        return None, "reference_version_mismatch"
    if str(payload.get("session_key") or "") != session_key:
        return None, "reference_session_mismatch"
    try:
        generation = int(payload.get("generation"))
        history_count = max(0, int(payload.get("history_prefix_count") or 0))
    except (TypeError, ValueError):
        return None, "reference_corrupt"
    raw_sections = payload.get("sections")
    if not isinstance(raw_sections, list):
        return None, "reference_corrupt"
    sections: list[ContextSectionState] = []
    for raw in raw_sections:
        if not isinstance(raw, dict):
            return None, "reference_corrupt"
        name = str(raw.get("name") or "")
        content = raw.get("content")
        fingerprint = str(raw.get("fingerprint") or "")
        try:
            order = max(0, int(raw.get("order") or 0))
        except (TypeError, ValueError):
            return None, "reference_corrupt"
        if (
            not name
            or not isinstance(content, str)
            or fingerprint != _fingerprint(name, content)
        ):
            return None, "reference_corrupt"
        sections.append(ContextSectionState(
            name,
            content,
            fingerprint,
            order,
        ))
    tool_schema = payload.get("tool_schema")
    cache_domain = payload.get("cache_domain")
    request_guard = payload.get("request_guard")
    snapshot = ContextSnapshot(
        session_key=session_key,
        generation=generation,
        sections=tuple(sorted(sections, key=lambda item: (item.order, item.name))),
    )
    return ReferenceContext(
        session_key=session_key,
        generation=generation,
        snapshot=snapshot,
        history_prefix_count=history_count,
        history_prefix_hash=str(payload.get("history_prefix_hash") or ""),
        shell_environment_baseline=str(
            payload.get("shell_environment_baseline") or ""
        ),
        tool_schema=dict(tool_schema) if isinstance(tool_schema, dict) else {},
        cache_domain=(
            dict(cache_domain)
            if isinstance(cache_domain, dict)
            else {}
        ),
        request_guard=(
            dict(request_guard)
            if isinstance(request_guard, dict)
            else {}
        ),
    ), "ok"


def history_prefix_hash(messages: list[dict[str, Any]]) -> str:
    payload = json.dumps(
        messages,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def reference_history_matches(
    reference: ReferenceContext,
    history_messages: list[dict[str, Any]],
) -> tuple[bool, str]:
    count = reference.history_prefix_count
    if len(history_messages) < count:
        return False, "history_shortened"
    if history_prefix_hash(history_messages[:count]) != reference.history_prefix_hash:
        return False, "history_mismatch"
    return True, "ok"


__all__ = [
    "ContextDelta",
    "ContextDeltaOperation",
    "ContextSectionDelta",
    "ContextSectionState",
    "ContextSnapshot",
    "ContextSnapshotTracker",
    "ReferenceContext",
    "decode_reference_context",
    "encode_reference_context",
    "history_prefix_hash",
    "reference_history_matches",
]
