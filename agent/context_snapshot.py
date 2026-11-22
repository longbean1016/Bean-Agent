"""动态上下文快照、差分与固定 section 顺序。"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from agent.prompt_block import (
    PromptChangeScope,
    PromptPlacement,
    PromptSectionRender,
)

_CORE_SECTION_ORDER = {
    "deferred_tools_hint": 10,
    "active_tools": 20,
    "active_skills": 30,
    "retrieved_memory": 40,
    "environment_state": 50,
}


@dataclass(frozen=True, slots=True)
class ContextSectionState:
    name: str
    content: str
    fingerprint: str


@dataclass(frozen=True, slots=True)
class ContextSnapshot:
    session_key: str
    generation: int
    sections: tuple[ContextSectionState, ...]


@dataclass(frozen=True, slots=True)
class ContextSectionDelta:
    name: str
    content: str
    operation: str
    fingerprint: str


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
                if section.operation == "remove"
                else section.content
            )
            rendered.append(PromptSectionRender(
                section.name,
                content,
                PromptPlacement.TURN_DYNAMIC,
                PromptChangeScope.TURN,
                False,
                False,
            ))
        return rendered


class ContextSnapshotTracker:
    """按会话维护动态状态基线；持久化由上层引用同一快照契约实现。"""

    def __init__(self) -> None:
        self._snapshots: dict[str, ContextSnapshot] = {}

    def snapshot(self, session_key: str) -> ContextSnapshot | None:
        return self._snapshots.get(session_key)

    def resolve(
        self,
        *,
        session_key: str,
        generation: int,
        sections: list[PromptSectionRender],
    ) -> ContextDelta:
        current = _section_states(sections)
        previous = self._snapshots.get(session_key)
        full_snapshot = (
            previous is None
            or previous.generation != generation
        )
        if full_snapshot:
            changes = tuple(
                ContextSectionDelta(
                    section.name,
                    section.content,
                    "snapshot",
                    section.fingerprint,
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
        self._snapshots[session_key] = ContextSnapshot(
            session_key=session_key,
            generation=generation,
            sections=current,
        )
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


def _section_states(
    sections: list[PromptSectionRender],
) -> tuple[ContextSectionState, ...]:
    states = [
        ContextSectionState(
            section.name,
            section.content,
            _fingerprint(section.name, section.content),
        )
        for section in sections
        if section.content.strip()
    ]
    return tuple(sorted(
        states,
        key=lambda state: (
            _CORE_SECTION_ORDER.get(state.name, len(_CORE_SECTION_ORDER)),
            state.name,
        ),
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
            _CORE_SECTION_ORDER.get(name, len(_CORE_SECTION_ORDER)),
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
                "remove",
                "",
            ))
        else:
            changes.append(ContextSectionDelta(
                name,
                new.content,
                "add" if old is None else "replace",
                new.fingerprint,
            ))
    return tuple(changes)


def _fingerprint(name: str, content: str) -> str:
    return hashlib.sha256(
        f"{name}\0{content}".encode("utf-8")
    ).hexdigest()


__all__ = [
    "ContextDelta",
    "ContextSectionDelta",
    "ContextSectionState",
    "ContextSnapshot",
    "ContextSnapshotTracker",
]
