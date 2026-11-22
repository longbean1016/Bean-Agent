"""Tool Schema Plan 的稳定性与显式代际测试。"""

from __future__ import annotations

from model_settings.models import ModelProfile

from agent.prompt_cache_diagnostics import canonical_json
from agent.tool_schema_plan import (
    ToolSchemaMode,
    ToolSchemaPlanner,
    ToolSchemaPolicy,
    resolve_tool_schema_policy,
)


def _schemas(names: tuple[str, ...]) -> list[dict[str, object]]:
    return [
        {
            "type": "function",
            "function": {"name": name, "parameters": {"type": "object"}},
        }
        for name in names
    ]


def test_allowed_tools_keep_top_level_schema_and_epoch_stable() -> None:
    planner = ToolSchemaPlanner.create(
        policy=ToolSchemaPolicy(
            mode=ToolSchemaMode.ALLOWED_TOOLS,
            allowed_tools_field="allowed_tools",
        ),
        schema_order=("tool_search", "hidden"),
        visible_order=("tool_search",),
        schema_loader=lambda names: _schemas(tuple(names)),
    )
    initial = planner.current

    updated = planner.update_visible_names(
        ("tool_search", "hidden"),
        reason="tool_search_unlocked",
    )

    assert initial.schema_names == updated.schema_names == ("tool_search", "hidden")
    assert initial.schema_hash == updated.schema_hash
    assert initial.schema_epoch == updated.schema_epoch == 0
    assert updated.allowed_names == ("tool_search", "hidden")
    assert updated.change_reason == "tool_search_unlocked"


def test_explicit_epoch_changes_when_top_level_schema_changes() -> None:
    planner = ToolSchemaPlanner.create(
        policy=ToolSchemaPolicy(mode=ToolSchemaMode.EXPLICIT_EPOCH),
        schema_order=("tool_search",),
        visible_order=("tool_search",),
        schema_loader=lambda names: _schemas(tuple(names)),
    )
    initial = planner.current

    updated = planner.update_visible_names(
        ("tool_search", "hidden"),
        reason="tool_search_unlocked",
    )

    assert initial.schema_names == ("tool_search",)
    assert updated.schema_names == ("tool_search", "hidden")
    assert initial.schema_hash != updated.schema_hash
    assert updated.schema_epoch == 1
    assert updated.cache_epoch != initial.cache_epoch


def test_schema_fingerprint_includes_definition_not_only_names() -> None:
    first = ToolSchemaPlanner.create(
        policy=ToolSchemaPolicy(mode=ToolSchemaMode.EXPLICIT_EPOCH),
        schema_order=("lookup",),
        visible_order=("lookup",),
        schema_loader=lambda names: _schemas(tuple(names)),
    ).current
    second = ToolSchemaPlanner.create(
        policy=ToolSchemaPolicy(mode=ToolSchemaMode.EXPLICIT_EPOCH),
        schema_order=("lookup",),
        visible_order=("lookup",),
        schema_loader=lambda names: [{
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "changed",
                "parameters": {"type": "object"},
            },
        }],
    ).current

    assert canonical_json(first.schemas) != canonical_json(second.schemas)
    assert first.schema_hash != second.schema_hash


def test_policy_resolution_defaults_to_explicit_epoch_and_allowlist_capability() -> None:
    default = resolve_tool_schema_policy(ModelProfile(
        "connection",
        "model",
        "Model",
        protocol="chat_completions",
    ))
    allowlisted = resolve_tool_schema_policy(ModelProfile(
        "connection",
        "model",
        "Model",
        protocol="responses",
        capabilities_json={
            "tool_schema": {
                "protocols": {
                    "responses": {
                        "mode": "allowed_tools",
                        "allowed_tools_field": "allowed_tools",
                    },
                },
            },
        },
    ))

    assert default.mode is ToolSchemaMode.EXPLICIT_EPOCH
    assert allowlisted.mode is ToolSchemaMode.ALLOWED_TOOLS
    assert allowlisted.allowed_tools_field == "allowed_tools"
