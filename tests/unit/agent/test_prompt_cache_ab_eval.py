"""真实 Prompt Cache A/B 评测器的离线逻辑测试。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.performance.prompt_cache_ab import (
    CacheCallRow,
    CodexRuntimeConfig,
    _append_history,
    _responses_usage,
    _validate_request_budget,
    _variant_definitions,
    load_codex_runtime_config,
    summarize_variant,
)
from tests.performance.prompt_cache_scenarios import (
    SCENARIOS,
    TOOLS,
    _frame,
    _tool_schema_hash,
)
from tests.performance.beanagent_end_to_end import (
    DynamicEvaluationBlock,
    LongStablePromptBlock,
    STABLE_DYNAMIC_SECTION,
    StubEmbedder,
    _summarize as summarize_e2e,
)


def _row(
    *,
    variant: str,
    request_type: str,
    input_tokens: int,
    read_tokens: int,
) -> CacheCallRow:
    return CacheCallRow(
        variant=variant,
        scenario="ordinary",
        session_id=f"session-{variant}",
        turn=1 if request_type == "cold_start" else 2,
        request=1,
        wire_api="responses",
        model="model",
        cache_key=f"key-{variant}",
        request_type=request_type,
        input_tokens=input_tokens,
        cache_read_tokens=read_tokens,
        cache_write_tokens=0,
        output_tokens=4,
        token_hit_rate=read_tokens / input_tokens,
        request_hit=read_tokens > 0,
        latency_ms=10,
    )


def test_variant_summary_separates_warm_main_and_request_hit_rate() -> None:
    rows = [
        _row(
            variant="B",
            request_type="cold_start",
            input_tokens=100,
            read_tokens=0,
        ),
        _row(
            variant="B",
            request_type="warm_main",
            input_tokens=200,
            read_tokens=190,
        ),
    ]

    summary = summarize_variant(rows, "B")

    assert summary.requests == 2
    assert summary.token_hit_rate == 190 / 300
    assert summary.warm_main_token_hit_rate == 190 / 200
    assert summary.request_hit_rate == 0.5
    assert summary.warm_main_request_hit_rate == 1.0
    assert summary.median_token_hit_rate == 0.475
    assert summary.cache_write_tokens == 0


def test_variant_definitions_use_independent_wire_and_disable_d() -> None:
    config = CodexRuntimeConfig(
        provider_key="custom",
        provider_name="custom",
        base_url="https://example.invalid/v1",
        wire_api="responses",
        model="model",
        reasoning_effort=None,
        api_key="secret",
        disable_response_storage=True,
    )

    variants = _variant_definitions(config)

    assert variants["A"]["wire_api"] == "responses"
    assert variants["B"]["wire_api"] == "responses"
    assert variants["C"]["wire_api"] == "responses"
    assert "previous_response_id" in variants["D"]["unavailable"]


def test_history_helper_preserves_append_only_prefix() -> None:
    history: list[dict[str, object]] = []
    _append_history(
        history,
        frame="frame-1",
        user_text="user-1",
        assistant_text="ok",
    )
    before = list(history)
    _append_history(
        history,
        frame="frame-2",
        user_text="user-2",
        assistant_text="ok",
    )

    assert history[:len(before)] == before
    assert [item["content"] for item in history] == [
        "frame-1",
        "user-1",
        "ok",
        "frame-2",
        "user-2",
        "ok",
    ]


def test_request_budget_rejects_oversized_plan() -> None:
    with pytest.raises(ValueError, match="超过授权上限"):
        _validate_request_budget(16, 15)


def test_responses_missing_usage_returns_unavailable_snapshot() -> None:
    usage = _responses_usage(SimpleNamespace(usage=None))

    assert usage.input_tokens is None
    assert usage.cache_read_tokens is None
    assert usage.cache_write_tokens is None
    assert usage.output_tokens is None


def test_loader_honors_codex_home_and_env_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "codex"
    home.mkdir()
    (home / "config.toml").write_text(
        """
model_provider = "custom"
model = "model-a"

[model_providers.custom]
name = "custom"
base_url = "https://example.invalid/v1"
wire_api = "responses"
env_key = "EVAL_KEY"
""".strip(),
        encoding="utf-8",
    )
    (home / "auth.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("CODEX_HOME", str(home))
    monkeypatch.setenv("EVAL_KEY", "secret")

    config = load_codex_runtime_config()

    assert config.model == "model-a"
    assert config.api_key == "secret"


def test_scenario_frames_include_full_context_only_for_baseline() -> None:
    full = _frame("dynamic_large", turn=2, full=True)
    delta = _frame("dynamic_large", turn=2, full=False)

    assert len(full) > len(delta)
    assert "Stable dynamic context section" in full
    assert "Stable dynamic context section" not in delta


def test_scenario_matrix_has_stable_tool_schema_and_required_cases() -> None:
    assert SCENARIOS == (
        "dynamic_large",
        "tool_schema_stable",
        "compaction_recovery",
        "client_resume",
    )
    assert _tool_schema_hash(TOOLS) == _tool_schema_hash(list(TOOLS))
    assert _tool_schema_hash(TOOLS) != _tool_schema_hash(list(reversed(TOOLS)))


def test_e2e_stable_block_and_stub_embedder_are_deterministic() -> None:
    block = LongStablePromptBlock()
    first = block.render(None)
    second = block.render(None)
    embedder = StubEmbedder()

    assert first == second
    assert len(first) > 10_000
    assert len(embedder._vector("same")) == 1024
    assert embedder._vector("same") == embedder._vector("same")


def test_e2e_summary_uses_only_available_provider_usage() -> None:
    rows = [
        {
            "variant": "B",
            "usage_status": "available",
            "request_type": "warm_main",
            "normalized_input_tokens": 100,
            "cache_read_tokens": 90,
            "request_hit": True,
            "provider": "custom",
            "model": "model",
            "wire_api": "responses",
            "cache_epoch": "epoch",
        },
        {
            "variant": "B",
            "usage_status": "unavailable",
            "request_type": "warm_main",
            "normalized_input_tokens": None,
            "cache_read_tokens": None,
            "request_hit": None,
        },
    ]

    summary = summarize_e2e(rows, "B")

    assert summary["requests"] == 2
    assert summary["warm_main_requests"] == 1
    assert summary["warm_main_token_hit_rate"] == 0.9
    assert summary["warm_main_request_hit_rate"] == 1.0


def test_e2e_dynamic_block_and_stable_section_are_separate() -> None:
    block = DynamicEvaluationBlock("changing", 200, "turn-1")
    assert block.render(None) == "turn-1"
    block.content = "turn-2"
    assert block.render(None) == "turn-2"
    assert len(STABLE_DYNAMIC_SECTION) > 5_000
