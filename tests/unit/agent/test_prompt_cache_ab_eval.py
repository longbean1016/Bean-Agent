"""真实 Prompt Cache A/B 评测器的离线逻辑测试。"""

from __future__ import annotations

from tests.performance.prompt_cache_ab import (
    CacheCallRow,
    CodexRuntimeConfig,
    _variant_definitions,
    summarize_variant,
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

    assert variants["A"]["wire_api"] == "chat_completions"
    assert variants["B"]["wire_api"] == "chat_completions"
    assert variants["C"]["wire_api"] == "responses"
    assert "response storage" in variants["D"]["unavailable"]
