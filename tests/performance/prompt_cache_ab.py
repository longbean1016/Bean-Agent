"""使用当前 Codex 会话配置执行 Prompt Cache A/B/C pilot。

正式评测必须显式通过 ``--execute-live`` 和请求硬上限。脚本不会输出 API Key，
默认只打印请求计划。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
import tomllib
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)


STABLE_PREFIX = (
    "This is a stable prompt-cache evaluation prefix. "
    "It contains harmless deterministic documentation text used only to measure provider cache usage. "
    "The same prefix must remain byte-for-byte identical across requests. "
) * 220


@dataclass(frozen=True, slots=True)
class CodexRuntimeConfig:
    provider_key: str
    provider_name: str
    base_url: str
    wire_api: str
    model: str
    reasoning_effort: str | None
    api_key: str
    disable_response_storage: bool


@dataclass(frozen=True, slots=True)
class CacheCallRow:
    variant: str
    scenario: str
    session_id: str
    turn: int
    request: int
    wire_api: str
    model: str
    cache_key: str
    request_type: str
    input_tokens: int | None
    cache_read_tokens: int | None
    cache_write_tokens: int | None
    output_tokens: int | None
    token_hit_rate: float | None
    request_hit: bool | None
    latency_ms: int
    error: str | None = None


@dataclass(frozen=True, slots=True)
class UsageSnapshot:
    input_tokens: int | None
    cache_read_tokens: int | None
    cache_write_tokens: int | None
    output_tokens: int | None


@dataclass(frozen=True, slots=True)
class VariantSummary:
    variant: str
    wire_api: str
    requests: int
    successful_requests: int
    warm_main_requests: int
    token_hit_rate: float | None
    warm_main_token_hit_rate: float | None
    request_hit_rate: float | None
    warm_main_request_hit_rate: float | None
    median_token_hit_rate: float | None
    p10_token_hit_rate: float | None
    p90_token_hit_rate: float | None
    cache_write_tokens: int
    total_input_tokens: int


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator > 0 else None


def summarize_variant(rows: list[CacheCallRow], variant: str) -> VariantSummary:
    matched = [row for row in rows if row.variant == variant]
    valid = [row for row in matched if row.error is None]
    warm = [row for row in valid if row.request_type == "warm_main"]
    input_tokens = sum(row.input_tokens or 0 for row in valid)
    cache_read = sum(row.cache_read_tokens or 0 for row in valid)
    warm_input = sum(row.input_tokens or 0 for row in warm)
    warm_read = sum(row.cache_read_tokens or 0 for row in warm)
    per_request = [
        row.token_hit_rate
        for row in valid
        if row.token_hit_rate is not None
    ]
    return VariantSummary(
        variant=variant,
        wire_api=matched[0].wire_api if matched else "",
        requests=len(matched),
        successful_requests=len(valid),
        warm_main_requests=len(warm),
        token_hit_rate=_rate(cache_read, input_tokens),
        warm_main_token_hit_rate=_rate(warm_read, warm_input),
        request_hit_rate=_rate(
            sum(1 for row in valid if row.request_hit),
            len(valid),
        ),
        warm_main_request_hit_rate=_rate(
            sum(1 for row in warm if row.request_hit),
            len(warm),
        ),
        median_token_hit_rate=(
            statistics.median(per_request) if per_request else None
        ),
        p10_token_hit_rate=_percentile(per_request, 0.10),
        p90_token_hit_rate=_percentile(per_request, 0.90),
        cache_write_tokens=sum(
            row.cache_write_tokens or 0 for row in valid
        ),
        total_input_tokens=input_tokens,
    )


def load_codex_runtime_config(
    codex_home: Path | None = None,
) -> CodexRuntimeConfig:
    home = (
        codex_home
        or (
            Path(os.environ["CODEX_HOME"])
            if os.environ.get("CODEX_HOME")
            else Path.home() / ".codex"
        )
    )
    config = tomllib.loads(
        (home / "config.toml").read_text(encoding="utf-8")
    )
    auth = json.loads(
        (home / "auth.json").read_text(encoding="utf-8")
    )
    provider_key = str(config.get("model_provider") or "").strip()
    providers = config.get("model_providers")
    provider = (
        providers.get(provider_key)
        if isinstance(providers, dict)
        else None
    )
    if not provider_key or not isinstance(provider, dict):
        raise ValueError("当前 Codex 配置缺少 model_provider")
    env_key = str(provider.get("env_key") or "").strip()
    api_key = (
        str(os.environ.get(env_key) or "").strip()
        if env_key
        else ""
    )
    if not api_key:
        api_key = str(auth.get("OPENAI_API_KEY") or "").strip()
    base_url = str(provider.get("base_url") or "").strip()
    model = str(config.get("model") or "").strip()
    if not api_key or not base_url or not model:
        raise ValueError("当前 Codex 配置缺少认证、base_url 或 model")
    return CodexRuntimeConfig(
        provider_key=provider_key,
        provider_name=str(provider.get("name") or provider_key),
        base_url=base_url,
        wire_api=str(provider.get("wire_api") or "responses"),
        model=model,
        reasoning_effort=(
            str(config.get("model_reasoning_effort") or "").strip()
            or None
        ),
        api_key=api_key,
        disable_response_storage=bool(
            config.get("disable_response_storage")
        ),
    )


def _variant_definitions(config: CodexRuntimeConfig) -> dict[str, dict[str, Any]]:
    return {
        "A": {
            "description": "legacy full dynamic frame",
            "wire_api": "responses",
            "delta": False,
        },
        "B": {
            "description": "snapshot/delta runtime",
            "wire_api": "responses",
            "delta": True,
        },
        "C": {
            "description": "snapshot/delta runtime on responses",
            "wire_api": "responses",
            "delta": True,
        },
        "D": {
            "description": "responses server continuation",
            "wire_api": "responses",
            "delta": True,
            "unavailable": (
                "previous_response_id capability is not declared"
            ),
        },
    }


def _cache_key(variant: str, scenario: str, session_id: str) -> str:
    return f"bean-eval-{variant}-{scenario}-{session_id}"


def _validate_request_budget(planned: int, maximum: int) -> None:
    if planned > maximum:
        raise ValueError(
            f"计划请求数 {planned} 超过授权上限 {maximum}"
        )


def _append_history(
    history: list[dict[str, Any]],
    *,
    frame: str | None,
    user_text: str,
    assistant_text: str,
) -> None:
    """只追加本轮 frame/用户/固定 assistant，保持请求前缀连续。"""

    if frame:
        history.append({"role": "user", "content": frame})
    history.extend([
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": assistant_text},
    ])


def _context_frame(
    *,
    turn: int,
    delta: bool,
    previous_turn: int | None,
) -> str | None:
    if delta and previous_turn is not None:
        return (
            '<system-reminder data-system-context-frame="true">\n'
            f"dynamic-memory-turn={turn}\n"
            "</system-reminder>"
        )
    return (
        '<system-reminder data-system-context-frame="true">\n'
        "dynamic-memory-baseline\n"
        f"dynamic-memory-turn={turn}\n"
        "</system-reminder>"
    )


async def _send_responses(
    client: AsyncOpenAI,
    *,
    config: CodexRuntimeConfig,
    instructions: str,
    input_items: list[dict[str, Any]],
    cache_key: str,
) -> Any:
    kwargs: dict[str, Any] = {
        "model": config.model,
        "instructions": instructions,
        "input": input_items,
        "max_output_tokens": 64,
        "store": False,
        "prompt_cache_key": cache_key,
    }
    if config.reasoning_effort:
        kwargs["reasoning"] = {"effort": config.reasoning_effort}
    return await client.responses.create(**kwargs)


def _stable_instructions() -> str:
    return (
        STABLE_PREFIX
        + "\nYou are a deterministic evaluation target. Answer briefly."
    )


def _responses_usage(response: Any) -> UsageSnapshot:
    usage = getattr(response, "usage", None)
    if usage is None:
        return UsageSnapshot(None, None, None, None)
    details = getattr(usage, "input_tokens_details", None)
    read = getattr(details, "cached_tokens", None) if details is not None else None
    write = (
        getattr(details, "cache_write_tokens", None)
        if details is not None
        else None
    )
    return UsageSnapshot(
        input_tokens=getattr(usage, "input_tokens", None),
        cache_read_tokens=read,
        cache_write_tokens=write,
        output_tokens=getattr(usage, "output_tokens", None),
    )


def _text_from_responses(response: Any) -> str:
    if getattr(response, "output_text", None):
        return str(response.output_text)
    parts: list[str] = []
    for item in getattr(response, "output", None) or []:
        if str(getattr(item, "type", "")) != "message":
            continue
        for block in getattr(item, "content", None) or []:
            text = getattr(block, "text", None)
            if text:
                parts.append(str(text))
    return "".join(parts)


async def run_pilot(
    *,
    config: CodexRuntimeConfig,
    turns: int,
    max_requests: int,
    output_path: Path,
) -> dict[str, Any]:
    variants = _variant_definitions(config)
    enabled = {
        key: value
        for key, value in variants.items()
        if not value.get("unavailable")
    }
    planned = len(enabled) * turns
    _validate_request_budget(planned, max_requests)

    rows: list[CacheCallRow] = []
    attempted_requests = 0
    for variant, definition in enabled.items():
        session_id = str(uuid.uuid4())
        cache_key = _cache_key(variant, "ordinary", session_id)
        client = AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            default_headers={"x-opencode-session": session_id},
            max_retries=0,
        )
        history: list[dict[str, Any]] = []
        previous_turn: int | None = None
        try:
            for turn in range(1, turns + 1):
                frame = _context_frame(
                    turn=turn,
                    delta=bool(definition["delta"]),
                    previous_turn=previous_turn,
                )
                user_text = f"连续对话第 {turn} 轮。请用一个短句确认。"
                input_items = list(history)
                if frame:
                    input_items.append({"role": "user", "content": frame})
                input_items.append({"role": "user", "content": user_text})

                started = perf_counter()
                error: str | None = None
                for attempt in range(3):
                    if attempted_requests >= max_requests:
                        raise ValueError(
                            f"实际请求数超过授权上限 {max_requests}"
                        )
                    attempted_requests += 1
                    try:
                        response = await _send_responses(
                            client,
                            config=config,
                            instructions=_stable_instructions(),
                            input_items=input_items,
                            cache_key=cache_key,
                        )
                        usage = _responses_usage(response)
                        input_tokens = usage.input_tokens
                        read = usage.cache_read_tokens
                        write = usage.cache_write_tokens
                        output = usage.output_tokens
                        error = None
                        break
                    except (
                        APIConnectionError,
                        APITimeoutError,
                        RateLimitError,
                    ) as exc:
                        input_tokens = read = write = output = None
                        error = (
                            f"{type(exc).__name__}: {exc}"[:500]
                            .replace(config.api_key, "<redacted>")
                        )
                        if attempt >= 2:
                            break
                        await asyncio.sleep((2, 5)[attempt])
                    except Exception as exc:
                        input_tokens = read = write = output = None
                        error = (
                            f"{type(exc).__name__}: {exc}"[:500]
                            .replace(config.api_key, "<redacted>")
                        )
                        break
                latency_ms = max(0, round((perf_counter() - started) * 1000))
                token_hit_rate = (
                    read / input_tokens
                    if (
                        error is None
                        and input_tokens is not None
                        and input_tokens > 0
                        and read is not None
                    )
                    else None
                )
                rows.append(CacheCallRow(
                    variant=variant,
                    scenario="ordinary",
                    session_id=session_id,
                    turn=turn,
                    request=turn,
                    wire_api=str(definition["wire_api"]),
                    model=config.model,
                    cache_key=cache_key,
                    request_type=(
                        "cold_start" if turn == 1 else "warm_main"
                    ),
                    input_tokens=input_tokens,
                    cache_read_tokens=read,
                    cache_write_tokens=write,
                    output_tokens=output,
                    token_hit_rate=token_hit_rate,
                    request_hit=(
                        bool(read and read > 0)
                        if error is None and read is not None
                        else None
                    ),
                    latency_ms=latency_ms,
                    error=error,
                ))
                if error is not None:
                    break
                # 后续轮次使用固定脚本 assistant，并保留本轮 frame，保证请求
                # 严格 append-only 且 A/B/C 的输入序列一致。
                _append_history(
                    history,
                    frame=frame,
                    user_text=user_text,
                    assistant_text="ok",
                )
                previous_turn = turn
        finally:
            await client.close()

    summaries = [
        summarize_variant(rows, variant)
        for variant in enabled
    ]
    capability_blocked = bool(
        summaries
        and all(summary.successful_requests == summary.requests
                for summary in summaries)
        and all(summary.request_hit_rate == 0.0 for summary in summaries)
    )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "provider_key": config.provider_key,
            "provider_name": config.provider_name,
            "base_url": config.base_url,
            "configured_wire_api": config.wire_api,
            "model": config.model,
            "reasoning_effort": config.reasoning_effort,
            "disable_response_storage": config.disable_response_storage,
        },
        "variants": variants,
        "turns": turns,
        "planned_requests": planned,
        "attempted_requests": attempted_requests,
        "executed_requests": len(rows),
        "rows": [asdict(row) for row in rows],
        "summaries": [asdict(summary) for summary in summaries],
        "capability_blocked": capability_blocked,
        "notes": [
            "pilot only; not a substitute for the formal 30x10x3 evaluation",
            "C uses the same prompt projection as B on Responses",
            "D is unavailable because previous_response_id capability is not declared",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute-live", action="store_true")
    parser.add_argument("--turns", type=int, default=5)
    parser.add_argument("--max-requests", type=int, default=48)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )
    args = parser.parse_args()
    config = load_codex_runtime_config()
    variants = _variant_definitions(config)
    enabled_count = sum(
        1 for item in variants.values()
        if not item.get("unavailable")
    )
    planned = enabled_count * max(1, args.turns)
    print(
        f"model={config.model} provider={config.provider_key} "
        f"wire={config.wire_api} planned_requests={planned} "
        f"max_requests={args.max_requests}"
    )
    for name, definition in variants.items():
        status = definition.get("unavailable") or "enabled"
        print(f"variant={name} wire={definition['wire_api']} status={status}")
    if not args.execute_live:
        print("dry_run=yes")
        return
    output = args.output or (
        Path(".scratch")
        / "prompt-cache-runtime"
        / "evaluations"
        / (
            "codex-config-pilot-"
            + datetime.now().strftime("%Y%m%d-%H%M%S")
            + ".json"
        )
    )
    report = asyncio.run(run_pilot(
        config=config,
        turns=max(1, args.turns),
        max_requests=max(1, args.max_requests),
        output_path=output,
    ))
    print(f"output={output}")
    print(json.dumps(report["summaries"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
