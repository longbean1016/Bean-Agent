"""真实 Provider 的 Prompt Cache 复杂场景矩阵。"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import uuid
from dataclasses import asdict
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

from tests.performance.prompt_cache_ab import (
    CacheCallRow,
    STABLE_PREFIX,
    _responses_usage,
    _stable_instructions,
    load_codex_runtime_config,
    summarize_variant,
)


TOOLS = [
    {
        "type": "function",
        "name": f"eval_tool_{index}",
        "description": f"Stable evaluation tool {index}.",
        "parameters": {
            "type": "object",
            "properties": {"value": {"type": "string"}},
        },
    }
    for index in range(6)
]

STABLE_DYNAMIC = (
    "Stable dynamic context section. This content is unchanged across turns. "
) * 120

SCENARIOS = (
    "dynamic_large",
    "tool_schema_stable",
    "compaction_recovery",
    "client_resume",
)


def _tool_schema_hash(tools: list[dict[str, Any]]) -> str:
    payload = json.dumps(
        tools,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _frame(
    scenario: str,
    *,
    turn: int,
    full: bool,
) -> str:
    changing = (
        f"Changing dynamic section for {scenario}, turn {turn}. "
        f"generation={1 if scenario == 'compaction_recovery' and turn >= 4 else 0}."
    )
    content = (
        f"{STABLE_DYNAMIC}\n{changing}"
        if full
        else changing
    )
    return (
        '<system-reminder data-system-context-frame="true">\n'
        f"{content}\n"
        "</system-reminder>"
    )


async def _run_session(
    *,
    config,
    scenario: str,
    variant: str,
    turns: int,
) -> list[CacheCallRow]:
    session_id = str(uuid.uuid4())
    cache_key = f"bean-scenario-{scenario}-{variant}-{session_id}"
    client = AsyncOpenAI(
        api_key=config.api_key,
        base_url=config.base_url,
        default_headers={"x-opencode-session": session_id},
        max_retries=0,
    )
    history: list[dict[str, Any]] = []
    rows: list[CacheCallRow] = []
    try:
        for turn in range(1, turns + 1):
            if scenario == "compaction_recovery" and turn == 4:
                # 模拟 generation 切换后的 retained tail：旧前缀失效一次。
                history = history[-4:]
            if scenario == "client_resume" and turn == 3:
                await client.close()
                client = AsyncOpenAI(
                    api_key=config.api_key,
                    base_url=config.base_url,
                    default_headers={"x-opencode-session": session_id},
                    max_retries=0,
                )

            full_frame = (
                variant == "A"
                or turn == 1
                or (scenario == "compaction_recovery" and turn == 4)
            )
            frame = _frame(
                scenario,
                turn=turn,
                full=full_frame,
            )
            user_text = (
                f"Scenario {scenario}, turn {turn}. Reply briefly."
            )
            input_items = [
                *history,
                {"role": "user", "content": frame},
                {"role": "user", "content": user_text},
            ]
            started = perf_counter()
            error: str | None = None
            request_type = (
                "cold_start"
                if turn == 1
                else (
                    "post_compaction"
                    if scenario == "compaction_recovery" and turn == 4
                    else "warm_main"
                )
            )
            usage = None
            error = None
            for attempt in range(3):
                try:
                    payload: dict[str, Any] = {
                        "model": config.model,
                        "instructions": _stable_instructions(),
                        "input": input_items,
                        "max_output_tokens": 64,
                        "store": False,
                        "prompt_cache_key": cache_key,
                        "tools": TOOLS,
                        "tool_choice": "auto",
                    }
                    if config.reasoning_effort:
                        payload["reasoning"] = {
                            "effort": config.reasoning_effort
                        }
                    response = await client.responses.create(**payload)
                    usage = _responses_usage(response)
                    error = None
                    break
                except (
                    APIConnectionError,
                    APITimeoutError,
                    RateLimitError,
                ) as exc:
                    usage = None
                    error = (
                        f"{type(exc).__name__}: {exc}"[:500]
                        .replace(config.api_key, "<redacted>")
                    )
                    if attempt >= 2:
                        break
                    await asyncio.sleep((2, 5)[attempt])
                except Exception as exc:
                    usage = None
                    error = (
                        f"{type(exc).__name__}: {exc}"[:500]
                        .replace(config.api_key, "<redacted>")
                    )
                    break
            latency_ms = max(0, round((perf_counter() - started) * 1000))
            input_tokens = usage.input_tokens if usage else None
            cache_read = usage.cache_read_tokens if usage else None
            token_hit_rate = (
                cache_read / input_tokens
                if (
                    error is None
                    and input_tokens is not None
                    and input_tokens > 0
                    and cache_read is not None
                )
                else None
            )
            rows.append(CacheCallRow(
                variant=variant,
                scenario=scenario,
                session_id=session_id,
                turn=turn,
                request=turn,
                wire_api="responses",
                model=config.model,
                cache_key=cache_key,
                request_type=request_type,
                input_tokens=input_tokens,
                cache_read_tokens=cache_read,
                cache_write_tokens=(
                    usage.cache_write_tokens if usage else None
                ),
                output_tokens=usage.output_tokens if usage else None,
                token_hit_rate=token_hit_rate,
                request_hit=(
                    bool(cache_read and cache_read > 0)
                    if error is None and cache_read is not None
                    else None
                ),
                latency_ms=latency_ms,
                error=error,
            ))
            if error is not None:
                break
            history.extend([
                {"role": "user", "content": frame},
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": "ok"},
            ])
    finally:
        await client.close()
    return rows


async def run_scenarios(
    *,
    sessions: int,
    turns: int,
    concurrency: int,
    output: Path,
) -> dict[str, Any]:
    config = load_codex_runtime_config()
    variants = ("A", "B", "C")
    planned = sessions * turns * len(variants) * len(SCENARIOS)
    if planned > 360:
        raise ValueError(
            f"场景计划 {planned} 次请求，超过当前硬上限 360"
        )
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def one(scenario: str, variant: str) -> list[CacheCallRow]:
        async with semaphore:
            return await _run_session(
                config=config,
                scenario=scenario,
                variant=variant,
                turns=turns,
            )

    batches = await asyncio.gather(*(
        one(scenario, variant)
        for scenario in SCENARIOS
        for variant in variants
        for _ in range(sessions)
    ))
    rows = [row for batch in batches for row in batch]
    summaries = [
        {
            "scenario": scenario,
            **asdict(summarize_variant(
                [
                    row for row in rows
                    if row.scenario == scenario
                ],
                variant,
            )),
        }
        for scenario in SCENARIOS
        for variant in variants
    ]
    for summary in summaries:
        rows_in_scenario = [
            row for row in rows
            if row.scenario == summary["scenario"]
            and row.variant == summary["variant"]
        ]
        summary["successful_requests"] = sum(
            1 for row in rows_in_scenario if row.error is None
        )
        summary["tool_schema_hash"] = _tool_schema_hash(TOOLS)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "provider_key": config.provider_key,
            "provider_name": config.provider_name,
            "base_url": config.base_url,
            "model": config.model,
            "wire_api": config.wire_api,
        },
        "sessions": sessions,
        "turns": turns,
        "planned_requests": planned,
        "executed_requests": len(rows),
        "successful_requests": sum(1 for row in rows if row.error is None),
        "rows": [asdict(row) for row in rows],
        "summaries": summaries,
        "limitations": [
            "real provider scenario matrix, not full production Session lifecycle",
            "expiry requires an actual retained-cache TTL wait and was not simulated",
            "D requires previous_response_id capability and is not executed",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute-live", action="store_true")
    parser.add_argument("--sessions", type=int, default=3)
    parser.add_argument("--turns", type=int, default=6)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    planned = args.sessions * args.turns * 3 * len(SCENARIOS)
    print(
        f"scenario_plan sessions={args.sessions} turns={args.turns} "
        f"variants=3 scenarios={len(SCENARIOS)} projected_requests={planned}"
    )
    if not args.execute_live:
        print("dry_run=yes")
        return
    output = args.output or (
        Path(".scratch")
        / "prompt-cache-runtime"
        / "evaluations"
        / (
            "codex-config-scenarios-"
            + datetime.now().strftime("%Y%m%d-%H%M%S")
            + ".json"
        )
    )
    report = asyncio.run(run_scenarios(
        sessions=max(1, args.sessions),
        turns=max(1, args.turns),
        concurrency=max(1, args.concurrency),
        output=output,
    ))
    print(f"output={output}")
    print(json.dumps(report["summaries"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
