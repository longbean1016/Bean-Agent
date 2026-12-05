"""执行当前 Codex 配置的 30x10x3 Prompt Cache 正式评测。"""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tests.performance.prompt_cache_ab import (
    CacheCallRow,
    load_codex_runtime_config,
    run_pilot,
    summarize_variant,
)


async def run_formal(
    *,
    sessions: int,
    turns: int,
    repeats: int,
    concurrency: int,
    output: Path,
) -> dict[str, Any]:
    config = load_codex_runtime_config()
    enabled_variants = ("A", "B", "C")
    calls_per_session = len(enabled_variants) * turns
    attempt_budget_per_session = calls_per_session * 2
    total_planned = sessions * repeats * calls_per_session
    total_attempt_budget = (
        sessions * repeats * attempt_budget_per_session
    )
    if total_planned > 2700 or total_attempt_budget > 5400:
        raise ValueError(
            f"正式评测计划 {total_planned} 次、尝试上限 "
            f"{total_attempt_budget}，超过硬上限"
        )
    semaphore = asyncio.Semaphore(max(1, concurrency))
    raw_dir = output.parent / (output.stem + "-raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    completed = 0

    async def run_one(repeat: int, session_index: int) -> dict[str, Any]:
        nonlocal completed
        async with semaphore:
            report = await run_pilot(
                config=config,
                turns=turns,
                max_requests=attempt_budget_per_session,
                output_path=(
                    raw_dir
                    / f"repeat-{repeat + 1}-session-{session_index + 1}.json"
                ),
            )
            completed += 1
            print(
                f"completed_sessions={completed}/"
                f"{sessions * repeats}",
                flush=True,
            )
            return report

    reports = await asyncio.gather(*(
        run_one(repeat, session_index)
        for repeat in range(repeats)
        for session_index in range(sessions)
    ))
    rows: list[CacheCallRow] = []
    for report in reports:
        rows.extend(CacheCallRow(**row) for row in report["rows"])
    summaries = [
        summarize_variant(rows, variant)
        for variant in enabled_variants
    ]
    successful = sum(
        1 for row in rows if row.error is None
    )
    warm_by_variant = {
        summary.variant: summary.warm_main_request_hit_rate
        for summary in summaries
    }
    warm_token_by_variant = {
        summary.variant: summary.warm_main_token_hit_rate
        for summary in summaries
    }
    c_vs_b_token_delta = (
        (warm_token_by_variant.get("C") or 0.0)
        - (warm_token_by_variant.get("B") or 0.0)
    )
    warm_request_by_variant = {
        summary.variant: summary.warm_main_request_hit_rate
        for summary in summaries
    }
    c_vs_b_request_delta = (
        warm_request_by_variant.get("C")
        - warm_request_by_variant.get("B")
        if warm_request_by_variant.get("C") is not None
        and warm_request_by_variant.get("B") is not None
        else None
    )
    acceptance = {
        "all_requests_successful": successful == total_planned,
        "warm_main_request_hits_100pct": all(
            rate == 1.0 for rate in warm_by_variant.values()
        ),
        "b_token_hit_at_least_95pct": (
            (warm_token_by_variant.get("B") or 0.0) >= 0.95
        ),
        "b_token_hit_not_below_a": (
            (warm_token_by_variant.get("B") or 0.0)
            >= (warm_token_by_variant.get("A") or 0.0)
        ),
        "d_capability_declared": False,
    }
    c_capability = {
        "current_default_wire_api": config.wire_api,
        "c_uses_distinct_wire_api": False,
        "warm_token_hit_delta_vs_b": c_vs_b_token_delta,
        "warm_request_hit_delta_vs_b": c_vs_b_request_delta,
        "status": "not_applicable",
        "reason": (
            "B and C both use Responses under the current Codex "
            "configuration; there is no separate C capability delta"
        ),
    }
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "provider_key": config.provider_key,
            "provider_name": config.provider_name,
            "base_url": config.base_url,
            "model": config.model,
            "configured_wire_api": config.wire_api,
        },
        "sessions": sessions,
        "turns": turns,
        "repeats": repeats,
        "variants": list(enabled_variants),
        "total_planned_requests": total_planned,
        "attempt_budget": total_attempt_budget,
        "attempted_requests": sum(
            int(report.get("attempted_requests") or 0)
            for report in reports
        ),
        "executed_requests": len(rows),
        "successful_requests": successful,
        "summaries": [asdict(summary) for summary in summaries],
        "acceptance": acceptance,
        "c_vs_b_capability": c_capability,
        "limitations": [
            "ordinary conversation scenario only",
            "D skipped: previous_response_id capability is not declared",
            "cost unavailable from current Codex configuration",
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
    parser.add_argument("--sessions", type=int, default=30)
    parser.add_argument("--turns", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    total = args.sessions * args.turns * args.repeats * 3
    print(
        f"formal_plan sessions={args.sessions} turns={args.turns} "
        f"repeats={args.repeats} variants=3 projected_requests={total}"
    )
    if not args.execute_live:
        print("dry_run=yes")
        return
    output = args.output or (
        Path(".scratch")
        / "prompt-cache-runtime"
        / "evaluations"
        / (
            "codex-config-formal-"
            + datetime.now().strftime("%Y%m%d-%H%M%S")
            + ".json"
        )
    )
    report = asyncio.run(run_formal(
        sessions=max(1, args.sessions),
        turns=max(1, args.turns),
        repeats=max(1, args.repeats),
        concurrency=max(1, args.concurrency),
        output=output,
    ))
    print(f"output={output}")
    print(json.dumps({
        "summaries": report["summaries"],
        "acceptance": report["acceptance"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
