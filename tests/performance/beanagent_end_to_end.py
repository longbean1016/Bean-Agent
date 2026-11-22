"""通过真实 BeanAgent Runtime 执行当前 Codex Provider 的 A/B/C 测试。"""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import uuid
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from openai import AsyncOpenAI

from agent.config import load_config
from agent.config_models import LLMConfig
from agent.event_bus import EventBus
from agent.message_bus import InboundMessage
from agent.prompt_assembler import MessageEnvelopeBuilder, PromptAssembler
from agent.prompt_block import (
    PromptChangeScope,
    PromptPlacement,
    SectionCache,
    SystemPromptBuilder,
    default_prompt_blocks,
)
from agent.provider import LLMProvider
from agent.provider_cache import ProviderCachePolicy
from agent.tool_schema_plan import ToolSchemaMode, ToolSchemaPolicy
from bootstrap.app import AppRuntime, build_core_runtime
from tests.performance.prompt_cache_ab import STABLE_PREFIX, load_codex_runtime_config
from tools.base import Tool


STABLE_DYNAMIC_SECTION = (
    "Stable dynamic workspace section. "
    "This section intentionally remains unchanged across turns. "
) * 120


class StubEmbedder:
    """使用真实 MemoryEngine，但避免外部 Embedding API 依赖。"""

    dimensions = 1024

    async def embed(self, text: str) -> list[float]:
        return self._vector(text)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    async def close(self) -> None:
        return None

    def _vector(self, text: str) -> list[float]:
        seed = sum(ord(char) for char in str(text))
        return [
            ((seed + index) % 97) / 97.0
            for index in range(self.dimensions)
        ]


class LongStablePromptBlock:
    priority = -100
    label = "e2e_stable_cache_prefix"
    is_static = True
    placement = PromptPlacement.GLOBAL_STABLE
    change_scope = PromptChangeScope.RELEASE

    def render(self, ctx, cached_signature=None) -> str:
        return STABLE_PREFIX

    def cache_signature(self, ctx) -> str:
        return "e2e-stable"


class DynamicEvaluationBlock:
    placement = PromptPlacement.TURN_DYNAMIC
    change_scope = PromptChangeScope.TURN
    is_static = False

    def __init__(self, label: str, priority: int, content: str) -> None:
        self.label = label
        self.priority = priority
        self.content = content

    def render(self, ctx, cached_signature=None) -> str:
        return self.content

    def cache_signature(self, ctx) -> str:
        return None


class DynamicEvalTool(Tool):
    name = "dynamic_eval_tool"
    description = "A tool registered mid-session for schema transition testing."
    parameters = {
        "type": "object",
        "properties": {"value": {"type": "string"}},
    }

    async def execute(self, **kwargs):
        return "dynamic-ok"


class StaticProviderManager:
    def __init__(
        self,
        provider: LLMProvider,
        *,
        protocol: str,
        cache_key: str,
        tool_schema_mode: str = "explicit_epoch",
    ) -> None:
        self.provider = provider
        self.policy = ProviderCachePolicy(
            protocol=protocol,
            cache_key=cache_key,
            request_fields={"prompt_cache_key": cache_key},
        )
        self.tool_schema_policy = ToolSchemaPolicy(
            mode=(
                ToolSchemaMode.GENERIC_DISPATCHER
                if tool_schema_mode == "generic_dispatcher"
                else ToolSchemaMode.EXPLICIT_EPOCH
            ),
            protocol=protocol,
        )

    async def acquire(self, metadata: dict[str, Any]):
        return SimpleNamespace(
            provider=self.provider,
            route=SimpleNamespace(
                prompt_cache_policy=self.policy,
                tool_schema_policy=self.tool_schema_policy,
            ),
        )

    async def release(self, lease) -> None:
        return None


class CountingProvider(LLMProvider):
    def __init__(self, *args, max_calls: int, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.calls = 0
        self.max_calls = max_calls

    async def chat(self, messages, tools=None, **kwargs):
        self.calls += 1
        if self.calls > self.max_calls:
            raise RuntimeError(
                f"Provider 请求超过硬上限 {self.max_calls}"
            )
        return await super().chat(messages, tools=tools, **kwargs)


def _runtime_config():
    base = load_config("config.toml")
    codex = load_codex_runtime_config()
    llm = replace(
        base.llm,
        provider=codex.provider_key,
        model=codex.model,
        api_key=codex.api_key,
        base_url=codex.base_url,
        max_tokens=512,
        context_window=1_000_000,
        extra_body=(
            {"reasoning_effort": codex.reasoning_effort}
            if codex.reasoning_effort
            else {}
        ),
    )
    memory = replace(
        base.memory,
        enabled=True,
        optimizer=replace(base.memory.optimizer, enabled=False),
    )
    return replace(base, llm=llm, memory=memory), codex, llm


async def _run_variant(
    *,
    variant: str,
    workspace: Path,
    turns: int,
    max_calls: int,
    scenario: str,
) -> dict[str, Any]:
    config, codex, llm_config = _runtime_config()
    session_id = str(uuid.uuid4())
    cache_key = f"bean-e2e-{variant}-{session_id}"
    provider = CountingProvider(
        llm_config,
        wire_api="responses",
        runtime_id=f"e2e-{variant}",
        max_calls=max_calls,
    )
    provider._client = AsyncOpenAI(
        api_key=codex.api_key,
        base_url=codex.base_url,
        default_headers={"x-opencode-session": session_id},
        max_retries=0,
    )
    embedder = StubEmbedder()
    core = build_core_runtime(
        config,
        workspace,
        provider=provider,
        embedder=embedder,
    )
    stable_dynamic = DynamicEvaluationBlock(
        "stable_dynamic_eval",
        200,
        STABLE_DYNAMIC_SECTION,
    )
    changing_dynamic = DynamicEvaluationBlock(
        "changing_dynamic_eval",
        201,
        "dynamic-turn=1",
    )
    assembler = PromptAssembler(
        SystemPromptBuilder(
            [
                LongStablePromptBlock(),
                *default_prompt_blocks(),
                stable_dynamic,
                changing_dynamic,
            ],
            SectionCache(),
        ),
        MessageEnvelopeBuilder(),
    )
    core.assembler = assembler
    core.pipeline._assembler = assembler
    core.pipeline._provider_manager = StaticProviderManager(
        provider,
        protocol="responses",
        cache_key=cache_key,
        tool_schema_mode=(
            "generic_dispatcher"
            if scenario == "dynamic_tool" and variant in {"B", "C"}
            else "explicit_epoch"
        ),
    )
    bus = core.message_bus
    session_key = f"web:e2e-{variant.lower()}"
    turn_results = []
    try:
        for turn in range(1, turns + 1):
            changing_dynamic.content = (
                f"Dynamic evaluation turn {turn}. "
                f"generation={1 if turn >= 8 else 0}. "
                f"payload={('x' * (120 + turn * 7))}"
            )
            if variant == "A":
                core.pipeline._context_snapshots.clear(session_key)
            if scenario == "dynamic_tool" and turn == 3:
                core.tools.register(DynamicEvalTool(), always_on=True)
            await bus.publish_inbound(InboundMessage(
                "web",
                "u",
                f"e2e-{variant.lower()}",
                f"端到端评测第 {turn} 轮。请直接用一句话回答，不需要工具。",
                metadata={"model_route": {"lease_key": "e2e"}},
            ))
            await core.agent_loop.run_once()
            turn_results.append({
                "turn": turn,
                "provider_calls": provider.calls,
                "tool_schema": dict(
                    core.pipeline._tool_schema_epochs.get(session_key, {})
                ),
            })
        trajectory = await asyncio.to_thread(
            core.sessions.store.get_session_usage_trajectory,
            session_key,
        )
        return {
            "variant": variant,
            "session_key": session_key,
            "cache_key": cache_key,
            "turns": turn_results,
            "provider_calls": provider.calls,
            "trajectory": trajectory,
        }
    finally:
        await AppRuntime(core).shutdown()


def _summarize(rows: list[dict[str, Any]], variant: str) -> dict[str, Any]:
    matched = [row for row in rows if row.get("variant") == variant]
    valid = [row for row in matched if row.get("usage_status") == "available"]
    warm = [row for row in valid if row.get("request_type") == "warm_main"]
    total_input = sum(int(row.get("normalized_input_tokens") or 0) for row in valid)
    cache_read = sum(int(row.get("cache_read_tokens") or 0) for row in valid)
    warm_input = sum(int(row.get("normalized_input_tokens") or 0) for row in warm)
    warm_read = sum(int(row.get("cache_read_tokens") or 0) for row in warm)
    warm_hits = sum(1 for row in warm if row.get("request_hit"))
    return {
        "variant": variant,
        "requests": len(matched),
        "warm_main_requests": len(warm),
        "token_hit_rate": cache_read / total_input if total_input else None,
        "warm_main_token_hit_rate": (
            warm_read / warm_input if warm_input else None
        ),
        "warm_main_request_hit_rate": (
            warm_hits / len(warm) if warm else None
        ),
        "provider": matched[0].get("provider") if matched else "",
        "model": matched[0].get("model") if matched else "",
        "wire_api": matched[0].get("wire_api") if matched else "",
        "cache_epoch": matched[0].get("cache_epoch") if matched else "",
    }


async def run_e2e(
    *,
    turns: int,
    max_calls: int,
    scenario: str,
    output: Path,
) -> dict[str, Any]:
    temp_root = Path(tempfile.mkdtemp(prefix="bean-e2e-cache-"))
    reports = []
    for variant in ("A", "B", "C"):
        reports.append(await _run_variant(
            variant=variant,
            workspace=temp_root / variant.lower(),
            turns=turns,
            max_calls=max_calls,
            scenario=scenario,
        ))
    rows = [
        {**row, "variant": report["variant"]}
        for report in reports
        for row in report["trajectory"]
    ]
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "turns": turns,
        "scenario": scenario,
        "max_calls_per_variant": max_calls,
        "reports": reports,
        "summaries": [
            _summarize(rows, variant)
            for variant in ("A", "B", "C")
        ],
        "tool_schema_turns": {
            report["variant"]: [
                {
                    "turn": turn["turn"],
                    "schema_epoch": turn["tool_schema"].get("schema_epoch"),
                    "schema_hash": turn["tool_schema"].get("schema_hash"),
                    "cache_epoch_id": turn["tool_schema"].get("cache_epoch_id"),
                }
                for turn in report["turns"]
            ]
            for report in reports
        },
        "notes": [
            "uses build_core_runtime with real SessionManager, MemoryEngine, ToolRegistry, Pipeline, AgentLoop",
            "StubEmbedder is deterministic and avoids external embedding API calls",
            "A clears the Context Snapshot before every turn to emulate legacy full dynamic frames",
            "B and C both use Responses because the current Codex config is Responses",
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
    parser.add_argument("--turns", type=int, default=12)
    parser.add_argument("--max-calls", type=int, default=45)
    parser.add_argument(
        "--scenario",
        choices=("ordinary", "dynamic_tool"),
        default="ordinary",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    print(
        f"e2e_plan variants=3 scenario={args.scenario} turns={args.turns} "
        f"max_calls_per_variant={args.max_calls}"
    )
    if not args.execute_live:
        print("dry_run=yes")
        return
    output = args.output or (
        Path(".scratch")
        / "prompt-cache-runtime"
        / "evaluations"
        / (
            f"beanagent-e2e-{args.scenario}-"
            + datetime.now().strftime("%Y%m%d-%H%M%S")
            + ".json"
        )
    )
    report = asyncio.run(run_e2e(
        turns=max(1, args.turns),
        max_calls=max(1, args.max_calls),
        scenario=args.scenario,
        output=output,
    ))
    print(f"output={output}")
    print(json.dumps(report["summaries"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
