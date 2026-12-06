"""配置模型与加载器的单元测试。"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import pytest

from agent.config import load_config
from agent.config_models import Config


def test_config_defaults_and_nested_instances_are_independent() -> None:
    first = Config()
    second = Config()

    assert [item.name for item in fields(Config)] == [
        "llm",
        "memory",
        "agent",
        "channels",
        "model_provider_config",
    ]
    assert first.llm.model == "deepseek-v4-flash"
    assert first.llm.max_tokens == 8192
    assert first.memory.enabled is True
    assert first.memory.embedding.dimensions == 1024
    assert first.memory.retrieval.procedure_threshold == 0.66
    assert first.memory.retrieval.max_forced_procedures == 3
    assert first.memory.retrieval.max_event_profile == 4
    assert first.memory.dedup.profile_candidate_threshold == 0.72
    assert first.memory.context_window == 0
    assert first.agent.max_concurrent_turns == 5
    assert first.agent.max_queued_turns == 20
    assert first.channels.chat.port == 6322
    assert first.channels.chat.channel_name == "web"
    assert first.model_provider_config.remote_url == ""
    assert first.model_provider_config.refresh_interval_seconds == 21600
    assert first.model_provider_config.local_check_interval_seconds == 30

    first.memory.embedding.model = "changed"
    assert second.memory.embedding.model == "text-embedding-v3"


def test_load_config_maps_nested_values_and_resolves_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BEAN_LLM_KEY", "llm-secret")
    monkeypatch.setenv("BEAN_EMBEDDING_KEY", "embedding-secret")
    config_path = tmp_path / "bean.toml"
    config_path.write_text(
        """
[llm]
provider = "qwen"
model = "qwen-plus"
api_key = "${BEAN_LLM_KEY}"
multimodal = false
max_tokens = 2048
max_iterations = 6
system_prompt = "测试助手"
request_timeout_s = 45.5
enable_thinking = true
reasoning_effort = "xhigh"

[llm.vl]
provider = "qwen"
model = "qwen-vl-max"
api_key = "${BEAN_LLM_KEY}"
base_url = "https://vl.example/v1"
max_tokens = 2048

[memory]
enabled = true
engine_name = "local"
context_window = 44

[memory.embedding]
model = "text-embedding-v3"
api_key = "${BEAN_EMBEDDING_KEY}"
base_url = "https://embedding.example/v1"
dimensions = 768

[memory.optimizer]
enabled = false
interval_seconds = 120
merge_max_tokens = 8000
self_update_max_tokens = 1000
step_delay_seconds = 3

[memory.retrieval]
hotness_alpha = 0.3
half_life_days = 10.0
rrf_k = 50
keyword_rrf_weight = 0.4
procedure_threshold = 0.7
preference_threshold = 0.6
event_threshold = 0.55
profile_threshold = 0.52
max_procedure_preference = 3
max_forced_procedures = 2
max_event_profile = 2

[memory.dedup]
event_candidate_threshold = 0.74
profile_candidate_threshold = 0.75
preference_candidate_threshold = 0.64
procedure_candidate_threshold = 0.81
candidate_top_k = 4

[agent]
workdir = "runtime"
max_concurrent_turns = 3
max_queued_turns = 12

[channels.chat]
enabled = false
host = "0.0.0.0"
port = 8000
""".strip(),
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.llm.api_key == "llm-secret"
    assert config.llm.base_url == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    assert config.llm.request_timeout_s == 45.5
    assert config.llm.extra_body == {
        "enable_thinking": True,
        "reasoning_effort": "xhigh",
    }
    assert config.llm.multimodal is False
    assert config.llm.vl is not None
    assert config.llm.vl.model == "qwen-vl-max"
    assert config.llm.vl.api_key == "llm-secret"
    assert config.llm.vl.base_url == "https://vl.example/v1"
    assert config.llm.vl.max_tokens == 2048
    assert config.memory.embedding.api_key == "embedding-secret"
    assert config.memory.embedding.dimensions == 768
    assert config.memory.optimizer.enabled is False
    assert config.memory.retrieval.rrf_k == 50
    assert config.memory.retrieval.procedure_threshold == 0.7
    assert config.memory.retrieval.max_procedure_preference == 3
    assert config.memory.retrieval.max_forced_procedures == 2
    assert config.memory.retrieval.max_event_profile == 2
    assert config.memory.dedup.event_candidate_threshold == 0.74
    assert config.memory.dedup.profile_candidate_threshold == 0.75
    assert config.memory.dedup.preference_candidate_threshold == 0.64
    assert config.memory.dedup.procedure_candidate_threshold == 0.81
    assert config.memory.dedup.candidate_top_k == 4
    assert config.memory.context_window == 44
    assert config.agent.workdir == "runtime"
    assert config.agent.max_concurrent_turns == 3
    assert config.agent.max_queued_turns == 12
    assert config.channels.chat.host == "0.0.0.0"
    assert config.channels.chat.port == 8000
    assert config.channels.chat.channel_name == "web"


def test_legacy_session_history_window_does_not_configure_token_gate(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "legacy.toml"
    config_path.write_text(
        "[session]\nhistory_window = 28\n",
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.memory.context_window == 0
    assert not hasattr(config, "session")


def test_memory_is_enabled_when_config_omits_memory_section(tmp_path: Path) -> None:
    config_path = tmp_path / "without-memory-section.toml"
    config_path.write_text("[llm]\nmodel = \"test-model\"\n", encoding="utf-8")

    assert load_config(config_path).memory.enabled is True


def test_memory_can_still_be_disabled_explicitly(tmp_path: Path) -> None:
    config_path = tmp_path / "memory-disabled.toml"
    config_path.write_text("[memory]\nenabled = false\n", encoding="utf-8")

    assert load_config(config_path).memory.enabled is False


def test_legacy_memory_context_window_is_not_a_message_strategy(tmp_path: Path) -> None:
    config_path = tmp_path / "rounding.toml"
    config_path.write_text(
        "[memory]\ncontext_window = 41\n",
        encoding="utf-8",
    )

    memory = load_config(config_path).memory

    assert memory.context_window == 41


def test_memory_context_window_does_not_control_context_guard() -> None:
    memory = Config().memory
    memory.context_window = 4

    assert memory.context_window == 4


def test_explicit_base_url_overrides_provider_preset(tmp_path: Path) -> None:
    config_path = tmp_path / "bean.toml"
    config_path.write_text(
        '[llm]\nprovider = "deepseek"\nbase_url = "https://proxy.example/v1"\n',
        encoding="utf-8",
    )

    assert load_config(config_path).llm.base_url == "https://proxy.example/v1"


def test_missing_provider_and_base_url_keep_none(tmp_path: Path) -> None:
    config_path = tmp_path / "bean.toml"
    config_path.write_text("[llm]\n", encoding="utf-8")

    assert load_config(config_path).llm.base_url is None


def test_unset_environment_placeholder_is_preserved(tmp_path: Path) -> None:
    config_path = tmp_path / "bean.toml"
    config_path.write_text(
        '[llm]\napi_key = "${BEAN_MISSING_KEY}"\n', encoding="utf-8"
    )

    assert load_config(config_path).llm.api_key == "${BEAN_MISSING_KEY}"


def test_load_config_rejects_non_toml_file(tmp_path: Path) -> None:
    config_path = tmp_path / "bean.json"
    config_path.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="主配置仅支持 TOML"):
        load_config(config_path)


@pytest.mark.parametrize(
    ("field_name", "value"),
    [("max_concurrent_turns", 0), ("max_queued_turns", -1)],
)
def test_agent_config_rejects_invalid_turn_limits(field_name: str, value: int) -> None:
    values = {"max_concurrent_turns": 5, "max_queued_turns": 20, field_name: value}

    with pytest.raises(ValueError, match=field_name):
        Config().agent.__class__(**values)


def test_config_template_uses_project_runtime_defaults() -> None:
    config = load_config("config.example.toml")

    assert config.llm.model == "deepseek-v4-flash"
    assert config.llm.max_tokens == 8192
    assert config.llm.max_iterations == 40
    assert config.llm.extra_body == {"enable_thinking": True}
    assert config.memory.embedding.model == "text-embedding-v3"
    assert (
        config.memory.embedding.base_url
        == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )

def test_load_config_maps_model_provider_refresh_settings(tmp_path: Path) -> None:
    config_path = tmp_path / "provider.toml"
    config_path.write_text(
        """
[model_provider_config]
enabled = true
remote_url = "https://example.com/builtin-providers.json"
refresh_interval_seconds = 7200
local_check_interval_seconds = 15
""",
        encoding="utf-8",
    )

    loaded = load_config(config_path)

    assert loaded.model_provider_config.remote_url == (
        "https://example.com/builtin-providers.json"
    )
    assert loaded.model_provider_config.refresh_interval_seconds == 7200
    assert loaded.model_provider_config.local_check_interval_seconds == 15
