import asyncio
import json
from pathlib import Path

import httpx
import pytest

from model_settings.provider_config_runtime import ProviderConfigRuntime


def write_config(path: Path, revision: int, *, model: str = "model-a") -> Path:
    path.write_text(json.dumps({
        "schema_version": 1,
        "revision": revision,
        "templates": [{
            "template_id": "one",
            "name": "One",
            "provider": "one",
            "base_url": "https://one.example/v1",
            "wire_api": "chat_completions",
            "models": [{"model_id": model, "display_name": model}],
        }],
    }, ensure_ascii=False), encoding="utf-8")
    return path


def test_runtime_prepares_active_config_from_bundle(tmp_path: Path) -> None:
    bundled = write_config(tmp_path / "bundled.json", 2)
    active = tmp_path / "runtime" / "active.json"
    runtime = ProviderConfigRuntime(bundled, active)

    config = runtime.prepare()

    assert config.revision == 2
    assert active.exists()
    assert runtime.status()["source"] == "bundled"
    assert runtime.status()["revision"] == 2


@pytest.mark.asyncio
async def test_runtime_detects_local_revision_change_and_notifies(tmp_path: Path) -> None:
    bundled = write_config(tmp_path / "bundled.json", 2)
    active = write_config(tmp_path / "active.json", 2)
    changed: list[int] = []
    runtime = ProviderConfigRuntime(
        bundled,
        active,
        change_callback=lambda event: changed.append(event.revision),
    )
    runtime.prepare()
    write_config(active, 3)

    status = await runtime.check_now(force=True)

    assert status["revision"] == 3
    assert status["source"] == "active"
    assert changed == [3]


@pytest.mark.asyncio
async def test_runtime_downloads_remote_revision_and_uses_etag(tmp_path: Path) -> None:
    bundled = write_config(tmp_path / "bundled.json", 2)
    active = tmp_path / "active.json"
    remote_payload = json.loads(write_config(tmp_path / "remote.json", 3).read_text("utf-8"))
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.headers.get("if-none-match") == '"rev-3"':
            return httpx.Response(304, headers={"etag": '"rev-3"'})
        return httpx.Response(
            200,
            json=remote_payload,
            headers={"etag": '"rev-3"', "last-modified": "Sat, 06 Dec 2026 10:00:00 GMT"},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    changed: list[int] = []
    runtime = ProviderConfigRuntime(
        bundled,
        active,
        remote_url="https://config.example/active.json",
        http_client=client,
        change_callback=lambda event: changed.append(event.revision),
    )
    runtime.prepare()

    first = await runtime.check_now(force=True)
    second = await runtime.check_now(force=True)

    assert first["revision"] == 3
    assert first["source"] == "remote"
    assert second["revision"] == 3
    assert changed == [3]
    assert requests[0].headers.get("if-none-match") is None
    assert requests[1].headers["if-none-match"] == '"rev-3"'
    await client.aclose()


@pytest.mark.asyncio
async def test_runtime_keeps_last_good_config_when_remote_is_invalid(tmp_path: Path) -> None:
    bundled = write_config(tmp_path / "bundled.json", 2)
    active = tmp_path / "active.json"
    client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda _request: httpx.Response(200, json={"schema_version": 1})
    ))
    runtime = ProviderConfigRuntime(
        bundled,
        active,
        remote_url="https://config.example/active.json",
        http_client=client,
    )
    runtime.prepare()

    status = await runtime.check_now(force=True)

    assert status["revision"] == 2
    assert status["error"]
    assert runtime.config_service.load().revision == 2
    await client.aclose()

@pytest.mark.asyncio
async def test_runtime_start_performs_immediate_remote_check(tmp_path: Path) -> None:
    bundled = write_config(tmp_path / "bundled.json", 2)
    remote_payload = json.loads(write_config(tmp_path / "remote.json", 4).read_text("utf-8"))
    client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda _request: httpx.Response(200, json=remote_payload)
    ))
    changed: list[int] = []
    runtime = ProviderConfigRuntime(
        bundled,
        tmp_path / "active.json",
        remote_url="https://config.example/active.json",
        http_client=client,
        local_check_interval_s=1,
        change_callback=lambda event: changed.append(event.revision),
    )

    await runtime.start()
    await runtime.stop()

    assert changed == [4]
    assert runtime.status()["revision"] == 4
    await client.aclose()

@pytest.mark.asyncio
async def test_runtime_restores_last_known_good_after_active_corruption(tmp_path: Path) -> None:
    bundled = write_config(tmp_path / "bundled.json", 2)
    active = write_config(tmp_path / "active.json", 5)
    first = ProviderConfigRuntime(bundled, active)
    assert first.prepare().revision == 5
    active.write_text("not-json", encoding="utf-8")

    restarted = ProviderConfigRuntime(bundled, active)
    restored = restarted.prepare()

    assert restored.revision == 5
    assert restarted.status()["source"] == "lkg"
    assert json.loads(active.read_text(encoding="utf-8"))["revision"] == 5


@pytest.mark.asyncio
async def test_runtime_retries_failed_change_callback(tmp_path: Path) -> None:
    bundled = write_config(tmp_path / "bundled.json", 2)
    active = write_config(tmp_path / "active.json", 2)
    attempts: list[int] = []

    def callback(event) -> None:
        attempts.append(event.revision)
        if len(attempts) == 1:
            raise RuntimeError("sync failed")

    runtime = ProviderConfigRuntime(bundled, active, change_callback=callback)
    runtime.prepare()
    write_config(active, 3)

    first = await runtime.check_now(force=True)
    second = await runtime.check_now(force=True)

    assert first["error"] == "同步模型配置失败: sync failed"
    assert second["error"] is None
    assert attempts == [3, 3]


@pytest.mark.asyncio
async def test_runtime_disabled_does_not_start_periodic_task(tmp_path: Path) -> None:
    bundled = write_config(tmp_path / "bundled.json", 2)
    active = write_config(tmp_path / "active.json", 2)
    changed: list[int] = []
    runtime = ProviderConfigRuntime(
        bundled,
        active,
        enabled=False,
        local_check_interval_s=1,
        change_callback=lambda event: changed.append(event.revision),
    )

    await runtime.start()
    write_config(active, 3)
    await asyncio.sleep(1.1)
    try:
        assert runtime.enabled is False
        assert changed == []
        assert runtime.status()["revision"] == 2
    finally:
        await runtime.stop()

@pytest.mark.asyncio
async def test_runtime_deduplicates_unchanged_local_file(tmp_path: Path) -> None:
    bundled = write_config(tmp_path / "bundled.json", 2)
    active = write_config(tmp_path / "active.json", 2)
    changed: list[int] = []
    runtime = ProviderConfigRuntime(
        bundled, active, change_callback=lambda event: changed.append(event.revision)
    )
    runtime.prepare()

    await runtime.check_now(force=True)
    await runtime.check_now(force=True)

    assert changed == []


@pytest.mark.asyncio
async def test_runtime_remembers_etag_for_unchanged_remote_revision(tmp_path: Path) -> None:
    bundled = write_config(tmp_path / "bundled.json", 2)
    active = write_config(tmp_path / "active.json", 5)
    remote_payload = json.loads(write_config(tmp_path / "remote.json", 5).read_text("utf-8"))
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=remote_payload, headers={"etag": '"rev-5"'})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    runtime = ProviderConfigRuntime(
        bundled,
        active,
        remote_url="https://config.example/active.json",
        http_client=client,
    )
    runtime.prepare()

    await runtime.check_now(force=True)
    await runtime.check_now(force=True)

    assert requests[0].headers.get("if-none-match") is None
    assert requests[1].headers["if-none-match"] == '"rev-5"'
    await client.aclose()


@pytest.mark.asyncio
async def test_runtime_keeps_active_file_when_atomic_replace_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundled = write_config(tmp_path / "bundled.json", 2)
    active = write_config(tmp_path / "active.json", 2)
    remote_payload = json.loads(write_config(tmp_path / "remote.json", 3).read_text("utf-8"))
    client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda _request: httpx.Response(200, json=remote_payload)
    ))
    runtime = ProviderConfigRuntime(
        bundled,
        active,
        remote_url="https://config.example/active.json",
        http_client=client,
    )
    runtime.prepare()
    monkeypatch.setattr("model_settings.provider_config_runtime.os.replace", lambda *_args: (_ for _ in ()).throw(OSError("replace failed")))

    status = await runtime.check_now(force=True)

    assert status["error"]
    assert json.loads(active.read_text(encoding="utf-8"))["revision"] == 2
    await client.aclose()


@pytest.mark.asyncio
async def test_runtime_backoff_defers_remote_retry(tmp_path: Path) -> None:
    bundled = write_config(tmp_path / "bundled.json", 2)
    active = write_config(tmp_path / "active.json", 2)
    clock = [0.0]
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(500)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    runtime = ProviderConfigRuntime(
        bundled,
        active,
        remote_url="https://config.example/active.json",
        refresh_interval_s=60,
        http_client=client,
        now=lambda: clock[0],
    )
    runtime.prepare()

    await runtime.check_now(force=True)
    await runtime.check_now()
    clock[0] = 61
    await runtime.check_now()

    assert len(requests) == 2
    await client.aclose()

@pytest.mark.asyncio
async def test_304_repairs_corrupt_active_file_from_lkg(tmp_path: Path) -> None:
    bundled = write_config(tmp_path / "bundled.json", 2)
    active = write_config(tmp_path / "active.json", 5)
    remote_payload = json.loads(write_config(tmp_path / "remote.json", 5).read_text("utf-8"))
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(200, json=remote_payload, headers={"etag": '"rev-5"'})
        return httpx.Response(304, headers={"etag": '"rev-5"'})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    runtime = ProviderConfigRuntime(
        bundled,
        active,
        remote_url="https://config.example/active.json",
        http_client=client,
    )
    runtime.prepare()
    await runtime.check_now(force=True)
    active.write_text("not-json", encoding="utf-8")

    status = await runtime.check_now(force=True)

    assert status["error"] is None
    assert json.loads(active.read_text(encoding="utf-8"))["revision"] == 5
    await client.aclose()
