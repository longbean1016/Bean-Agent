"""版本化供应商配置的本地与静态远端刷新运行时。"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import tempfile
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from model_settings.models import utc_now
from model_settings.provider_config import (
    ProviderConfig,
    ProviderConfigError,
    ProviderConfigService,
    parse_provider_config_payload,
)


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ProviderConfigChangeEvent:
    revision: int
    source: str
    config: ProviderConfig


ProviderConfigChangeCallback = Callable[
    [ProviderConfigChangeEvent], Awaitable[None] | None
]


@dataclass(slots=True)
class ProviderConfigRuntimeStatus:
    revision: int = 0
    source: str = "bundled"
    active_path: str = ""
    remote_url: str = ""
    checked_at: str | None = None
    error: str | None = None
    etag: str | None = None
    last_modified: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "revision": self.revision,
            "source": self.source,
            "active_path": self.active_path,
            "remote_url": self.remote_url,
            "checked_at": self.checked_at,
            "error": self.error,
            "etag": self.etag,
            "last_modified": self.last_modified,
        }


class ProviderConfigRuntime:
    """负责配置来源、刷新调度和变化通知，不承担模型合并语义。"""

    def __init__(
        self,
        bundled_path: str | Path,
        active_path: str | Path,
        *,
        enabled: bool = True,
        remote_url: str = "",
        refresh_interval_s: int = 21600,
        local_check_interval_s: int = 30,
        http_client: httpx.AsyncClient | None = None,
        change_callback: ProviderConfigChangeCallback | None = None,
        now: Callable[[], float] = time.monotonic,
    ) -> None:
        self.bundled_path = Path(bundled_path).expanduser().resolve()
        self.active_path = Path(active_path).expanduser().resolve()
        self.lkg_path = self.active_path.with_name(
            f"{self.active_path.stem}.lkg{self.active_path.suffix}"
        )
        self.enabled = bool(enabled)
        self.remote_url = str(remote_url or "").strip()
        parsed = urlparse(self.remote_url) if self.remote_url else None
        if parsed is not None and parsed.scheme not in {"http", "https"}:
            raise ValueError("供应商配置远端 URL 必须是 HTTP/HTTPS")
        self.refresh_interval_s = max(1, int(refresh_interval_s))
        self.local_check_interval_s = max(1, int(local_check_interval_s))
        self._client = http_client
        self._owns_client = http_client is None
        self._change_callback = change_callback
        self._now = now
        self._task: asyncio.Task[None] | None = None
        self._stopped = False
        self._next_remote_at = 0.0
        self._synced_revision = 0
        self._local_signature: tuple[int, int] | None = None
        self._status = ProviderConfigRuntimeStatus(
            active_path=str(self.active_path), remote_url=self.remote_url
        )
        self.config_service = ProviderConfigService(self.active_path)

    def set_change_callback(self, callback: ProviderConfigChangeCallback | None) -> None:
        self._change_callback = callback

    def prepare(self) -> ProviderConfig:
        """同步准备 Active 配置，保证构造模型服务前已有有效事实源。"""

        self.active_path.parent.mkdir(parents=True, exist_ok=True)
        if self.active_path.exists():
            try:
                config = self._load_file(self.active_path)
            except Exception as error:
                self._status.error = str(error)
                logger.warning("Active 供应商配置无效: %s", error)
                config = self._restore_last_good()
            else:
                self._write_lkg(self.active_path)
                self._remember(config, source="active")
                self._synced_revision = config.revision
                self._capture_local_signature()
                return config
        else:
            config = self._restore_last_good()
        self._remember(config, source=self._status.source)
        self._synced_revision = config.revision
        self._capture_local_signature()
        return config

    async def start(self) -> None:
        if self._task is not None or self._stopped:
            return
        self.prepare()
        if not self.enabled:
            return
        try:
            await self.check_now(force=True)
        except Exception:
            logger.exception("启动时检查供应商配置失败")
        self._task = asyncio.create_task(self._run(), name="provider-config-runtime")

    async def stop(self) -> None:
        self._stopped = True
        task = self._task
        self._task = None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    def status(self) -> dict[str, Any]:
        return self._status.to_dict()

    async def check_now(self, *, force: bool = False) -> dict[str, Any]:
        self._status.checked_at = utc_now()
        self._check_local()
        remote_due = bool(self.remote_url) and (
            force or self._now() >= self._next_remote_at
        )
        if remote_due:
            await self._check_remote()
        await self._notify_current_if_needed()
        return self.status()

    def _check_local(self) -> None:
        try:
            stat = self.active_path.stat()
            signature = (stat.st_mtime_ns, stat.st_size)
            if signature == self._local_signature:
                return
            config = self._load_file(self.active_path)
        except Exception as error:
            self._status.error = str(error)
            self._capture_local_signature()
            return
        self._write_lkg(self.active_path)
        self._local_signature = signature
        self._remember(config, source="active")

    async def _check_remote(self) -> None:
        client = self._client or httpx.AsyncClient()
        self._client = client
        headers: dict[str, str] = {}
        if self._status.etag:
            headers["If-None-Match"] = self._status.etag
        if self._status.last_modified:
            headers["If-Modified-Since"] = self._status.last_modified
        try:
            response = await client.get(self.remote_url, headers=headers, timeout=25.0)
            if response.status_code == 304:
                self._repair_active_if_needed()
                self._next_remote_at = self._now() + self.refresh_interval_s
                return
            response.raise_for_status()
            if len(response.content) > 8 * 1024 * 1024:
                raise ProviderConfigError("远端供应商配置过大")
            payload = response.json()
            config = parse_provider_config_payload(payload)
            # 200 响应即使 revision 未变化也要保存验证器，下一轮才能走 304。
            self._status.etag = response.headers.get("etag")
            self._status.last_modified = response.headers.get("last-modified")
            self._next_remote_at = self._now() + self.refresh_interval_s
            if config.revision <= self._status.revision:
                self._repair_active_if_needed()
                return
            self._write_lkg(self.active_path)
            serialized = json.dumps(payload, ensure_ascii=False, indent=2) + chr(10)
            self._write_atomic(serialized.encode("utf-8"))
            loaded = self._load_file(self.active_path)
            self._capture_local_signature()
            self._remember(loaded, source="remote")
        except Exception as error:
            self._status.error = str(error)
            self._next_remote_at = self._now() + min(300, self.refresh_interval_s)
            logger.warning("供应商配置远端检查失败: %s", error)

    def _restore_last_good(self) -> ProviderConfig:
        # 恢复顺序固定为 LKG -> bundled：LKG 保留最近一次已验证版本，
        # bundled 只作为首次启动或双重损坏时的最终兜底。
        for path, source in ((self.lkg_path, "lkg"), (self.bundled_path, "bundled")):
            if not path.exists():
                continue
            try:
                config = self._load_file(path)
            except Exception:
                continue
            self._write_atomic(path.read_bytes())
            self._status.source = source
            self._status.error = None
            return config
        raise ProviderConfigError("没有可用的供应商配置")

    def _repair_active_if_needed(self) -> None:
        try:
            self._load_file(self.active_path)
        except Exception:
            # 304 只说明远端没变，不代表本地 Active 仍完整；此时必须用 LKG 修复，
            # 否则会把本地损坏误报成健康状态。
            self._restore_last_good()
            self._capture_local_signature()
        else:
            self._status.error = None

    def _load_file(self, path: Path) -> ProviderConfig:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return parse_provider_config_payload(payload)

    def _write_lkg(self, path: Path) -> None:
        if not path.exists():
            return
        try:
            self._load_file(path)
        except Exception:
            return
        self._write_atomic(path.read_bytes(), target=self.lkg_path)

    def _write_atomic(self, content: bytes, *, target: Path | None = None) -> None:
        destination = target or self.active_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
        )
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            # 先写临时文件并落盘，再原子替换；失败时原 Active/LKG 保持不变。
            os.replace(temporary, destination)
        except Exception:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise

    async def _notify_current_if_needed(self) -> None:
        if self._status.revision == self._synced_revision:
            return
        callback = self._change_callback
        if callback is None:
            self._synced_revision = self._status.revision
            return
        event = ProviderConfigChangeEvent(
            revision=self._status.revision,
            source=self._status.source,
            config=self.config_service.load(),
        )
        try:
            result = callback(event)
            if inspect.isawaitable(result):
                await result
        except Exception as error:
            # 回调失败不能把 revision 标记为已消费；下一轮会继续重试同一事件。
            self._status.error = f"同步模型配置失败: {error}"
            return
        self._synced_revision = event.revision
        self._status.error = None

    async def _run(self) -> None:
        while not self._stopped:
            await asyncio.sleep(self.local_check_interval_s)
            if self._stopped:
                return
            try:
                await self.check_now()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("供应商配置周期检查失败")

    def _capture_local_signature(self) -> None:
        try:
            stat = self.active_path.stat()
        except OSError:
            self._local_signature = None
        else:
            self._local_signature = (stat.st_mtime_ns, stat.st_size)

    def _remember(self, config: ProviderConfig, *, source: str) -> None:
        self._status.revision = config.revision
        self._status.source = source
        self._status.error = None


__all__ = [
    "ProviderConfigChangeCallback",
    "ProviderConfigChangeEvent",
    "ProviderConfigRuntime",
    "ProviderConfigRuntimeStatus",
]
