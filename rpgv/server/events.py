"""SSE pub-sub hub and lightweight SQLite data_rev watcher for live Web UI <-> MCP <-> CLI sync."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, AsyncIterator
from urllib.parse import quote

logger = logging.getLogger(__name__)


def _sqlite_ro_uri(db_path: Path) -> str:
    """Build a properly URI-escaped read-only SQLite URI (handles ?, #, %, spaces)."""
    posix = db_path.resolve().as_posix()
    escaped = quote(posix, safe="/:")
    if not escaped.startswith("/"):
        escaped = "/" + escaped
    return f"file:{escaped}?mode=ro"


class EventHub:
    """Broadcasts studio events (job_update, job_log, cloud_status, workspace_changed) over SSE."""

    def __init__(self, workspaces_root: Path, *, max_queue_size: int = 200) -> None:
        self.workspaces_root = Path(workspaces_root)
        self._max_queue_size = max(1, int(max_queue_size))
        self._subscribers: set[asyncio.Queue[tuple[str, dict[str, Any]]]] = set()
        self._rev_cache: dict[str, int] = {}
        self._watcher_task: asyncio.Task[None] | None = None
        self._stop_event: asyncio.Event | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._last_error_log: dict[str, float] = {}
        self._error_log_interval_sec: float = 30.0

    def _capture_loop(self) -> asyncio.AbstractEventLoop | None:
        try:
            running = asyncio.get_running_loop()
            self._loop = running
            return running
        except RuntimeError:
            return self._loop

    def _ensure_stop_event(self) -> asyncio.Event:
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if self._stop_event is None or (running is not None and self._loop is not None and running is not self._loop):
            self._stop_event = asyncio.Event()
            if running is not None:
                self._loop = running
                self._watcher_task = None
        return self._stop_event

    def _log_rate_limited(self, key: str, message: str, *args: Any) -> None:
        now = time.monotonic()
        last = self._last_error_log.get(key, 0.0)
        if now - last >= self._error_log_interval_sec:
            self._last_error_log[key] = now
            logger.warning(message, *args)

    def _enqueue_on_loop(self, q: asyncio.Queue[tuple[str, dict[str, Any]]], event_type: str, payload: dict[str, Any]) -> bool:
        """Enqueue an event onto a subscriber queue, dropping job_log entries before state events."""
        try:
            q.put_nowait((event_type, payload))
            return True
        except asyncio.QueueFull:
            if event_type == "job_log":
                return True
            # Drop the oldest job_log entry first to preserve state events.
            buffer: list[tuple[str, dict[str, Any]]] = []
            dropped_log = False
            while not q.empty():
                try:
                    item = q.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if not dropped_log and item[0] == "job_log":
                    dropped_log = True
                    continue
                buffer.append(item)
            if not dropped_log and buffer:
                # No job_log available to drop; drop the oldest event.
                buffer.pop(0)
            for item in buffer:
                try:
                    q.put_nowait(item)
                except asyncio.QueueFull:
                    break
            try:
                q.put_nowait((event_type, payload))
                return True
            except Exception:
                return False

    def _publish_on_loop(self, event_type: str, payload: dict[str, Any]) -> None:
        dead: list[asyncio.Queue[tuple[str, dict[str, Any]]]] = []
        for q in list(self._subscribers):
            if not self._enqueue_on_loop(q, event_type, payload):
                dead.append(q)
        for q in dead:
            self._subscribers.discard(q)

    def publish_threadsafe(self, event_type: str, payload: dict[str, Any]) -> None:
        """Publish an event safely from either the event loop thread or any worker thread."""
        loop = self._loop
        try:
            running = asyncio.get_running_loop()
            self._loop = running
            if loop is None or running is loop or running is self._loop:
                self._publish_on_loop(event_type, payload)
                return
        except RuntimeError:
            pass

        if loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(self._publish_on_loop, event_type, payload)
        except RuntimeError:
            # Event loop closed between check and scheduling.
            pass

    def publish(self, event_type: str, payload: dict[str, Any]) -> None:
        self.publish_threadsafe(event_type, payload)

    async def subscribe(self) -> AsyncIterator[str]:
        self._capture_loop()
        stop_event = self._ensure_stop_event()
        q: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue(maxsize=self._max_queue_size)
        self._subscribers.add(q)
        try:
            yield f"event: connected\ndata: {json.dumps({'ok': True})}\n\n"
            while not stop_event.is_set():
                try:
                    ev_type, payload = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield f"event: {ev_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            self._subscribers.discard(q)

    def _scan_revs(self) -> list[tuple[str, int]]:
        changed: list[tuple[str, int]] = []
        if not self.workspaces_root.exists():
            self._rev_cache.clear()
            return changed

        seen_slugs: set[str] = set()
        try:
            entries = list(self.workspaces_root.iterdir())
        except Exception as exc:
            self._log_rate_limited("iterdir", "EventHub failed scanning workspaces_root: %s", exc)
            return changed

        for sub in entries:
            if not sub.is_dir():
                continue
            db_path = sub / "project.db"
            if not db_path.exists():
                continue
            slug = sub.name
            seen_slugs.add(slug)
            try:
                uri = _sqlite_ro_uri(db_path)
                conn = sqlite3.connect(uri, uri=True, timeout=0.5)
                try:
                    row = conn.execute("SELECT value FROM meta WHERE key = 'data_rev'").fetchone()
                    rev = int(row[0]) if row else 0
                finally:
                    conn.close()
            except Exception as exc:
                self._log_rate_limited(f"db:{slug}", "EventHub watcher failed reading %s: %s", slug, exc)
                continue
            prev = self._rev_cache.get(slug)
            if prev is None:
                self._rev_cache[slug] = rev
            elif rev != prev:
                self._rev_cache[slug] = rev
                changed.append((slug, rev))

        # Prune workspaces that no longer exist.
        for stale in list(self._rev_cache.keys()):
            if stale not in seen_slugs:
                self._rev_cache.pop(stale, None)
        return changed

    async def _watch_loop(self) -> None:
        stop_event = self._ensure_stop_event()
        while not stop_event.is_set():
            try:
                if self._subscribers:
                    changes = await asyncio.to_thread(self._scan_revs)
                    for slug, rev in changes:
                        self._publish_on_loop("workspace_changed", {"slug": slug, "data_rev": rev})
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._log_rate_limited("watch_loop", "EventHub watch loop error: %s", exc)
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=0.5)
            except asyncio.TimeoutError:
                continue

    def start_watcher(self) -> None:
        prev_loop = self._loop
        running = self._capture_loop()
        if running is not None and prev_loop is not None and running is not prev_loop:
            self._watcher_task = None
            self._stop_event = asyncio.Event()
        elif self._watcher_task is not None and running is not None and self._watcher_task.get_loop() is not running:
            self._watcher_task = None
            self._stop_event = asyncio.Event()
        stop_event = self._ensure_stop_event()
        stop_event.clear()
        if self._watcher_task is None or self._watcher_task.done():
            self._stop_event = asyncio.Event()
            self._watcher_task = asyncio.create_task(self._watch_loop())

    async def stop_watcher(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        if self._watcher_task is not None:
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is None or self._watcher_task.get_loop() is running:
                self._watcher_task.cancel()
                try:
                    await self._watcher_task
                except asyncio.CancelledError:
                    pass
            self._watcher_task = None
