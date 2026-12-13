"""SSE pub-sub hub and lightweight SQLite data_rev watcher for live Web UI <-> MCP <-> CLI sync."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Any, AsyncIterator


class EventHub:
    """Broadcasts studio events (job_update, job_log, cloud_status, workspace_changed) over SSE."""

    def __init__(self, workspaces_root: Path) -> None:
        self.workspaces_root = Path(workspaces_root)
        self._subscribers: set[asyncio.Queue[tuple[str, dict[str, Any]]]] = set()
        self._rev_cache: dict[str, int] = {}
        self._watcher_task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()

    def publish(self, event_type: str, payload: dict[str, Any]) -> None:
        dead: list[asyncio.Queue[tuple[str, dict[str, Any]]]] = []
        for q in list(self._subscribers):
            try:
                q.put_nowait((event_type, payload))
            except asyncio.QueueFull:
                try:
                    q.get_nowait()
                    q.put_nowait((event_type, payload))
                except Exception:
                    dead.append(q)
        for q in dead:
            self._subscribers.discard(q)

    async def subscribe(self) -> AsyncIterator[str]:
        q: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue(maxsize=200)
        self._subscribers.add(q)
        try:
            yield f"event: connected\ndata: {json.dumps({'ok': True})}\n\n"
            while not self._stop_event.is_set():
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
            return changed
        for sub in self.workspaces_root.iterdir():
            if not sub.is_dir():
                continue
            db_path = sub / "project.db"
            if not db_path.exists():
                continue
            slug = sub.name
            try:
                conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=0.5)
                try:
                    row = conn.execute("SELECT value FROM meta WHERE key = 'data_rev'").fetchone()
                    rev = int(row[0]) if row else 0
                finally:
                    conn.close()
            except Exception:
                continue
            prev = self._rev_cache.get(slug)
            if prev is None:
                self._rev_cache[slug] = rev
            elif rev != prev:
                self._rev_cache[slug] = rev
                changed.append((slug, rev))
        return changed

    async def _watch_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                if self._subscribers:
                    changes = await asyncio.to_thread(self._scan_revs)
                    for slug, rev in changes:
                        self.publish("workspace_changed", {"slug": slug, "data_rev": rev})
            except Exception:
                pass
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=0.5)
            except asyncio.TimeoutError:
                continue

    def start_watcher(self) -> None:
        self._stop_event.clear()
        if self._watcher_task is None or self._watcher_task.done():
            self._watcher_task = asyncio.create_task(self._watch_loop())

    async def stop_watcher(self) -> None:
        self._stop_event.set()
        if self._watcher_task is not None:
            self._watcher_task.cancel()
            try:
                await self._watcher_task
            except asyncio.CancelledError:
                pass
            self._watcher_task = None
