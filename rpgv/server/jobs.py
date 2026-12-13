"""In-memory async job manager with SSE progress streaming, cancellation, and Colab auto-stop guard."""

from __future__ import annotations

import asyncio
import time
import traceback
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from rpgv.server.events import EventHub


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class JobRecord:
    job_id: str
    kind: str
    slug: str = ""
    status: str = "running"  # running | completed | failed | cancelled
    created_at: str = field(default_factory=_utc_now)
    finished_at: str | None = None
    started_monotonic: float = field(default_factory=time.monotonic)
    done: int = 0
    total: int = 0
    succeeded: int = 0
    failed: int = 0
    current_label: str = ""
    result: dict[str, Any] | None = None
    error: str | None = None
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=300))
    recent_items: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=25))
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[None] | None = None

    def to_dict(self, *, include_logs: bool = False) -> dict[str, Any]:
        elapsed = max(0.001, time.monotonic() - self.started_monotonic)
        rate_per_min = round((self.done / elapsed) * 60.0, 1) if self.done > 0 else 0.0
        eta_sec = (
            round(((self.total - self.done) / (self.done / elapsed)), 1)
            if self.done > 0 and self.total > self.done and self.status == "running"
            else 0.0
        )
        data: dict[str, Any] = {
            "job_id": self.job_id,
            "kind": self.kind,
            "slug": self.slug,
            "status": self.status,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
            "done": self.done,
            "total": self.total,
            "succeeded": self.succeeded,
            "failed": self.failed,
            "rate_per_min": rate_per_min,
            "eta_sec": eta_sec,
            "current_label": self.current_label,
            "result": self.result,
            "error": self.error,
            "recent_items": list(self.recent_items),
        }
        if include_logs:
            data["logs"] = list(self.logs)
        return data


class JobContext:
    """Helper passed into background job coroutines to report logs, progress, and recent items."""

    def __init__(self, record: JobRecord, hub: EventHub) -> None:
        self.record = record
        self.hub = hub

    @property
    def cancel_event(self) -> asyncio.Event:
        return self.record.cancel_event

    def log(self, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {message}"
        self.record.logs.append(line)
        self.hub.publish("job_log", {"job_id": self.record.job_id, "line": line})

    def progress(
        self,
        done: int,
        total: int,
        label: str = "",
        *,
        succeeded: int | None = None,
        failed: int | None = None,
    ) -> None:
        self.record.done = done
        self.record.total = total
        if label:
            self.record.current_label = label
        if succeeded is not None:
            self.record.succeeded = succeeded
        if failed is not None:
            self.record.failed = failed
        self.hub.publish("job_update", self.record.to_dict())

    def push_item(self, item: dict[str, Any]) -> None:
        self.record.recent_items.appendleft(item)
        if item.get("ok"):
            self.record.succeeded += 1
        elif item.get("error"):
            self.record.failed += 1


class JobManager:
    def __init__(self, hub: EventHub) -> None:
        self.hub = hub
        self._jobs: dict[str, JobRecord] = {}
        self._order: deque[str] = deque(maxlen=100)

    def list_jobs(self, slug: str | None = None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for jid in reversed(self._order):
            rec = self._jobs.get(jid)
            if not rec:
                continue
            if slug and rec.slug != slug:
                continue
            out.append(rec.to_dict(include_logs=False))
        return out

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        rec = self._jobs.get(job_id)
        return rec.to_dict(include_logs=True) if rec else None

    def cancel_job(self, job_id: str) -> dict[str, Any] | None:
        rec = self._jobs.get(job_id)
        if not rec:
            return None
        rec.cancel_event.set()
        rec.logs.append("[system] Cancellation requested by user...")
        self.hub.publish("job_log", {"job_id": job_id, "line": "[system] Cancellation requested by user..."})
        self.hub.publish("job_update", rec.to_dict())
        return rec.to_dict(include_logs=True)

    def start(
        self,
        *,
        kind: str,
        slug: str,
        runner: Callable[[JobContext], Awaitable[dict[str, Any]]],
    ) -> dict[str, Any]:
        job_id = uuid.uuid4().hex[:12]
        rec = JobRecord(job_id=job_id, kind=kind, slug=slug)
        self._jobs[job_id] = rec
        self._order.append(job_id)
        ctx = JobContext(rec, self.hub)

        async def _wrapper() -> None:
            self.hub.publish("job_update", rec.to_dict())
            try:
                res = await runner(ctx)
                rec.result = res
                if isinstance(res, dict) and res.get("cancelled"):
                    rec.status = "cancelled"
                elif rec.cancel_event.is_set():
                    rec.status = "cancelled"
                else:
                    rec.status = "completed"
                ctx.log(f"Finished ({rec.status}).")
            except asyncio.CancelledError:
                rec.status = "cancelled"
                ctx.log("Job cancelled.")
            except Exception as exc:
                rec.status = "failed"
                rec.error = f"{type(exc).__name__}: {exc}"
                ctx.log(f"ERROR: {rec.error}")
                ctx.log(traceback.format_exc().splitlines()[-1])
            finally:
                rec.finished_at = _utc_now()
                self.hub.publish("job_update", rec.to_dict())
                if slug:
                    self.hub.publish("workspace_changed", {"slug": slug, "job_id": job_id})

        rec.task = asyncio.create_task(_wrapper())
        return rec.to_dict(include_logs=True)

    async def shutdown(self) -> None:
        for rec in list(self._jobs.values()):
            if rec.status == "running":
                rec.cancel_event.set()
                if rec.task and not rec.task.done():
                    rec.task.cancel()
