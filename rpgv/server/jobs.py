"""In-memory async job manager with SSE progress streaming, dedup guards, cancellation, and LRU eviction."""

from __future__ import annotations

import asyncio
import re
import time
import traceback
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from rpgv.server.events import EventHub

_ACTIVE_STATUSES = ("running", "cancelling")
_TERMINAL_STATUSES = ("completed", "failed", "cancelled")

_SENSITIVE_KEYS = frozenset({
    "api_key",
    "apikey",
    "password",
    "passwd",
    "hf_token",
    "auth_token",
    "token",
    "secret",
    "authorization",
    "bearer",
    "x-rpgv-token",
    "x-goog-api-key",
})

_RE_BEARER = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-~+/]+=*", re.IGNORECASE)
_RE_KEY_PARAM = re.compile(r"([?&](?:key|token|api_key)=)[^&\s'\"]+", re.IGNORECASE)
_RE_SK_TOKEN = re.compile(r"\b(sk-[A-Za-z0-9_\-]{12,}|AIza[0-9A-Za-z_\-]{20,}|hf_[A-Za-z0-9]{16,})\b")

GLOBAL_EXCLUSIVE_KINDS = frozenset({
    "cloud_start",
    "cloud_stop",
    "local_tts_start",
    "local_tts_install",
})

_KIND_FAMILY_MAP: dict[str, str] = {
    "unpack": "extract",
    "extract": "extract",
    "assets": "assets",
    "analyze": "analyze",
    "script": "script",
    "cast_generate": "cast_generate",
    "synth": "synth",
    "autodl_synth": "synth",
    "colab_web_synth": "synth",
    "colab_web_import": "synth",
    "kaggle_synth": "synth",
    "kaggle_submit": "synth",
    "kaggle_pull": "synth",
    "kaggle_direct": "director",
    "kaggle_direct_submit": "director",
    "kaggle_direct_pull": "director",
    "cloud_start": "cloud",
    "cloud_stop": "cloud",
    "local_tts_start": "cloud",
    "local_tts_install": "cloud",
}


def kind_family(kind: str) -> str:
    return _KIND_FAMILY_MAP.get(kind, kind)


def redact_text(text: str) -> str:
    if not text:
        return text
    out = _RE_BEARER.sub(r"\1[REDACTED]", text)
    out = _RE_KEY_PARAM.sub(r"\1[REDACTED]", out)
    out = _RE_SK_TOKEN.sub("[REDACTED]", out)
    return out


def scrub_sensitive(obj: Any) -> Any:
    """Recursively strip secrets (e.g. api_key, password, tokens) from stored job results/events."""
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in _SENSITIVE_KEYS:
                if kl == "api_key":
                    cleaned["has_api_key"] = bool(v)
                continue
            cleaned[k] = scrub_sensitive(v)
        return cleaned
    if isinstance(obj, list):
        return [scrub_sensitive(item) for item in obj]
    if isinstance(obj, tuple):
        return [scrub_sensitive(item) for item in obj]
    if isinstance(obj, str):
        return redact_text(obj)
    return obj


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class DuplicateJobError(RuntimeError):
    """Raised when a conflicting job in the same family is already active."""

    def __init__(self, message: str, existing_job: dict[str, Any]) -> None:
        super().__init__(message)
        self.existing_job = existing_job


@dataclass
class JobRecord:
    job_id: str
    kind: str
    slug: str = ""
    status: str = "running"  # running | cancelling | completed | failed | cancelled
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
            if self.done > 0 and self.total > self.done and self.status in _ACTIVE_STATUSES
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

    def is_cancelled(self) -> bool:
        return self.record.cancel_event.is_set()

    def log(self, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        safe_msg = redact_text(str(message))
        line = f"[{ts}] {safe_msg}"
        self.record.logs.append(line)
        self.hub.publish_threadsafe("job_log", {"job_id": self.record.job_id, "line": line})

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
            self.record.current_label = redact_text(str(label))
        if succeeded is not None:
            self.record.succeeded = succeeded
        if failed is not None:
            self.record.failed = failed
        self.hub.publish_threadsafe("job_update", self.record.to_dict())

    def push_item(self, item: dict[str, Any]) -> None:
        safe_item = scrub_sensitive(item)
        self.record.recent_items.appendleft(safe_item)
        if safe_item.get("ok"):
            self.record.succeeded += 1
        elif safe_item.get("error"):
            self.record.failed += 1


class JobManager:
    def __init__(self, hub: EventHub, *, max_terminal_jobs: int = 200) -> None:
        self.hub = hub
        self._max_terminal_jobs = max(1, int(max_terminal_jobs))
        self._jobs: dict[str, JobRecord] = {}
        self._order: deque[str] = deque()

    def _evict_terminal(self) -> None:
        terminal_ids = [
            jid for jid in self._order
            if (rec := self._jobs.get(jid)) is not None and rec.status in _TERMINAL_STATUSES
        ]
        excess = len(terminal_ids) - self._max_terminal_jobs
        if excess <= 0:
            return
        to_drop = set(terminal_ids[:excess])
        for jid in to_drop:
            self._jobs.pop(jid, None)
        self._order = deque(jid for jid in self._order if jid not in to_drop)

    def _find_conflict(self, kind: str, slug: str) -> JobRecord | None:
        fam = kind_family(kind)
        is_global = kind in GLOBAL_EXCLUSIVE_KINDS
        for rec in self._jobs.values():
            if rec.status not in _ACTIVE_STATUSES:
                continue
            if is_global and rec.kind in GLOBAL_EXCLUSIVE_KINDS:
                return rec
            if not is_global and rec.slug == slug and kind_family(rec.kind) == fam:
                return rec
        return None

    def get_running_job(
        self,
        slug: str | None = None,
        *,
        kind: str | None = None,
        family: str | None = None,
    ) -> dict[str, Any] | None:
        for jid in reversed(self._order):
            rec = self._jobs.get(jid)
            if not rec or rec.status not in _ACTIVE_STATUSES:
                continue
            if slug is not None and rec.slug != slug:
                continue
            if kind is not None and rec.kind != kind:
                continue
            if family is not None and kind_family(rec.kind) != family:
                continue
            return rec.to_dict(include_logs=False)
        return None

    def list_jobs(self, slug: str | None = None, *, limit: int = 100) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for jid in reversed(self._order):
            rec = self._jobs.get(jid)
            if not rec:
                continue
            if slug and rec.slug != slug:
                continue
            out.append(rec.to_dict(include_logs=False))
            if len(out) >= limit:
                break
        return out

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        rec = self._jobs.get(job_id)
        return rec.to_dict(include_logs=True) if rec else None

    def cancel_job(self, job_id: str) -> dict[str, Any] | None:
        rec = self._jobs.get(job_id)
        if not rec:
            return None
        if rec.status in _ACTIVE_STATUSES:
            rec.status = "cancelling"
            rec.cancel_event.set()
            line = "[system] Cancellation requested by user..."
            rec.logs.append(line)
            self.hub.publish_threadsafe("job_log", {"job_id": job_id, "line": line})
            self.hub.publish_threadsafe("job_update", rec.to_dict())
        return rec.to_dict(include_logs=True)

    def cancel_active_for_slug(self, slug: str, *, kind: str | None = None) -> list[dict[str, Any]]:
        cancelled: list[dict[str, Any]] = []
        for rec in list(self._jobs.values()):
            if rec.status not in _ACTIVE_STATUSES:
                continue
            if rec.slug != slug:
                continue
            if kind is not None and rec.kind != kind:
                continue
            info = self.cancel_job(rec.job_id)
            if info is not None:
                cancelled.append(info)
        return cancelled

    def start(
        self,
        *,
        kind: str,
        slug: str,
        runner: Callable[[JobContext], Awaitable[dict[str, Any]]],
        allow_duplicate: bool = False,
    ) -> dict[str, Any]:
        if not allow_duplicate:
            conflict = self._find_conflict(kind, slug)
            if conflict is not None:
                scope = "global" if kind in GLOBAL_EXCLUSIVE_KINDS else f"workspace '{slug}'"
                raise DuplicateJobError(
                    f"Job '{conflict.job_id}' ({conflict.kind}) is already {conflict.status} for {scope}.",
                    existing_job=conflict.to_dict(include_logs=False),
                )

        job_id = uuid.uuid4().hex[:12]
        rec = JobRecord(job_id=job_id, kind=kind, slug=slug)
        self._jobs[job_id] = rec
        self._order.append(job_id)
        ctx = JobContext(rec, self.hub)

        async def _wrapper() -> None:
            self.hub.publish_threadsafe("job_update", rec.to_dict())
            try:
                res = await runner(ctx)
                safe_res = scrub_sensitive(res) if isinstance(res, dict) else {"value": scrub_sensitive(res)}
                rec.result = safe_res
                if isinstance(safe_res, dict) and "cancelled" in safe_res:
                    rec.status = "cancelled" if safe_res.get("cancelled") else "completed"
                elif rec.cancel_event.is_set():
                    ctx.log("Cancellation was requested, but runner completed without acknowledging cancel.")
                    rec.status = "completed"
                else:
                    rec.status = "completed"
                ctx.log(f"Finished ({rec.status}).")
            except asyncio.CancelledError:
                rec.status = "cancelled"
                ctx.log("Job cancelled.")
                raise
            except Exception as exc:
                rec.status = "failed"
                rec.error = redact_text(f"{type(exc).__name__}: {exc}")
                ctx.log(f"ERROR: {rec.error}")
                ctx.log(redact_text(traceback.format_exc().splitlines()[-1]))
            finally:
                rec.finished_at = _utc_now()
                self._evict_terminal()
                self.hub.publish_threadsafe("job_update", rec.to_dict())
                if slug:
                    self.hub.publish_threadsafe("workspace_changed", {"slug": slug, "job_id": job_id})

        rec.task = asyncio.create_task(_wrapper())
        return rec.to_dict(include_logs=True)

    async def shutdown(self, *, timeout: float = 5.0) -> None:
        tasks: list[asyncio.Task[None]] = []
        for rec in list(self._jobs.values()):
            if rec.status in _ACTIVE_STATUSES:
                rec.status = "cancelling"
                rec.cancel_event.set()
                if rec.task and not rec.task.done():
                    rec.task.cancel()
                    tasks.append(rec.task)
        if tasks:
            try:
                await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=timeout)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                pass
