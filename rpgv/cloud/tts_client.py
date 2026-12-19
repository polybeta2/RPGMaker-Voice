"""Async HTTP client for Aratako/Irodori-TTS-Server and batch synthesis orchestrator."""

from __future__ import annotations

import asyncio
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import httpx

from rpgv.cloud.audio_post import check_audio_quality, generate_mock_ogg, process_wav_to_ogg
from rpgv.config import CastEntry, load_cast_entries, save_cast_entries
from rpgv.db import ProjectDB


def _is_loopback_url(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").strip().lower()
    except Exception:
        return False
    return host in ("127.0.0.1", "localhost", "::1", "0.0.0.0")


def _encode_m4a_atomic(src_ogg: Path, out_m4a: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found in PATH. Please install ffmpeg.")
    out_m4a.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".m4a", dir=str(out_m4a.parent))
    os.close(fd)
    tmp_m4a = Path(tmp_name)
    try:
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(src_ogg),
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                str(tmp_m4a),
            ],
            check=True,
        )
        os.replace(tmp_m4a, out_m4a)
    finally:
        tmp_m4a.unlink(missing_ok=True)


def _process_and_stage_audio(tmp_in: Path, out_ogg: Path, *, also_m4a: bool = False) -> tuple[Path, int, float]:
    """Encode audio into a staged temp OGG in `out_ogg.parent` so quality gate runs BEFORE publishing."""
    out_ogg = Path(out_ogg)
    out_ogg.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".stage_", suffix=".ogg", dir=str(out_ogg.parent))
    os.close(fd)
    staged_ogg = Path(tmp_name)
    try:
        dur_ms, max_db = process_wav_to_ogg(tmp_in, staged_ogg, also_m4a=False)
        return staged_ogg, dur_ms, max_db
    except BaseException:
        staged_ogg.unlink(missing_ok=True)
        raise


def _publish_staged_audio(staged_ogg: Path, out_ogg: Path, *, also_m4a: bool = False) -> None:
    """Publish M4A (if requested) and atomically replace `out_ogg` last so paired files stay consistent."""
    try:
        if also_m4a:
            _encode_m4a_atomic(staged_ogg, out_ogg.with_suffix(".m4a"))
        os.replace(staged_ogg, out_ogg)
    finally:
        staged_ogg.unlink(missing_ok=True)


def _build_async_client(
    base_url: str,
    headers: dict[str, str],
    timeout: httpx.Timeout,
    transport: httpx.AsyncBaseTransport | None,
) -> httpx.AsyncClient:
    trust_env = not _is_loopback_url(base_url)
    try:
        return httpx.AsyncClient(
            base_url=base_url,
            headers=headers,
            timeout=timeout,
            transport=transport,
            trust_env=trust_env,
        )
    except httpx.InvalidURL as exc:
        if not trust_env:
            raise
        print(
            f"[warn] httpx failed parsing proxy env ({exc}); falling back to trust_env=False for {base_url}",
            file=sys.stderr,
            flush=True,
        )
        return httpx.AsyncClient(
            base_url=base_url,
            headers=headers,
            timeout=timeout,
            transport=transport,
            trust_env=False,
        )


class IrodoriTTSClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        timeout: float = 240.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        headers = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = _build_async_client(
            self.base_url,
            headers,
            httpx.Timeout(timeout, connect=30.0),
            transport,
        )

    async def __aenter__(self) -> "IrodoriTTSClient":
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()

    async def close(self) -> None:
        await self._client.aclose()

    async def health(self) -> dict[str, Any]:
        resp = await self._client.get("/health")
        resp.raise_for_status()
        return resp.json()

    async def upload_voice(self, voice_id: str, wav_path: Path) -> dict[str, Any]:
        wav_bytes = Path(wav_path).read_bytes()
        files = {"file": (Path(wav_path).name, wav_bytes, "audio/wav")}
        data = {"voice_id": voice_id}
        resp = await self._client.post("/v1/audio/voices", data=data, files=files)
        if resp.status_code == 409:
            # Already uploaded in this session -> replace via PUT
            resp = await self._client.put(f"/v1/audio/voices/{voice_id}", files=files)
        resp.raise_for_status()
        return resp.json()

    async def synthesize(
        self,
        *,
        text: str,
        voice: str = "none",
        voice_caption: str = "",
        style_caption: str = "",
        seed: int | None = None,
        response_format: str = "wav",
        num_steps: int | None = None,
        speed: float | None = None,
    ) -> bytes:
        irodori: dict[str, Any] = {}
        if voice_caption and voice == "none":
            irodori["voice_caption"] = voice_caption
        if style_caption:
            irodori["style_caption"] = style_caption
        if seed is not None:
            irodori["seed"] = int(seed)
        if num_steps is not None:
            irodori["num_steps"] = int(num_steps)

        payload: dict[str, Any] = {
            "model": "irodori-tts",
            "input": text,
            "voice": voice,
            "response_format": response_format,
        }
        if speed is not None:
            payload["speed"] = float(speed)
        if irodori:
            payload["irodori"] = irodori

        resp = await self._client.post("/v1/audio/speech", json=payload)
        resp.raise_for_status()
        return resp.content


async def run_cast_generation(
    client: IrodoriTTSClient,
    cast_path: Path,
    workspace_dir: Path,
    *,
    extra_clients: list[IrodoriTTSClient] | None = None,
    db: ProjectDB | None = None,
    candidates: int = 2,
    speaker_filter: str | None = None,
    speaker_ids: set[str] | None = None,
    auto_lock_first: bool = False,
    force: bool = False,
    seed_override: int | None = None,
    concurrency: int = 8,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, int]:
    """Generate reference voice candidates via v5-Small voice_caption across 1+ GPU clients with incremental checkpoints."""
    entries = load_cast_entries(cast_path)
    cast_dir = workspace_dir / "cast"
    cast_dir.mkdir(parents=True, exist_ok=True)
    generated = 0
    skipped = 0
    failed = 0

    tasks: list[tuple[Any, int, Path, str]] = []
    target_entries: list[tuple[Any, str]] = []

    for entry in entries:
        if not entry.enabled and not speaker_filter:
            skipped += 1
            continue
        if speaker_filter and entry.speaker_id != speaker_filter:
            continue
        if speaker_ids is not None and entry.speaker_id not in speaker_ids:
            skipped += 1
            continue
        if not force and entry.ref_audio_path and (workspace_dir / entry.ref_audio_path).exists():
            skipped += 1
            continue
        if not entry.voice_caption.strip():
            skipped += 1
            continue

        sample_text = entry.sample_text.strip() or "こんにちは。今日はいい天気ですね。一緒に頑張りましょう！"
        cand_dir = cast_dir / "candidates" / entry.speaker_id
        cand_dir.mkdir(parents=True, exist_ok=True)
        target_entries.append((entry, sample_text))

        for idx in range(1, candidates + 1):
            out_wav = cand_dir / f"cand_{idx}.wav"
            if not force and out_wav.exists() and out_wav.stat().st_size > 1024:
                skipped += 1
                continue
            tasks.append((entry, idx, out_wav, sample_text))

    all_clients = [client, *(extra_clients or [])]
    total_tasks = len(tasks)
    queue: asyncio.Queue[tuple[Any, int, Path, str] | None] = asyncio.Queue()
    for t in tasks:
        queue.put_nowait(t)
    workers_per_client = max(1, concurrency)
    for _ in range(len(all_clients) * workers_per_client):
        queue.put_nowait(None)

    def _lock_entry(entry: Any, sample_text: str) -> None:
        cand_1 = cast_dir / "candidates" / entry.speaker_id / "cand_1.wav"
        if cand_1.exists() and cand_1.stat().st_size > 1024:
            locked = cast_dir / f"{entry.speaker_id}.wav"
            locked.write_bytes(cand_1.read_bytes())
            entry.ref_audio_path = f"cast/{entry.speaker_id}.wav"
            entry.ref_text = sample_text
            if db is not None:
                db.update_speaker_cast(
                    entry.speaker_id,
                    ref_audio_path=entry.ref_audio_path,
                    ref_text=entry.ref_text,
                )

    async def _worker(c_idx: int, cli: IrodoriTTSClient) -> None:
        nonlocal generated, failed
        while True:
            item = await queue.get()
            if item is None:
                queue.task_done()
                return
            entry, idx, out_wav, sample_text = item
            seed = (seed_override + idx - 1) if seed_override is not None else random.randint(1000, 999999)
            ok = False
            last_err = ""
            # Try assigned client first, then fail over to another client if available
            attempt_clients = [cli] + [c for j, c in enumerate(all_clients) if j != c_idx] + [cli]
            for att_cli in attempt_clients[:3]:
                try:
                    wav_bytes = await att_cli.synthesize(
                        text=sample_text,
                        voice="none",
                        voice_caption=entry.voice_caption,
                        style_caption="自然で聞き取りやすい話し方。",
                        seed=seed,
                        response_format="wav",
                    )
                    if wav_bytes and len(wav_bytes) > 1024:
                        out_wav.write_bytes(wav_bytes)
                        generated += 1
                        ok = True
                        if auto_lock_first and idx == 1:
                            _lock_entry(entry, sample_text)
                        if generated % 25 == 0:
                            save_cast_entries(entries, cast_path)
                        if on_progress:
                            on_progress(
                                f"[{generated + failed}/{total_tasks}] gpu{c_idx + 1} cast {entry.speaker_id} cand_{idx} ({len(wav_bytes) // 1024} KB)"
                            )
                        break
                    last_err = "short_wav"
                except Exception as exc:
                    last_err = type(exc).__name__
                    await asyncio.sleep(1.0)
            if not ok:
                failed += 1
                if on_progress:
                    on_progress(f"[{generated + failed}/{total_tasks}] gpu{c_idx + 1} cast {entry.speaker_id} cand_{idx} FAILED ({last_err})")
            queue.task_done()

    if tasks:
        await asyncio.gather(
            *(_worker(ci, cli) for ci, cli in enumerate(all_clients) for _ in range(workers_per_client))
        )

    if auto_lock_first:
        for entry, sample_text in target_entries:
            if not entry.ref_audio_path or not (workspace_dir / entry.ref_audio_path).exists():
                _lock_entry(entry, sample_text)

    save_cast_entries(entries, cast_path)
    return {"generated": generated, "skipped": skipped, "failed": failed}


async def run_batch_synthesis(
    db: ProjectDB,
    workspace_dir: Path,
    client: IrodoriTTSClient | None,
    *,
    extra_clients: list[IrodoriTTSClient] | None = None,
    dry_run: bool = False,
    concurrency: int = 24,
    ffmpeg_concurrency: int = 6,
    response_format: str = "flac",
    limit: int | None = None,
    speaker_filter: str | None = None,
    file_filter: str | None = None,
    tier_filter: str | None = None,
    scene_filter: str = "all",
    require_locked_voice: bool = False,
    also_m4a: bool = False,
    model_label: str = "v5-Small-MF",
    gpu_label: str = "L4",
    max_retries: int = 2,
    cancel_event: asyncio.Event | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
    on_item_done: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Synthesize all pending deduplicated lines across 1+ GPU clients with lazy voice upload, work-stealing, quality gate, and SQLite checkpoints."""
    groups = db.get_pending_synth_groups(
        limit=limit,
        speaker_filter=speaker_filter,
        file_filter=file_filter,
        tier_filter=tier_filter,
        scene_filter=scene_filter,
        require_locked_voice=require_locked_voice,
    )
    total = len(groups)
    if total == 0:
        return {"total": 0, "succeeded": 0, "failed": 0, "total_audio_ms": 0, "cancelled": False}

    speakers_map = {s["speaker_id"]: s for s in db.get_speakers(enabled_only=False)}
    audio_root = workspace_dir / "audio"
    audio_root.mkdir(parents=True, exist_ok=True)

    all_clients: list[IrodoriTTSClient] = []
    if not dry_run:
        if client is None:
            raise ValueError("Live synthesis requires an active IrodoriTTSClient.")
        all_clients = [client, *(extra_clients or [])]

    run_id = db.start_run(
        phase="synth",
        model_name="mock" if dry_run else model_label,
        gpu_type="mock" if dry_run else f"{gpu_label}x{len(all_clients)}",
    )

    # Lazy per-(client, speaker_id) reference voice upload with per-key Lock (avoids 1,300+ upfront upload stall)
    uploaded_by_client: list[set[str]] = [set() for _ in range(max(1, len(all_clients)))]
    upload_locks: dict[tuple[int, str], asyncio.Lock] = {}

    async def _ensure_voice(c_idx: int, cli: IrodoriTTSClient, sid: str) -> str:
        if sid in uploaded_by_client[c_idx]:
            return sid
        sp = speakers_map.get(sid)
        if not sp or not sp.get("ref_audio_path"):
            return "none"
        ref_file = workspace_dir / sp["ref_audio_path"]
        if not ref_file.exists():
            return "none"
        lock = upload_locks.setdefault((c_idx, sid), asyncio.Lock())
        async with lock:
            if sid in uploaded_by_client[c_idx]:
                return sid
            await cli.upload_voice(sid, ref_file)
            uploaded_by_client[c_idx].add(sid)
            return sid

    ffmpeg_sem = asyncio.Semaphore(max(2, ffmpeg_concurrency))
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    for g in groups:
        queue.put_nowait(g)

    n_clients = 1 if dry_run else len(all_clients)
    workers_per_client = max(1, concurrency)
    for _ in range(n_clients * workers_per_client):
        queue.put_nowait(None)

    succeeded = 0
    failed = 0
    completed = 0
    total_audio_ms = 0
    cancelled = False
    consec_net_err = [0 for _ in range(n_clients)]

    async def _process_group(c_idx: int, group: dict[str, Any]) -> None:
        nonlocal succeeded, failed, completed, total_audio_ms, cancelled
        if cancel_event and cancel_event.is_set():
            cancelled = True
            return
        dedup_key = group["dedup_key"]
        sid = group["speaker_id"] or "narrator"
        tts_text = group["tts_text"]
        style_caption = group["style_caption"] or ""
        relpath = f"{sid}/{dedup_key}.ogg"
        out_ogg = audio_root / relpath

        item_info: dict[str, Any] = {
            "dedup_key": dedup_key,
            "speaker_id": sid,
            "tts_text": tts_text,
            "audio_relpath": relpath,
            "ok": False,
            "duration_ms": 0,
            "error": "",
        }
        try:
            if dry_run:
                async with ffmpeg_sem:
                    dur_ms = await asyncio.to_thread(
                        generate_mock_ogg, out_ogg, duration_sec=0.4, also_m4a=also_m4a
                    )
                db.mark_dedup_done(dedup_key, relpath, dur_ms, "mock")
                succeeded += 1
                total_audio_ms += dur_ms
                item_info["ok"] = True
                item_info["duration_ms"] = dur_ms
            else:
                sp = speakers_map.get(sid) or {}
                last_err = "unknown"
                ok = False
                for attempt in range(max_retries + 1):
                    if cancel_event and cancel_event.is_set():
                        cancelled = True
                        return
                    # Pick assigned client on attempt 0 (unless degraded while another GPU is healthy); fail over on retries
                    use_cidx = (c_idx + attempt) % len(all_clients)
                    if (
                        len(all_clients) > 1
                        and consec_net_err[use_cidx] >= 15
                    ):
                        healthy = [j for j in range(len(all_clients)) if consec_net_err[j] < 10]
                        if healthy:
                            use_cidx = healthy[attempt % len(healthy)]
                    cli = all_clients[use_cidx]
                    try:
                        use_voice = await _ensure_voice(use_cidx, cli, sid)
                        voice_caption = "" if use_voice != "none" else (sp.get("voice_caption") or "")
                        seed = random.randint(1000, 9_999_999)
                        audio_bytes = await cli.synthesize(
                            text=tts_text,
                            voice=use_voice,
                            voice_caption=voice_caption,
                            style_caption=style_caption,
                            seed=seed,
                            response_format=response_format,
                        )
                        consec_net_err[use_cidx] = 0
                    except Exception as net_exc:
                        consec_net_err[use_cidx] += 1
                        last_err = f"gpu{use_cidx + 1}:{type(net_exc).__name__}"
                        await asyncio.sleep(min(4.0, 0.7 * (attempt + 1)))
                        continue

                    if not audio_bytes:
                        last_err = "empty_response"
                        continue
                    ext = f".{response_format.lstrip('.')}"
                    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
                        tf.write(audio_bytes)
                        tmp_in = Path(tf.name)
                    try:
                        async with ffmpeg_sem:
                            staged_ogg, dur_ms, max_db = await asyncio.to_thread(
                                _process_and_stage_audio, tmp_in, out_ogg, also_m4a=also_m4a
                            )
                    finally:
                        tmp_in.unlink(missing_ok=True)

                    qg_err = check_audio_quality(tts_text, dur_ms, max_db)
                    if qg_err is None:
                        async with ffmpeg_sem:
                            await asyncio.to_thread(
                                _publish_staged_audio, staged_ogg, out_ogg, also_m4a=also_m4a
                            )
                        db.mark_dedup_done(dedup_key, relpath, dur_ms, model_label)
                        succeeded += 1
                        total_audio_ms += dur_ms
                        item_info["ok"] = True
                        item_info["duration_ms"] = dur_ms
                        ok = True
                        break
                    staged_ogg.unlink(missing_ok=True)
                    last_err = f"quality_gate:{qg_err}(dur={dur_ms}ms,db={max_db:.1f})"

                if not ok:
                    db.mark_dedup_failed(dedup_key, last_err)
                    failed += 1
                    item_info["error"] = last_err
        except Exception as exc:
            err_s = f"{type(exc).__name__}"
            db.mark_dedup_failed(dedup_key, err_s)
            failed += 1
            item_info["error"] = err_s
        finally:
            completed += 1
            if on_item_done:
                on_item_done(item_info)
            if on_progress:
                on_progress(completed, total, f"gpu{c_idx + 1}:{sid}/{dedup_key[:10]}")

    async def _worker_loop(c_idx: int) -> None:
        nonlocal cancelled
        while True:
            group = await queue.get()
            if group is None:
                queue.task_done()
                return
            try:
                if cancel_event and cancel_event.is_set():
                    cancelled = True
                    continue
                await _process_group(c_idx, group)
            finally:
                queue.task_done()

    await asyncio.gather(*(_worker_loop(ci) for ci in range(n_clients) for _ in range(workers_per_client)))
    db.finish_run(
        run_id,
        succeeded=succeeded,
        failed=failed,
        total_audio_ms=total_audio_ms,
        notes=f"dry_run={dry_run}, gpus={n_clients}, concurrency={concurrency}, tier={tier_filter or 'all'}, scene={scene_filter}, cancelled={cancelled}",
    )
    return {
        "total": total,
        "succeeded": succeeded,
        "failed": failed,
        "total_audio_ms": total_audio_ms,
        "cancelled": cancelled,
    }
