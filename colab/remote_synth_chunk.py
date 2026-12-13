"""Colab-side loopback batch synthesizer: hits 127.0.0.1:8088 at full batch_size, runs ffmpeg Ogg + quality gate on Colab CPU, and packs a single tar."""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

WORK_DIR = Path("/tmp/tts_work")
CHUNK_IN = WORK_DIR / "chunk_in.json"
CHUNK_GO = WORK_DIR / "chunk_go.json"
WORKER_ALIVE = WORK_DIR / "worker_alive.json"
WORKER_PROGRESS = WORK_DIR / "worker_progress.json"
CHUNK_OUT_TAR = WORK_DIR / "chunk_out.tar"
CHUNK_PART_BYTES = 3 * 1024 * 1024  # 3 MB binary (~4 MB base64 JSON) -> fast & proxy-safe
VOICES_TAR = WORK_DIR / "voices_delta.tar"
VOICES_STAGING = WORK_DIR / "voices_staging"
REGISTERED_JSON = WORK_DIR / ".registered_voices.json"
OUT_OGG_DIR = WORK_DIR / "chunk_ogg"
TTS_URL = "http://127.0.0.1:8088"

_RE_MAX_VOL = re.compile(r"max_volume:\s*(-?\d+(?:\.\d+)?)\s*dB")
_RE_DURATION = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_RE_INLINE_TAGS = re.compile(r"<[^>]+>|\[[^\]]+\]")


def _check_audio_quality(tts_text: str, duration_ms: int, max_volume_db: float) -> str | None:
    if duration_ms < 150:
        return "duration_too_short"
    if max_volume_db < -45.0:
        return "near_silence"
    plain = _RE_INLINE_TAGS.sub("", tts_text or "").strip()
    char_count = max(1, len(re.sub(r"\s+", "", plain)))
    dur_sec = duration_ms / 1000.0
    if char_count <= 4:
        return "duration_too_long" if dur_sec > 6.0 else None
    min_sec = max(0.25, char_count * 0.045)
    max_sec = max(4.5, char_count * 1.35 + 2.0)
    if dur_sec < min_sec:
        return "duration_too_short"
    if dur_sec > max_sec:
        return "duration_too_long"
    return None


def _probe_audio_stats(audio_path: Path) -> tuple[int, float]:
    res = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-i", str(audio_path), "-af", "volumedetect", "-f", "null", "-"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    stderr = res.stderr or ""
    dur_ms = 0
    m_dur = _RE_DURATION.search(stderr)
    if m_dur:
        h, m, s = int(m_dur.group(1)), int(m_dur.group(2)), float(m_dur.group(3))
        dur_ms = int(round((h * 3600 + m * 60 + s) * 1000))
    max_db = -91.0
    m_vol = _RE_MAX_VOL.search(stderr)
    if m_vol:
        max_db = float(m_vol.group(1))
    return dur_ms, max_db


def _wav_to_ogg(in_wav: Path, out_ogg: Path) -> tuple[int, float]:
    out_ogg.parent.mkdir(parents=True, exist_ok=True)
    af = (
        "silenceremove=start_periods=1:start_duration=0.02:start_threshold=-50dB,"
        "areverse,"
        "silenceremove=start_periods=1:start_duration=0.05:start_threshold=-50dB,"
        "areverse,"
        "loudnorm=I=-16:TP=-1.5:LRA=11"
    )
    first_ok = False
    try:
        res = subprocess.run(
            [
                "ffmpeg", "-nostdin", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(in_wav), "-af", af,
                "-ar", "44100", "-ac", "1", "-c:a", "libvorbis", "-q:a", "5",
                str(out_ogg),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=30,
            check=False,
        )
        first_ok = res.returncode == 0 and out_ogg.exists() and out_ogg.stat().st_size > 0
    except subprocess.TimeoutExpired:
        out_ogg.unlink(missing_ok=True)
        first_ok = False

    if not first_ok:
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(in_wav), "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
                "-ar", "44100", "-ac", "1", "-c:a", "libvorbis", "-q:a", "5",
                str(out_ogg),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=30,
            check=True,
        )
    return _probe_audio_stats(out_ogg)


def _upload_voice_local(api_key: str, voice_id: str, wav_path: Path) -> None:
    """Register a voice WAV directly against 127.0.0.1:8088 via curl (zero external deps)."""
    res = subprocess.run(
        [
            "curl", "-sS", "-o", "/dev/null", "-w", "%{http_code}",
            "-H", f"Authorization: Bearer {api_key}",
            "-F", f"voice_id={voice_id}",
            "-F", f"file=@{wav_path};type=audio/wav",
            f"{TTS_URL}/v1/audio/voices",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    code = (res.stdout or "").strip()
    if code == "409":
        subprocess.run(
            [
                "curl", "-sS", "-o", "/dev/null", "-X", "PUT",
                "-H", f"Authorization: Bearer {api_key}",
                "-F", f"file=@{wav_path};type=audio/wav",
                f"{TTS_URL}/v1/audio/voices/{voice_id}",
            ],
            check=False,
        )


def _register_new_voices(api_key: str) -> int:
    registered: set[str] = set()
    if REGISTERED_JSON.exists():
        try:
            registered = set(json.loads(REGISTERED_JSON.read_text(encoding="utf-8")))
        except Exception:
            registered = set()

    if VOICES_TAR.exists():
        VOICES_STAGING.mkdir(parents=True, exist_ok=True)
        with tarfile.open(VOICES_TAR, "r") as tf:
            try:
                tf.extractall(VOICES_STAGING, filter="data")
            except TypeError:
                tf.extractall(VOICES_STAGING)
        VOICES_TAR.unlink(missing_ok=True)

    added = 0
    if VOICES_STAGING.exists():
        wavs = sorted(VOICES_STAGING.glob("*.wav"))
        for wp in wavs:
            vid = wp.stem
            if vid not in registered:
                _upload_voice_local(api_key, vid, wp)
                registered.add(vid)
                added += 1
            wp.unlink(missing_ok=True)
    REGISTERED_JSON.write_text(json.dumps(sorted(registered)), encoding="utf-8")
    return added


def _run_one_chunk(job_id: str = "oneshot") -> dict[str, Any]:
    cfg = json.loads(CHUNK_IN.read_text(encoding="utf-8"))
    api_key: str = cfg["api_key"]
    concurrency: int = int(cfg.get("concurrency", 24))
    ffmpeg_workers: int = int(cfg.get("ffmpeg_workers", 8))
    max_retries: int = int(cfg.get("max_retries", 2))
    items: list[dict[str, Any]] = cfg["items"]

    t0 = time.monotonic()
    # Fast fail-fast health check so a dead TTS server doesn't hang the chunk
    try:
        with urllib.request.urlopen(f"{TTS_URL}/health", timeout=10) as hr:
            if hr.status != 200:
                raise RuntimeError(f"TTS server /health returned HTTP {hr.status}")
    except Exception as exc:
        raise RuntimeError(f"Local Irodori-TTS-Server on {TTS_URL} unreachable: {exc}") from exc

    reg_added = _register_new_voices(api_key)

    if OUT_OGG_DIR.exists():
        shutil.rmtree(OUT_OGG_DIR, ignore_errors=True)
    OUT_OGG_DIR.mkdir(parents=True, exist_ok=True)

    ffmpeg_sem = threading.Semaphore(max(2, ffmpeg_workers))
    prog_lock = threading.Lock()
    prog = {"done": 0, "ok": 0, "fail": 0}
    stop_hb = threading.Event()

    def _write_progress(done_n: int, ok_n: int, fail_n: int, el_s: float) -> None:
        try:
            payload = json.dumps(
                {
                    "job_id": job_id,
                    "done": done_n,
                    "total": len(items),
                    "ok": ok_n,
                    "fail": fail_n,
                    "rate": round(done_n / max(0.1, el_s), 2),
                    "elapsed_s": round(el_s, 1),
                },
                ensure_ascii=False,
            )
            tmp_p = WORKER_PROGRESS.with_suffix(".tmp")
            tmp_p.write_text(payload, encoding="utf-8")
            tmp_p.replace(WORKER_PROGRESS)
        except Exception:
            pass

    _write_progress(0, 0, 0, 0.0)

    def _heartbeat() -> None:
        while not stop_hb.wait(20.0):
            with prog_lock:
                d, ok_c, fl_c = prog["done"], prog["ok"], prog["fail"]
            el = max(0.1, time.monotonic() - t0)
            _write_progress(d, ok_c, fl_c, el)
            print(f"[hb] {d}/{len(items)} ok={ok_c} fail={fl_c} rate={d/el:.2f}/s elapsed={el:.0f}s", flush=True)

    hb_thread = threading.Thread(target=_heartbeat, daemon=True)
    hb_thread.start()

    def _synth_one(it: dict[str, Any]) -> dict[str, Any]:
        dk = it["dedup_key"]
        sid = it["speaker_id"] or "narrator"
        tts_text = it["tts_text"]
        style_caption = it.get("style_caption") or ""
        voice = it.get("voice") or sid
        voice_caption = it.get("voice_caption") or ""
        relpath = f"{sid}/{dk}.ogg"
        out_ogg = OUT_OGG_DIR / relpath

        last_err = "unknown"
        for attempt in range(max_retries + 1):
            irodori: dict[str, Any] = {"seed": random.randint(1000, 9_999_999)}
            if style_caption:
                irodori["style_caption"] = style_caption
            if voice == "none" and voice_caption:
                irodori["voice_caption"] = voice_caption
            payload = json.dumps(
                {
                    "model": "irodori-tts",
                    "input": tts_text,
                    "voice": voice,
                    "response_format": "wav",
                    "irodori": irodori,
                },
                ensure_ascii=False,
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{TTS_URL}/v1/audio/speech",
                data=payload,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    wav_bytes = resp.read()
            except Exception as exc:
                last_err = f"http:{type(exc).__name__}"
                time.sleep(0.3 * (attempt + 1))
                continue

            if not wav_bytes or len(wav_bytes) < 256:
                last_err = "empty_response"
                continue

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir=str(WORK_DIR)) as tf:
                tf.write(wav_bytes)
                tmp_wav = Path(tf.name)
            try:
                with ffmpeg_sem:
                    dur_ms, max_db = _wav_to_ogg(tmp_wav, out_ogg)
            except Exception as exc:
                last_err = f"ffmpeg:{type(exc).__name__}"
                continue
            finally:
                tmp_wav.unlink(missing_ok=True)

            qg_err = _check_audio_quality(tts_text, dur_ms, max_db)
            if qg_err is None:
                with prog_lock:
                    prog["done"] += 1
                    prog["ok"] += 1
                return {"dedup_key": dk, "ok": True, "relpath": relpath, "duration_ms": dur_ms, "error": ""}
            last_err = f"quality_gate:{qg_err}(dur={dur_ms}ms,db={max_db:.1f})"
            out_ogg.unlink(missing_ok=True)

        with prog_lock:
            prog["done"] += 1
            prog["fail"] += 1
        return {"dedup_key": dk, "ok": False, "relpath": relpath, "duration_ms": 0, "error": last_err}

    try:
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
            results = list(ex.map(_synth_one, items))
    finally:
        stop_hb.set()
        hb_thread.join(timeout=2.0)

    ok_cnt = sum(1 for r in results if r["ok"])
    fail_cnt = len(results) - ok_cnt
    total_ms = sum(int(r["duration_ms"]) for r in results if r["ok"])

    res_json_path = OUT_OGG_DIR / "results.json"
    res_json_path.write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")

    if CHUNK_OUT_TAR.exists():
        CHUNK_OUT_TAR.unlink(missing_ok=True)
    if job_id == "oneshot":
        for old_part in list(WORK_DIR.glob("chunk_out.part*")):
            old_part.unlink(missing_ok=True)

    with tarfile.open(CHUNK_OUT_TAR, "w") as tf:
        tf.add(res_json_path, arcname="results.json")
        for r in results:
            if r["ok"]:
                fp = OUT_OGG_DIR / r["relpath"]
                if fp.exists():
                    tf.add(fp, arcname=r["relpath"])

    tar_bytes = CHUNK_OUT_TAR.stat().st_size if CHUNK_OUT_TAR.exists() else 0
    parts: list[str] = []
    if CHUNK_OUT_TAR.exists() and tar_bytes > 0:
        part_prefix = f"chunk_{job_id}" if job_id != "oneshot" else "chunk_out"
        with CHUNK_OUT_TAR.open("rb") as src_f:
            idx = 0
            while True:
                buf = src_f.read(CHUNK_PART_BYTES)
                if not buf:
                    break
                pname = f"{part_prefix}.part{idx:03d}"
                (WORK_DIR / pname).write_bytes(buf)
                parts.append(pname)
                idx += 1
        # Keep CHUNK_OUT_TAR only for oneshot legacy callers; daemon mode uses job-scoped parts for pipelining
        if job_id != "oneshot":
            CHUNK_OUT_TAR.unlink(missing_ok=True)

    shutil.rmtree(OUT_OGG_DIR, ignore_errors=True)
    CHUNK_IN.unlink(missing_ok=True)
    _write_progress(len(results), ok_cnt, fail_cnt, max(0.1, time.monotonic() - t0))

    elapsed = max(0.1, time.monotonic() - t0)
    summary = {
        "total": len(results),
        "ok": ok_cnt,
        "fail": fail_cnt,
        "voices_added": reg_added,
        "total_audio_ms": total_ms,
        "elapsed_s": round(elapsed, 2),
        "rate": round(len(results) / elapsed, 2),
        "tar_kb": int(tar_bytes // 1024),
        "parts": parts,
    }
    return summary


def main() -> None:
    summary = _run_one_chunk()
    print(f"RPGV_CHUNK_RESULT={json.dumps(summary, ensure_ascii=False)}", flush=True)


def run_daemon() -> None:
    """Stateless HTTPS-REST worker daemon: polls /tmp/tts_work/chunk_go.json so local PC needs ZERO `colab exec` per chunk."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    alive_tmp = WORKER_ALIVE.with_suffix(".tmp")
    alive_tmp.write_text(json.dumps({"pid": os.getpid(), "started_at": time.time()}), encoding="utf-8")
    alive_tmp.replace(WORKER_ALIVE)
    print(f"[worker] Stateless chunk daemon alive (PID={os.getpid()}) watching {CHUNK_GO}", flush=True)

    recent_jobs: list[str] = []

    while True:
        if not CHUNK_GO.exists():
            time.sleep(0.5)
            continue
        job_id = "unknown"
        try:
            go_cfg = json.loads(CHUNK_GO.read_text(encoding="utf-8"))
            job_id = str(go_cfg.get("job_id") or "job")
        except Exception:
            time.sleep(0.3)
            continue
        CHUNK_GO.unlink(missing_ok=True)

        # Keep artifacts from the previous job alive so local PC can pipeline-download job N-1 while GPU runs job N!
        # Purge anything older than the last 2 jobs to keep /tmp/tts_work compact (< ~60 MB).
        recent_jobs.append(job_id)
        while len(recent_jobs) > 2:
            evict_id = recent_jobs.pop(0)
            for fp in list(WORK_DIR.glob(f"chunk_{evict_id}.part*")):
                fp.unlink(missing_ok=True)
            (WORK_DIR / f"chunk_done_{evict_id}.json").unlink(missing_ok=True)
            (WORK_DIR / f"chunk_err_{evict_id}.json").unlink(missing_ok=True)

        print(f"[worker] Starting chunk job '{job_id}'...", flush=True)
        try:
            summary = _run_one_chunk(job_id=job_id)
            summary["job_id"] = job_id
            done_path = WORK_DIR / f"chunk_done_{job_id}.json"
            tmp_p = done_path.with_suffix(".tmp")
            tmp_p.write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
            tmp_p.replace(done_path)
            print(f"[worker] Job '{job_id}' done: ok={summary['ok']} fail={summary['fail']} rate={summary['rate']}/s", flush=True)
        except Exception as exc:
            err_path = WORK_DIR / f"chunk_err_{job_id}.json"
            tmp_p = err_path.with_suffix(".tmp")
            tmp_p.write_text(json.dumps({"job_id": job_id, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), encoding="utf-8")
            tmp_p.replace(err_path)
            print(f"[worker] Job '{job_id}' FAILED: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    import sys

    if "--daemon" in sys.argv:
        run_daemon()
    else:
        main()
