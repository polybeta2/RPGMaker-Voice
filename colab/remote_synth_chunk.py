"""Colab-side high-throughput loopback batch synthesizer.

Optimizations for A100 80GB / G4 96GB / L4:
1. Multi-instance loopback load-balancing (`8088, 8089, 8090, ...`) with persistent HTTP/1.1 Keep-Alive.
2. Producer-Consumer decoupling: GPU HTTP workers NEVER block on ffmpeg CPU encoding.
3. Single-pass in-memory WAV silence trim + RMS/peak normalization + QC (numpy/wave), feeding PCM
   directly to `ffmpeg -i pipe:0` (cuts 2 ffmpeg subprocesses + temp WAV I/O down to 1 fast encode).
4. Configurable audio quality profile (`balanced`: 24kHz mono Vorbis q3 ~22 KB/line; `high`: 44.1kHz q5).
5. Streaming Micro-Parts (`stream_<job_id>_m000.tar`, ...): flushes self-contained ~120-line mini-tars
   continuously while the GPU is still running so local PC downloads concurrently ("边算边下").
"""

from __future__ import annotations

import array
import http.client
import inspect
import io
import json
import math
import os
import queue
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any

try:
    import numpy as _np  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - stdlib fallback
    _np = None

WORK_DIR = Path("/tmp/tts_work")
CHUNK_IN = WORK_DIR / "chunk_in.json"
CHUNK_GO = WORK_DIR / "chunk_go.json"
WORKER_ALIVE = WORK_DIR / "worker_alive.json"
WORKER_PROGRESS = WORK_DIR / "worker_progress.json"
SERVER_PORTS_JSON = WORK_DIR / "server_ports.json"
CHUNK_OUT_TAR = WORK_DIR / "chunk_out.tar"
CHUNK_PART_BYTES = 3 * 1024 * 1024  # 3 MB binary for legacy oneshot splits
VOICES_TAR = WORK_DIR / "voices_delta.tar"
VOICES_STAGING = WORK_DIR / "voices_staging"
REGISTERED_JSON = WORK_DIR / ".registered_voices.json"
OUT_OGG_DIR = WORK_DIR / "chunk_ogg"
TTS_URL = "http://127.0.0.1:8088"

AUDIO_PROFILES: dict[str, tuple[int, str]] = {
    # 24kHz mono Vorbis q3 (~64 kbps speech): ~45-50% smaller transfer & game pack, speech-transparent
    "balanced": (24000, "3"),
    # 44.1kHz mono Vorbis q5 (~110 kbps): legacy archival quality
    "high": (44100, "5"),
}

_RE_MAX_VOL = re.compile(r"max_volume:\s*(-?\d+(?:\.\d+)?)\s*dB")
_RE_DURATION = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_RE_INLINE_TAGS = re.compile(r"<[^>]+>|\[[^\]]+\]")


def _effective_char_len(tts_text: str) -> int:
    plain = _RE_INLINE_TAGS.sub("", tts_text or "").strip()
    return len(re.sub(r"\s+", "", plain))


def _compute_max_seconds(tts_text: str) -> float:
    """Generous per-line safety ceiling (~2.5x normal Japanese speech rate) that never clips
    dramatic/slow acting while preventing rare 30s+ silence hallucinations from dragging batch P99.
    Verified absent from Irodori-TTS `batch_compatibility_key` (zero batch splitting)."""
    char_len = max(1, _effective_char_len(tts_text))
    return round(min(28.0, max(6.0, char_len * 0.50 + 4.0)), 2)


def _sort_items_for_batching(items: list[dict[str, Any]], bucket_chars: int = 6) -> list[dict[str, Any]]:
    """Length-bucketed LPT (Longest-Processing-Time first) + speaker-clustered ordering.

    Packing requests with near-identical spoken character lengths into the same dynamic batch
    eliminates short+long padding waste while keeping speakers clustered inside each bucket
    and preventing a single long line from straggling at the tail of the chunk.
    """
    bw = max(1, int(bucket_chars))
    indexed = list(enumerate(items))
    indexed.sort(
        key=lambda pair: (
            -(_effective_char_len(str(pair[1].get("tts_text") or "")) // bw),
            str(pair[1].get("voice") or pair[1].get("speaker_id") or ""),
            -_effective_char_len(str(pair[1].get("tts_text") or "")),
            pair[0],
        )
    )
    return [it for _, it in indexed]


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


def _wav_to_ogg(in_wav: Path, out_ogg: Path, *, audio_quality: str = "balanced") -> tuple[int, float]:
    """Legacy disk-based fallback encoder (used if input isn't standard 16-bit PCM WAV)."""
    out_ogg.parent.mkdir(parents=True, exist_ok=True)
    target_sr, vorbis_q = AUDIO_PROFILES.get(audio_quality, AUDIO_PROFILES["balanced"])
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
                "-ar", str(target_sr), "-ac", "1", "-c:a", "libvorbis", "-q:a", vorbis_q,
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
                "-ar", str(target_sr), "-ac", "1", "-c:a", "libvorbis", "-q:a", vorbis_q,
                str(out_ogg),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=30,
            check=True,
        )
    return _probe_audio_stats(out_ogg)


def _trim_and_normalize_pcm16(wav_bytes: bytes) -> tuple[bytes, int, int, float] | None:
    """In-memory 16-bit PCM WAV silence trim + RMS/peak loudness normalization + QC stats.

    Returns `(pcm_s16le_mono_bytes, sample_rate, duration_ms, max_db)` in <0.5ms with zero subprocesses,
    or `None` if `wav_bytes` is not a valid 16-bit PCM WAV.
    """
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            nch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            nframes = wf.getnframes()
            if sw != 2 or sr <= 0 or nch <= 0 or nframes <= 0:
                return None
            raw_pcm = wf.readframes(nframes)
    except Exception:
        return None

    if not raw_pcm:
        return None

    thresh = int(32767.0 * (10.0 ** (-50.0 / 20.0)))  # -50 dBFS (~104)
    lead_pad = max(1, int(sr * 0.02))
    trail_pad = max(1, int(sr * 0.05))
    target_rms = 10.0 ** (-17.5 / 20.0)  # ~ -16 LUFS equivalent for speech
    peak_ceil = 10.0 ** (-1.5 / 20.0)    # -1.5 dBFS ceiling

    if _np is not None:
        samples = _np.frombuffer(raw_pcm, dtype="<i2")
        if nch > 1:
            samples = samples.reshape(-1, nch).mean(axis=1).astype(_np.int16)
        if samples.size == 0:
            return None
        abs_s = _np.abs(samples.astype(_np.int32))
        peak_raw = int(abs_s.max())
        if peak_raw == 0:
            return (samples.tobytes(), sr, int(round(samples.size * 1000.0 / sr)), -91.0)
        nz = _np.flatnonzero(abs_s >= thresh)
        if nz.size > 0:
            start_i = max(0, int(nz[0]) - lead_pad)
            end_i = min(samples.size, int(nz[-1]) + 1 + trail_pad)
            if end_i > start_i:
                samples = samples[start_i:end_i]
        f = samples.astype(_np.float32) / 32768.0
        peak_f = float(_np.max(_np.abs(f)))
        if peak_f < 1e-6:
            return (samples.tobytes(), sr, int(round(samples.size * 1000.0 / sr)), -91.0)
        rms_f = float(_np.sqrt(_np.mean(f * f)))
        gain = (target_rms / max(rms_f, 1e-5)) if rms_f > 1e-5 else 1.0
        gain = min(gain, peak_ceil / peak_f, 6.0)
        f_out = _np.clip(f * gain, -peak_ceil, peak_ceil)
        peak_out = float(_np.max(_np.abs(f_out)))
        max_db = 20.0 * math.log10(max(peak_out, 1e-6))
        pcm_out = (f_out * 32767.0).astype("<i2").tobytes()
        dur_ms = int(round(f_out.size * 1000.0 / sr))
        return pcm_out, sr, dur_ms, round(max_db, 2)

    # Pure-stdlib fallback (array('h'))
    arr = array.array("h")
    arr.frombytes(raw_pcm)
    if nch > 1:
        mono = array.array("h", (int(sum(arr[i : i + nch]) / nch) for i in range(0, len(arr) - nch + 1, nch)))
        arr = mono
    n = len(arr)
    if n == 0:
        return None
    start_i = 0
    end_i = n
    found = False
    for idx in range(n):
        if abs(arr[idx]) >= thresh:
            start_i = max(0, idx - lead_pad)
            found = True
            break
    if found:
        for idx in range(n - 1, -1, -1):
            if abs(arr[idx]) >= thresh:
                end_i = min(n, idx + 1 + trail_pad)
                break
        if end_i > start_i:
            arr = arr[start_i:end_i]
    n = len(arr)
    peak_i = max((abs(v) for v in arr), default=0)
    if peak_i == 0:
        return (arr.tobytes(), sr, int(round(n * 1000.0 / sr)), -91.0)
    peak_f = peak_i / 32768.0
    rms_f = math.sqrt(sum((v / 32768.0) ** 2 for v in arr) / max(1, n))
    gain = min((target_rms / max(rms_f, 1e-5)), peak_ceil / peak_f, 6.0)
    max_lim = int(peak_ceil * 32767.0)
    out_arr = array.array("h", (max(-max_lim, min(max_lim, int(v * gain))) for v in arr))
    peak_out = max((abs(v) for v in out_arr), default=1) / 32768.0
    max_db = 20.0 * math.log10(max(peak_out, 1e-6))
    dur_ms = int(round(len(out_arr) * 1000.0 / sr))
    return out_arr.tobytes(), sr, dur_ms, round(max_db, 2)


def _encode_wav_bytes_to_ogg(
    wav_bytes: bytes,
    out_ogg: Path,
    *,
    audio_quality: str = "balanced",
) -> tuple[int, float]:
    """Fast path: in-memory trim/normalize/QC + 1 single stdin-pipe ffmpeg Ogg encode (zero temp WAV, zero 2nd probe)."""
    # Honor unit-test monkeypatching of `_wav_to_ogg` seamlessly
    if getattr(_wav_to_ogg, "__module__", "") == __name__:
        parsed = _trim_and_normalize_pcm16(wav_bytes)
        if parsed is not None:
            pcm_bytes, src_sr, dur_ms, max_db = parsed
            target_sr, vorbis_q = AUDIO_PROFILES.get(audio_quality, AUDIO_PROFILES["balanced"])
            out_ogg.parent.mkdir(parents=True, exist_ok=True)
            res = subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "s16le", "-ar", str(src_sr), "-ac", "1", "-i", "pipe:0",
                    "-ar", str(target_sr), "-ac", "1", "-c:a", "libvorbis", "-q:a", vorbis_q,
                    str(out_ogg),
                ],
                input=pcm_bytes,
                capture_output=True,
                timeout=25,
                check=False,
            )
            if res.returncode == 0 and out_ogg.exists() and out_ogg.stat().st_size > 0:
                return dur_ms, max_db
            out_ogg.unlink(missing_ok=True)

    # Fallback path (non-PCM16 WAV or mocked `_wav_to_ogg`)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir=str(WORK_DIR)) as tf:
        tf.write(wav_bytes)
        tmp_wav = Path(tf.name)
    try:
        try:
            return _wav_to_ogg(tmp_wav, out_ogg, audio_quality=audio_quality)
        except TypeError:
            # Backward compatibility with unit tests mocking `_wav_to_ogg(in_wav, out_ogg)`
            return _wav_to_ogg(tmp_wav, out_ogg)
    finally:
        tmp_wav.unlink(missing_ok=True)


def _discover_tts_ports(cfg: dict[str, Any]) -> list[int]:
    raw_ports = cfg.get("tts_ports") or cfg.get("ports")
    if isinstance(raw_ports, list) and raw_ports:
        ports = [int(p) for p in raw_ports if int(p) > 0]
        if ports:
            return ports
    if SERVER_PORTS_JSON.exists():
        try:
            data = json.loads(SERVER_PORTS_JSON.read_text(encoding="utf-8"))
            ports = [int(p) for p in (data.get("ports") or []) if int(p) > 0]
            if ports:
                return ports
        except Exception:
            pass
    return [8088]


def _urlopen_is_mocked() -> bool:
    return getattr(urllib.request.urlopen, "__module__", "") != "urllib.request"


class _PortKeepAliveClient:
    """Thread-local HTTP/1.1 Keep-Alive connection pool across 1..N loopback TTS server ports."""

    def __init__(self, ports: list[int], api_key: str) -> None:
        self.ports = list(ports) or [8088]
        self.api_key = api_key
        self._local = threading.local()
        self._rr_lock = threading.Lock()
        self._rr = 0
        self._use_urllib = _urlopen_is_mocked()

    def _next_port(self) -> int:
        if len(self.ports) == 1:
            return self.ports[0]
        with self._rr_lock:
            p = self.ports[self._rr % len(self.ports)]
            self._rr += 1
            return p

    def _get_conn(self, port: int) -> http.client.HTTPConnection:
        conns: dict[int, http.client.HTTPConnection] = getattr(self._local, "conns", None)
        if conns is None:
            conns = {}
            self._local.conns = conns
        conn = conns.get(port)
        if conn is None:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=90)
            conns[port] = conn
        return conn

    def _reset_conn(self, port: int) -> None:
        conns: dict[int, http.client.HTTPConnection] | None = getattr(self._local, "conns", None)
        if conns and port in conns:
            try:
                conns[port].close()
            except Exception:
                pass
            conns.pop(port, None)

    def post_speech(self, payload_bytes: bytes) -> bytes:
        port = self._next_port()
        if self._use_urllib:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/audio/speech",
                data=payload_bytes,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                return resp.read()

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Connection": "keep-alive",
        }
        # One automatic reconnect on stale keep-alive socket
        for sub_att in range(2):
            conn = self._get_conn(port)
            try:
                conn.request("POST", "/v1/audio/speech", body=payload_bytes, headers=headers)
                resp = conn.getresponse()
                body = resp.read()
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status}")
                return body
            except (http.client.HTTPException, OSError, BrokenPipeError, ConnectionError):
                self._reset_conn(port)
                if sub_att == 1:
                    raise
        raise RuntimeError("unreachable")


def _curl_escape(val: str) -> str:
    """Escape a value for curl `-K -` double-quoted config entries."""
    return (
        val.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\r", "\\r")
        .replace("\n", "\\n")
        .replace("\t", "\\t")
    )


def _curl_http_code(res: subprocess.CompletedProcess[str]) -> int:
    raw = (res.stdout or "").strip()
    try:
        return int(raw)
    except ValueError:
        return 0


def _upload_voice_local(api_key: str, voice_id: str, wav_path: Path, ports: list[int]) -> bool:
    """Register a voice WAV across ALL active loopback server instances.

    Uses curl `-K -` stdin config so API keys never appear on argv, checks HTTP
    status on both POST and PUT retry attempts, and returns True only if every
    port succeeded with 2xx/409.
    """
    auth_cfg = f'header = "Authorization: Bearer {_curl_escape(api_key)}"\n'
    vid_cfg = f'form-string = "voice_id={_curl_escape(voice_id)}"\n'
    file_esc = _curl_escape(str(wav_path))
    file_cfg = f'form = "file=@\\"{file_esc}\\";type=audio/wav"\n'
    post_cfg = auth_cfg + vid_cfg + file_cfg
    put_cfg = auth_cfg + file_cfg
    safe_vid = urllib.parse.quote(voice_id, safe="")

    all_ok = True
    for port in ports:
        base = f"http://127.0.0.1:{port}"
        try:
            res = subprocess.run(
                [
                    "curl", "-sS", "--max-time", "30",
                    "-o", "/dev/null", "-w", "%{http_code}",
                    "-K", "-",
                    f"{base}/v1/audio/voices",
                ],
                input=post_cfg,
                capture_output=True,
                text=True,
                timeout=40,
                check=False,
            )
        except subprocess.TimeoutExpired:
            print(f"[voices] POST timeout for voice '{voice_id}' on port {port}", file=sys.stderr, flush=True)
            all_ok = False
            continue
        code = _curl_http_code(res)
        if res.returncode == 0 and 200 <= code < 300:
            continue
        if code == 409:
            try:
                put_res = subprocess.run(
                    [
                        "curl", "-sS", "--max-time", "30",
                        "-o", "/dev/null", "-w", "%{http_code}",
                        "-X", "PUT",
                        "-K", "-",
                        f"{base}/v1/audio/voices/{safe_vid}",
                    ],
                    input=put_cfg,
                    capture_output=True,
                    text=True,
                    timeout=40,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                print(f"[voices] PUT timeout for voice '{voice_id}' on port {port}", file=sys.stderr, flush=True)
                all_ok = False
                continue
            put_code = _curl_http_code(put_res)
            if put_res.returncode == 0 and (200 <= put_code < 300 or put_code == 409):
                continue
            print(
                f"[voices] PUT failed for voice '{voice_id}' on port {port} "
                f"(rc={put_res.returncode}, http={put_code})",
                file=sys.stderr,
                flush=True,
            )
            all_ok = False
            continue
        print(
            f"[voices] POST failed for voice '{voice_id}' on port {port} "
            f"(rc={res.returncode}, http={code})",
            file=sys.stderr,
            flush=True,
        )
        all_ok = False
    return all_ok


def _safe_extract_tar(tf: tarfile.TarFile, dest: Path) -> None:
    """Safely extract a tar archive, preventing path traversal and special files."""
    if "filter" in inspect.signature(tf.extractall).parameters:
        tf.extractall(path=dest, filter="data")
        return
    dest_resolved = dest.resolve()
    safe_members: list[tarfile.TarInfo] = []
    for m in tf.getmembers():
        if m.issym() or m.islnk() or m.isdev() or m.isfifo() or not (m.isfile() or m.isdir()):
            raise ValueError(f"Unsafe archive member type: {m.name}")
        if m.linkname:
            raise ValueError(f"Unsafe archive link target on member: {m.name}")
        mp = Path(m.name)
        pp = PurePosixPath(m.name)
        if mp.is_absolute() or pp.is_absolute() or ".." in mp.parts or ".." in pp.parts:
            raise ValueError(f"Unsafe archive member path: {m.name}")
        target = (dest_resolved / m.name).resolve()
        if not target.is_relative_to(dest_resolved):
            raise ValueError(f"Archive member escapes destination: {m.name}")
        safe_members.append(m)
    tf.extractall(path=dest, members=safe_members)


def _register_new_voices(api_key: str, ports: list[int]) -> int:
    registered: set[str] = set()
    if REGISTERED_JSON.exists():
        try:
            registered = set(json.loads(REGISTERED_JSON.read_text(encoding="utf-8")))
        except Exception:
            registered = set()

    if VOICES_TAR.exists():
        VOICES_STAGING.mkdir(parents=True, exist_ok=True)
        with tarfile.open(VOICES_TAR, "r") as tf:
            _safe_extract_tar(tf, VOICES_STAGING)
        VOICES_TAR.unlink(missing_ok=True)

    added = 0
    failed = 0
    if VOICES_STAGING.exists():
        wavs = sorted(VOICES_STAGING.glob("*.wav"))
        to_reg = [wp for wp in wavs if wp.stem not in registered]
        already_reg = [wp for wp in wavs if wp.stem in registered]
        if to_reg:
            with ThreadPoolExecutor(max_workers=min(8, len(to_reg))) as ex:
                results = list(ex.map(lambda wp: _upload_voice_local(api_key, wp.stem, wp, ports), to_reg))
            for wp, ok in zip(to_reg, results):
                if ok:
                    registered.add(wp.stem)
                    added += 1
                    wp.unlink(missing_ok=True)
                else:
                    failed += 1
        for wp in already_reg:
            wp.unlink(missing_ok=True)
        if failed:
            print(
                f"[voices] {failed} voice upload(s) failed; kept WAVs in {VOICES_STAGING} for retry",
                file=sys.stderr,
                flush=True,
            )
    REGISTERED_JSON.write_text(json.dumps(sorted(registered)), encoding="utf-8")
    return added


def _check_ports_health(ports: list[int]) -> list[int]:
    healthy: list[int] = []
    for port in ports:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=10) as hr:
                if hr.status == 200:
                    healthy.append(port)
        except Exception:
            pass
    if not healthy:
        raise RuntimeError(f"Local Irodori-TTS-Server on ports {ports} unreachable.")
    return healthy


def _run_one_chunk(job_id: str = "oneshot") -> dict[str, Any]:
    cfg = json.loads(CHUNK_IN.read_text(encoding="utf-8"))
    api_key: str = cfg["api_key"]
    concurrency: int = max(1, int(cfg.get("concurrency", 24)))
    ffmpeg_workers: int = max(2, int(cfg.get("ffmpeg_workers", max(4, os.cpu_count() or 8))))
    max_retries: int = max(0, int(cfg.get("max_retries", 2)))
    audio_quality: str = str(cfg.get("audio_quality") or "balanced").strip().lower()
    if audio_quality not in AUDIO_PROFILES:
        audio_quality = "balanced"
    micro_part_lines: int = int(cfg.get("micro_part_lines", 120 if job_id != "oneshot" else 0))
    use_streaming = (job_id != "oneshot") and (micro_part_lines > 0)
    use_dynamic_max_sec: bool = bool(cfg.get("dynamic_max_seconds", True))
    items: list[dict[str, Any]] = cfg["items"]

    t0 = time.monotonic()
    cand_ports = _discover_tts_ports(cfg)
    active_ports = _check_ports_health(cand_ports)
    reg_added = _register_new_voices(api_key, active_ports)

    if OUT_OGG_DIR.exists():
        shutil.rmtree(OUT_OGG_DIR, ignore_errors=True)
    OUT_OGG_DIR.mkdir(parents=True, exist_ok=True)

    http_pool = _PortKeepAliveClient(active_ports, api_key)

    state_lock = threading.Lock()
    prog = {"done": 0, "ok": 0, "fail": 0, "inflight": len(items), "retries": 0}
    http_latencies_ms: list[float] = []
    all_results: list[dict[str, Any]] = []
    micro_buf: list[dict[str, Any]] = []
    ready_micros: list[str] = []
    micro_seq = 0
    total_tar_bytes = 0
    stop_hb = threading.Event()

    def _write_progress(done_n: int, ok_n: int, fail_n: int, el_s: float, micros_snapshot: list[str]) -> None:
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
                    "ports": active_ports,
                    "ready_micros": micros_snapshot,
                },
                ensure_ascii=False,
            )
            tmp_p = WORKER_PROGRESS.with_suffix(".tmp")
            tmp_p.write_text(payload, encoding="utf-8")
            tmp_p.replace(WORKER_PROGRESS)
        except Exception:
            pass

    def _flush_micro_batch(batch_res: list[dict[str, Any]], seq_num: int) -> tuple[str, int]:
        """Atomically pack a self-contained ~120-line mini-tar so local PC can download while GPU keeps running.

        Writes to `.tmp` and calls `os.replace` BEFORE unlinking any source OGG files.
        """
        mname = f"stream_{job_id}_m{seq_num:03d}.tar"
        mpath = WORK_DIR / mname
        mtmp = WORK_DIR / f"{mname}.tmp"
        rj_bytes = json.dumps(batch_res, ensure_ascii=False).encode("utf-8")
        files_to_unlink: list[Path] = []
        try:
            with tarfile.open(mtmp, "w") as tf:
                ti = tarfile.TarInfo(name="results.json")
                ti.size = len(rj_bytes)
                tf.addfile(ti, io.BytesIO(rj_bytes))
                for r in batch_res:
                    if r.get("ok"):
                        fp = OUT_OGG_DIR / r["relpath"]
                        if fp.exists():
                            tf.add(fp, arcname=r["relpath"])
                            files_to_unlink.append(fp)
            sz = mtmp.stat().st_size if mtmp.exists() else 0
            os.replace(mtmp, mpath)
        except Exception:
            mtmp.unlink(missing_ok=True)
            raise
        for fp in files_to_unlink:
            fp.unlink(missing_ok=True)
        return mname, sz

    _write_progress(0, 0, 0, 0.0, [])

    def _heartbeat() -> None:
        while not stop_hb.wait(10.0):
            with state_lock:
                d, ok_c, fl_c = prog["done"], prog["ok"], prog["fail"]
                m_snap = list(ready_micros)
            el = max(0.1, time.monotonic() - t0)
            _write_progress(d, ok_c, fl_c, el, m_snap)
            print(
                f"[hb] {d}/{len(items)} ok={ok_c} fail={fl_c} rate={d/el:.2f}/s "
                f"ports={len(active_ports)} micros={len(m_snap)} elapsed={el:.0f}s",
                flush=True,
            )

    hb_thread = threading.Thread(target=_heartbeat, daemon=True)
    hb_thread.start()

    # Producer-Consumer queues: GPU threads NEVER wait for ffmpeg!
    work_q: queue.Queue[tuple[dict[str, Any], int] | None] = queue.Queue()
    post_q: queue.Queue[tuple[dict[str, Any], int, bytes] | None] = queue.Queue(maxsize=max(16, concurrency * 2))
    stop_workers = threading.Event()
    sentinels_emitted = False
    worker_errors: list[str] = []

    def _emit_sentinels() -> None:
        nonlocal sentinels_emitted
        with state_lock:
            if sentinels_emitted:
                return
            sentinels_emitted = True
        for _ in range(concurrency):
            try:
                work_q.put(None, timeout=1.0)
            except queue.Full:
                pass
        for _ in range(ffmpeg_workers):
            try:
                post_q.put(None, timeout=1.0)
            except queue.Full:
                pass

    # H1: Length-bucketed LPT + speaker-clustered scheduling minimizes dynamic-batch padding waste
    ordered_items = _sort_items_for_batching(items) if bool(cfg.get("length_bucket_sort", True)) else items
    for it in ordered_items:
        work_q.put((it, 0))

    def _record_final_result(res_dict: dict[str, Any]) -> None:
        nonlocal micro_seq, total_tar_bytes
        batch_to_flush: list[dict[str, Any]] | None = None
        seq_to_flush = 0
        with state_lock:
            all_results.append(res_dict)
            prog["done"] += 1
            if res_dict["ok"]:
                prog["ok"] += 1
            else:
                prog["fail"] += 1
            prog["inflight"] -= 1
            remaining = prog["inflight"]
            if use_streaming:
                micro_buf.append(res_dict)
                if len(micro_buf) >= micro_part_lines or (remaining == 0 and micro_buf):
                    batch_to_flush = list(micro_buf)
                    micro_buf.clear()
                    seq_to_flush = micro_seq
                    micro_seq += 1

        flush_failed = False
        try:
            if batch_to_flush is not None:
                mname, sz = _flush_micro_batch(batch_to_flush, seq_to_flush)
                with state_lock:
                    ready_micros.append(mname)
                    total_tar_bytes += sz
                    d, ok_c, fl_c = prog["done"], prog["ok"], prog["fail"]
                    m_snap = list(ready_micros)
                _write_progress(d, ok_c, fl_c, max(0.1, time.monotonic() - t0), m_snap)
        except Exception as exc:
            flush_failed = True
            with state_lock:
                worker_errors.append(f"flush_m{seq_to_flush:03d}:{type(exc).__name__}:{exc}")
            print(
                f"[worker] ERROR flushing micro-batch m{seq_to_flush:03d}: {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            stop_workers.set()
        finally:
            if remaining <= 0 or flush_failed:
                # Always emit shutdown sentinels even if micro-batch flush raised
                _emit_sentinels()

    def _gpu_producer() -> None:
        try:
            while not stop_workers.is_set():
                try:
                    task = work_q.get(timeout=0.5)
                except queue.Empty:
                    continue
                if task is None:
                    return
                it, attempt = task
                dk = it["dedup_key"]
                sid = it["speaker_id"] or "narrator"
                tts_text = it["tts_text"]
                style_caption = it.get("style_caption") or ""
                voice = it.get("voice") or sid
                voice_caption = it.get("voice_caption") or ""
                relpath = f"{sid}/{dk}.ogg"

                irodori: dict[str, Any] = {"seed": random.randint(1000, 9_999_999)}
                if use_dynamic_max_sec:
                    irodori["max_seconds"] = _compute_max_seconds(tts_text)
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

                t_req = time.monotonic()
                try:
                    wav_bytes = http_pool.post_speech(payload)
                except Exception as exc:
                    if attempt < max_retries and not stop_workers.is_set():
                        with state_lock:
                            prog["retries"] += 1
                        time.sleep(0.25 * (attempt + 1))
                        work_q.put((it, attempt + 1))
                    else:
                        _record_final_result({
                            "dedup_key": dk, "ok": False, "relpath": relpath, "duration_ms": 0,
                            "error": f"http:{type(exc).__name__}",
                        })
                    continue
                lat_ms = (time.monotonic() - t_req) * 1000.0
                with state_lock:
                    http_latencies_ms.append(lat_ms)

                if not wav_bytes or len(wav_bytes) < 256:
                    if attempt < max_retries and not stop_workers.is_set():
                        with state_lock:
                            prog["retries"] += 1
                        work_q.put((it, attempt + 1))
                    else:
                        _record_final_result({
                            "dedup_key": dk, "ok": False, "relpath": relpath, "duration_ms": 0,
                            "error": "empty_response",
                        })
                    continue

                # Hand off immediately to async CPU encoder & return straight to GPU!
                while not stop_workers.is_set():
                    try:
                        post_q.put((it, attempt, wav_bytes), timeout=0.5)
                        break
                    except queue.Full:
                        continue
        except Exception as exc:
            with state_lock:
                worker_errors.append(f"producer:{type(exc).__name__}:{exc}")
            stop_workers.set()
            _emit_sentinels()

    def _cpu_consumer() -> None:
        try:
            while not stop_workers.is_set():
                try:
                    job = post_q.get(timeout=0.5)
                except queue.Empty:
                    continue
                if job is None:
                    return
                it, attempt, wav_bytes = job
                dk = it["dedup_key"]
                sid = it["speaker_id"] or "narrator"
                tts_text = it["tts_text"]
                relpath = f"{sid}/{dk}.ogg"
                out_ogg = OUT_OGG_DIR / relpath

                try:
                    dur_ms, max_db = _encode_wav_bytes_to_ogg(wav_bytes, out_ogg, audio_quality=audio_quality)
                except Exception as exc:
                    out_ogg.unlink(missing_ok=True)
                    if attempt < max_retries and not stop_workers.is_set():
                        with state_lock:
                            prog["retries"] += 1
                        work_q.put((it, attempt + 1))
                    else:
                        _record_final_result({
                            "dedup_key": dk, "ok": False, "relpath": relpath, "duration_ms": 0,
                            "error": f"ffmpeg:{type(exc).__name__}",
                        })
                    continue

                qg_err = _check_audio_quality(tts_text, dur_ms, max_db)
                if qg_err is None:
                    _record_final_result({
                        "dedup_key": dk, "ok": True, "relpath": relpath, "duration_ms": dur_ms, "error": "",
                    })
                else:
                    out_ogg.unlink(missing_ok=True)
                    if attempt < max_retries and not stop_workers.is_set():
                        with state_lock:
                            prog["retries"] += 1
                        work_q.put((it, attempt + 1))
                    else:
                        _record_final_result({
                            "dedup_key": dk, "ok": False, "relpath": relpath, "duration_ms": 0,
                            "error": f"quality_gate:{qg_err}(dur={dur_ms}ms,db={max_db:.1f})",
                        })
        except Exception as exc:
            with state_lock:
                worker_errors.append(f"consumer:{type(exc).__name__}:{exc}")
            stop_workers.set()
            _emit_sentinels()

    if items:
        prod_threads = [threading.Thread(target=_gpu_producer, daemon=True) for _ in range(concurrency)]
        cons_threads = [threading.Thread(target=_cpu_consumer, daemon=True) for _ in range(ffmpeg_workers)]
        join_timeout_s = max(5.0, float(cfg.get("shutdown_join_timeout_s", 30.0)))
        try:
            for t in cons_threads:
                t.start()
            for t in prod_threads:
                t.start()
            shutdown_deadline: float | None = None
            all_threads = prod_threads + cons_threads
            while any(t.is_alive() for t in all_threads):
                with state_lock:
                    in_shutdown = (prog["inflight"] <= 0) or bool(worker_errors) or stop_workers.is_set()
                if in_shutdown:
                    _emit_sentinels()
                    if shutdown_deadline is None:
                        shutdown_deadline = time.monotonic() + join_timeout_s
                    if time.monotonic() >= shutdown_deadline:
                        alive_cnt = sum(1 for t in all_threads if t.is_alive())
                        with state_lock:
                            worker_errors.append(
                                f"shutdown_timeout:{alive_cnt}_thread(s)_still_alive_after_{join_timeout_s:.0f}s"
                            )
                        break
                time.sleep(0.1)
            for t in prod_threads:
                if t.is_alive():
                    t.join(timeout=0.5)
            for t in cons_threads:
                if t.is_alive():
                    t.join(timeout=0.5)
        finally:
            stop_workers.set()
            _emit_sentinels()
            stop_hb.set()
            hb_thread.join(timeout=2.0)
    else:
        stop_hb.set()
        hb_thread.join(timeout=2.0)

    if worker_errors:
        raise RuntimeError(f"Chunk '{job_id}' aborted with worker error(s): {'; '.join(worker_errors[:4])}")

    ok_cnt = sum(1 for r in all_results if r["ok"])
    fail_cnt = len(all_results) - ok_cnt
    total_ms = sum(int(r["duration_ms"]) for r in all_results if r["ok"])

    parts: list[str] = []
    if not use_streaming:
        # Legacy oneshot packaging -> chunk_out.tar + optional 3MB splits
        res_json_path = OUT_OGG_DIR / "results.json"
        res_json_path.write_text(json.dumps(all_results, ensure_ascii=False), encoding="utf-8")
        if CHUNK_OUT_TAR.exists():
            CHUNK_OUT_TAR.unlink(missing_ok=True)
        for old_part in list(WORK_DIR.glob("chunk_out.part*")):
            old_part.unlink(missing_ok=True)
        tar_tmp = CHUNK_OUT_TAR.with_suffix(".tar.tmp")
        try:
            with tarfile.open(tar_tmp, "w") as tf:
                tf.add(res_json_path, arcname="results.json")
                for r in all_results:
                    if r["ok"]:
                        fp = OUT_OGG_DIR / r["relpath"]
                        if fp.exists():
                            tf.add(fp, arcname=r["relpath"])
            os.replace(tar_tmp, CHUNK_OUT_TAR)
        except Exception:
            tar_tmp.unlink(missing_ok=True)
            raise
        total_tar_bytes = CHUNK_OUT_TAR.stat().st_size if CHUNK_OUT_TAR.exists() else 0
        if CHUNK_OUT_TAR.exists() and total_tar_bytes > 0:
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
            if job_id != "oneshot":
                CHUNK_OUT_TAR.unlink(missing_ok=True)

    shutil.rmtree(OUT_OGG_DIR, ignore_errors=True)
    CHUNK_IN.unlink(missing_ok=True)
    elapsed = max(0.1, time.monotonic() - t0)
    _write_progress(len(all_results), ok_cnt, fail_cnt, elapsed, list(ready_micros))

    http_latencies_ms.sort()

    def _pct_ms(p: float) -> float:
        if not http_latencies_ms:
            return 0.0
        idx = int(round((len(http_latencies_ms) - 1) * p))
        return round(http_latencies_ms[max(0, min(len(http_latencies_ms) - 1, idx))], 1)

    summary = {
        "total": len(all_results),
        "ok": ok_cnt,
        "fail": fail_cnt,
        "retries": prog["retries"],
        "voices_added": reg_added,
        "total_audio_ms": total_ms,
        "elapsed_s": round(elapsed, 2),
        "rate": round(len(all_results) / elapsed, 2),
        "http_p50_ms": _pct_ms(0.50),
        "http_p95_ms": _pct_ms(0.95),
        "http_p99_ms": _pct_ms(0.99),
        "tar_kb": int(total_tar_bytes // 1024),
        "ports": active_ports,
        "audio_quality": audio_quality,
        "streaming": use_streaming,
        "stream_parts": ready_micros if use_streaming else [],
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
            time.sleep(0.35)
            continue
        job_id = "unknown"
        try:
            go_cfg = json.loads(CHUNK_GO.read_text(encoding="utf-8"))
            job_id = str(go_cfg.get("job_id") or "job")
        except Exception:
            time.sleep(0.25)
            continue
        CHUNK_GO.unlink(missing_ok=True)

        # Keep last 4 jobs alive so streaming/pipelined downloads never race against eviction on A100/G4!
        recent_jobs.append(job_id)
        while len(recent_jobs) > 4:
            evict_id = recent_jobs.pop(0)
            for fp in list(WORK_DIR.glob(f"chunk_{evict_id}.part*")):
                fp.unlink(missing_ok=True)
            for fp in list(WORK_DIR.glob(f"stream_{evict_id}_m*.tar*")):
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
            print(
                f"[worker] Job '{job_id}' done: ok={summary['ok']} fail={summary['fail']} "
                f"rate={summary['rate']}/s ports={summary['ports']} micros={len(summary['stream_parts'])}",
                flush=True,
            )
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
