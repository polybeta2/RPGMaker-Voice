"""Local controller for High-Speed Colab Web Bridge (Multi-Tunnel HTTP/2 + Chunked Upload + Range Resume + Browser-Drop).

Connects local RPGMaker-Voice workspace (`project.db` + `synth_leases`) to a user-started
Google Colab Web GPU runtime (high GPU priority: G4 / A100 / L4 / T4) without `colab-cli`:
  - Compresses speaker voices to 48kHz 128kbps Opus (~5.6x smaller) with content-hash dedup
    (`<speaker_id>_<sha256[:12]>`), filtering ONLY speakers needed by the claimed shard.
  - Compresses dialogue payload to gzipped JSON (~10x smaller).
  - Stripes resumable 4 MiB upload chunks (with per-chunk + final SHA256) and HTTP `Range`
    resumable micro-part downloads across N parallel `cloudflared --protocol http2` tunnels
    with adaptive routing and automatic failover.
  - Supports `browser-drop` fallback: packs ONE compact Opus+gzip tar to drag directly into
    Colab Web's `/content/rpgv_drop/` pane (Google GCP edge at 10-30 MB/s), auto-ingested once landed.
  - Full SQLite `synth_leases` ownership (`worker_id`), atomic tar validation, and verified remote stop.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import hmac
import io
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Any, Callable, Literal
import urllib.parse
import uuid

import httpx

from rpgv.db import ProjectDB

COLAB_WEB_WORKER_PREFIX = "colab_web:"
DEFAULT_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MiB slices -> never hit CF 100 MB cap or 100s timeout
DEFAULT_CHECKPOINT_LINES = 400         # ~10-15 MiB per micro-part tar -> fast Range-resumable pulls
DEFAULT_LEASE_TTL_MINUTES = 720
DEFAULT_DRIVE_OUT_DIR = "/content/drive/MyDrive/rpgv_exports"
REPO_RAW_BRIDGE_URL = (
    os.environ.get("RPGV_COLAB_WEB_BRIDGE_URL")
    or "https://raw.githubusercontent.com/polybeta2/RPGMaker-Voice/main/colab/colab_web_bridge.py"
)

_STATE_FILE_NAME = ".colab_web_state.json"
_SENSITIVE_STATE_KEYS = frozenset({"token", "colab_web_token", "api_key", "password", "hf_token"})
_SAFE_PART_NAME_RE = re.compile(r"^(?:autodl_)?part_\d{4,5}\.tar$")


def _emit(msg: str, log_fn: Callable[[str], None] | None = None) -> None:
    if log_fn is not None:
        try:
            log_fn(msg)
            return
        except Exception:
            pass
    print(msg, file=sys.stderr, flush=True)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(262144)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _make_httpx_client(url: str, *, timeout: float = 60.0) -> httpx.Client:
    """Create an httpx.Client defending against broken Windows `NO_PROXY=[::1]` (V4) & honoring loopback."""
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").lower()
    is_loopback = host in ("127.0.0.1", "localhost", "::1")
    if is_loopback:
        return httpx.Client(timeout=timeout, trust_env=False, follow_redirects=False)
    try:
        return httpx.Client(timeout=timeout, trust_env=True, follow_redirects=False)
    except httpx.InvalidURL:
        return httpx.Client(timeout=timeout, trust_env=False, follow_redirects=False)


def parse_tunnel_urls(raw: str | list[str] | tuple[str, ...]) -> list[str]:
    """Parse & validate one or more Colab Web bridge URLs (comma/whitespace/newline separated)."""
    items: list[str] = []
    if isinstance(raw, (list, tuple)):
        for x in raw:
            items.extend(re.split(r"[\s,;]+", str(x or "").strip()))
    else:
        items.extend(re.split(r"[\s,;]+", str(raw or "").strip()))

    urls: list[str] = []
    seen: set[str] = set()
    for item in items:
        s = item.strip().rstrip("/")
        if not s:
            continue
        p = urllib.parse.urlsplit(s)
        host = (p.hostname or "").lower()
        if p.scheme == "https" and host:
            pass
        elif p.scheme == "http" and host in ("127.0.0.1", "localhost", "::1"):
            pass
        else:
            raise ValueError(f"Unsupported or insecure Colab Web URL: {s!r} (expected https:// or loopback http://)")
        if s not in seen:
            seen.add(s)
            urls.append(s)
    if not urls:
        raise ValueError("At least one valid COLAB_WEB_URL is required.")
    return urls


def generate_colab_web_cell(
    *,
    tunnels: int = 3,
    protocol: Literal["http2", "quic"] = "http2",
    drive_offload: bool = False,
    drive_out_dir: str = DEFAULT_DRIVE_OUT_DIR,
    bridge_url: str = REPO_RAW_BRIDGE_URL,
) -> str:
    """Generate a compact, ready-to-paste 1-cell Python launcher for Google Colab Web."""
    n = max(1, min(4, int(tunnels)))
    proto = "quic" if protocol == "quic" else "http2"
    out_dir = (drive_out_dir or DEFAULT_DRIVE_OUT_DIR).strip()
    drive_lines = ""
    if drive_offload:
        drive_lines = (
            "from google.colab import drive\n"
            "drive.mount('/content/drive')\n"
        )
    return (
        "# === RPGMaker-Voice High-Speed Colab Web Bridge (Plan E: Multi-Tunnel HTTP/2 + Browser-Drop + Drive Offload) ===\n"
        "# 1. Choose GPU runtime in Colab Web (Pro tip: choosing G4 often falls back to A100 instead of L4!) and run this cell.\n"
        "# 2. Optional: add your read-only HF_TOKEN in Colab Secrets (left key icon) for fast model pulls.\n"
        "# 3. Copy COLAB_WEB_URLS & COLAB_WEB_TOKEN into `rpgv colab-web synth` or Web Studio!\n"
        "# 4. Keep this cell running during synthesis; disconnect runtime immediately when done (or after Drive export) to stop CU billing.\n"
        "import os, subprocess, sys\n"
        f"{drive_lines}"
        f"BRIDGE_URL = {bridge_url!r}\n"
        "subprocess.run(['curl', '-fsSL', '--max-time', '60', '-o', '/tmp/colab_web_bridge.py', BRIDGE_URL], check=True)\n"
        "_p = subprocess.Popen(\n"
        "    [sys.executable, '-u', '/tmp/colab_web_bridge.py',\n"
        f"     '--tunnels', '{n}', '--protocol', '{proto}', '--drive-out-dir', {out_dir!r}],\n"
        "    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,\n"
        ")\n"
        "try:\n"
        "    for _line in _p.stdout:\n"
        "        print(_line, end='', flush=True)\n"
        "finally:\n"
        "    _p.terminate()\n"
        "    _p.wait()\n"
    )


def _state_path(workspace_dir: Path) -> Path:
    return workspace_dir / _STATE_FILE_NAME


def _load_state(workspace_dir: Path) -> dict[str, Any]:
    p = _state_path(workspace_dir)
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_state(workspace_dir: Path, data: dict[str, Any]) -> None:
    cleaned = {k: v for k, v in data.items() if str(k).lower() not in _SENSITIVE_STATE_KEYS}
    p = _state_path(workspace_dir)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)


class MultiTunnelPool:
    """Adaptive multi-tunnel HTTP pool with EWMA scoring, striping, and automatic failover."""

    def __init__(self, urls: list[str], token: str) -> None:
        self.urls = list(urls)
        self.token = token.strip()
        if not self.urls:
            raise ValueError("MultiTunnelPool requires at least one URL")
        self._lock = threading.Lock()
        self._stats: dict[str, dict[str, float]] = {
            u: {"ewma_bps": 2_000_000.0, "errors": 0.0, "uses": 0.0} for u in self.urls
        }
        self._rr = 0

    def headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        h = {"Authorization": f"Bearer {self.token}"}
        if extra:
            h.update(extra)
        return h

    def pick_url(self, exclude: set[str] | None = None) -> str:
        ex = exclude or set()
        with self._lock:
            cands = [u for u in self.urls if u not in ex] or list(self.urls)
            if len(cands) == 1:
                self._stats[cands[0]]["uses"] += 1
                return cands[0]
            # Prefer healthy URLs (errors == 0), striped round-robin weighted by speed
            healthy = [u for u in cands if self._stats[u]["errors"] == 0]
            pool = healthy if healthy else sorted(cands, key=lambda u: (self._stats[u]["errors"], -self._stats[u]["ewma_bps"]))
            # Round-robin across healthy tunnels so parallel workers stripe evenly across all tunnels
            idx = self._rr % len(pool)
            self._rr += 1
            chosen = pool[idx]
            self._stats[chosen]["uses"] += 1
            return chosen

    def record_success(self, url: str, num_bytes: int, elapsed_s: float) -> None:
        bps = max(10_000.0, float(num_bytes) / max(0.01, elapsed_s))
        with self._lock:
            st = self._stats.get(url)
            if st is not None:
                st["errors"] = 0.0
                st["ewma_bps"] = 0.7 * st["ewma_bps"] + 0.3 * bps

    def record_error(self, url: str) -> None:
        with self._lock:
            st = self._stats.get(url)
            if st is not None:
                st["errors"] += 1.0
                st["ewma_bps"] *= 0.5

    def request_json(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        timeout: float = 30.0,
        retries: int = 4,
    ) -> tuple[int, dict[str, Any]]:
        tried: set[str] = set()
        last_exc: Exception | None = None
        for attempt in range(max(1, retries)):
            url = self.pick_url(exclude=tried if len(tried) < len(self.urls) else None)
            tried.add(url)
            t0 = time.monotonic()
            try:
                with _make_httpx_client(url, timeout=timeout) as client:
                    resp = client.request(
                        method,
                        f"{url}{path}",
                        headers=self.headers(),
                        json=json_body,
                    )
                if resp.status_code >= 500 and attempt + 1 < retries:
                    self.record_error(url)
                    time.sleep(min(4.0, 0.5 * (2**attempt)))
                    continue
                self.record_success(url, max(256, len(resp.content)), time.monotonic() - t0)
                try:
                    data = resp.json()
                except Exception:
                    data = {"ok": False, "error": resp.text[:300]}
                return resp.status_code, data if isinstance(data, dict) else {"data": data}
            except Exception as exc:
                last_exc = exc
                self.record_error(url)
                if attempt + 1 < retries:
                    time.sleep(min(4.0, 0.5 * (2**attempt)))
        raise RuntimeError(f"Colab Web {method} {path} failed across {len(self.urls)} tunnel(s): {last_exc}")


def probe_colab_web(
    *,
    urls: str | list[str],
    token: str,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Probe every tunnel URL in parallel, reporting GPU/VRAM/cached voices and per-tunnel latency."""
    parsed_urls = parse_tunnel_urls(urls)
    tok = (token or os.environ.get("COLAB_WEB_TOKEN") or "").strip()
    if not tok:
        raise ValueError("COLAB_WEB_TOKEN is required.")

    def _probe_one(u: str) -> dict[str, Any]:
        t0 = time.monotonic()
        try:
            with _make_httpx_client(u, timeout=timeout) as client:
                r = client.get(f"{u}/health", headers={"Authorization": f"Bearer {tok}"})
            ms = round((time.monotonic() - t0) * 1000.0, 1)
            if r.status_code == 200:
                return {"url": u, "ok": True, "status_code": 200, "latency_ms": ms, "health": r.json()}
            return {"url": u, "ok": False, "status_code": r.status_code, "latency_ms": ms, "error": r.text[:200]}
        except Exception as exc:
            return {
                "url": u,
                "ok": False,
                "status_code": 0,
                "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                "error": f"{type(exc).__name__}: {exc}",
            }

    with ThreadPoolExecutor(max_workers=min(4, len(parsed_urls))) as pool:
        results = list(pool.map(_probe_one, parsed_urls))

    healthy = [r for r in results if r["ok"]]
    primary = healthy[0]["health"] if healthy else {}
    return {
        "ok": len(healthy) > 0,
        "healthy_tunnels": len(healthy),
        "total_tunnels": len(parsed_urls),
        "tunnels": [{k: v for k, v in r.items() if k != "health"} for r in results],
        "gpu": primary.get("gpu", ""),
        "vram_mib": primary.get("vram_mib", 0),
        "instances": primary.get("instances", 0),
        "max_batch": primary.get("max_batch", 0),
        "concurrency": primary.get("concurrency", 0),
        "fast_batch_decode": bool(primary.get("fast_batch_decode", False)),
        "ready": bool(primary.get("ready", False)),
        "cached_voices_count": int(primary.get("cached_voices_count", 0)),
        "active_job": str(primary.get("active_job", "")),
        "job_state": str(primary.get("job_state", "")),
        "browser_drop_dir": str(primary.get("browser_drop_dir", "/content/rpgv_drop")),
        "browser_drop_files": primary.get("browser_drop_files") or [],
        "drive_mounted": bool(primary.get("drive_mounted", False)),
        "drive_out_dir": str(primary.get("drive_out_dir", DEFAULT_DRIVE_OUT_DIR)),
    }


def _format_eta(seconds: float | None) -> str:
    if seconds is None or seconds <= 0:
        return "0s"
    sec = int(round(seconds))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m"
    if m > 0:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def _format_progress_bar(done: int, total: int, width: int = 16) -> str:
    if total <= 0:
        return "[" + ("░" * width) + "]"
    ratio = max(0.0, min(1.0, float(done) / float(total)))
    filled = int(round(ratio * width))
    return "[" + ("█" * filled) + ("░" * (width - filled)) + "]"


def get_colab_web_job_status(workspace_dir: Path, *, db: ProjectDB | None = None) -> dict[str, Any]:
    st = _load_state(workspace_dir)
    active_leases = 0
    if db is not None:
        try:
            row = db.conn.execute(
                "SELECT COUNT(*) FROM synth_leases WHERE worker_id LIKE 'colab_web:%' AND expires_at > datetime('now')"
            ).fetchone()
            active_leases = int(row[0]) if row else 0
        except Exception:
            active_leases = 0
    done = int(st.get("done", 0))
    total = int(st.get("total", 0))
    rate_lps = float(st.get("rate_lps", 0.0))
    progress_pct = round(min(100.0, (done * 100.0 / total)), 2) if total > 0 else 0.0
    raw_eta = st.get("eta_s")
    if raw_eta is not None:
        eta_s: float | None = max(0.0, float(raw_eta))
    elif total > done and rate_lps > 0 and st.get("state") == "running":
        eta_s = round((total - done) / rate_lps, 1)
    else:
        eta_s = None
    return {
        "state": st.get("state", "idle"),
        "job_id": st.get("job_id", ""),
        "worker_id": st.get("worker_id", ""),
        "upload_mode": st.get("upload_mode", "tunnel"),
        "download_mode": st.get("download_mode", "tunnel"),
        "urls_count": len(st.get("urls") or []),
        "urls": st.get("urls") or [],
        "gpu": st.get("gpu", ""),
        "done": done,
        "ok": int(st.get("ok", 0)),
        "fail": int(st.get("fail", 0)),
        "total": total,
        "progress_pct": progress_pct,
        "rate_lps": rate_lps,
        "rtf": float(st.get("rtf", 0.0)),
        "eta_s": eta_s,
        "started_at": st.get("started_at", ""),
        "elapsed_s": float(st.get("elapsed_s", 0.0)),
        "parts_ready": int(st.get("parts_ready", 0)),
        "parts_bytes": int(st.get("parts_bytes", 0)),
        "worker_alive": bool(st.get("worker_alive", st.get("state") == "running")),
        "drop_bundle_path": st.get("drop_bundle_path", ""),
        "drive_out_dir": st.get("drive_out_dir", DEFAULT_DRIVE_OUT_DIR),
        "drive_export_path": st.get("drive_export_path", ""),
        "drive_export_filename": st.get("drive_export_filename", ""),
        "drive_export_bytes": int(st.get("drive_export_bytes", 0)),
        "drive_export_sha256": st.get("drive_export_sha256", ""),
        "error": st.get("error"),
        "updated_at": st.get("updated_at", ""),
        "active_leases": active_leases,
    }


def _encode_single_voice_opus(src_wav: Path, dst_opus: Path) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        proc = subprocess.run(
            [
                ffmpeg, "-nostdin", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(src_wav), "-ar", "48000", "-c:a", "libopus", "-b:a", "128k",
                str(dst_opus),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and dst_opus.exists() and dst_opus.stat().st_size > 128:
            return dst_opus
    # Fallback: copy raw WAV cleanly if ffmpeg/libopus unavailable (e.g. minimal test env)
    dst_wav = dst_opus.with_suffix(".wav")
    shutil.copyfile(src_wav, dst_wav)
    return dst_wav


def _collect_required_voices(
    db: ProjectDB,
    workspace_dir: Path,
    speaker_ids: set[str],
) -> dict[str, tuple[str, Path]]:
    """Return `{speaker_id: (cache_key, wav_path)}` keyed by `<speaker_id>_<sha256[:12]>`."""
    speakers = {str(s["speaker_id"]): s for s in db.get_speakers(enabled_only=False)}
    out: dict[str, tuple[str, Path]] = {}
    missing: list[str] = []
    for sid in sorted(speaker_ids):
        sp = speakers.get(sid)
        ref_rel = str((sp or {}).get("ref_audio_path") or "").strip()
        if not ref_rel:
            missing.append(sid)
            continue
        p = Path(ref_rel)
        if not p.is_absolute():
            p = workspace_dir / ref_rel
        if not p.exists():
            missing.append(sid)
            continue
        sha12 = _sha256_file(p)[:12]
        out[sid] = (f"{sid}_{sha12}", p)
    if missing:
        raise ValueError(f"Missing locked reference WAV for {len(missing)} speaker(s): {missing[:5]}")
    return out


def _build_voices_opus_tar(
    required_voices: dict[str, tuple[str, Path]],
    cached_remote_keys: set[str],
    out_tar: Path,
    *,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[int, int, int]:
    """Encode ONLY non-cached voices to 48kHz 128kbps Opus and tar them. Returns (encoded_cnt, skipped_cnt, raw_bytes)."""
    to_encode: list[tuple[str, Path]] = []
    skipped = 0
    raw_bytes = 0
    for _sid, (ckey, wav_p) in sorted(required_voices.items()):
        if ckey in cached_remote_keys:
            skipped += 1
            continue
        raw_bytes += wav_p.stat().st_size
        to_encode.append((ckey, wav_p))

    if not to_encode:
        return 0, skipped, 0

    tmp_dir = Path(tempfile.mkdtemp(prefix="rpgv_cw_opus_"))
    try:
        workers = max(1, min(12, os.cpu_count() or 4))

        def _work(item: tuple[str, Path]) -> tuple[str, Path]:
            ckey, wp = item
            out_f = _encode_single_voice_opus(wp, tmp_dir / f"{ckey}.opus")
            return ckey, out_f

        with ThreadPoolExecutor(max_workers=workers) as pool:
            encoded = list(pool.map(_work, to_encode))

        if len(encoded) != len(to_encode):
            raise RuntimeError(f"Voice encode mismatch: {len(encoded)}/{len(to_encode)}")

        tmp_tar = out_tar.with_suffix(".tar.tmp")
        with tarfile.open(tmp_tar, "w") as tf:
            for _ckey, fp in encoded:
                tf.add(fp, arcname=fp.name)
        os.replace(tmp_tar, out_tar)
        comp_mb = out_tar.stat().st_size / (1024 * 1024)
        raw_mb = raw_bytes / (1024 * 1024)
        ratio = (raw_mb / comp_mb) if comp_mb > 0.01 else 1.0
        _emit(
            f"[colab-web] Encoded {len(encoded)} voices -> {comp_mb:.2f} MiB (raw {raw_mb:.2f} MiB, {ratio:.1f}x smaller; skipped {skipped} cached)",
            log_fn,
        )
        return len(encoded), skipped, raw_bytes
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def upload_file_chunked(
    pool: MultiTunnelPool,
    file_path: Path,
    *,
    purpose: Literal["voices_opus", "payload_gz", "browser_bundle"],
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    max_workers: int | None = None,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Upload a file via resumable N-MiB SHA256-verified chunks striped across all healthy tunnels."""
    total_bytes = file_path.stat().st_size
    file_sha = _sha256_file(file_path)
    csize = max(4096, min(16 * 1024 * 1024, int(chunk_bytes)))
    total_chunks = max(1, (total_bytes + csize - 1) // csize)
    upload_id = f"up_{uuid.uuid4().hex[:12]}"
    workers = max_workers or min(6, max(2, len(pool.urls) * 2))

    _emit(
        f"[colab-web] Uploading {file_path.name} ({total_bytes / (1024 * 1024):.2f} MiB) "
        f"in {total_chunks} chunk(s) across {len(pool.urls)} tunnel(s)...",
        log_fn,
    )

    t0 = time.monotonic()
    bytes_done = 0
    done_lock = threading.Lock()

    def _upload_one(chunk_idx: int) -> None:
        nonlocal bytes_done
        if cancel_event and cancel_event.is_set():
            raise KeyboardInterrupt("Upload cancelled")
        offset = chunk_idx * csize
        with file_path.open("rb") as f:
            f.seek(offset)
            data = f.read(csize)
        chunk_sha = _sha256_bytes(data)

        tried: set[str] = set()
        last_err: Exception | None = None
        for attempt in range(5):
            if cancel_event and cancel_event.is_set():
                raise KeyboardInterrupt("Upload cancelled")
            url = pool.pick_url(exclude=tried if len(tried) < len(pool.urls) else None)
            tried.add(url)
            ct0 = time.monotonic()
            try:
                with _make_httpx_client(url, timeout=90.0) as client:
                    resp = client.put(
                        f"{url}/upload/{upload_id}/{chunk_idx}",
                        content=data,
                        headers=pool.headers(
                            {
                                "Content-Type": "application/octet-stream",
                                "X-Chunk-SHA256": chunk_sha,
                            }
                        ),
                    )
                if resp.status_code == 200:
                    pool.record_success(url, len(data), time.monotonic() - ct0)
                    with done_lock:
                        bytes_done += len(data)
                        cur = bytes_done
                    if on_progress:
                        mb_s = (cur / (1024 * 1024)) / max(0.01, time.monotonic() - t0)
                        on_progress(cur, total_bytes, f"upload {file_path.name} ({mb_s:.2f} MiB/s)")
                    return
                pool.record_error(url)
                last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            except Exception as exc:
                pool.record_error(url)
                last_err = exc
            time.sleep(min(5.0, 0.5 * (2**attempt)))
        raise RuntimeError(f"Chunk {chunk_idx}/{total_chunks} failed after retries: {last_err}")

    if workers <= 1 or total_chunks == 1:
        for idx in range(total_chunks):
            _upload_one(idx)
    else:
        with ThreadPoolExecutor(max_workers=min(workers, total_chunks)) as ex:
            futs = [ex.submit(_upload_one, idx) for idx in range(total_chunks)]
            for fut in as_completed(futs):
                fut.result()

    status, commit_res = pool.request_json(
        "POST",
        f"/upload/{upload_id}/commit",
        json_body={
            "total_chunks": total_chunks,
            "sha256": file_sha,
            "purpose": purpose,
            "filename": file_path.name,
        },
        timeout=180.0,
        retries=3,
    )
    if status != 200 or not commit_res.get("ok"):
        raise RuntimeError(f"Upload commit failed ({status}): {commit_res}")

    el = max(0.01, time.monotonic() - t0)
    _emit(
        f"[colab-web] Uploaded & verified {file_path.name} in {el:.1f}s "
        f"({(total_bytes / (1024 * 1024)) / el:.2f} MiB/s)",
        log_fn,
    )
    return commit_res


def download_part_resumable(
    pool: MultiTunnelPool,
    part_name: str,
    dest_path: Path,
    *,
    expected_sha256: str = "",
    cancel_event: threading.Event | None = None,
    max_retries: int = 6,
) -> Path:
    """Download a micro-part `.tar` with HTTP `Range` resume across sibling tunnels + SHA256 verification."""
    if not _SAFE_PART_NAME_RE.fullmatch(part_name):
        raise ValueError(f"Invalid part name: {part_name!r}")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(".tar.part.tmp")

    tried: set[str] = set()
    last_err: Exception | None = None
    remote_sha = expected_sha256.strip().lower()

    for attempt in range(max_retries):
        if cancel_event and cancel_event.is_set():
            raise KeyboardInterrupt("Download cancelled")
        url = pool.pick_url(exclude=tried if len(tried) < len(pool.urls) else None)
        tried.add(url)
        offset = tmp_path.stat().st_size if tmp_path.exists() else 0
        req_headers = pool.headers()
        if offset > 0:
            req_headers["Range"] = f"bytes={offset}-"

        t0 = time.monotonic()
        written_this_try = 0
        try:
            with _make_httpx_client(url, timeout=90.0) as client:
                with client.stream("GET", f"{url}/parts/{part_name}", headers=req_headers) as resp:
                    hdr_sha = (resp.headers.get("X-File-SHA256") or "").strip().lower()
                    if hdr_sha and not remote_sha:
                        remote_sha = hdr_sha

                    if resp.status_code == 416 and offset > 0:
                        # Local temp already >= remote file; verify SHA below
                        pass
                    elif resp.status_code == 206:
                        mode = "ab"
                        with tmp_path.open(mode) as out_f:
                            for chunk in resp.iter_bytes(chunk_size=131072):
                                if cancel_event and cancel_event.is_set():
                                    raise KeyboardInterrupt("Download cancelled")
                                out_f.write(chunk)
                                written_this_try += len(chunk)
                    elif resp.status_code == 200:
                        with tmp_path.open("wb") as out_f:
                            for chunk in resp.iter_bytes(chunk_size=131072):
                                if cancel_event and cancel_event.is_set():
                                    raise KeyboardInterrupt("Download cancelled")
                                out_f.write(chunk)
                                written_this_try += len(chunk)
                    else:
                        pool.record_error(url)
                        last_err = RuntimeError(f"GET /parts/{part_name} HTTP {resp.status_code}")
                        time.sleep(min(4.0, 0.5 * (2**attempt)))
                        continue

            pool.record_success(url, max(256, written_this_try), time.monotonic() - t0)
            actual_sha = _sha256_file(tmp_path)
            if remote_sha and not hmac.compare_digest(actual_sha, remote_sha):
                # Corrupt/stale partial file -> wipe and retry fresh
                tmp_path.unlink(missing_ok=True)
                last_err = RuntimeError(f"SHA256 mismatch on {part_name}: got {actual_sha[:12]} expected {remote_sha[:12]}")
                pool.record_error(url)
                continue
            os.replace(tmp_path, dest_path)
            return dest_path
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            pool.record_error(url)
            last_err = exc
            time.sleep(min(4.0, 0.5 * (2**attempt)))

    raise RuntimeError(f"Failed to download {part_name} after {max_retries} attempts: {last_err}")


def _normalize_tar_rel(name: str) -> str:
    norm = name.replace("\\", "/").strip()
    while norm.startswith("./"):
        norm = norm[2:]
    if not norm or norm.startswith("/") or PureWindowsPath(name).drive:
        raise ValueError(f"Unsafe tar member path: {name!r}")
    parts = PurePosixPath(norm).parts
    if not parts or any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"Unsafe tar member path: {name!r}")
    return "/".join(parts)


def _import_part_tar(
    db: ProjectDB,
    workspace_dir: Path,
    tar_path: Path,
    *,
    worker_id: str | None = None,
) -> tuple[int, int]:
    """Traversal-safe tar extraction + worker_id-scoped SQLite commit returning (ok_transitioned, fail_transitioned)."""
    audio_root = (workspace_dir / "audio").resolve()
    audio_root.mkdir(parents=True, exist_ok=True)

    with tarfile.open(tar_path, "r:*") as tf:
        try:
            res_member = tf.getmember("results.json")
        except KeyError as exc:
            raise RuntimeError(f"Part tar {tar_path.name} missing required results.json") from exc
        raw_res_f = tf.extractfile(res_member)
        if raw_res_f is None:
            raise RuntimeError(f"Cannot read results.json from {tar_path.name}")
        results = json.loads(raw_res_f.read().decode("utf-8"))
        if not isinstance(results, list):
            raise RuntimeError(f"Malformed results.json in {tar_path.name}")

        # Validate & extract all non-results audio members safely first
        for m in tf.getmembers():
            if m.name == "results.json" or m.isdir():
                continue
            if not m.isfile() or m.issym() or m.islnk() or m.isdev():
                raise ValueError(f"Unsafe non-regular member in {tar_path.name}: {m.name!r}")
            rel = _normalize_tar_rel(m.name)
            dst = (audio_root / rel).resolve()
            if not dst.is_relative_to(audio_root):
                raise ValueError(f"Tar member escapes audio_root: {m.name!r}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(m)
            if src is None:
                continue
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            try:
                with src, tmp.open("wb") as out_f:
                    shutil.copyfileobj(src, out_f, length=131072)
                os.replace(tmp, dst)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise

    ok_cnt = 0
    fail_cnt = 0
    for rec in results:
        if not isinstance(rec, dict):
            continue
        dk = str(rec.get("dedup_key") or "").strip()
        if not dk:
            continue
        if rec.get("ok"):
            rel = _normalize_tar_rel(str(rec.get("relpath") or ""))
            dst_check = (audio_root / rel).resolve()
            if not dst_check.is_relative_to(audio_root) or not dst_check.exists():
                continue
            dur_ms = int(rec.get("duration_ms") or 0)
            model = str(rec.get("model") or "v5-Small-MF")
            changed = db.mark_dedup_done(dk, rel, dur_ms, model, worker_id=worker_id)
            if changed > 0:
                ok_cnt += 1
        else:
            err = str(rec.get("error") or "colab_web synth failed")[:300]
            changed = db.mark_dedup_failed(dk, err, worker_id=worker_id)
            if changed > 0:
                fail_cnt += 1
    if ok_cnt > 0 or fail_cnt > 0:
        db.bump_rev()
    return ok_cnt, fail_cnt


def pack_browser_drop_bundle(
    db: ProjectDB,
    workspace_dir: Path,
    *,
    items: list[dict[str, Any]],
    required_voices: dict[str, tuple[str, Path]],
    cached_remote_keys: set[str] | None = None,
    job_id: str,
    audio_quality: str = "balanced",
    out_path: Path | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Pack a single compact Opus+gzip tar for direct Chrome drag-and-drop into Colab Web `/content/rpgv_drop/`."""
    bundle_path = out_path or (workspace_dir / f"colab_web_drop_{job_id}.tar")
    tmp_dir = Path(tempfile.mkdtemp(prefix="rpgv_cw_drop_"))
    try:
        voices_tar = tmp_dir / "voices_opus.tar"
        enc_cnt, skip_cnt, _ = _build_voices_opus_tar(
            required_voices,
            cached_remote_keys or set(),
            voices_tar,
            log_fn=log_fn,
        )
        payload_gz = tmp_dir / "payload.json.gz"
        payload_obj = {
            "job_id": job_id,
            "audio_quality": audio_quality,
            "items": items,
        }
        payload_gz.write_bytes(gzip.compress(json.dumps(payload_obj, ensure_ascii=False).encode("utf-8"), compresslevel=6))

        tmp_bundle = bundle_path.with_suffix(".tar.tmp")
        with tarfile.open(tmp_bundle, "w") as tf:
            tf.add(payload_gz, arcname="payload.json.gz")
            if enc_cnt > 0 and voices_tar.exists():
                tf.add(voices_tar, arcname="voices_opus.tar")
        os.replace(tmp_bundle, bundle_path)
        sha = _sha256_file(bundle_path)
        size = bundle_path.stat().st_size
        return {
            "bundle_path": str(bundle_path),
            "filename": bundle_path.name,
            "size_bytes": size,
            "size_mb": round(size / (1024 * 1024), 2),
            "sha256": sha,
            "voices_encoded": enc_cnt,
            "voices_skipped_cached": skip_cnt,
            "lines": len(items),
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def stop_colab_web_worker(
    workspace_dir: Path,
    *,
    db: ProjectDB | None = None,
    urls: str | list[str] | None = None,
    token: str = "",
    worker_id: str = "",
    release_leases: bool = True,
) -> dict[str, Any]:
    """Verified remote stop FIRST, then release SQLite leases ONLY after confirmed kill (A3+FE-03 parity)."""
    st = _load_state(workspace_dir)
    resolved_worker_id = worker_id.strip() or str(st.get("worker_id") or "").strip()
    raw_urls = urls if urls else (st.get("urls") or [])
    tok = (token or os.environ.get("COLAB_WEB_TOKEN") or "").strip()

    if not raw_urls or not tok:
        return {
            "ok": False,
            "remote_killed": False,
            "leases_released": 0,
            "worker_id": resolved_worker_id,
            "error": "Missing COLAB_WEB_URLS or COLAB_WEB_TOKEN; cannot verify remote stop.",
            "billing_reminder": "请前往 Google Colab Web 页面手动点击「断开连接并删除运行时」以停止 CU 计费。",
        }

    try:
        parsed_urls = parse_tunnel_urls(raw_urls)
    except ValueError as exc:
        return {
            "ok": False,
            "remote_killed": False,
            "leases_released": 0,
            "worker_id": resolved_worker_id,
            "error": str(exc),
            "billing_reminder": "请前往 Google Colab Web 页面手动点击「断开连接并删除运行时」以停止 CU 计费。",
        }

    pool = MultiTunnelPool(parsed_urls, tok)
    try:
        status_code, res = pool.request_json("POST", "/jobs/stop", json_body={}, timeout=20.0, retries=2)
    except Exception as exc:
        return {
            "ok": False,
            "remote_killed": False,
            "leases_released": 0,
            "worker_id": resolved_worker_id,
            "error": f"Remote stop request failed: {exc}",
            "billing_reminder": "未能确认远端停止！请直接到 Google Colab Web 页面停止运行时。",
        }

    remote_killed = status_code == 200 and bool(res.get("remote_killed"))
    if not remote_killed:
        return {
            "ok": False,
            "remote_killed": False,
            "leases_released": 0,
            "worker_id": resolved_worker_id,
            "error": str(res.get("error") or f"Bridge returned HTTP {status_code} without confirmed kill"),
            "billing_reminder": "远端进程未确认停止！请直接到 Google Colab Web 页面停止运行时。",
        }

    released = 0
    if release_leases and db is not None and resolved_worker_id:
        released = db.release_synth_leases(worker_id=resolved_worker_id)
        db.bump_rev()

    st["state"] = "stopped"
    st["error"] = None
    st["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _save_state(workspace_dir, st)

    return {
        "ok": True,
        "remote_killed": True,
        "leases_released": released,
        "worker_id": resolved_worker_id,
        "error": None,
        "billing_reminder": "远端合成任务已停止。如不再继续合成，请记得在 Colab Web 点击「断开连接并删除运行时」以停止 CU 计费。",
    }


def export_colab_web_drive(
    workspace_dir: Path,
    *,
    urls: str | list[str] | None = None,
    token: str = "",
    drive_out_dir: str = "",
    cleanup_parts: bool = False,
) -> dict[str, Any]:
    """Trigger on-demand Google Drive bundle export on a running Colab Web Bridge (compute-egress decoupling)."""
    st = _load_state(workspace_dir)
    raw_urls = urls if urls else (st.get("urls") or [])
    tok = (token or os.environ.get("COLAB_WEB_TOKEN") or "").strip()
    if not raw_urls or not tok:
        raise ValueError("Both COLAB_WEB_URLS and COLAB_WEB_TOKEN are required to export parts to Drive.")
    parsed_urls = parse_tunnel_urls(raw_urls)
    pool = MultiTunnelPool(parsed_urls, tok)
    sc, res = pool.request_json(
        "POST",
        "/jobs/export-drive",
        json_body={
            "job_id": str(st.get("job_id") or ""),
            "drive_out_dir": (drive_out_dir or str(st.get("drive_out_dir") or DEFAULT_DRIVE_OUT_DIR)).strip(),
            "cleanup_parts": bool(cleanup_parts),
        },
        timeout=300.0,
        retries=2,
    )
    if sc != 200 or not res.get("ok"):
        raise RuntimeError(f"Drive export failed (HTTP {sc}): {res.get('error') or res}")

    st["drive_export_path"] = str(res.get("drive_export_path") or "")
    st["drive_export_filename"] = str(res.get("drive_export_filename") or "")
    st["drive_export_bytes"] = int(res.get("drive_export_bytes") or 0)
    st["drive_export_sha256"] = str(res.get("drive_export_sha256") or "")
    st["state"] = "awaiting_bundle_import"
    st["error"] = None
    st["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _save_state(workspace_dir, st)

    return {
        **res,
        "billing_reminder": "已打包保存到 Google Drive！现在可立即断开并删除 Colab 运行时停计费，从 Drive 高速下载到本地后执行 `rpgv colab-web import-bundle` 一键导入。",
    }


def import_colab_web_bundle(
    db: ProjectDB,
    workspace_dir: Path,
    bundle_path: str | Path,
    *,
    expected_sha256: str = "",
    release_leases: bool = True,
    on_progress: Callable[[int, int, str], None] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Import a downloaded Colab Web / Drive bundle `.tar`, single part `.tar`, or directory of part tars into `audio/` + DB."""
    src = Path(bundle_path).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Bundle path does not exist: {src}")

    st = _load_state(workspace_dir)
    exp_sha = expected_sha256.strip().lower()
    if not exp_sha and src.is_file() and st.get("drive_export_filename") == src.name and st.get("drive_export_sha256"):
        exp_sha = str(st["drive_export_sha256"]).strip().lower()

    if src.is_file() and exp_sha:
        actual_sha = _sha256_file(src)
        if not hmac.compare_digest(actual_sha, exp_sha):
            raise ValueError(f"Bundle SHA256 mismatch: expected {exp_sha[:12]}, got {actual_sha[:12]}")

    tmp_extract: Path | None = None
    part_files: list[Path] = []
    try:
        if src.is_dir():
            part_files = sorted(
                p for p in src.iterdir()
                if p.is_file() and p.suffix.lower() == ".tar"
            )
            if not part_files:
                raise ValueError(f"No .tar part files found in directory: {src}")
        else:
            with tarfile.open(src, "r:*") as tf:
                names = [m.name for m in tf.getmembers() if m.isfile()]
                if "results.json" in names:
                    part_files = [src]
                else:
                    nested = [
                        m for m in tf.getmembers()
                        if m.isfile() and not m.issym() and not m.islnk() and not m.isdev() and m.name.lower().endswith(".tar")
                    ]
                    if not nested:
                        raise ValueError(f"Tar {src.name} contains neither results.json nor nested part *.tar archives.")
                    tmp_extract = Path(tempfile.mkdtemp(prefix="rpgv_cw_import_", dir=str(workspace_dir)))
                    tmp_root = tmp_extract.resolve()
                    _emit(f"[colab-web] Extracting {len(nested)} nested part tar(s) from {src.name}...", log_fn)
                    for m in sorted(nested, key=lambda x: x.name):
                        rel = _normalize_tar_rel(m.name)
                        out_p = (tmp_root / Path(rel).name).resolve()
                        if not out_p.is_relative_to(tmp_root):
                            raise ValueError(f"Unsafe nested tar member: {m.name!r}")
                        fobj = tf.extractfile(m)
                        if fobj is None:
                            continue
                        with fobj, out_p.open("wb") as out_f:
                            shutil.copyfileobj(fobj, out_f, length=1048576)
                        part_files.append(out_p)

        total_parts = len(part_files)
        imported_ok = 0
        imported_fail = 0
        for idx, pf in enumerate(part_files, start=1):
            ok_c, fail_c = _import_part_tar(db, workspace_dir, pf, worker_id=None)
            imported_ok += ok_c
            imported_fail += fail_c
            _emit(
                f"[colab-web] Imported {pf.name} ({idx}/{total_parts}): +{ok_c} ok / +{fail_c} fail",
                log_fn,
            )
            if on_progress:
                on_progress(idx, total_parts, f"importing {pf.name} (+{imported_ok} ok)")

        released = 0
        if release_leases:
            wid = str(st.get("worker_id") or "").strip()
            if wid:
                released = db.release_synth_leases(worker_id=wid)
                if released > 0:
                    db.bump_rev()

        st["state"] = "completed"
        st["ok"] = int(st.get("ok") or 0) + imported_ok
        st["fail"] = int(st.get("fail") or 0) + imported_fail
        st["done"] = max(int(st.get("done") or 0), st["ok"] + st["fail"])
        st["error"] = None
        st["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _save_state(workspace_dir, st)

        return {
            "ok": True,
            "bundle_path": str(src),
            "parts_imported": total_parts,
            "imported_ok": imported_ok,
            "imported_fail": imported_fail,
            "leases_released": released,
            "data_rev": db.get_data_rev(),
        }
    finally:
        if tmp_extract is not None:
            shutil.rmtree(tmp_extract, ignore_errors=True)


def run_colab_web_synthesis(
    db: ProjectDB,
    workspace_dir: Path,
    *,
    urls: str | list[str],
    token: str,
    upload_mode: Literal["tunnel", "browser-drop"] = "tunnel",
    download_mode: Literal["tunnel", "drive"] = "tunnel",
    drive_out_dir: str = DEFAULT_DRIVE_OUT_DIR,
    shard_size: int = 0,
    order: Literal["asc", "desc"] = "asc",
    checkpoint_lines: int = DEFAULT_CHECKPOINT_LINES,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    audio_quality: Literal["balanced", "high"] = "balanced",
    tier_filter: str = "all",
    scene_filter: str = "all",
    speaker_filter: str | None = None,
    require_locked_voice: bool = True,
    worker_id: str = "",
    poll_interval_sec: float = 4.0,
    browser_drop_timeout_sec: float = 1800.0,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run full streaming synthesis against a Colab Web Bridge with SQLite shard leasing."""
    parsed_urls = parse_tunnel_urls(urls)
    tok = (token or os.environ.get("COLAB_WEB_TOKEN") or "").strip()
    if not tok:
        raise ValueError("COLAB_WEB_TOKEN is required.")

    pool = MultiTunnelPool(parsed_urls, tok)
    probe = probe_colab_web(urls=parsed_urls, token=tok)
    if not probe["ok"]:
        raise RuntimeError(f"Colab Web Bridge unreachable on all {len(parsed_urls)} tunnel(s): {probe['tunnels']}")

    wid = worker_id.strip() or f"{COLAB_WEB_WORKER_PREFIX}{uuid.uuid4().hex[:12]}"
    job_id = f"cw_{uuid.uuid4().hex[:8]}"

    # 1. Query pending unleased dedup groups
    groups = db.get_pending_synth_groups(
        limit=None,
        speaker_filter=speaker_filter,
        require_locked_voice=require_locked_voice,
        exclude_leased_for=wid,
        tier_filter=None if tier_filter == "all" else tier_filter,
        scene_filter=scene_filter,
    )
    if order == "desc":
        groups.reverse()
    if shard_size > 0:
        groups = groups[:shard_size]
    if not groups:
        return {
            "ok": True,
            "worker_id": wid,
            "job_id": job_id,
            "claimed": 0,
            "imported_ok": 0,
            "imported_fail": 0,
            "message": "No pending unleased lines to synthesize.",
        }

    dedup_keys = [str(g["dedup_key"]) for g in groups]
    claimed = db.claim_synth_leases(dedup_keys, wid, ttl_minutes=DEFAULT_LEASE_TTL_MINUTES)
    claimed_set = set(claimed)
    groups = [g for g in groups if str(g["dedup_key"]) in claimed_set]
    if not groups:
        return {
            "ok": True,
            "worker_id": wid,
            "job_id": job_id,
            "claimed": 0,
            "imported_ok": 0,
            "imported_fail": 0,
            "message": "All candidate lines were leased by another worker.",
        }

    stage_dir = workspace_dir / f".colab_web_stage_{job_id}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    imported_ok = 0
    imported_fail = 0
    imported_parts: set[str] = set()
    state_obj: dict[str, Any] = {
        "state": "uploading",
        "job_id": job_id,
        "worker_id": wid,
        "upload_mode": upload_mode,
        "download_mode": download_mode,
        "drive_out_dir": (drive_out_dir or DEFAULT_DRIVE_OUT_DIR).strip(),
        "drive_export_path": "",
        "drive_export_filename": "",
        "drive_export_bytes": 0,
        "drive_export_sha256": "",
        "urls": parsed_urls,
        "gpu": probe.get("gpu", ""),
        "done": 0,
        "ok": 0,
        "fail": 0,
        "total": len(groups),
        "rate_lps": 0.0,
        "rtf": 0.0,
        "drop_bundle_path": "",
        "error": None,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _save_state(workspace_dir, state_obj)

    try:
        # 2. Check remote voice inventory & build content-hash map ONLY for speakers in this shard
        speaker_ids = {str(g["speaker_id"]) for g in groups}
        required_voices = _collect_required_voices(db, workspace_dir, speaker_ids)

        st_inv, inv_res = pool.request_json("GET", "/voices/inventory", timeout=20.0)
        cached_keys = set(inv_res.get("cached_keys") or []) if st_inv == 200 else set()

        payload_items = [
            {
                "dedup_key": str(g["dedup_key"]),
                "speaker_id": str(g["speaker_id"]),
                "voice_cache_key": required_voices[str(g["speaker_id"])][0],
                "tts_text": str(g["tts_text"] or g["jp_text"] or ""),
                "style_caption": str(g["style_caption"] or ""),
            }
            for g in groups
        ]

        # 3. Upload via Multi-Tunnel Chunked HTTP OR Browser-Drop Direct GCP Edge
        if upload_mode == "browser-drop":
            drop_info = pack_browser_drop_bundle(
                db,
                workspace_dir,
                items=payload_items,
                required_voices=required_voices,
                cached_remote_keys=cached_keys,
                job_id=job_id,
                audio_quality=audio_quality,
                log_fn=log_fn,
            )
            state_obj["state"] = "waiting_browser_drop"
            state_obj["drop_bundle_path"] = drop_info["bundle_path"]
            state_obj["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            _save_state(workspace_dir, state_obj)

            drop_dir = probe.get("browser_drop_dir", "/content/rpgv_drop")
            _emit(
                f"[colab-web] BROWSER-DROP READY: drag `{drop_info['bundle_path']}` "
                f"({drop_info['size_mb']:.2f} MiB) into Colab Web `{drop_dir}`! Waiting for upload...",
                log_fn,
            )
            if on_progress:
                on_progress(0, len(groups), f"waiting browser-drop ({drop_info['filename']}, {drop_info['size_mb']:.1f} MiB)")

            deadline = time.monotonic() + browser_drop_timeout_sec
            landed = False
            while time.monotonic() < deadline:
                if cancel_event and cancel_event.is_set():
                    raise KeyboardInterrupt("Cancelled while waiting for browser-drop bundle")
                sc, h = pool.request_json("GET", "/health", timeout=20.0)
                if sc == 200:
                    for fitem in h.get("browser_drop_files") or []:
                        if fitem.get("name") == drop_info["filename"] and int(fitem.get("size", -1)) == drop_info["size_bytes"]:
                            landed = True
                            break
                if landed:
                    break
                time.sleep(min(3.0, poll_interval_sec))
            if not landed:
                raise TimeoutError(f"Timed out waiting for browser-drop file `{drop_info['filename']}` in `{drop_dir}`")

            sc_in, in_res = pool.request_json(
                "POST",
                "/browser-drop/ingest",
                json_body={
                    "filename": drop_info["filename"],
                    "expected_sha256": drop_info["sha256"],
                    "cleanup": True,
                },
                timeout=240.0,
                retries=2,
            )
            if sc_in != 200 or not in_res.get("ok"):
                raise RuntimeError(f"Browser-drop ingest failed ({sc_in}): {in_res}")
            Path(drop_info["bundle_path"]).unlink(missing_ok=True)
            _emit(f"[colab-web] Browser-drop bundle ingested cleanly ({len(groups)} lines ready).", log_fn)
        else:
            voices_tar = stage_dir / "voices_opus.tar"
            enc_cnt, skip_cnt, _ = _build_voices_opus_tar(required_voices, cached_keys, voices_tar, log_fn=log_fn)
            if enc_cnt > 0:
                upload_file_chunked(
                    pool,
                    voices_tar,
                    purpose="voices_opus",
                    chunk_bytes=chunk_bytes,
                    cancel_event=cancel_event,
                    on_progress=on_progress,
                    log_fn=log_fn,
                )
            else:
                _emit(f"[colab-web] All {skip_cnt} required speaker voice(s) already cached on Colab!", log_fn)

            payload_gz = stage_dir / "payload.json.gz"
            payload_gz.write_bytes(
                gzip.compress(
                    json.dumps({"job_id": job_id, "audio_quality": audio_quality, "items": payload_items}, ensure_ascii=False).encode("utf-8"),
                    compresslevel=6,
                )
            )
            upload_file_chunked(
                pool,
                payload_gz,
                purpose="payload_gz",
                chunk_bytes=chunk_bytes,
                cancel_event=cancel_event,
                on_progress=on_progress,
                log_fn=log_fn,
            )

        # 4. Launch synthesis on Colab GPU
        sc_start, start_res = pool.request_json(
            "POST",
            "/jobs/start",
            json_body={
                "job_id": job_id,
                "checkpoint_lines": max(50, int(checkpoint_lines)),
                "audio_quality": audio_quality,
                "download_mode": download_mode,
                "drive_out_dir": state_obj["drive_out_dir"],
            },
            timeout=60.0,
            retries=3,
        )
        if sc_start != 200 or not start_res.get("ok"):
            raise RuntimeError(f"Failed to start Colab Web synthesis job ({sc_start}): {start_res}")

        t_synth_start = time.monotonic()
        state_obj["state"] = "running"
        state_obj["started_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        state_obj["elapsed_s"] = 0.0
        state_obj["eta_s"] = None
        state_obj["parts_ready"] = 0
        state_obj["parts_bytes"] = 0
        state_obj["worker_alive"] = True
        state_obj["updated_at"] = state_obj["started_at"]
        _save_state(workspace_dir, state_obj)
        _emit(
            f"[colab-web] Synthesis started on {probe.get('gpu')} "
            f"(job={job_id}, lines={len(groups)}, tunnels={len(parsed_urls)}, download_mode={download_mode})",
            log_fn,
        )

        # 5. Poll progress & stream-download micro-parts in parallel across all tunnels with Range resume
        def _drain_parts(parts_list: list[dict[str, Any]]) -> None:
            nonlocal imported_ok, imported_fail
            pending: list[tuple[str, str]] = []
            for pmeta in parts_list:
                pname = str(pmeta.get("name") or "")
                psha = str(pmeta.get("sha256") or "")
                if pname and pname not in imported_parts:
                    pending.append((pname, psha))
            if not pending:
                return
            dl_workers = max(1, min(len(parsed_urls), len(pending)))

            def _fetch_one(item: tuple[str, str]) -> tuple[str, Path]:
                pname, psha = item
                local_tar = stage_dir / pname
                download_part_resumable(
                    pool,
                    pname,
                    local_tar,
                    expected_sha256=psha,
                    cancel_event=cancel_event,
                )
                return pname, local_tar

            if dl_workers <= 1:
                fetched = [_fetch_one(it) for it in pending]
            else:
                fetched = []
                with ThreadPoolExecutor(max_workers=dl_workers) as dl_ex:
                    futs = [dl_ex.submit(_fetch_one, it) for it in pending]
                    for fut in as_completed(futs):
                        fetched.append(fut.result())
                fetched.sort(key=lambda x: x[0])

            for pname, local_tar in fetched:
                ok_c, fail_c = _import_part_tar(db, workspace_dir, local_tar, worker_id=wid)
                imported_ok += ok_c
                imported_fail += fail_c
                imported_parts.add(pname)
                local_tar.unlink(missing_ok=True)
                try:
                    pool.request_json("DELETE", f"/parts/{pname}", timeout=15.0, retries=2)
                except Exception:
                    pass

        terminal_state = "running"
        terminal_error: str | None = None
        drive_export_meta: dict[str, Any] = {}
        last_cli_log_t = 0.0
        last_cli_done = -1
        last_cli_parts = -1
        while True:
            if cancel_event and cancel_event.is_set():
                _emit("[colab-web] Cancel requested — stopping remote worker...", log_fn)
                stop_colab_web_worker(workspace_dir, db=db, urls=parsed_urls, token=tok, worker_id=wid, release_leases=True)
                terminal_state = "cancelled"
                break

            sc_st, jst = pool.request_json("GET", "/jobs/status", timeout=25.0, retries=4)
            if sc_st != 200:
                time.sleep(poll_interval_sec)
                continue

            parts_list = jst.get("parts") or []
            if download_mode == "tunnel":
                _drain_parts(parts_list)

            r_state = str(jst.get("state") or "running")
            r_done = int(jst.get("done") or 0)
            r_ok = int(jst.get("ok") or 0)
            r_fail = int(jst.get("fail") or 0)
            r_total = int(jst.get("total") or len(groups))
            r_rate = float(jst.get("rate_lps") or 0.0)
            r_rtf = float(jst.get("rtf") or 0.0)
            eff_done = max(r_done, imported_ok + imported_fail)
            elapsed_s = round(max(0.0, time.monotonic() - t_synth_start), 1)
            eta_s = round((r_total - eff_done) / r_rate, 1) if (r_rate > 0 and r_total > eff_done) else (0.0 if eff_done >= r_total else None)
            parts_cnt = len(parts_list) if download_mode == "drive" else len(imported_parts)
            parts_bytes = sum(int(p.get("size") or 0) for p in parts_list) if download_mode == "drive" else 0
            state_obj.update(
                {
                    "state": r_state,
                    "done": eff_done,
                    "ok": imported_ok if download_mode == "tunnel" else r_ok,
                    "fail": imported_fail if download_mode == "tunnel" else r_fail,
                    "total": r_total,
                    "rate_lps": r_rate,
                    "rtf": r_rtf,
                    "elapsed_s": elapsed_s,
                    "eta_s": eta_s,
                    "parts_ready": parts_cnt,
                    "parts_bytes": parts_bytes,
                    "worker_alive": bool(jst.get("worker_alive", r_state == "running")),
                    "error": jst.get("error"),
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
            )
            _save_state(workspace_dir, state_obj)

            now_t = time.monotonic()
            if (eff_done > last_cli_done and (now_t - last_cli_log_t >= 15.0 or parts_cnt > last_cli_parts)) or r_state in ("done", "failed", "stopped"):
                pct = (eff_done * 100.0 / r_total) if r_total > 0 else 0.0
                bar = _format_progress_bar(eff_done, r_total, width=16)
                mb_str = f" ({parts_bytes / (1024 * 1024):.1f} MiB)" if parts_bytes > 0 else ""
                eta_str = f" | ETA ~{_format_eta(eta_s)}" if eta_s is not None and r_state == "running" else ""
                _emit(
                    f"[colab-web] {bar} {pct:5.1f}% | {eff_done:,}/{r_total:,} "
                    f"(ok={state_obj['ok']:,} fail={state_obj['fail']:,}) | "
                    f"{r_rate:.2f} l/s | {r_rtf:.1f}x RTF | parts={parts_cnt}{mb_str}{eta_str}",
                    log_fn,
                )
                last_cli_log_t = now_t
                last_cli_done = eff_done
                last_cli_parts = parts_cnt

            if on_progress:
                mode_lbl = (
                    f"imported={imported_ok} fail={imported_fail}"
                    if download_mode == "tunnel"
                    else f"remote_ok={r_ok} fail={r_fail} (Drive offload)"
                )
                eta_lbl = f" | ETA ~{_format_eta(eta_s)}" if eta_s is not None else ""
                on_progress(
                    eff_done,
                    r_total,
                    f"Colab Web {probe.get('gpu')} | {mode_lbl} | {r_rate:.1f} l/s ({r_rtf:.1f}x RTF){eta_lbl}",
                )

            if r_state in ("done", "failed", "stopped"):
                sc_f, jst_f = pool.request_json("GET", "/jobs/status", timeout=25.0, retries=3)
                final_jst = jst_f if sc_f == 200 else jst
                if download_mode == "tunnel":
                    _drain_parts(final_jst.get("parts") or [])
                elif r_state == "done":
                    if final_jst.get("drive_export_path"):
                        drive_export_meta = {
                            "drive_export_path": str(final_jst.get("drive_export_path") or ""),
                            "drive_export_filename": str(final_jst.get("drive_export_filename") or ""),
                            "drive_export_bytes": int(final_jst.get("drive_export_bytes") or 0),
                            "drive_export_sha256": str(final_jst.get("drive_export_sha256") or ""),
                            "parts_exported": int(final_jst.get("drive_export_parts") or len(final_jst.get("parts") or [])),
                        }
                    else:
                        sc_ex, ex_res = pool.request_json(
                            "POST",
                            "/jobs/export-drive",
                            json_body={"job_id": job_id, "drive_out_dir": state_obj["drive_out_dir"], "cleanup_parts": False},
                            timeout=300.0,
                            retries=2,
                        )
                        if sc_ex == 200 and ex_res.get("ok"):
                            drive_export_meta = ex_res
                        else:
                            terminal_error = str(ex_res.get("error") or final_jst.get("drive_export_error") or f"Drive export HTTP {sc_ex}")
                terminal_state = r_state
                terminal_error = terminal_error or final_jst.get("error")
                break
            time.sleep(poll_interval_sec)

        if download_mode == "drive" and terminal_state == "done" and drive_export_meta.get("drive_export_path"):
            state_obj.update(
                {
                    "state": "awaiting_bundle_import",
                    "drive_export_path": str(drive_export_meta.get("drive_export_path") or ""),
                    "drive_export_filename": str(drive_export_meta.get("drive_export_filename") or ""),
                    "drive_export_bytes": int(drive_export_meta.get("drive_export_bytes") or 0),
                    "drive_export_sha256": str(drive_export_meta.get("drive_export_sha256") or ""),
                    "error": None,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
            )
            _save_state(workspace_dir, state_obj)
            mb = round(int(state_obj["drive_export_bytes"]) / (1024 * 1024), 2)
            _emit(
                f"[colab-web] DRIVE_OFFLOAD_READY: {state_obj['drive_export_path']} ({mb} MiB). "
                "Stop Colab GPU runtime NOW, download from Drive in browser, then run `rpgv colab-web import-bundle`!",
                log_fn,
            )
            return {
                "ok": True,
                "state": "awaiting_bundle_import",
                "download_mode": "drive",
                "worker_id": wid,
                "job_id": job_id,
                "claimed": len(groups),
                "imported_ok": 0,
                "imported_fail": 0,
                "parts_imported": 0,
                "leases_released": 0,
                "drive_export_path": state_obj["drive_export_path"],
                "drive_export_filename": state_obj["drive_export_filename"],
                "drive_export_bytes": state_obj["drive_export_bytes"],
                "drive_export_sha256": state_obj["drive_export_sha256"],
                "error": None,
                "billing_reminder": "全部合成已导出至 Google Drive！请立即在 Colab Web 点击「断开连接并删除运行时」停止计费，再从浏览器高速下载离线包并用 `rpgv colab-web import-bundle` 或 Web Studio 一键导入。",
            }

        # Release any remaining leases for this worker on normal completion
        released = db.release_synth_leases(worker_id=wid)
        state_obj["state"] = "completed" if terminal_state == "done" else terminal_state
        state_obj["ok"] = imported_ok
        state_obj["fail"] = imported_fail
        state_obj["error"] = terminal_error
        state_obj["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _save_state(workspace_dir, state_obj)

        return {
            "ok": terminal_state == "done" and terminal_error is None,
            "state": state_obj["state"],
            "download_mode": download_mode,
            "worker_id": wid,
            "job_id": job_id,
            "claimed": len(groups),
            "imported_ok": imported_ok,
            "imported_fail": imported_fail,
            "parts_imported": len(imported_parts),
            "leases_released": released,
            "error": terminal_error,
            "billing_reminder": "合成任务已结束！请记得在 Colab Web 点击「断开连接并删除运行时」以停止 CU 计费。",
        }
    except BaseException as exc:
        # A2 invariant: NEVER leave 12-hour orphaned leases on upload/bootstrap error or Ctrl-C
        try:
            db.release_synth_leases(worker_id=wid)
        except Exception:
            pass
        state_obj["state"] = "cancelled" if isinstance(exc, KeyboardInterrupt) else "failed"
        state_obj["error"] = f"{type(exc).__name__}: {exc}"
        state_obj["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _save_state(workspace_dir, state_obj)
        raise
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
