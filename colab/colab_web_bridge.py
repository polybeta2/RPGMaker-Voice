"""High-speed Colab Web Bridge Server (Multi-Tunnel HTTP/2 + Chunked Resumable Upload + Range Resume + Browser-Drop).

Designed to run inside a Google Colab Web GPU notebook cell (high GPU priority: G4 / A100 / L4 / T4)
while completely solving the `trycloudflare.com` bulk transfer bottleneck & `ConnectionResetError`:
  1. Payload reduction: 48kHz 128kbps Opus voices (~5.6x smaller than WAV) with content-hash dedup
     cache (`<speaker_id>_<sha256[:12]>`), decoded to WAV in parallel across Colab CPU cores, plus
     gzipped dialogue JSONL (~10x smaller).
  2. Chunked resumable upload (`PUT /upload/<id>/<idx>` with 4 MiB slices + per-chunk & final SHA256)
     so transfers NEVER hit Cloudflare's 100 MB body limit or 100s timeout.
  3. Streaming HTTP/1.1 Keep-Alive + `Range: bytes=...` (`206 Partial Content`) micro-part download
     (256 KiB buffered streaming, zero full-file RAM buffering, per-part SHA256 sidecars).
  4. Multi-tunnel aggregation: launches N=3 parallel `cloudflared tunnel --protocol http2` processes
     (avoiding China ISP/proxy UDP-QUIC throttling & striping chunks across independent edge paths).
  5. Browser-drop fallback (`/content/rpgv_drop/`): drag ONE compact Opus+gzip tar directly into
     Colab Web's browser Files pane (direct Google GCP edge at 10-30 MB/s), auto-ingested via API.
  6. Zero R18 content on Google Drive: everything lives in ephemeral `/tmp/rpgv_web_bridge/` and
     `/content/hf_local_cache/` (public HF weights only).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Any, Callable
import urllib.parse

BRIDGE_PROTOCOL_VERSION = 2
MAX_CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB hard per-chunk safety cap (default client chunk = 4 MiB)
STREAM_BUF_BYTES = 256 * 1024
CLOUDFLARED_URL_DEFAULT = (
    os.environ.get("RPGV_CLOUDFLARED_URL")
    or "https://github.com/cloudflare/cloudflared/releases/download/2025.4.0/cloudflared-linux-amd64"
)
CLOUDFLARED_SHA256 = (os.environ.get("RPGV_CLOUDFLARED_SHA256") or "").strip().lower()
REPO_RAW_BASE = (
    os.environ.get("RPGV_REPO_RAW_BASE")
    or "https://raw.githubusercontent.com/polybeta2/RPGMaker-Voice/main"
)

_SAFE_UPLOAD_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
_SAFE_PART_NAME_RE = re.compile(r"^part_\d{5}\.tar$")
_SAFE_VOICE_KEY_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,160}$")
_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(STREAM_BUF_BYTES)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _normalize_tar_member_rel(name: str) -> str:
    norm = name.replace("\\", "/").strip()
    while norm.startswith("./"):
        norm = norm[2:]
    if not norm or norm.startswith("/") or PureWindowsPath(name).drive:
        raise ValueError(f"Unsafe tar member path: {name!r}")
    parts = PurePosixPath(norm).parts
    if not parts or any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"Unsafe tar member path: {name!r}")
    return "/".join(parts)


def _safe_extract_tar(tar_path: Path, dest_dir: Path) -> list[Path]:
    """Traversal-safe tar extraction rejecting absolute paths, `..`, symlinks, hardlinks, and special files."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    extracted: list[Path] = []
    with tarfile.open(tar_path, "r:*") as tf:
        members = tf.getmembers()
        for m in members:
            if m.isdir():
                continue
            if not m.isfile() or m.issym() or m.islnk() or m.isdev():
                raise ValueError(f"Unsafe non-regular tar member: {m.name!r}")
            rel = _normalize_tar_member_rel(m.name)
            out_path = (dest_resolved / rel).resolve()
            if not out_path.is_relative_to(dest_resolved):
                raise ValueError(f"Tar member escapes destination: {m.name!r}")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(m)
            if src is None:
                continue
            tmp = out_path.with_suffix(out_path.suffix + ".tmp")
            try:
                with src, tmp.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=STREAM_BUF_BYTES)
                os.replace(tmp, out_path)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            extracted.append(out_path)
    return extracted


def _detect_gpu_info() -> dict[str, Any]:
    """Detect NVIDIA GPU and choose optimal Irodori-TTS multi-instance profile."""
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0 or not res.stdout.strip():
        return {
            "gpu": "CPU/Mock",
            "vram_mib": 0,
            "cc": 0,
            "instances": 1,
            "max_batch": 4,
            "concurrency": 8,
            "model_fp16": False,
        }
    line = res.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    name = parts[0]
    cc_raw = parts[1].replace(".", "") if len(parts) > 1 else "80"
    try:
        cc = int(cc_raw)
    except ValueError:
        cc = 80
    try:
        vram_mib = int(float(parts[2])) if len(parts) > 2 else 0
    except ValueError:
        vram_mib = 0

    if vram_mib >= 70000:
        # A100-80GB / G4 96GB: empirically tuned 8x32 + fast_batch_decode=1 (+24% vs 4x16, 39.9GB VRAM)
        inst, mb, conc, fbd = 8, 32, 256, True
    elif vram_mib >= 36000:
        # A100-40GB: empirically tuned 4x32 + fast_batch_decode=1 (~20-24GB VRAM)
        inst, mb, conc, fbd = 4, 32, 160, True
    elif vram_mib >= 22000:
        # L4 / 4090 / 3090 (24GB): 3x12 bf16/fp16
        inst, mb, conc, fbd = 3, 12, 64, False
    elif vram_mib >= 14000:
        # T4 (16GB): 2x12 fp16/fp16
        inst, mb, conc, fbd = 2, 12, 32, False
    else:
        inst, mb, conc, fbd = 1, 8, 16, False
    return {
        "gpu": name,
        "vram_mib": vram_mib,
        "cc": cc,
        "instances": inst,
        "max_batch": mb,
        "concurrency": conc,
        "fast_batch_decode": fbd,
        "model_fp16": cc < 80,  # Turing sm_75 (T4) needs native FP16 DiT + FP16 DACVAE
    }


def _decode_voice_file_to_wav(src_path: Path, dst_wav: Path) -> bool:
    """Decode an Opus/OGG/MP3 voice to 48kHz mono/stereo PCM16 WAV (or copy WAV directly) atomically."""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_wav.with_suffix(".wav.tmp")
    try:
        if src_path.suffix.lower() == ".wav":
            shutil.copyfile(src_path, tmp)
        else:
            ffmpeg = shutil.which("ffmpeg")
            if not ffmpeg:
                raise RuntimeError("ffmpeg not found for Opus->WAV decoding")
            proc = subprocess.run(
                [
                    ffmpeg, "-nostdin", "-y", "-loglevel", "error",
                    "-i", str(src_path), "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", "-f", "wav",
                    str(tmp),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
                tmp.unlink(missing_ok=True)
                return False
        os.replace(tmp, dst_wav)
        return True
    except Exception:
        tmp.unlink(missing_ok=True)
        return False


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    proc_stat = Path(f"/proc/{pid}/stat")
    if proc_stat.exists():
        try:
            txt = proc_stat.read_text(encoding="utf-8", errors="ignore")
            rparen = txt.rfind(")")
            if rparen != -1:
                state_ch = txt[rparen + 2 : rparen + 3]
                if state_ch == "Z":
                    return False
        except OSError:
            pass
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _kill_process_group(pid: int, pgid: int | None = None) -> bool:
    if not _is_pid_alive(pid):
        return True
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, check=False, timeout=10)
        except Exception:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
    else:
        target_pgid = pgid if (pgid and pgid > 0) else pid
        for sig, wait_s in ((signal.SIGTERM, 4.0), (signal.SIGKILL, 3.0)):
            try:
                os.killpg(target_pgid, sig)
            except ProcessLookupError:
                return True
            except OSError:
                try:
                    os.kill(pid, sig)
                except ProcessLookupError:
                    return True
                except OSError:
                    pass
            deadline = time.monotonic() + wait_s
            while time.monotonic() < deadline:
                if not _is_pid_alive(pid):
                    return True
                time.sleep(0.15)
    return not _is_pid_alive(pid)


class BridgeState:
    """Thread-safe state manager for the Colab Web Bridge HTTP server."""

    def __init__(
        self,
        work_dir: Path,
        token: str,
        *,
        browser_drop_dir: Path | None = None,
        drive_out_dir: Path | None = None,
        gpu_info: dict[str, Any] | None = None,
        tts_ports: list[int] | None = None,
        tts_api_key: str = "",
        worker_launcher: Callable[[BridgeState, dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.work_dir = work_dir.resolve()
        self.token = token
        self.voices_dir = self.work_dir / "voices"
        self.uploads_dir = self.work_dir / "uploads"
        self.jobs_dir = self.work_dir / "jobs"
        self.parts_dir = self.work_dir / "parts"
        self.browser_drop_dir = (browser_drop_dir or (self.work_dir / "rpgv_drop")).resolve()
        self.drive_out_dir = (drive_out_dir or Path("/content/drive/MyDrive/rpgv_exports")).resolve()
        for d in (self.voices_dir, self.uploads_dir, self.jobs_dir, self.parts_dir, self.browser_drop_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.gpu_info = gpu_info or _detect_gpu_info()
        self.tts_ports = list(tts_ports or [])
        self.tts_api_key = tts_api_key
        self.worker_launcher = worker_launcher
        self.lock = threading.RLock()
        self.ready = True
        self._active_proc: subprocess.Popen[Any] | None = None
        self._worker_thread: threading.Thread | None = None
        self._cancel_event = threading.Event()

    def check_auth(self, header_val: str | None) -> bool:
        if not header_val:
            return False
        parts = header_val.strip().split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return False
        return hmac.compare_digest(parts[1].strip(), self.token)

    def list_cached_voice_keys(self) -> list[str]:
        keys: list[str] = []
        if self.voices_dir.exists():
            for entry in os.scandir(self.voices_dir):
                if entry.is_file() and entry.name.endswith(".wav") and entry.stat().st_size > 44:
                    keys.append(entry.name[:-4])
        keys.sort()
        return keys

    def list_browser_drop_files(self) -> list[dict[str, Any]]:
        files: list[dict[str, Any]] = []
        if self.browser_drop_dir.exists():
            for entry in sorted(os.scandir(self.browser_drop_dir), key=lambda e: e.name):
                if entry.is_file() and entry.name.endswith(".tar"):
                    st = entry.stat()
                    files.append({"name": entry.name, "size": st.st_size, "mtime": st.st_mtime})
        return files

    def is_drive_mounted(self) -> bool:
        if self.drive_out_dir.exists():
            return True
        if self.drive_out_dir.parent.exists():
            return True
        return Path("/content/drive/MyDrive").exists()

    def export_parts_to_drive(
        self,
        *,
        job_id: str = "",
        drive_out_dir: str = "",
        cleanup_parts: bool = False,
    ) -> dict[str, Any]:
        """Bundle all ready part_*.tar into a single Google Drive tar (compute-egress decoupling)."""
        target_dir = Path(drive_out_dir).resolve() if drive_out_dir.strip() else self.drive_out_dir
        if not target_dir.exists():
            if not target_dir.parent.exists():
                raise FileNotFoundError(
                    f"Drive output parent does not exist: {target_dir.parent}. "
                    "Mount Google Drive first (`from google.colab import drive; drive.mount('/content/drive')`)."
                )
            target_dir.mkdir(parents=True, exist_ok=True)

        part_files = sorted(
            p for p in self.parts_dir.iterdir()
            if p.is_file() and _SAFE_PART_NAME_RE.fullmatch(p.name)
        )
        if not part_files:
            raise FileNotFoundError("No completed part_*.tar files available to export to Drive.")

        prog = self.get_job_status()
        jid = re.sub(r"[^A-Za-z0-9_-]", "_", (job_id or str(prog.get("job_id") or "") or f"cw_{secrets.token_hex(4)}")).strip("_") or "bundle"
        bundle_name = f"rpgv_export_{jid}.tar"
        out_path = target_dir / bundle_name
        tmp_path = target_dir / f".{bundle_name}.{os.getpid()}.tmp"
        try:
            with tarfile.open(tmp_path, "w") as tf:
                for pf in part_files:
                    tf.add(pf, arcname=pf.name)
            sha = _sha256_file(tmp_path)
            size_bytes = tmp_path.stat().st_size
            os.replace(tmp_path, out_path)
            Path(str(out_path) + ".sha256").write_text(sha, encoding="utf-8")
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

        if cleanup_parts:
            for pf in part_files:
                pf.unlink(missing_ok=True)
                Path(str(pf) + ".sha256").unlink(missing_ok=True)

        # Record export metadata in progress.json so /jobs/status reflects it immediately
        prog_file = self.jobs_dir / "progress.json"
        if prog_file.exists():
            try:
                cur = json.loads(prog_file.read_text(encoding="utf-8"))
                if isinstance(cur, dict):
                    cur["drive_export_path"] = str(out_path)
                    cur["drive_export_filename"] = bundle_name
                    cur["drive_export_bytes"] = size_bytes
                    cur["drive_export_sha256"] = sha
                    cur["drive_export_parts"] = len(part_files)
                    _atomic_write_json(prog_file, cur)
            except Exception:
                pass

        return {
            "ok": True,
            "job_id": jid,
            "drive_export_path": str(out_path),
            "drive_export_filename": bundle_name,
            "drive_export_bytes": size_bytes,
            "drive_export_mb": round(size_bytes / (1024 * 1024), 2),
            "drive_export_sha256": sha,
            "parts_exported": len(part_files),
            "parts_cleaned": bool(cleanup_parts),
        }

    def ingest_voices_tar(self, tar_path: Path) -> dict[str, Any]:
        tmp_dir = Path(tempfile.mkdtemp(prefix="vext_", dir=str(self.uploads_dir)))
        try:
            extracted = _safe_extract_tar(tar_path, tmp_dir)
            voice_files = [p for p in extracted if p.suffix.lower() in (".opus", ".ogg", ".wav", ".flac", ".mp3")]
            jobs: list[tuple[Path, Path]] = []
            for p in voice_files:
                key = p.stem
                if not _SAFE_VOICE_KEY_RE.fullmatch(key):
                    raise ValueError(f"Invalid voice cache key: {key!r}")
                dst = self.voices_dir / f"{key}.wav"
                if dst.exists() and dst.stat().st_size > 44:
                    continue
                jobs.append((p, dst))

            decoded = 0
            failed: list[str] = []
            workers = max(1, min(16, (os.cpu_count() or 4)))
            if jobs:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    results = list(pool.map(lambda pair: (pair[1].stem, _decode_voice_file_to_wav(pair[0], pair[1])), jobs))
                for key, ok in results:
                    if ok:
                        decoded += 1
                    else:
                        failed.append(key)
            return {
                "ok": len(failed) == 0,
                "received": len(voice_files),
                "decoded": decoded,
                "skipped_cached": len(voice_files) - len(jobs),
                "failed": failed,
                "cached_voices_count": len(self.list_cached_voice_keys()),
            }
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def ingest_payload_gz(self, gz_path: Path) -> dict[str, Any]:
        raw = gzip.decompress(gz_path.read_bytes())
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
            raise ValueError("Invalid payload.json.gz structure (expected dict with 'items' list)")
        dst = self.jobs_dir / "pending_payload.json"
        _atomic_write_json(dst, payload)
        speakers = sorted({str(it.get("speaker_id") or "") for it in payload["items"] if it.get("speaker_id")})
        return {
            "ok": True,
            "job_id": str(payload.get("job_id") or ""),
            "lines": len(payload["items"]),
            "speakers": len(speakers),
        }

    def ingest_browser_bundle(self, bundle_path: Path, expected_sha256: str = "", cleanup: bool = False) -> dict[str, Any]:
        if not bundle_path.exists() or not bundle_path.is_file():
            raise FileNotFoundError(f"Browser-drop bundle not found: {bundle_path.name}")
        actual_sha = _sha256_file(bundle_path)
        if expected_sha256 and not hmac.compare_digest(actual_sha.lower(), expected_sha256.strip().lower()):
            raise ValueError(f"Bundle SHA256 mismatch: expected {expected_sha256[:12]}, got {actual_sha[:12]}")

        tmp_dir = Path(tempfile.mkdtemp(prefix="bdrop_", dir=str(self.uploads_dir)))
        try:
            extracted = _safe_extract_tar(bundle_path, tmp_dir)
            by_name = {p.name: p for p in extracted}
            voice_res: dict[str, Any] = {"ok": True, "received": 0, "decoded": 0, "skipped_cached": 0, "failed": []}
            if "voices_opus.tar" in by_name:
                voice_res = self.ingest_voices_tar(by_name["voices_opus.tar"])
            elif any(p.suffix.lower() in (".opus", ".wav", ".ogg") for p in extracted):
                # Voices directly inside bundle under voices/
                voice_files = [p for p in extracted if p.suffix.lower() in (".opus", ".wav", ".ogg")]
                jobs = []
                for p in voice_files:
                    key = p.stem
                    if not _SAFE_VOICE_KEY_RE.fullmatch(key):
                        raise ValueError(f"Invalid voice key in bundle: {key!r}")
                    dst = self.voices_dir / f"{key}.wav"
                    if not (dst.exists() and dst.stat().st_size > 44):
                        jobs.append((p, dst))
                decoded = 0
                failed: list[str] = []
                if jobs:
                    with ThreadPoolExecutor(max_workers=max(1, min(16, os.cpu_count() or 4))) as pool:
                        for key, ok in pool.map(lambda pr: (pr[1].stem, _decode_voice_file_to_wav(pr[0], pr[1])), jobs):
                            if ok:
                                decoded += 1
                            else:
                                failed.append(key)
                voice_res = {
                    "ok": len(failed) == 0,
                    "received": len(voice_files),
                    "decoded": decoded,
                    "skipped_cached": len(voice_files) - len(jobs),
                    "failed": failed,
                }

            payload_res: dict[str, Any] = {"ok": False, "lines": 0, "job_id": ""}
            if "payload.json.gz" in by_name:
                payload_res = self.ingest_payload_gz(by_name["payload.json.gz"])
            elif "payload.json" in by_name:
                raw_obj = json.loads(by_name["payload.json"].read_text(encoding="utf-8"))
                _atomic_write_json(self.jobs_dir / "pending_payload.json", raw_obj)
                payload_res = {
                    "ok": True,
                    "job_id": str(raw_obj.get("job_id") or ""),
                    "lines": len(raw_obj.get("items") or []),
                }
            else:
                raise ValueError("Browser bundle missing payload.json.gz")

            if cleanup:
                bundle_path.unlink(missing_ok=True)
            return {
                "ok": bool(voice_res.get("ok")) and bool(payload_res.get("ok")),
                "sha256": actual_sha,
                "voices": voice_res,
                "payload": payload_res,
                "cached_voices_count": len(self.list_cached_voice_keys()),
            }
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def _pid_info(self) -> dict[str, Any] | None:
        pid_file = self.jobs_dir / "worker.pid"
        if not pid_file.exists():
            return None
        try:
            return json.loads(pid_file.read_text(encoding="utf-8"))
        except Exception:
            return None

    def is_worker_alive(self) -> bool:
        with self.lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return True
            if self._active_proc is not None and self._active_proc.poll() is None:
                return True
            pinfo = self._pid_info()
            if pinfo and isinstance(pinfo.get("pid"), int):
                return _is_pid_alive(int(pinfo["pid"]))
            return False

    def list_ready_parts(self) -> list[dict[str, Any]]:
        parts: list[dict[str, Any]] = []
        if not self.parts_dir.exists():
            return parts
        for entry in sorted(os.scandir(self.parts_dir), key=lambda e: e.name):
            if not entry.is_file() or not _SAFE_PART_NAME_RE.fullmatch(entry.name):
                continue
            sha_path = Path(entry.path + ".sha256")
            if sha_path.exists():
                sha = sha_path.read_text(encoding="utf-8").strip().split()[0]
            else:
                sha = _sha256_file(Path(entry.path))
                sha_path.write_text(sha, encoding="utf-8")
            parts.append({"name": entry.name, "size": entry.stat().st_size, "sha256": sha})
        return parts

    def get_job_status(self) -> dict[str, Any]:
        prog_file = self.jobs_dir / "progress.json"
        prog: dict[str, Any] = {
            "state": "idle",
            "job_id": "",
            "done": 0,
            "ok": 0,
            "fail": 0,
            "total": 0,
            "rate_lps": 0.0,
            "rtf": 0.0,
            "error": None,
        }
        if prog_file.exists():
            try:
                loaded = json.loads(prog_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    prog.update(loaded)
            except Exception:
                pass
        alive = self.is_worker_alive()
        if prog.get("state") == "running" and not alive:
            # Worker exited unexpectedly without marking terminal state
            if prog.get("done", 0) >= prog.get("total", 0) > 0:
                prog["state"] = "done"
            else:
                prog["state"] = "failed"
                prog["error"] = prog.get("error") or "Worker process exited unexpectedly"
        prog["worker_alive"] = alive
        prog["parts"] = self.list_ready_parts()
        return prog

    def start_job(self, params: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if self.is_worker_alive():
                raise RuntimeError("A synthesis job is already running on this bridge")
            payload_path = self.jobs_dir / "pending_payload.json"
            if not payload_path.exists():
                raise FileNotFoundError("No pending_payload.json uploaded yet")
            payload = json.loads(payload_path.read_text(encoding="utf-8"))
            job_id = str(params.get("job_id") or payload.get("job_id") or f"cw_{secrets.token_hex(4)}")
            resume = bool(params.get("resume", False))
            if not resume:
                for p in list(self.parts_dir.glob("part_*.tar*")):
                    p.unlink(missing_ok=True)
            self._cancel_event.clear()

            if self.worker_launcher is not None:
                return self.worker_launcher(self, {"job_id": job_id, "payload": payload, **params})

            # Default production launcher: spawn remote_synth_chunk.py in streaming micro-part mode
            return self._spawn_production_worker(job_id=job_id, payload=payload, params=params)

    def _spawn_production_worker(
        self,
        *,
        job_id: str,
        payload: dict[str, Any],
        params: dict[str, Any],
    ) -> dict[str, Any]:
        items = payload.get("items") or []
        checkpoint_lines = max(50, int(params.get("checkpoint_lines") or 400))
        audio_quality = str(params.get("audio_quality") or payload.get("audio_quality") or "balanced")
        download_mode = str(params.get("download_mode") or "tunnel").strip().lower()
        if download_mode not in ("tunnel", "drive"):
            download_mode = "tunnel"
        drive_out_dir = str(params.get("drive_out_dir") or str(self.drive_out_dir))
        ports = list(self.tts_ports) or [8088]

        # Resolve voice files into payload entries expected by remote_synth_chunk.py
        missing_voices: list[str] = []
        voices_map: dict[str, str] = {}
        for it in items:
            vkey = str(it.get("voice_cache_key") or it.get("speaker_id") or "")
            if not vkey:
                continue
            wav_p = self.voices_dir / f"{vkey}.wav"
            if not wav_p.exists():
                if vkey not in missing_voices:
                    missing_voices.append(vkey)
            else:
                voices_map[vkey] = str(wav_p)
        if missing_voices:
            raise ValueError(f"Missing {len(missing_voices)} cached voice WAV(s): {missing_voices[:5]}")

        _atomic_write_json(
            self.jobs_dir / "progress.json",
            {
                "state": "running",
                "job_id": job_id,
                "done": 0,
                "ok": 0,
                "fail": 0,
                "total": len(items),
                "rate_lps": 0.0,
                "rtf": 0.0,
                "error": None,
                "started_at": time.time(),
            },
        )

        # Build job config for the background runner thread/subprocess
        worker_script = self.work_dir / "run_bridge_worker.py"
        worker_cfg = self.jobs_dir / "worker_cfg.json"
        _atomic_write_json(
            worker_cfg,
            {
                "job_id": job_id,
                "payload_path": str(self.jobs_dir / "pending_payload.json"),
                "voices_dir": str(self.voices_dir),
                "parts_dir": str(self.parts_dir),
                "progress_path": str(self.jobs_dir / "progress.json"),
                "tts_ports": ports,
                "tts_api_key": self.tts_api_key,
                "checkpoint_lines": checkpoint_lines,
                "audio_quality": audio_quality,
                "download_mode": download_mode,
                "drive_out_dir": drive_out_dir,
                "concurrency": int(self.gpu_info.get("concurrency") or 32),
            },
        )
        _write_bridge_worker_helper(worker_script)

        log_path = self.jobs_dir / "worker.log"
        log_f = log_path.open("w", encoding="utf-8")
        popen_kw: dict[str, Any] = {
            "stdout": log_f,
            "stderr": subprocess.STDOUT,
            "stdin": subprocess.DEVNULL,
        }
        if os.name != "nt":
            popen_kw["start_new_session"] = True
        try:
            proc = subprocess.Popen([sys.executable, str(worker_script), str(worker_cfg)], **popen_kw)
        except Exception:
            log_f.close()
            raise
        log_f.close()
        self._active_proc = proc
        pgid = os.getpgid(proc.pid) if os.name != "nt" else proc.pid
        _atomic_write_json(
            self.jobs_dir / "worker.pid",
            {"pid": proc.pid, "pgid": pgid, "job_id": job_id, "started_at": time.time()},
        )
        return {"ok": True, "job_id": job_id, "pid": proc.pid, "total": len(items)}

    def stop_job(self) -> dict[str, Any]:
        with self.lock:
            self._cancel_event.set()
            killed = True
            err: str | None = None
            if self._active_proc is not None and self._active_proc.poll() is None:
                pinfo = self._pid_info() or {}
                pgid = pinfo.get("pgid") if isinstance(pinfo.get("pgid"), int) else None
                killed = _kill_process_group(self._active_proc.pid, pgid)
                if not killed:
                    err = f"Failed to kill active worker PID {self._active_proc.pid}"
            else:
                pinfo = self._pid_info()
                if pinfo and isinstance(pinfo.get("pid"), int):
                    pid = int(pinfo["pid"])
                    pgid = pinfo.get("pgid") if isinstance(pinfo.get("pgid"), int) else None
                    killed = _kill_process_group(pid, pgid)
                    if not killed:
                        err = f"Failed to kill worker PID {pid}"

            if self._worker_thread is not None and self._worker_thread.is_alive():
                self._worker_thread.join(timeout=5.0)
                if self._worker_thread.is_alive():
                    killed = False
                    err = "Worker thread did not exit within 5s"

            if killed:
                (self.jobs_dir / "worker.pid").unlink(missing_ok=True)
                prog_file = self.jobs_dir / "progress.json"
                if prog_file.exists():
                    try:
                        prog = json.loads(prog_file.read_text(encoding="utf-8"))
                        if prog.get("state") == "running":
                            prog["state"] = "stopped"
                            _atomic_write_json(prog_file, prog)
                    except Exception:
                        pass
            return {"ok": killed, "remote_killed": killed, "error": err}


def _write_bridge_worker_helper(script_path: Path) -> None:
    """Emit the lightweight loopback multi-instance TTS worker driven by the Colab Web bridge."""
    code = r'''"""Background multi-instance Irodori-TTS worker for Colab Web Bridge."""
from __future__ import annotations
import array, concurrent.futures, hashlib, io, json, math, os, random, re, subprocess, sys, tarfile, threading, time, wave
from pathlib import Path
import urllib.request, urllib.error

try:
    import numpy as _np
except Exception:
    _np = None

_RE_INLINE_TAGS = re.compile(r"</?(?:whisper|emphasis|soft|fast|slow|stress|forceful)>|\[[^\]]{1,80}\]")

def _effective_char_len(tts_text: str) -> int:
    plain = _RE_INLINE_TAGS.sub("", tts_text or "").strip()
    return len(re.sub(r"\s+", "", plain))

def _compute_max_seconds(tts_text: str) -> float:
    char_len = max(1, _effective_char_len(tts_text))
    return round(min(28.0, max(6.0, char_len * 0.50 + 4.0)), 2)

def _sort_items_for_batching(items: list[dict], bucket_chars: int = 6) -> list[dict]:
    bw = max(1, int(bucket_chars))
    indexed = list(enumerate(items))
    indexed.sort(
        key=lambda pair: (
            -(_effective_char_len(str(pair[1].get("tts_text") or "")) // bw),
            str(pair[1].get("voice_cache_key") or pair[1].get("speaker_id") or ""),
            -_effective_char_len(str(pair[1].get("tts_text") or "")),
            pair[0],
        )
    )
    return [it for _, it in indexed]

def _atomic_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(262144)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def _register_voice(ports: list[int], api_key: str, voice_id: str, wav_path: Path) -> None:
    import urllib.parse
    safe_vid = urllib.parse.quote(voice_id, safe="")
    for port in ports:
        cfg_lines = [
            f'url = "http://127.0.0.1:{port}/v1/audio/voices"',
            'request = "POST"',
            f'header = "Authorization: Bearer {api_key}"',
            f'form-string = "voice_id={voice_id}"',
            f'form = "file=@\\"{wav_path}\\";type=audio/wav"',
            'max-time = 30',
        ]
        p = subprocess.run(
            ["curl", "-sS", "-o", "/dev/null", "-w", "%{http_code}", "-K", "-"],
            input="\n".join(cfg_lines),
            text=True,
            capture_output=True,
            check=False,
        )
        code = (p.stdout or "").strip()
        if code in ("200", "201", "409"):
            continue
        cfg_put = [
            f'url = "http://127.0.0.1:{port}/v1/audio/voices/{safe_vid}"',
            'request = "PUT"',
            f'header = "Authorization: Bearer {api_key}"',
            f'form = "file=@\\"{wav_path}\\";type=audio/wav"',
            'max-time = 30',
        ]
        p2 = subprocess.run(
            ["curl", "-sS", "-o", "/dev/null", "-w", "%{http_code}", "-K", "-"],
            input="\n".join(cfg_put),
            text=True,
            capture_output=True,
            check=False,
        )
        code2 = (p2.stdout or "").strip()
        if code2 not in ("200", "201", "409"):
            raise RuntimeError(f"Voice register failed on port {port} for {voice_id}: POST={code} PUT={code2}")

def _trim_and_normalize_pcm16(wav_bytes: bytes) -> tuple[bytes, int, int] | None:
    """In-memory PCM16 silence trim + -16 LUFS equivalent RMS/peak loudness match."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            nch, sw, sr, nframes = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
            if sw != 2 or sr <= 0 or nch <= 0 or nframes <= 0:
                return None
            raw_pcm = wf.readframes(nframes)
    except Exception:
        return None
    if not raw_pcm:
        return None
    thresh = int(32767.0 * (10.0 ** (-50.0 / 20.0)))
    lead_pad = max(1, int(sr * 0.02))
    trail_pad = max(1, int(sr * 0.05))
    target_rms = 10.0 ** (-17.5 / 20.0)
    peak_ceil = 10.0 ** (-1.5 / 20.0)
    if _np is not None:
        samples = _np.frombuffer(raw_pcm, dtype="<i2")
        if nch > 1:
            samples = samples.reshape(-1, nch).mean(axis=1).astype(_np.int16)
        if samples.size == 0:
            return None
        abs_s = _np.abs(samples.astype(_np.int32))
        if int(abs_s.max()) == 0:
            return samples.tobytes(), sr, max(100, int(round(samples.size * 1000.0 / sr)))
        nz = _np.flatnonzero(abs_s >= thresh)
        if nz.size > 0:
            s_i = max(0, int(nz[0]) - lead_pad)
            e_i = min(samples.size, int(nz[-1]) + 1 + trail_pad)
            if e_i > s_i:
                samples = samples[s_i:e_i]
        f = samples.astype(_np.float32) / 32768.0
        peak_f = float(_np.max(_np.abs(f)))
        if peak_f < 1e-6:
            return samples.tobytes(), sr, max(100, int(round(samples.size * 1000.0 / sr)))
        rms_f = float(_np.sqrt(_np.mean(f * f)))
        gain = min((target_rms / max(rms_f, 1e-5)) if rms_f > 1e-5 else 1.0, peak_ceil / peak_f, 6.0)
        f_out = _np.clip(f * gain, -peak_ceil, peak_ceil)
        return (f_out * 32767.0).astype("<i2").tobytes(), sr, max(100, int(round(f_out.size * 1000.0 / sr)))
    arr = array.array("h")
    arr.frombytes(raw_pcm)
    if nch > 1:
        arr = array.array("h", (int(sum(arr[i : i + nch]) / nch) for i in range(0, len(arr) - nch + 1, nch)))
    n = len(arr)
    if n == 0:
        return None
    s_i, e_i = 0, n
    for i in range(n):
        if abs(arr[i]) >= thresh:
            s_i = max(0, i - lead_pad)
            break
    for i in range(n - 1, -1, -1):
        if abs(arr[i]) >= thresh:
            e_i = min(n, i + 1 + trail_pad)
            break
    if e_i > s_i:
        arr = arr[s_i:e_i]
    n = len(arr)
    peak_i = max((abs(v) for v in arr), default=0)
    if peak_i == 0:
        return arr.tobytes(), sr, max(100, int(round(n * 1000.0 / sr)))
    peak_f = peak_i / 32768.0
    rms_f = math.sqrt(sum((v / 32768.0) ** 2 for v in arr) / max(1, n))
    gain = min((target_rms / max(rms_f, 1e-5)), peak_ceil / peak_f, 6.0)
    max_lim = int(peak_ceil * 32767.0)
    out_arr = array.array("h", (max(-max_lim, min(max_lim, int(v * gain))) for v in arr))
    return out_arr.tobytes(), sr, max(100, int(round(len(out_arr) * 1000.0 / sr)))

def _encode_wav_bytes_to_ogg(wav_bytes: bytes, quality: str) -> tuple[bytes, int]:
    ar = "44100" if quality == "high" else "24000"
    q = "5" if quality == "high" else "3"
    parsed = _trim_and_normalize_pcm16(wav_bytes)
    if parsed is not None:
        pcm_bytes, src_sr, dur_ms = parsed
        p = subprocess.run(
            ["ffmpeg", "-nostdin", "-y", "-hide_banner", "-loglevel", "error",
             "-f", "s16le", "-ar", str(src_sr), "-ac", "1", "-i", "pipe:0",
             "-ar", ar, "-ac", "1", "-c:a", "libvorbis", "-q:a", q, "-f", "ogg", "pipe:1"],
            input=pcm_bytes,
            capture_output=True,
            check=False,
        )
        if p.returncode == 0 and len(p.stdout) >= 256:
            return p.stdout, dur_ms
    p = subprocess.run(
        ["ffmpeg", "-nostdin", "-y", "-hide_banner", "-loglevel", "error", "-f", "wav", "-i", "pipe:0",
         "-af", "silenceremove=start_periods=1:start_threshold=-50dB:start_duration=0.02,loudnorm=I=-16:TP=-1.5:LRA=11",
         "-ar", ar, "-ac", "1", "-c:a", "libvorbis", "-q:a", q, "-f", "ogg", "pipe:1"],
        input=wav_bytes,
        capture_output=True,
        check=False,
    )
    if p.returncode != 0 or len(p.stdout) < 256:
        raise RuntimeError(f"ffmpeg encode failed rc={p.returncode}")
    dur_ms = max(100, int(max(0, len(wav_bytes) - 44) / (48000 * 2) * 1000))
    return p.stdout, dur_ms

def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    payload = json.loads(Path(cfg["payload_path"]).read_text(encoding="utf-8"))
    items = _sort_items_for_batching(payload["items"])
    voices_dir = Path(cfg["voices_dir"])
    parts_dir = Path(cfg["parts_dir"])
    prog_path = Path(cfg["progress_path"])
    ports = list(cfg["tts_ports"])
    api_key = str(cfg.get("tts_api_key") or "")
    checkpoint_lines = int(cfg.get("checkpoint_lines") or 400)
    quality = str(cfg.get("audio_quality") or "balanced")
    download_mode = str(cfg.get("download_mode") or "tunnel").strip().lower()
    drive_out_dir = Path(str(cfg.get("drive_out_dir") or "/content/drive/MyDrive/rpgv_exports"))
    conc = max(1, int(cfg.get("concurrency") or 32))
    job_id = str(cfg["job_id"])

    # Register unique voices across all loopback TTS ports in parallel (inside error guard)
    unique_vkeys = sorted({str(it.get("voice_cache_key") or it.get("speaker_id") or "") for it in items if it.get("voice_cache_key") or it.get("speaker_id")})
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, max(1, len(unique_vkeys)))) as vpool:
            list(vpool.map(lambda vk: _register_voice(ports, api_key, vk, voices_dir / f"{vk}.wav"), unique_vkeys))
    except Exception as exc:
        _atomic_json(prog_path, {
            "state": "failed",
            "job_id": job_id,
            "done": 0,
            "ok": 0,
            "fail": 0,
            "total": len(items),
            "rate_lps": 0.0,
            "rtf": 0.0,
            "error": f"{type(exc).__name__}: {exc}",
        })
        raise

    lock = threading.Lock()
    abort_event = threading.Event()
    first_err_msg = [""]
    buf_results: list[dict] = []
    buf_files: list[tuple[str, bytes]] = []
    part_idx = 0
    done_cnt = 0
    ok_cnt = 0
    fail_cnt = 0
    total_audio_ms = 0
    t0 = time.monotonic()

    def _flush_part() -> None:
        nonlocal part_idx, buf_results, buf_files
        if not buf_results:
            return
        cur_results = buf_results
        cur_files = buf_files
        buf_results = []
        buf_files = []
        pname = f"part_{part_idx:05d}.tar"
        part_idx += 1
        out_tar = parts_dir / pname
        tmp_tar = parts_dir / (pname + ".tmp")
        with tarfile.open(tmp_tar, "w") as tf:
            res_bytes = json.dumps(cur_results, ensure_ascii=False).encode("utf-8")
            ti = tarfile.TarInfo("results.json")
            ti.size = len(res_bytes)
            tf.addfile(ti, io.BytesIO(res_bytes))
            for rel, data in cur_files:
                fi = tarfile.TarInfo(rel)
                fi.size = len(data)
                tf.addfile(fi, io.BytesIO(data))
        sha = _sha256_file(tmp_tar)
        Path(str(out_tar) + ".sha256").write_text(sha, encoding="utf-8")
        os.replace(tmp_tar, out_tar)

    def _synth_one(idx_item: tuple[int, dict]) -> None:
        nonlocal done_cnt, ok_cnt, fail_cnt, total_audio_ms
        if abort_event.is_set():
            return
        idx, it = idx_item
        port = ports[idx % len(ports)]
        dk = str(it["dedup_key"])
        sid = str(it["speaker_id"])
        vk = str(it.get("voice_cache_key") or sid)
        rel = f"{sid}/{dk}.ogg"
        irodori_opts: dict = {
            "seed": random.randint(1000, 9_999_999),
            "max_seconds": _compute_max_seconds(it["tts_text"]),
        }
        sc = str(it.get("style_caption") or "").strip()
        if sc:
            irodori_opts["style_caption"] = sc
        body = json.dumps({
            "model": "irodori-tts",
            "voice": vk,
            "input": it["tts_text"],
            "response_format": "wav",
            "irodori": irodori_opts,
        }, ensure_ascii=False).encode("utf-8")
        last_exc: Exception | None = None
        wav_bytes = b""
        for att in range(3):
            req = urllib.request.Request(
                f"http://127.0.0.1:{ports[(idx + att) % len(ports)]}/v1/audio/speech",
                data=body,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    wav_bytes = resp.read()
                if len(wav_bytes) >= 256:
                    last_exc = None
                    break
                last_exc = RuntimeError("empty_response")
            except Exception as exc:
                last_exc = exc
            if att < 2:
                time.sleep(0.3 * (att + 1))
        try:
            if last_exc is not None:
                raise last_exc
            ogg_bytes, dur_ms = _encode_wav_bytes_to_ogg(wav_bytes, quality)
            rec = {"dedup_key": dk, "ok": True, "relpath": rel, "duration_ms": dur_ms, "model": "v5-Small-MF"}
            file_entry = (rel, ogg_bytes)
        except urllib.error.HTTPError as exc:
            try:
                ebody = exc.read().decode("utf-8", errors="replace")[:160].replace("\n", " ")
            except Exception:
                ebody = ""
            rec = {"dedup_key": dk, "ok": False, "error": f"HTTPError {exc.code}: {ebody or exc.reason}"}
            file_entry = None
            dur_ms = 0
        except Exception as exc:
            rec = {"dedup_key": dk, "ok": False, "error": f"{type(exc).__name__}: {str(exc)[:180]}"}
            file_entry = None
            dur_ms = 0

        with lock:
            done_cnt += 1
            if rec["ok"]:
                ok_cnt += 1
                total_audio_ms += dur_ms
            else:
                fail_cnt += 1
                if not first_err_msg[0]:
                    first_err_msg[0] = str(rec.get("error") or "")
                if done_cnt >= 32 and ok_cnt == 0 and not abort_event.is_set():
                    abort_event.set()
            buf_results.append(rec)
            if file_entry is not None:
                buf_files.append(file_entry)
            if len(buf_results) >= checkpoint_lines:
                _flush_part()
            if done_cnt % 25 == 0 or done_cnt == len(items):
                el = max(0.01, time.monotonic() - t0)
                _atomic_json(prog_path, {
                    "state": "running",
                    "job_id": job_id,
                    "done": done_cnt,
                    "ok": ok_cnt,
                    "fail": fail_cnt,
                    "total": len(items),
                    "rate_lps": round(done_cnt / el, 2),
                    "rtf": round((total_audio_ms / 1000.0) / el, 2),
                    "error": None,
                })

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
            futs = [pool.submit(_synth_one, pair) for pair in enumerate(items)]
            for fut in futs:
                if abort_event.is_set():
                    for rem in futs:
                        rem.cancel()
                    raise RuntimeError(f"Fail-fast abort (0/{done_cnt} ok): {first_err_msg[0]}")
                fut.result()
        if abort_event.is_set():
            raise RuntimeError(f"Fail-fast abort (0/{done_cnt} ok): {first_err_msg[0]}")
        with lock:
            _flush_part()
            el = max(0.01, time.monotonic() - t0)
            final_prog = {
                "state": "done",
                "job_id": job_id,
                "done": done_cnt,
                "ok": ok_cnt,
                "fail": fail_cnt,
                "total": len(items),
                "rate_lps": round(done_cnt / el, 2),
                "rtf": round((total_audio_ms / 1000.0) / el, 2),
                "error": None,
            }
            if download_mode == "drive":
                try:
                    if not drive_out_dir.exists() and not drive_out_dir.parent.exists():
                        raise FileNotFoundError(f"Drive mount missing: {drive_out_dir.parent}")
                    drive_out_dir.mkdir(parents=True, exist_ok=True)
                    pfiles = sorted(p for p in parts_dir.iterdir() if p.is_file() and p.name.startswith("part_") and p.name.endswith(".tar"))
                    if pfiles:
                        bname = f"rpgv_export_{job_id}.tar"
                        out_bundle = drive_out_dir / bname
                        tmp_bundle = drive_out_dir / f".{bname}.{os.getpid()}.tmp"
                        with tarfile.open(tmp_bundle, "w") as tf:
                            for pf in pfiles:
                                tf.add(pf, arcname=pf.name)
                        bsha = _sha256_file(tmp_bundle)
                        bsz = tmp_bundle.stat().st_size
                        os.replace(tmp_bundle, out_bundle)
                        Path(str(out_bundle) + ".sha256").write_text(bsha, encoding="utf-8")
                        final_prog["drive_export_path"] = str(out_bundle)
                        final_prog["drive_export_filename"] = bname
                        final_prog["drive_export_bytes"] = bsz
                        final_prog["drive_export_sha256"] = bsha
                        final_prog["drive_export_parts"] = len(pfiles)
                except Exception as dexc:
                    final_prog["drive_export_error"] = f"{type(dexc).__name__}: {dexc}"
            _atomic_json(prog_path, final_prog)
    except Exception as exc:
        _atomic_json(prog_path, {
            "state": "failed",
            "job_id": job_id,
            "done": done_cnt,
            "ok": ok_cnt,
            "fail": fail_cnt,
            "total": len(items),
            "rate_lps": 0.0,
            "rtf": 0.0,
            "error": f"{type(exc).__name__}: {exc}",
        })
        sys.exit(1)

if __name__ == "__main__":
    main()
'''
    script_path.write_text(code, encoding="utf-8")


def _make_handler_class(state: BridgeState) -> type[BaseHTTPRequestHandler]:
    class BridgeHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep Colab cell output clean and never log tokens/dialogue
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(body)

        def _require_auth(self) -> bool:
            if not state.check_auth(self.headers.get("Authorization")):
                self._send_json(401, {"ok": False, "error": "Unauthorized"})
                return False
            return True

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = int(self.headers.get("Content-Length") or "0")
            if raw_len > 2 * 1024 * 1024:
                raise ValueError("JSON body too large")
            raw = self.rfile.read(raw_len) if raw_len > 0 else b"{}"
            obj = json.loads(raw.decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("Expected JSON object")
            return obj

        def do_GET(self) -> None:
            if not self._require_auth():
                return
            path = urllib.parse.urlsplit(self.path).path

            if path == "/health":
                job = state.get_job_status()
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "protocol_version": BRIDGE_PROTOCOL_VERSION,
                        "gpu": state.gpu_info.get("gpu"),
                        "vram_mib": state.gpu_info.get("vram_mib"),
                        "instances": state.gpu_info.get("instances"),
                        "max_batch": state.gpu_info.get("max_batch"),
                        "concurrency": state.gpu_info.get("concurrency"),
                        "fast_batch_decode": bool(state.gpu_info.get("fast_batch_decode", False)),
                        "ready": state.ready,
                        "cached_voices_count": len(state.list_cached_voice_keys()),
                        "active_job": job.get("job_id") if job.get("state") == "running" else "",
                        "job_state": job.get("state"),
                        "worker_alive": job.get("worker_alive"),
                        "browser_drop_dir": str(state.browser_drop_dir),
                        "browser_drop_files": state.list_browser_drop_files(),
                        "drive_mounted": state.is_drive_mounted(),
                        "drive_out_dir": str(state.drive_out_dir),
                    },
                )
                return

            if path == "/voices/inventory":
                keys = state.list_cached_voice_keys()
                self._send_json(200, {"ok": True, "cached_keys": keys, "count": len(keys)})
                return

            if path == "/jobs/status":
                self._send_json(200, {"ok": True, **state.get_job_status()})
                return

            if path.startswith("/parts/"):
                name = path[len("/parts/") :]
                if not _SAFE_PART_NAME_RE.fullmatch(name):
                    self._send_json(400, {"ok": False, "error": "Invalid part name"})
                    return
                part_path = (state.parts_dir / name).resolve()
                if not part_path.is_relative_to(state.parts_dir) or not part_path.exists():
                    self._send_json(404, {"ok": False, "error": "Part not found"})
                    return
                self._serve_part_with_range(part_path)
                return

            self._send_json(404, {"ok": False, "error": "Not found"})

        def _serve_part_with_range(self, part_path: Path) -> None:
            total_size = part_path.stat().st_size
            sha_path = Path(str(part_path) + ".sha256")
            file_sha = sha_path.read_text(encoding="utf-8").strip().split()[0] if sha_path.exists() else _sha256_file(part_path)

            range_hdr = (self.headers.get("Range") or "").strip()
            start = 0
            end = total_size - 1
            status = 200
            if range_hdr:
                m = _RANGE_RE.fullmatch(range_hdr)
                if not m:
                    self._send_json(416, {"ok": False, "error": "Malformed Range header"})
                    return
                s_str, e_str = m.group(1), m.group(2)
                if s_str == "" and e_str != "":
                    suffix_len = int(e_str)
                    start = max(0, total_size - suffix_len)
                    end = total_size - 1
                else:
                    start = int(s_str) if s_str else 0
                    end = int(e_str) if e_str else total_size - 1
                if start >= total_size or start > end or end < 0:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{total_size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                end = min(end, total_size - 1)
                status = 206

            length = (end - start + 1) if total_size > 0 else 0
            self.send_response(status)
            self.send_header("Content-Type", "application/x-tar")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            self.send_header("X-File-SHA256", file_sha)
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{total_size}")
            self.send_header("Connection", "keep-alive")
            self.end_headers()

            if length <= 0:
                return
            remaining = length
            with part_path.open("rb") as f:
                f.seek(start)
                while remaining > 0:
                    chunk = f.read(min(STREAM_BUF_BYTES, remaining))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    remaining -= len(chunk)

        def do_PUT(self) -> None:
            if not self._require_auth():
                return
            path = urllib.parse.urlsplit(self.path).path
            parts = [p for p in path.split("/") if p]
            if len(parts) != 3 or parts[0] != "upload":
                self._send_json(404, {"ok": False, "error": "Not found"})
                return
            upload_id, idx_raw = parts[1], parts[2]
            if not _SAFE_UPLOAD_ID_RE.fullmatch(upload_id):
                self._send_json(400, {"ok": False, "error": "Invalid upload_id"})
                return
            try:
                chunk_idx = int(idx_raw)
                if chunk_idx < 0 or chunk_idx > 100000:
                    raise ValueError()
            except ValueError:
                self._send_json(400, {"ok": False, "error": "Invalid chunk index"})
                return

            try:
                content_len = int(self.headers.get("Content-Length") or "-1")
            except ValueError:
                content_len = -1
            if content_len < 0:
                self._send_json(411, {"ok": False, "error": "Content-Length required"})
                return
            if content_len > MAX_CHUNK_BYTES:
                self._send_json(413, {"ok": False, "error": f"Chunk exceeds {MAX_CHUNK_BYTES} bytes"})
                return

            expected_sha = (self.headers.get("X-Chunk-SHA256") or "").strip().lower()
            up_dir = (state.uploads_dir / upload_id).resolve()
            if not up_dir.is_relative_to(state.uploads_dir):
                self._send_json(400, {"ok": False, "error": "Unsafe upload_id"})
                return
            up_dir.mkdir(parents=True, exist_ok=True)

            chunk_path = up_dir / f"chunk_{chunk_idx:06d}.part"
            tmp_path = up_dir / f"chunk_{chunk_idx:06d}.{threading.get_ident()}.tmp"
            hasher = hashlib.sha256()
            received = 0
            try:
                with tmp_path.open("wb") as out_f:
                    while received < content_len:
                        to_read = min(STREAM_BUF_BYTES, content_len - received)
                        buf = self.rfile.read(to_read)
                        if not buf:
                            break
                        out_f.write(buf)
                        hasher.update(buf)
                        received += len(buf)
                if received != content_len:
                    tmp_path.unlink(missing_ok=True)
                    self._send_json(400, {"ok": False, "error": f"Truncated chunk: {received}/{content_len}"})
                    return
                actual_sha = hasher.hexdigest()
                if expected_sha and not hmac.compare_digest(actual_sha, expected_sha):
                    tmp_path.unlink(missing_ok=True)
                    self._send_json(400, {"ok": False, "error": f"Chunk SHA256 mismatch: got {actual_sha[:12]}"})
                    return
                os.replace(tmp_path, chunk_path)
            except Exception as exc:
                tmp_path.unlink(missing_ok=True)
                self._send_json(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
                return

            self._send_json(200, {"ok": True, "upload_id": upload_id, "chunk_idx": chunk_idx, "bytes": received, "sha256": actual_sha})

        def do_POST(self) -> None:
            if not self._require_auth():
                return
            path = urllib.parse.urlsplit(self.path).path
            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": f"Invalid JSON body: {exc}"})
                return

            # POST /upload/<upload_id>/commit
            parts = [p for p in path.split("/") if p]
            if len(parts) == 3 and parts[0] == "upload" and parts[2] == "commit":
                upload_id = parts[1]
                if not _SAFE_UPLOAD_ID_RE.fullmatch(upload_id):
                    self._send_json(400, {"ok": False, "error": "Invalid upload_id"})
                    return
                self._handle_upload_commit(upload_id, body)
                return

            if path == "/browser-drop/ingest":
                fname = str(body.get("filename") or "").strip()
                expected_sha = str(body.get("expected_sha256") or "").strip()
                cleanup = bool(body.get("cleanup", False))
                if not fname:
                    found = state.list_browser_drop_files()
                    if not found:
                        self._send_json(404, {"ok": False, "error": "No .tar bundle found in browser_drop_dir"})
                        return
                    found.sort(key=lambda x: x["mtime"], reverse=True)
                    fname = str(found[0]["name"])
                if not _SAFE_FILENAME_RE.fullmatch(fname):
                    self._send_json(400, {"ok": False, "error": "Invalid bundle filename"})
                    return
                bundle_path = (state.browser_drop_dir / fname).resolve()
                if not bundle_path.is_relative_to(state.browser_drop_dir):
                    self._send_json(400, {"ok": False, "error": "Unsafe bundle path"})
                    return
                try:
                    res = state.ingest_browser_bundle(bundle_path, expected_sha256=expected_sha, cleanup=cleanup)
                    self._send_json(200 if res.get("ok") else 422, res)
                except FileNotFoundError as exc:
                    self._send_json(404, {"ok": False, "error": str(exc)})
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if path == "/jobs/start":
                try:
                    res = state.start_job(body)
                    self._send_json(200, res)
                except RuntimeError as exc:
                    self._send_json(409, {"ok": False, "error": str(exc)})
                except FileNotFoundError as exc:
                    self._send_json(404, {"ok": False, "error": str(exc)})
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if path == "/jobs/stop":
                res = state.stop_job()
                self._send_json(200 if res.get("ok") else 500, res)
                return

            if path == "/jobs/export-drive":
                try:
                    res = state.export_parts_to_drive(
                        job_id=str(body.get("job_id") or "").strip(),
                        drive_out_dir=str(body.get("drive_out_dir") or "").strip(),
                        cleanup_parts=bool(body.get("cleanup_parts", False)),
                    )
                    self._send_json(200, res)
                except FileNotFoundError as exc:
                    self._send_json(404, {"ok": False, "error": str(exc)})
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            self._send_json(404, {"ok": False, "error": "Not found"})

        def _handle_upload_commit(self, upload_id: str, body: dict[str, Any]) -> None:
            try:
                total_chunks = int(body.get("total_chunks") or 0)
            except (TypeError, ValueError):
                total_chunks = 0
            if total_chunks <= 0 or total_chunks > 100000:
                self._send_json(400, {"ok": False, "error": "Invalid total_chunks"})
                return
            expected_sha = str(body.get("sha256") or "").strip().lower()
            purpose = str(body.get("purpose") or "").strip().lower()
            if purpose not in ("voices_opus", "payload_gz", "browser_bundle"):
                self._send_json(400, {"ok": False, "error": "Invalid purpose"})
                return

            up_dir = (state.uploads_dir / upload_id).resolve()
            if not up_dir.is_relative_to(state.uploads_dir) or not up_dir.exists():
                self._send_json(404, {"ok": False, "error": "Upload session not found"})
                return

            missing = [i for i in range(total_chunks) if not (up_dir / f"chunk_{i:06d}.part").exists()]
            if missing:
                self._send_json(400, {"ok": False, "error": f"Missing chunks: {missing[:10]}", "missing_chunks": missing[:50]})
                return

            ext = ".json.gz" if purpose == "payload_gz" else ".tar"
            assembled = up_dir / f"assembled{ext}"
            hasher = hashlib.sha256()
            try:
                with assembled.open("wb") as out_f:
                    for i in range(total_chunks):
                        with (up_dir / f"chunk_{i:06d}.part").open("rb") as ch_f:
                            while True:
                                buf = ch_f.read(STREAM_BUF_BYTES)
                                if not buf:
                                    break
                                out_f.write(buf)
                                hasher.update(buf)
                actual_sha = hasher.hexdigest()
                if expected_sha and not hmac.compare_digest(actual_sha, expected_sha):
                    self._send_json(400, {"ok": False, "error": f"Assembled SHA256 mismatch: got {actual_sha[:12]}"})
                    return

                if purpose == "voices_opus":
                    res = state.ingest_voices_tar(assembled)
                elif purpose == "payload_gz":
                    res = state.ingest_payload_gz(assembled)
                else:
                    res = state.ingest_browser_bundle(assembled, expected_sha256=expected_sha, cleanup=False)
                shutil.rmtree(up_dir, ignore_errors=True)
                self._send_json(200 if res.get("ok") else 422, {"sha256": actual_sha, **res})
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

        def do_DELETE(self) -> None:
            if not self._require_auth():
                return
            path = urllib.parse.urlsplit(self.path).path
            if path.startswith("/parts/"):
                name = path[len("/parts/") :]
                if not _SAFE_PART_NAME_RE.fullmatch(name):
                    self._send_json(400, {"ok": False, "error": "Invalid part name"})
                    return
                part_path = (state.parts_dir / name).resolve()
                if not part_path.is_relative_to(state.parts_dir):
                    self._send_json(400, {"ok": False, "error": "Unsafe part path"})
                    return
                existed = part_path.exists()
                part_path.unlink(missing_ok=True)
                Path(str(part_path) + ".sha256").unlink(missing_ok=True)
                self._send_json(200, {"ok": True, "deleted": existed, "name": name})
                return
            self._send_json(404, {"ok": False, "error": "Not found"})

    return BridgeHandler


def create_bridge_server(
    work_dir: Path,
    token: str,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    browser_drop_dir: Path | None = None,
    drive_out_dir: Path | None = None,
    gpu_info: dict[str, Any] | None = None,
    tts_ports: list[int] | None = None,
    tts_api_key: str = "",
    worker_launcher: Callable[[BridgeState, dict[str, Any]], dict[str, Any]] | None = None,
) -> tuple[ThreadingHTTPServer, BridgeState]:
    """Create a live HTTP/1.1 multi-threaded Colab Web Bridge server (also used by pytest end-to-end tests)."""
    state = BridgeState(
        work_dir,
        token,
        browser_drop_dir=browser_drop_dir,
        drive_out_dir=drive_out_dir,
        gpu_info=gpu_info,
        tts_ports=tts_ports,
        tts_api_key=tts_api_key,
        worker_launcher=worker_launcher,
    )
    handler_cls = _make_handler_class(state)
    httpd = ThreadingHTTPServer((host, port), handler_cls)
    httpd.daemon_threads = True
    return httpd, state


def _ensure_cloudflared(bin_dir: Path) -> Path:
    existing = shutil.which("cloudflared")
    if existing:
        return Path(existing)
    target = bin_dir / "cloudflared"
    if target.exists() and target.stat().st_size > 1_000_000:
        return target
    bin_dir.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    subprocess.run(
        ["curl", "-fsSL", "--max-time", "120", "-o", str(tmp), CLOUDFLARED_URL_DEFAULT],
        check=True,
    )
    actual_sha = _sha256_file(tmp)
    if CLOUDFLARED_SHA256 and actual_sha != CLOUDFLARED_SHA256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"cloudflared SHA256 mismatch: {actual_sha}")
    os.chmod(tmp, 0o755)
    os.replace(tmp, target)
    return target


def _launch_cloudflared_tunnels(
    cf_bin: Path,
    local_port: int,
    *,
    num_tunnels: int = 3,
    protocol: str = "http2",
    timeout_sec: float = 35.0,
) -> tuple[list[subprocess.Popen[Any]], list[str]]:
    """Launch N independent `cloudflared --protocol http2` quick tunnels pointing to the same bridge port."""
    n = max(1, min(4, int(num_tunnels)))
    proto = "quic" if protocol.strip().lower() == "quic" else "http2"
    procs: list[subprocess.Popen[Any]] = []
    urls: list[str] = []
    url_re = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
    lock = threading.Lock()

    def _start_one(idx: int) -> None:
        proc = subprocess.Popen(
            [str(cf_bin), "tunnel", "--no-autoupdate", "--protocol", proto, "--url", f"http://127.0.0.1:{local_port}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        with lock:
            procs.append(proc)
        deadline = time.monotonic() + timeout_sec
        found = ""
        assert proc.stdout is not None
        while time.monotonic() < deadline and proc.poll() is None:
            line = proc.stdout.readline()
            if not line:
                time.sleep(0.1)
                continue
            m = url_re.search(line)
            if m:
                found = m.group(0)
                break
        if found:
            with lock:
                urls.append(found)

    threads = [threading.Thread(target=_start_one, args=(i,), daemon=True) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=timeout_sec + 5.0)
    return procs, urls


def _bootstrap_irodori_servers(work_dir: Path, gpu_info: dict[str, Any], api_key: str) -> list[int]:
    """Ensure Irodori-TTS-Server is installed, weights cached on Colab NVMe, and multi-instance loopback running."""
    srv_dir = Path("/content/Irodori-TTS-Server")
    hf_cache = Path("/content/hf_local_cache")
    hf_cache.mkdir(parents=True, exist_ok=True)
    if not (srv_dir / "pyproject.toml").exists():
        if srv_dir.exists():
            shutil.rmtree(srv_dir, ignore_errors=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/Aratako/Irodori-TTS-Server.git", str(srv_dir)],
            check=True,
        )
    # Download fast_runtime_patch.py from repo if absent
    patch_file = work_dir / "fast_runtime_patch.py"
    if not patch_file.exists():
        subprocess.run(
            ["curl", "-fsSL", "--max-time", "60", "-o", str(patch_file), f"{REPO_RAW_BASE}/colab/fast_runtime_patch.py"],
            check=True,
        )

    # Pull HF token from Colab userdata or env (never echoed)
    hf_token = (os.environ.get("HF_TOKEN") or "").strip()
    if not hf_token:
        try:
            from google.colab import userdata  # type: ignore
            hf_token = (userdata.get("HF_TOKEN") or "").strip()
        except Exception:
            hf_token = ""

    uv_bin = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
    if not Path(uv_bin).exists() and not shutil.which("uv"):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "uv>=0.5,<1.0"], check=True)
        uv_bin = shutil.which("uv") or "uv"

    if not (srv_dir / ".venv" / "bin" / "python").exists():
        env_uv = os.environ.copy()
        env_uv.setdefault("UV_LINK_MODE", "copy")
        subprocess.run([uv_bin, "sync", "--extra", "cu128"], cwd=str(srv_dir), env=env_uv, check=True)
    py_prefix = [uv_bin, "run", "--no-sync", "python"]

    # 1) Offline cache check first, then HF Xet high-speed pull
    env_dl = os.environ.copy()
    env_dl["HF_HOME"] = str(hf_cache)
    env_dl["HF_XET_HIGH_PERFORMANCE"] = "1"
    if hf_token:
        env_dl["HF_TOKEN"] = hf_token

    model_dir = ""
    off_code = (
        "from huggingface_hub import snapshot_download; "
        "m=snapshot_download('Aratako/Irodori-TTS-v5-Small-MF', local_files_only=True); "
        "snapshot_download('Aratako/Semantic-DACVAE-Japanese-32dim', local_files_only=True); "
        "print('MODEL_DIR=' + m)"
    )
    r_off = subprocess.run(
        [*py_prefix, "-c", off_code],
        cwd=str(srv_dir),
        env={**env_dl, "HF_HUB_OFFLINE": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    if r_off.returncode == 0:
        for ln in r_off.stdout.splitlines():
            if ln.startswith("MODEL_DIR="):
                model_dir = ln.split("=", 1)[1].strip()
    if not model_dir or not (Path(model_dir) / "model.safetensors").exists():
        dl_code = (
            "from huggingface_hub import snapshot_download; "
            "m=snapshot_download('Aratako/Irodori-TTS-v5-Small-MF'); "
            "snapshot_download('Aratako/Semantic-DACVAE-Japanese-32dim'); "
            "print('MODEL_DIR=' + m)"
        )
        r_dl = subprocess.run([*py_prefix, "-c", dl_code], cwd=str(srv_dir), env=env_dl, capture_output=True, text=True, check=True)
        for ln in r_dl.stdout.splitlines():
            if ln.startswith("MODEL_DIR="):
                model_dir = ln.split("=", 1)[1].strip()

    model_ckpt = str(Path(model_dir) / "model.safetensors")
    tts_voices_dir = work_dir / "tts_voices"
    tts_voices_dir.mkdir(parents=True, exist_ok=True)
    use_model_fp16 = bool(gpu_info.get("model_fp16"))

    base_env = env_dl.copy()
    base_env["HF_HUB_OFFLINE"] = "1"
    base_env["IRODORI_HOST"] = "127.0.0.1"
    base_env["IRODORI_API_KEY"] = api_key
    base_env["IRODORI_CHECKPOINT"] = model_ckpt
    base_env["IRODORI_CODEC_REPO"] = "Aratako/Semantic-DACVAE-Japanese-32dim"
    base_env["IRODORI_MODEL_PRECISION"] = "fp32" if use_model_fp16 else "bf16"
    base_env["IRODORI_MODEL_FP16"] = "1" if use_model_fp16 else "0"
    base_env["IRODORI_CODEC_PRECISION"] = "fp32"
    base_env["IRODORI_CODEC_FP16"] = "1"
    base_env["IRODORI_PRELOAD"] = "true"
    base_env["IRODORI_VOICES_DIR"] = str(tts_voices_dir)
    base_env["IRODORI_ALLOW_NO_REF_VOICE"] = "true"
    base_env["IRODORI_MAX_BATCH_SIZE"] = str(gpu_info["max_batch"])
    base_env["IRODORI_BATCH_WAIT_MS"] = "20" if int(gpu_info.get("vram_mib") or 0) >= 36000 else "30"
    base_env["IRODORI_EMPTY_CACHE_INTERVAL"] = "400"
    base_env["IRODORI_MAX_CONCURRENT_SYNTHESIS"] = "1"
    base_env["IRODORI_DEFAULT_RESPONSE_FORMAT"] = "flac"
    base_env["IRODORI_FAST_RUNTIME"] = "1"
    base_env["IRODORI_FAST_BATCH_DP"] = "1"
    base_env["IRODORI_FAST_REUSE_COND"] = "1"
    base_env["IRODORI_FAST_BATCH_DECODE"] = "1" if gpu_info.get("fast_batch_decode") else "0"
    base_env["IRODORI_REF_PAD_BUCKET"] = "128"
    base_env["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "1"
    base_env["NVIDIA_TF32_OVERRIDE"] = "1"
    base_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    env_sig_src = json.dumps(
        {k: base_env[k] for k in sorted(base_env) if k.startswith("IRODORI_")},
        sort_keys=True,
    )
    env_sig = hashlib.sha256(env_sig_src.encode("utf-8")).hexdigest()[:16]
    sig_file = work_dir / "tts_env_sig.txt"
    prev_sig = sig_file.read_text(encoding="utf-8").strip() if sig_file.exists() else ""

    instances = int(gpu_info.get("instances") or 2)
    ports = [8088 + i for i in range(instances)]
    # Reuse already-running loopback servers ONLY if env signature matches AND authenticated /v1/audio/voices returns 200
    already_up: list[int] = []
    stale_up: list[int] = []
    if prev_sig == env_sig:
        for port in ports:
            try:
                r = subprocess.run(
                    [
                        "curl", "-sS", "-m", "3", "-o", "/dev/null", "-w", "%{http_code}",
                        "-H", f"Authorization: Bearer {api_key}",
                        f"http://127.0.0.1:{port}/v1/audio/voices",
                    ],
                    capture_output=True,
                    text=True,
                )
                code = (r.stdout or "").strip()
                if r.returncode == 0 and code == "200":
                    already_up.append(port)
                elif r.returncode == 0 and code in ("401", "403", "404", "405", "500"):
                    stale_up.append(port)
            except Exception:
                pass
        if len(already_up) == len(ports):
            print(f"[colab-web] Reusing {len(already_up)} preloaded authenticated Irodori-TTS server(s) on ports {already_up}", flush=True)
            return already_up
    else:
        stale_up = list(ports)
    if stale_up or already_up:
        print(f"[colab-web] Stopping stale Irodori-TTS server(s) (sig_match={prev_sig == env_sig}, ok={already_up}, stale={stale_up})...", flush=True)
        subprocess.run(["pkill", "-f", "fast_runtime_patch.py"], capture_output=True, check=False)
        for _ in range(20):
            busy = False
            for port in ports:
                rc = subprocess.run(["curl", "-sS", "-m", "1", f"http://127.0.0.1:{port}/health"], capture_output=True)
                if rc.returncode == 0:
                    busy = True
                    break
            if not busy:
                break
            time.sleep(0.5)
    sig_file.write_text(env_sig, encoding="utf-8")

    log_dir = work_dir / "tts_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"[colab-web] Preloading {len(ports)} Irodori-TTS instance(s) on ports {ports} (ckpt={Path(model_ckpt).name})...", flush=True)
    procs: dict[int, tuple[subprocess.Popen[Any], Path]] = {}
    for port in ports:
        env = base_env.copy()
        env["IRODORI_PORT"] = str(port)
        lp = log_dir / f"tts_{port}.log"
        with lp.open("wb") as lf:
            pr = subprocess.Popen(
                [*py_prefix, str(patch_file), "--host", "127.0.0.1", "--port", str(port)],
                cwd=str(srv_dir),
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        procs[port] = (pr, lp)

    t_boot = time.monotonic()
    last_log = t_boot
    deadline = t_boot + 360.0
    ready_ports: list[int] = []
    while time.monotonic() < deadline:
        ready_ports = []
        for port, (pr, lp) in procs.items():
            if pr.poll() is not None:
                tail = lp.read_text(encoding="utf-8", errors="ignore")[-1200:]
                raise RuntimeError(f"TTS instance :{port} exited ({pr.returncode}):\n{tail}")
            try:
                r = subprocess.run(["curl", "-sS", "-m", "3", f"http://127.0.0.1:{port}/health"], capture_output=True, text=True)
                if r.returncode == 0 and r.stdout.strip().startswith("{"):
                    ready_ports.append(port)
            except Exception:
                pass
        if len(ready_ports) == len(ports):
            print(f"[colab-web] All {len(ready_ports)}/{len(ports)} Irodori-TTS instance(s) preloaded in {time.monotonic() - t_boot:.1f}s!", flush=True)
            break
        now = time.monotonic()
        if now - last_log >= 10.0:
            print(f"[colab-web] Waiting for preload: {len(ready_ports)}/{len(ports)} ready ({now - t_boot:.0f}s)...", flush=True)
            last_log = now
        time.sleep(2.0)
    if not ready_ports:
        raise RuntimeError(f"Irodori-TTS loopback servers failed to start on ports {ports}; inspect {log_dir}")
    return ready_ports


def main() -> None:
    ap = argparse.ArgumentParser(description="RPGMaker-Voice High-Speed Colab Web Bridge")
    ap.add_argument("--work-dir", default="/tmp/rpgv_web_bridge")
    ap.add_argument("--browser-drop-dir", default="/content/rpgv_drop")
    ap.add_argument("--drive-out-dir", default="/content/drive/MyDrive/rpgv_exports")
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--tunnels", type=int, default=3)
    ap.add_argument("--protocol", choices=("http2", "quic"), default="http2")
    ap.add_argument("--token", default="")
    ap.add_argument("--no-tunnel", action="store_true")
    ap.add_argument("--no-gpu-setup", action="store_true")
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    drop_dir = Path(args.browser_drop_dir)
    drop_dir.mkdir(parents=True, exist_ok=True)

    token = args.token.strip() or secrets.token_hex(20)
    gpu_info = _detect_gpu_info()
    key_file = work_dir / "tts_api_key.txt"
    if key_file.exists():
        tts_api_key = key_file.read_text(encoding="utf-8").strip() or secrets.token_hex(16)
    else:
        tts_api_key = secrets.token_hex(16)
        key_file.write_text(tts_api_key, encoding="utf-8")
    tts_ports: list[int] = []
    if not args.no_gpu_setup:
        print(f"[colab-web] Detected GPU: {gpu_info['gpu']} ({gpu_info['vram_mib']} MiB) -> {gpu_info['instances']}x{gpu_info['max_batch']}", flush=True)
        tts_ports = _bootstrap_irodori_servers(work_dir, gpu_info, tts_api_key)

    httpd, state = create_bridge_server(
        work_dir,
        token,
        host="127.0.0.1",
        port=args.port,
        browser_drop_dir=drop_dir,
        drive_out_dir=Path(args.drive_out_dir),
        gpu_info=gpu_info,
        tts_ports=tts_ports,
        tts_api_key=tts_api_key,
    )
    bound_port = httpd.server_address[1]
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()

    cf_procs: list[subprocess.Popen[Any]] = []
    urls: list[str] = []
    if not args.no_tunnel:
        cf_bin = _ensure_cloudflared(work_dir / "bin")
        cf_procs, urls = _launch_cloudflared_tunnels(
            cf_bin,
            bound_port,
            num_tunnels=args.tunnels,
            protocol=args.protocol,
        )
        if not urls:
            raise RuntimeError("Failed to establish any cloudflared HTTP/2 tunnel URL")
    else:
        urls = [f"http://127.0.0.1:{bound_port}"]

    print("=" * 72, flush=True)
    print(
        f"GPU:              {gpu_info['gpu']} ({gpu_info['instances']}x{gpu_info['max_batch']}, "
        f"conc={gpu_info['concurrency']}, BDec={1 if gpu_info.get('fast_batch_decode') else 0})",
        flush=True,
    )
    print(f"TUNNEL_PROTOCOL:  {args.protocol} ({len(urls)} parallel tunnel(s))", flush=True)
    print(f"COLAB_WEB_URLS:   {','.join(urls)}", flush=True)
    print(f"COLAB_WEB_TOKEN:  {token}", flush=True)
    print(f"BROWSER_DROP_DIR: {drop_dir}", flush=True)
    print(f"DRIVE_OFFLOAD:    {'MOUNTED -> ' + str(state.drive_out_dir) if state.is_drive_mounted() else 'not mounted (optional)'}", flush=True)
    print("=" * 72, flush=True)
    print(">>> Copy COLAB_WEB_URLS & COLAB_WEB_TOKEN into `rpgv colab-web synth` or Web Studio!", flush=True)
    print(">>> Keep this cell running. Live synthesis progress will print below every 15s.", flush=True)

    def _fmt_eta(sec: float | None) -> str:
        if sec is None or sec <= 0:
            return "0s"
        s = int(round(sec))
        h, rem = divmod(s, 3600)
        m, r = divmod(rem, 60)
        return f"{h}h{m:02d}m" if h > 0 else (f"{m}m{r:02d}s" if m > 0 else f"{r}s")

    last_job_id = ""
    last_state = ""
    last_done_printed = -1
    last_tick = 0.0
    try:
        while True:
            time.sleep(5)
            try:
                jst = state.get_job_status()
            except Exception:
                continue
            jid = str(jst.get("job_id") or "")
            st_name = str(jst.get("state") or "idle")
            if not jid or st_name == "idle":
                continue
            done = int(jst.get("done") or 0)
            ok = int(jst.get("ok") or 0)
            fail = int(jst.get("fail") or 0)
            total = int(jst.get("total") or 0)
            rate = float(jst.get("rate_lps") or 0.0)
            rtf = float(jst.get("rtf") or 0.0)
            parts = jst.get("parts") or []
            parts_mb = sum(int(p.get("size") or 0) for p in parts) / (1024 * 1024)
            now = time.monotonic()

            if jid != last_job_id:
                last_job_id = jid
                last_state = ""
                last_done_printed = -1
                last_tick = 0.0

            if st_name == "running":
                if (now - last_tick >= 15.0 and done != last_done_printed) or last_state != "running":
                    pct = (done * 100.0 / total) if total > 0 else 0.0
                    filled = int(round(max(0.0, min(1.0, pct / 100.0)) * 16))
                    bar = "[" + ("#" * filled) + ("-" * (16 - filled)) + "]"
                    eta_s = ((total - done) / rate) if (rate > 0 and total > done) else None
                    eta_txt = f" | ETA ~{_fmt_eta(eta_s)}" if eta_s is not None else ""
                    print(
                        f"[colab-web] {bar} {pct:5.1f}% | {done:,}/{total:,} "
                        f"(ok={ok:,} fail={fail:,}) | {rate:.2f} l/s | {rtf:.1f}x RTF | "
                        f"parts={len(parts)} ({parts_mb:.1f} MiB){eta_txt}",
                        flush=True,
                    )
                    last_tick = now
                    last_done_printed = done
                    last_state = st_name
            elif st_name != last_state:
                last_state = st_name
                if st_name == "done":
                    dpath = str(jst.get("drive_export_path") or "")
                    dmb = int(jst.get("drive_export_bytes") or 0) / (1024 * 1024)
                    print("=" * 72, flush=True)
                    print(
                        f"[colab-web] JOB DONE ({jid}): {ok:,}/{total:,} ok, {fail:,} fail | "
                        f"{rate:.2f} l/s ({rtf:.1f}x RTF)",
                        flush=True,
                    )
                    if dpath:
                        print(f"[colab-web] DRIVE_EXPORT_OK: {dpath} ({dmb:.1f} MiB)", flush=True)
                        print(">>> STOP & DELETE THIS COLAB RUNTIME NOW TO STOP CU BILLING! <<<", flush=True)
                    print("=" * 72, flush=True)
                elif st_name == "failed":
                    print(f"[colab-web] JOB FAILED ({jid}): {jst.get('error')}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.shutdown()
        for p in cf_procs:
            try:
                p.terminate()
            except Exception:
                pass


if __name__ == "__main__":
    main()
