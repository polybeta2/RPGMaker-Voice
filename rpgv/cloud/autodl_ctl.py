"""AutoDL / Generic SSH Linux GPU streaming TTS orchestrator (`rpgv autodl`).

Connects to an AutoDL (or any SSH Linux NVIDIA GPU host such as RunPod / Vast.ai / LAN workstation)
over SSH/SFTP, syncs reference voices using 4-stream parallel 128kbps Opus compression (~5.6x smaller
than raw 48kHz WAV, skipping upload when already cached on the instance), runs `colab/autodl_synth_worker.py`
with multi-instance `Irodori-TTS v5-Small-MF` (`4x12` = 115x-169x RTF on RTX 4090), and streams
completed 2,000-line `.tar` checkpoints directly into `workspaces/<slug>/audio/` and `project.db`
with SQLite `synth_leases` coordination (100% parallel-safe with Kaggle T4x2 / Colab / Local GPU).

SECURITY & BILLING HYGIENE:
  - SSH passwords and HF tokens are NEVER written to state files, logs, or git-tracked files.
  - Stopping an AutoDL Docker container via `shutdown -h now` does NOT stop host billing; always
    alert the user to click 关机 (Shut Down) in the AutoDL Web Console immediately on completion.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import secrets
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Literal

from rpgv.config import COLAB_DIR, ROOT_DIR
from rpgv.db import ProjectDB

DEFAULT_REMOTE_BASE = "/root/autodl-tmp/rpgv_synth"
AUTODL_STATE_FILENAME = "autodl_state.json"

_RE_SSH_PORT = re.compile(r"(?:^|\s)-p\s*(\d+)")
_RE_SSH_USER_HOST = re.compile(r"([A-Za-z0-9_.-]+)@([A-Za-z0-9_.-]+)")


def detect_ssh_backend() -> dict[str, Any]:
    """Check whether `paramiko` is installed for AutoDL / SSH GPU orchestration."""
    try:
        import paramiko  # type: ignore[import-untyped]

        return {
            "available": True,
            "version": getattr(paramiko, "__version__", "unknown"),
            "error": "",
        }
    except Exception as exc:
        return {
            "available": False,
            "version": "",
            "error": f"paramiko not installed ({exc}). Install with: pip install -e \".[ssh]\"",
        }


def parse_ssh_command(
    ssh_command: str = "",
    *,
    host: str = "",
    port: int = 22,
    user: str = "root",
) -> tuple[str, int, str]:
    """Parse an AutoDL SSH login command (e.g. `ssh -p 12345 root@connect.example.seetacloud.com`) or host/port/user."""
    raw = (ssh_command or "").strip()
    parsed_host = (host or "").strip()
    parsed_port = int(port or 22)
    parsed_user = (user or "root").strip() or "root"

    if raw:
        m_port = _RE_SSH_PORT.search(raw)
        if m_port:
            parsed_port = int(m_port.group(1))
        m_uh = _RE_SSH_USER_HOST.search(raw)
        if m_uh:
            parsed_user = m_uh.group(1)
            parsed_host = m_uh.group(2)
        elif not parsed_host:
            # Handle bare host:port or host
            token = raw.split()[-1]
            if ":" in token:
                h_part, p_part = token.rsplit(":", 1)
                parsed_host = h_part
                if p_part.isdigit():
                    parsed_port = int(p_part)
            else:
                parsed_host = token

    if not parsed_host:
        raise ValueError("SSH host is required (pass --ssh 'ssh -p PORT root@HOST' or --host HOST --port PORT).")
    if parsed_port <= 0 or parsed_port > 65535:
        raise ValueError(f"Invalid SSH port: {parsed_port}")
    return parsed_host, parsed_port, parsed_user


def recommend_autodl_profile(vram_mb: int, gpu_name: str = "") -> dict[str, Any]:
    """Return empirically calibrated multi-instance profile and throughput estimates for a remote GPU."""
    g_upper = (gpu_name or "").upper()
    if vram_mb >= 44000:
        est_lps = 35.0 if ("5090" in g_upper or "H100" in g_upper or "G4" in g_upper) else 24.0
        est_rtf = 140.0 if est_lps >= 30.0 else 95.0
        return {
            "tier": "ultra-48g+",
            "instances_per_gpu": 4,
            "max_batch": 16,
            "concurrency": 96,
            "est_lines_s": est_lps,
            "est_rtf": est_rtf,
        }
    if vram_mb >= 22000:
        if "5090" in g_upper:
            est_lps, est_rtf = 38.0, 165.0
        elif "4090" in g_upper:
            # Measured across 170k+ lines on AutoDL RTX 4090 (4x12): 25-33 lines/s, 115x-169x RTF
            est_lps, est_rtf = 28.0, 130.0
        elif "3090" in g_upper:
            est_lps, est_rtf = 17.0, 80.0
        elif "L4" in g_upper:
            est_lps, est_rtf = 6.6, 38.0
        else:
            est_lps, est_rtf = 22.0, 100.0
        return {
            "tier": "high-24g",
            "instances_per_gpu": 4,
            "max_batch": 12,
            "concurrency": 80,
            "est_lines_s": est_lps,
            "est_rtf": est_rtf,
        }
    if vram_mb >= 15000:
        est_lps, est_rtf = (20.0, 95.0) if ("4080" in g_upper or "5080" in g_upper) else (12.0, 55.0)
        return {
            "tier": "mid-16g",
            "instances_per_gpu": 2,
            "max_batch": 12,
            "concurrency": 48,
            "est_lines_s": est_lps,
            "est_rtf": est_rtf,
        }
    return {
        "tier": "entry-12g",
        "instances_per_gpu": 2,
        "max_batch": 10,
        "concurrency": 40,
        "est_lines_s": 10.0,
        "est_rtf": 48.0,
    }


def _read_dotenv_hf_token() -> str:
    env_tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if env_tok:
        return env_tok
    env_file = ROOT_DIR / ".env"
    if env_file.exists():
        for raw in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    return ""


def _ssh_connect(host: str, port: int, user: str, password: str, timeout: int = 25):
    try:
        import paramiko  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError("paramiko is required for AutoDL / SSH GPU nodes. Install with: pip install -e \".[ssh]\"") from exc

    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(
        hostname=host,
        port=int(port),
        username=user,
        password=password,
        timeout=timeout,
        auth_timeout=timeout,
        banner_timeout=timeout,
        allow_agent=False,
        look_for_keys=False,
    )
    tr = cli.get_transport()
    if tr:
        tr.set_keepalive(20)
    return cli


def _ssh_exec(cli: Any, cmd: str, timeout: int = 60) -> tuple[int, str, str]:
    _, stdout, stderr = cli.exec_command(cmd, timeout=timeout)
    out = stdout.read().decode("utf-8", errors="replace")
    err = stderr.read().decode("utf-8", errors="replace")
    rc = stdout.channel.recv_exit_status()
    return rc, out, err


def _state_path(ws: Path) -> Path:
    return ws / AUTODL_STATE_FILENAME


def _load_autodl_state(ws: Path) -> dict[str, Any] | None:
    p = _state_path(ws)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _save_autodl_state(ws: Path, st: dict[str, Any]) -> None:
    safe = {k: v for k, v in st.items() if "password" not in k.lower() and "token" not in k.lower()}
    safe["updated_at"] = datetime.now().isoformat(timespec="seconds")
    p = _state_path(ws)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(safe, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


def get_autodl_job_status(ws: Path, db: ProjectDB | None = None) -> dict[str, Any]:
    """Return local AutoDL state metadata and active `autodl:*` SQLite leases (zero network call)."""
    st = _load_autodl_state(ws)
    leases: list[dict[str, Any]] = []
    if db is not None:
        all_leases = db.get_active_synth_leases()
        leases = [l for l in all_leases if str(l.get("worker_id") or "").startswith("autodl:")]
    return {
        "active": bool(st and st.get("phase") in ("uploading_and_bootstrapping", "running")),
        "state": st,
        "active_leases": leases,
    }


def probe_autodl_host(
    *,
    ssh_command: str = "",
    host: str = "",
    port: int = 22,
    user: str = "root",
    password: str = "",
    remote_base: str = DEFAULT_REMOTE_BASE,
) -> dict[str, Any]:
    """Test SSH connection and inspect remote NVIDIA GPU, VRAM, cached voices & TTS weights."""
    h, p, u = parse_ssh_command(ssh_command, host=host, port=port, user=user)
    pw = password or os.environ.get("AUTODL_SSH_PASSWORD", "")
    if not pw:
        raise ValueError("SSH password is required (pass --password or set AUTODL_SSH_PASSWORD).")

    cli = _ssh_connect(h, p, u, pw, timeout=20)
    try:
        probe_cmd = (
            "export PATH=/root/miniconda3/bin:/usr/local/bin:$PATH; "
            "echo '===GPU==='; nvidia-smi --query-gpu=index,name,memory.total,temperature.gpu --format=csv,noheader,nounits 2>/dev/null || true; "
            f"echo '===VOICES==='; ls -1 {remote_base}/work/voices/*.wav 2>/dev/null | wc -l; "
            f"echo '===WEIGHTS==='; find {remote_base}/hf_cache -name 'model.safetensors' 2>/dev/null | head -n 3; "
            f"echo '===DISK==='; df -BG {Path(remote_base).parent} 2>/dev/null | tail -n 1 || true; "
            "echo '===PY==='; python3 --version 2>/dev/null || true"
        )
        rc, out, err = _ssh_exec(cli, probe_cmd, timeout=25)
        if rc != 0 and not out.strip():
            raise RuntimeError(f"Remote probe failed (rc={rc}): {err.strip()[:300]}")

        sections: dict[str, list[str]] = {}
        cur = ""
        for ln in out.splitlines():
            s = ln.strip()
            if s.startswith("===") and s.endswith("==="):
                cur = s.strip("=")
                sections[cur] = []
            elif cur and s:
                sections[cur].append(s)

        gpus: list[dict[str, Any]] = []
        for ln in sections.get("GPU", []):
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 3:
                gpus.append({
                    "index": int(parts[0]),
                    "name": parts[1],
                    "vram_mb": int(float(parts[2])),
                    "vram_gb": round(float(parts[2]) / 1024.0, 1),
                    "temp_c": int(float(parts[3])) if len(parts) >= 4 and parts[3].isdigit() else None,
                })

        primary = max(gpus, key=lambda g: g["vram_mb"]) if gpus else None
        cached_voices = int((sections.get("VOICES") or ["0"])[-1])
        weights_cached = bool(sections.get("WEIGHTS"))
        prof = recommend_autodl_profile(primary["vram_mb"], primary["name"]) if primary else recommend_autodl_profile(0)

        return {
            "ok": True,
            "host": h,
            "port": p,
            "user": u,
            "remote_base": remote_base,
            "gpus": gpus,
            "primary_gpu": primary["name"] if primary else "Unknown",
            "vram_gb": primary["vram_gb"] if primary else 0.0,
            "cached_voices": cached_voices,
            "weights_cached": weights_cached,
            "python_version": (sections.get("PY") or [""])[0],
            "disk_line": (sections.get("DISK") or [""])[0],
            "recommended": prof,
        }
    finally:
        cli.close()


def _import_part_tar(
    db: ProjectDB,
    audio_root: Path,
    tar_path: Path,
    model_label: str = "v5-Small-MF",
) -> tuple[int, int, int]:
    """Extract Ogg files from an `autodl_part_NNNN.tar` into `audio/` and commit to SQLite."""
    ok_cnt = 0
    fail_cnt = 0
    total_ms = 0
    results_list: list[dict[str, Any]] = []

    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            name = m.name.lstrip("./")
            if name == "results.json":
                f = tf.extractfile(m)
                if f:
                    results_list = json.loads(f.read().decode("utf-8"))
            elif name.endswith(".ogg"):
                dest = audio_root / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                f = tf.extractfile(m)
                if f:
                    dest.write_bytes(f.read())

    for att in range(1, 8):
        try:
            with db.conn:
                for r in results_list:
                    dk = str(r.get("dedup_key") or "")
                    if not dk:
                        continue
                    if r.get("ok"):
                        relpath = str(r.get("relpath") or "").lstrip("/")
                        dur_ms = int(r.get("duration_ms") or 0)
                        db.conn.execute(
                            """
                            UPDATE lines
                            SET status = 'done',
                                audio_relpath = ?,
                                duration_ms = ?,
                                model_used = ?,
                                error_msg = NULL,
                                updated_at = datetime('now')
                            WHERE dedup_key = ? AND status != 'done'
                            """,
                            (relpath, dur_ms, model_label, dk),
                        )
                        db.conn.execute("DELETE FROM synth_leases WHERE dedup_key = ?", (dk,))
                        ok_cnt += 1
                        total_ms += dur_ms
                    else:
                        db.conn.execute(
                            """
                            UPDATE lines
                            SET status = 'failed',
                                attempts = attempts + 1,
                                error_msg = ?,
                                updated_at = datetime('now')
                            WHERE dedup_key = ? AND status != 'done'
                            """,
                            (str(r.get("error") or "autodl_failed")[:500], dk),
                        )
                        fail_cnt += 1
                db.bump_rev(commit=False)
            break
        except Exception as exc:
            if "locked" in str(exc).lower() and att < 7:
                time.sleep(0.5 * att)
                continue
            raise
    return ok_cnt, fail_cnt, total_ms


def _upload_voices_fast_opus(
    *,
    host: str,
    port: int,
    user: str,
    password: str,
    remote_base: str,
    voice_files: list[tuple[str, Path]],
    streams: int = 4,
    log_fn: Callable[[str], None],
) -> int:
    """Encode speaker WAVs to 48kHz 128kbps Opus and upload across N parallel SSH tar pipes (~5.6x smaller)."""
    if not voice_files:
        return 0
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        # Fallback: single tar upload over SFTP
        log_fn(f"[autodl] Local ffmpeg not found; falling back to raw WAV SFTP upload ({len(voice_files)} voices)...")
        with tempfile.TemporaryDirectory(prefix="rpgv_raw_voices_") as td:
            vtar = Path(td) / "voices.tar"
            with tarfile.open(vtar, "w") as tf:
                for sid, wp in voice_files:
                    tf.add(str(wp), arcname=f"{sid}.wav")
            cli = _ssh_connect(host, port, user, password)
            try:
                sftp = cli.open_sftp()
                sftp.put(str(vtar), f"{remote_base}/voices.tar")
                sftp.close()
            finally:
                cli.close()
        return len(voice_files)

    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="rpgv_opus_voices_") as td:
        opus_dir = Path(td) / "opus"
        opus_dir.mkdir(parents=True, exist_ok=True)

        def _enc(pair: tuple[str, Path]) -> Path | None:
            sid, wp = pair
            out_p = opus_dir / f"{sid}.opus"
            r = subprocess.run(
                [
                    ffmpeg_bin, "-nostdin", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(wp), "-ar", "48000", "-ac", "1", "-c:a", "libopus", "-b:a", "128k",
                    str(out_p),
                ],
                capture_output=True,
                check=False,
            )
            return out_p if (r.returncode == 0 and out_p.exists()) else None

        with ThreadPoolExecutor(max_workers=min(12, max(4, os.cpu_count() or 6))) as ex:
            encoded = [p for p in ex.map(_enc, voice_files) if p is not None]

        total_mb = sum(p.stat().st_size for p in encoded) / (1024 * 1024)
        log_fn(
            f"[autodl] Encoded {len(encoded)}/{len(voice_files)} voices -> Opus 128kbps "
            f"({total_mb:.1f} MiB in {time.time() - t0:.1f}s); uploading via {streams} parallel SSH streams..."
        )

        # Split encoded opus files into N tarballs and stream in parallel
        n_streams = max(1, min(streams, len(encoded)))
        buckets: list[list[Path]] = [[] for _ in range(n_streams)]
        for i, fp in enumerate(encoded):
            buckets[i % n_streams].append(fp)

        t_up0 = time.time()

        def _upload_bucket(idx_files: tuple[int, list[Path]]) -> int:
            idx, files = idx_files
            tar_p = Path(td) / f"opus_b{idx}.tar"
            with tarfile.open(tar_p, "w") as tf:
                for fp in files:
                    tf.add(str(fp), arcname=fp.name)
            cli_u = _ssh_connect(host, port, user, password)
            try:
                _ssh_exec(cli_u, f"mkdir -p {remote_base}/voices_opus", timeout=20)
                sftp = cli_u.open_sftp()
                r_tar = f"{remote_base}/voices_opus/batch_{idx}.tar"
                sftp.put(str(tar_p), r_tar)
                sftp.close()
                _ssh_exec(cli_u, f"tar -xf {r_tar} -C {remote_base}/voices_opus && rm -f {r_tar}", timeout=60)
                return len(files)
            finally:
                cli_u.close()

        with ThreadPoolExecutor(max_workers=n_streams) as ex:
            uploaded = sum(ex.map(_upload_bucket, enumerate(buckets)))
        dt_up = max(0.1, time.time() - t_up0)
        log_fn(f"[autodl] Uploaded {uploaded} Opus voices ({total_mb:.1f} MiB) in {dt_up:.1f}s ({total_mb / dt_up:.2f} MiB/s)!")
        return uploaded


def stop_autodl_worker(
    ws: Path,
    *,
    db: ProjectDB | None = None,
    ssh_command: str = "",
    host: str = "",
    port: int = 22,
    user: str = "root",
    password: str = "",
    release_leases: bool = True,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Terminate remote AutoDL worker/TTS server processes and release local SQLite leases."""
    emit = log_fn or (lambda m: None)
    st = _load_autodl_state(ws) or {}
    released = 0
    if release_leases and db is not None:
        wid = str(st.get("worker_id") or "")
        if wid:
            released = db.release_synth_leases(worker_id=wid)
        else:
            for l in db.get_active_synth_leases():
                if str(l.get("worker_id") or "").startswith("autodl:"):
                    released += db.release_synth_leases(worker_id=str(l["worker_id"]))

    remote_killed = False
    pw = password or os.environ.get("AUTODL_SSH_PASSWORD", "")
    eff_host = host or str(st.get("host") or "")
    eff_port = int(port if (host or ssh_command) else (st.get("port") or 22))
    eff_user = user or str(st.get("user") or "root")
    if (ssh_command or eff_host) and pw:
        try:
            h, p, u = parse_ssh_command(ssh_command, host=eff_host, port=eff_port, user=eff_user)
            cli = _ssh_connect(h, p, u, pw, timeout=15)
            try:
                _ssh_exec(
                    cli,
                    "pkill -f autodl_synth_worker.py || true; "
                    "pkill -f remote_synth_chunk.py || true; "
                    "pkill -f fast_runtime_patch.py || true; "
                    "pkill -f irodori_openai_tts || true",
                    timeout=20,
                )
                remote_killed = True
                emit("[autodl] Remote worker & TTS server processes stopped.")
            finally:
                cli.close()
        except Exception as exc:
            emit(f"[autodl] Remote kill skipped/warn: {exc}")

    if st:
        st["phase"] = "stopped"
        _save_autodl_state(ws, st)

    return {
        "ok": True,
        "remote_killed": remote_killed,
        "leases_released": released,
        "billing_reminder": "⚠️ AutoDL 容器内停进程不会停止计费！请务必前往 AutoDL 网页控制台点击【关机】。",
    }


def run_autodl_synthesis(
    db: ProjectDB,
    ws: Path,
    *,
    ssh_command: str = "",
    host: str = "",
    port: int = 22,
    user: str = "root",
    password: str = "",
    shard_size: int = 0,
    order: Literal["asc", "desc"] = "asc",
    checkpoint_lines: int = 2000,
    audio_quality: Literal["balanced", "high"] = "balanced",
    tier_filter: str = "all",
    scene_filter: str = "all",
    speaker_filter: str | None = None,
    require_locked_voice: bool = True,
    worker_id: str = "",
    remote_base: str = DEFAULT_REMOTE_BASE,
    resume: bool = False,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run full streaming synthesis on an AutoDL / SSH Linux GPU host with live SQLite checkpoint imports.

    `shard_size=0` claims 100% of remaining unleased pending unique lines in one sweep.
    """
    emit = log_fn or (lambda m: print(m, flush=True))
    h, p, u = parse_ssh_command(ssh_command, host=host, port=port, user=user)
    pw = password or os.environ.get("AUTODL_SSH_PASSWORD", "")
    if not pw:
        raise ValueError("SSH password is required (pass --password or set AUTODL_SSH_PASSWORD).")

    stage_dir = ws / "autodl_stage"
    stage_dir.mkdir(parents=True, exist_ok=True)
    dl_tmp = stage_dir / "pulled_tars"
    dl_tmp.mkdir(parents=True, exist_ok=True)
    audio_root = ws / "audio"
    audio_root.mkdir(parents=True, exist_ok=True)

    wid = worker_id.strip() or f"autodl:{h.split('.')[0]}:{p}"
    st: dict[str, Any] = {
        "worker_id": wid,
        "host": h,
        "port": p,
        "user": u,
        "remote_base": remote_base,
        "phase": "init",
        "shard_size": 0,
        "imported_parts": [],
        "imported_ok": 0,
        "imported_fail": 0,
        "imported_audio_ms": 0,
        "started_at": datetime.now().isoformat(timespec="seconds"),
    }

    worker_script = COLAB_DIR / "autodl_synth_worker.py"
    patch_script = COLAB_DIR / "fast_runtime_patch.py"
    chunk_script = COLAB_DIR / "remote_synth_chunk.py"
    for req_f in (worker_script, patch_script, chunk_script):
        if not req_f.exists():
            raise FileNotFoundError(f"Required worker script missing: {req_f}")

    cli_main = None
    try:
        if resume:
            old = _load_autodl_state(ws)
            if old and old.get("shard_id"):
                st.update(old)
                wid = str(st.get("worker_id") or wid)
                emit(f"[autodl] Resuming shard={st['shard_id']} ({st.get('imported_ok', 0)}/{st.get('shard_size', 0)} already imported)...")
            cli_main = _ssh_connect(h, p, u, pw)
        else:
            # 1) Claim unleased pending unique dedup_keys from SQLite
            all_pending = db.get_pending_synth_groups(
                limit=None,
                tier_filter=tier_filter,
                scene_filter=scene_filter,
                speaker_filter=speaker_filter,
                require_locked_voice=require_locked_voice,
                exclude_leased_for=wid,
            )
            if order == "desc":
                all_pending = list(reversed(all_pending))
            selected = all_pending[:shard_size] if shard_size > 0 else all_pending
            if not selected:
                return {
                    "ok": True,
                    "claimed": 0,
                    "imported_ok": 0,
                    "imported_fail": 0,
                    "message": "No unleased pending lines remaining.",
                    "billing_reminder": "⚠️ 如无后续任务，请前往 AutoDL 控制台点击【关机】停止计费！",
                }

            raw_keys = [str(g["dedup_key"]) for g in selected]
            claimed = set(db.claim_synth_leases(raw_keys, wid, ttl_minutes=720))
            selected = [g for g in selected if str(g["dedup_key"]) in claimed]
            if not selected:
                raise RuntimeError("All candidate lines were leased concurrently by another worker.")

            speakers_map = {s["speaker_id"]: s for s in db.get_speakers(enabled_only=False)}
            needed_voices: dict[str, Path] = {}
            items_payload: list[dict[str, Any]] = []
            for g in selected:
                sid = str(g.get("speaker_id") or "narrator")
                sp = speakers_map.get(sid) or {}
                ref_p = (ws / sp["ref_audio_path"]) if sp.get("ref_audio_path") else None
                has_ref = bool(ref_p and ref_p.exists())
                if has_ref and ref_p is not None:
                    needed_voices[sid] = ref_p
                items_payload.append({
                    "dedup_key": str(g["dedup_key"]),
                    "speaker_id": sid,
                    "tts_text": str(g["tts_text"]),
                    "style_caption": str(g.get("style_caption") or ""),
                    "voice": sid if has_ref else "none",
                    "voice_caption": "" if has_ref else str(sp.get("voice_caption") or ""),
                })

            shard_id = f"autodl_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(2)}"
            payload_obj = {
                "shard_id": shard_id,
                "worker_id": wid,
                "audio_quality": audio_quality,
                "checkpoint_lines": max(200, int(checkpoint_lines)),
                "ref_pad_bucket": 128,
                "items": items_payload,
            }
            gz_path = stage_dir / "shard_payload.json.gz"
            with gzip.open(gz_path, "wt", encoding="utf-8", compresslevel=5) as f:
                json.dump(payload_obj, f, ensure_ascii=False, separators=(",", ":"))

            st["shard_id"] = shard_id
            st["shard_size"] = len(items_payload)
            st["phase"] = "uploading_and_bootstrapping"
            _save_autodl_state(ws, st)
            emit(
                f"[autodl] Claimed {len(items_payload)} unique lines ({wid}, order={order}) -> "
                f"{gz_path.stat().st_size / (1024 * 1024):.2f} MiB gzip"
            )

            # 2) Upload scripts + payload + optional HF token (chmod 600, auto-unlinked by worker)
            cli_main = _ssh_connect(h, p, u, pw)
            _ssh_exec(cli_main, f"mkdir -p {remote_base}/out {remote_base}/work/voices", timeout=20)
            sftp0 = cli_main.open_sftp()
            for lp, rname in [
                (worker_script, "autodl_synth_worker.py"),
                (patch_script, "fast_runtime_patch.py"),
                (chunk_script, "remote_synth_chunk.py"),
                (gz_path, "shard_payload.json.gz"),
            ]:
                sftp0.put(str(lp), f"{remote_base}/{rname}")
            hf_tok = _read_dotenv_hf_token()
            if hf_tok:
                with sftp0.open(f"{remote_base}/.hf_token", "w") as tf:
                    tf.write(hf_tok)
                sftp0.chmod(f"{remote_base}/.hf_token", 0o600)
            sftp0.close()

            # Check which voices are ALREADY cached on remote instance (skip upload!)
            _, existing_out, _ = _ssh_exec(
                cli_main,
                f"ls -1 {remote_base}/work/voices/*.wav 2>/dev/null | xargs -r -n1 basename || true",
                timeout=30,
            )
            existing_set = {Path(x.strip()).stem for x in existing_out.splitlines() if x.strip()}
            missing_voices = [(sid, vp) for sid, vp in needed_voices.items() if sid not in existing_set]

            # Run bootstrap + missing voice upload in parallel!
            boot_err: list[str] = []
            up_err: list[str] = []

            def _do_bootstrap() -> None:
                try:
                    c_b = _ssh_connect(h, p, u, pw)
                    try:
                        emit("[autodl] Verifying remote Python/CUDA env & HF weights...")
                        rc, out, err = _ssh_exec(
                            c_b,
                            f"export PATH=/root/miniconda3/bin:/usr/local/bin:$PATH; "
                            f"python3 -u {remote_base}/autodl_synth_worker.py --base-dir {remote_base} --bootstrap-only",
                            timeout=1200,
                        )
                        for ln in out.splitlines()[-8:]:
                            if ln.strip():
                                emit(f"[autodl-bootstrap] {ln.strip()}")
                        if rc != 0:
                            boot_err.append(f"rc={rc}: {(err or out)[-400:]}")
                    finally:
                        c_b.close()
                except Exception as exc:
                    boot_err.append(str(exc))

            def _do_voices() -> None:
                try:
                    if not missing_voices:
                        emit(f"[autodl] All {len(needed_voices)} needed voices already cached on remote — skipping upload!")
                        return
                    emit(
                        f"[autodl] Syncing {len(missing_voices)}/{len(needed_voices)} missing voices "
                        f"({len(needed_voices) - len(missing_voices)} cached)..."
                    )
                    _upload_voices_fast_opus(
                        host=h,
                        port=p,
                        user=u,
                        password=pw,
                        remote_base=remote_base,
                        voice_files=missing_voices,
                        streams=4,
                        log_fn=emit,
                    )
                except Exception as exc:
                    up_err.append(str(exc))

            tb = threading.Thread(target=_do_bootstrap, daemon=True)
            tu = threading.Thread(target=_do_voices, daemon=True)
            tb.start()
            tu.start()
            tb.join()
            tu.join()
            if boot_err:
                raise RuntimeError(f"AutoDL bootstrap failed: {boot_err[0]}")
            if up_err:
                raise RuntimeError(f"AutoDL voice sync failed: {up_err[0]}")

            # Clean stale remote checkpoints and launch detached worker
            _ssh_exec(
                cli_main,
                f"rm -f {remote_base}/out/autodl_part_*.tar {remote_base}/out/autodl_done.json {remote_base}/out/autodl_progress.json",
                timeout=20,
            )
            launch_cmd = (
                f"export PATH=/root/miniconda3/bin:/usr/local/bin:$PATH; "
                f"nohup python3 -u {remote_base}/autodl_synth_worker.py "
                f"--base-dir {remote_base} "
                f"--payload {remote_base}/shard_payload.json.gz "
                f"--checkpoint-lines {max(200, int(checkpoint_lines))} "
                f"> {remote_base}/worker.log 2>&1 < /dev/null & echo $!"
            )
            _, pid_out, _ = _ssh_exec(cli_main, launch_cmd, timeout=20)
            st["remote_pid"] = pid_out.strip().splitlines()[-1] if pid_out.strip() else ""
            st["phase"] = "running"
            _save_autodl_state(ws, st)
            emit(f"[autodl] Launched remote worker PID={st['remote_pid']} for {st['shard_size']} unique lines!")

        # 3) Streaming pull loop: import every finished autodl_part_NNNN.tar live
        imported_set = set(st.get("imported_parts") or [])
        last_log_tail = ""
        poll_count = 0

        while True:
            if cancel_event is not None and cancel_event.is_set():
                emit("[autodl] Cancellation requested — stopping remote worker and releasing remaining leases...")
                stop_autodl_worker(ws, db=db, host=h, port=p, user=u, password=pw, release_leases=True, log_fn=emit)
                st["phase"] = "cancelled"
                _save_autodl_state(ws, st)
                return {
                    "ok": False,
                    "cancelled": True,
                    "imported_ok": int(st["imported_ok"]),
                    "imported_fail": int(st["imported_fail"]),
                    "billing_reminder": "⚠️ 任务已中止。请立即前往 AutoDL 网页控制台点击【关机】停止计费！",
                }

            try:
                if cli_main is None or cli_main.get_transport() is None or not cli_main.get_transport().is_active():
                    cli_main = _ssh_connect(h, p, u, pw)

                _, ls_out, _ = _ssh_exec(
                    cli_main,
                    f"ls -1 {remote_base}/out/autodl_part_*.tar 2>/dev/null | sort || true",
                    timeout=20,
                )
                ready_parts = [Path(x.strip()).name for x in ls_out.splitlines() if x.strip().endswith(".tar")]
                new_parts = [pn for pn in ready_parts if pn not in imported_set]

                if new_parts:
                    sftp = cli_main.open_sftp()
                    try:
                        for pname in new_parts:
                            rpath = f"{remote_base}/out/{pname}"
                            lpath = dl_tmp / pname
                            t_dl0 = time.time()
                            sftp.get(rpath, str(lpath))
                            dt_dl = max(0.1, time.time() - t_dl0)
                            mb = lpath.stat().st_size / (1024 * 1024)
                            ok_n, fail_n, ms_n = _import_part_tar(db, audio_root, lpath)
                            lpath.unlink(missing_ok=True)
                            try:
                                sftp.remove(rpath)
                            except Exception:
                                pass
                            imported_set.add(pname)
                            st["imported_parts"] = sorted(imported_set)
                            st["imported_ok"] = int(st["imported_ok"]) + ok_n
                            st["imported_fail"] = int(st["imported_fail"]) + fail_n
                            st["imported_audio_ms"] = int(st["imported_audio_ms"]) + ms_n
                            _save_autodl_state(ws, st)
                            done_tot = int(st["imported_ok"]) + int(st["imported_fail"])
                            label = (
                                f"Imported {pname} ({mb:.1f} MiB in {dt_dl:.1f}s, {mb/dt_dl:.1f} MiB/s) "
                                f"-> +{ok_n} ok / +{fail_n} fail | {done_tot}/{st['shard_size']}"
                            )
                            emit(f"[autodl-pull] {label}")
                            if on_progress:
                                on_progress(done_tot, max(1, int(st["shard_size"])), label)
                    finally:
                        sftp.close()

                _, done_chk, _ = _ssh_exec(
                    cli_main,
                    f"test -f {remote_base}/out/autodl_done.json && echo DONE || "
                    f"(pgrep -f autodl_synth_worker.py >/dev/null && echo ALIVE || echo DEAD)",
                    timeout=15,
                )
                status_word = (done_chk.strip().splitlines() or ["ALIVE"])[-1]

                poll_count += 1
                if poll_count % 3 == 0 or new_parts or status_word != "ALIVE":
                    _, tail_out, _ = _ssh_exec(
                        cli_main,
                        f"grep -E 'autodl-progress|autodl-worker|warmup|\\[ok\\]|RPGV_AUTODL_DONE|Traceback|Error' "
                        f"{remote_base}/worker.log 2>/dev/null | tail -n 2 || true",
                        timeout=15,
                    )
                    tail_clean = tail_out.strip()
                    if tail_clean and tail_clean != last_log_tail:
                        last_log_tail = tail_clean
                        for ln in tail_clean.splitlines():
                            emit(f"[autodl-remote] {ln}")

                if status_word == "DONE":
                    # Final sweep for any remaining .tar before finishing
                    _, ls2, _ = _ssh_exec(
                        cli_main,
                        f"ls -1 {remote_base}/out/autodl_part_*.tar 2>/dev/null | sort || true",
                        timeout=20,
                    )
                    rem_parts = [
                        Path(x.strip()).name
                        for x in ls2.splitlines()
                        if x.strip().endswith(".tar") and Path(x.strip()).name not in imported_set
                    ]
                    if rem_parts:
                        continue
                    db.release_synth_leases(worker_id=wid)
                    st["phase"] = "complete"
                    _save_autodl_state(ws, st)
                    audio_hours = round(int(st["imported_audio_ms"]) / 3_600_000.0, 2)
                    emit(
                        f"[autodl-done] 100% completed! ok={st['imported_ok']} fail={st['imported_fail']} "
                        f"audio={audio_hours}h. "
                        "⚠️ 请立即前往 AutoDL 网页控制台点击【关机】以停止计费！"
                    )
                    return {
                        "ok": True,
                        "shard_id": st.get("shard_id"),
                        "worker_id": wid,
                        "shard_size": int(st["shard_size"]),
                        "imported_ok": int(st["imported_ok"]),
                        "imported_fail": int(st["imported_fail"]),
                        "audio_hours": audio_hours,
                        "billing_reminder": "⚠️ AutoDL 合成已全部完成！请立即前往 AutoDL 网页控制台点击【关机】以停止计费。",
                    }

                if status_word == "DEAD":
                    _, err_tail, _ = _ssh_exec(cli_main, f"tail -n 30 {remote_base}/worker.log 2>/dev/null || true", timeout=15)
                    db.release_synth_leases(worker_id=wid)
                    st["phase"] = "error"
                    st["error"] = err_tail[-1000:]
                    _save_autodl_state(ws, st)
                    raise RuntimeError(f"Remote AutoDL worker exited unexpectedly:\n{err_tail[-1200:]}")
            except RuntimeError:
                raise
            except Exception as exc:
                emit(f"[autodl-warn] Transient SSH poll error (reconnecting): {exc}")
                try:
                    if cli_main is not None:
                        cli_main.close()
                except Exception:
                    pass
                cli_main = None
                time.sleep(8)
                continue

            time.sleep(10)
    finally:
        try:
            if cli_main is not None:
                cli_main.close()
        except Exception:
            pass
