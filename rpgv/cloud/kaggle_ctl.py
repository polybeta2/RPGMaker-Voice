"""Local controller wrapping the `kaggle` CLI for free Dual-T4 (T4x2, 30h/week) batch synthesis.

Architecture (100% official Kaggle API — zero tunnels, zero ban risk, survives local PC sleep):
- Atomically leases a shard of pending lines in `project.db` (`synth_leases` table) so 1..N Colab
  GPUs and/or local GPUs can synthesize non-overlapping lines in parallel with zero duplicate work.
- Packages only the required locked reference WAVs + `shard_payload.json` + `fast_runtime_patch.py`
  + `remote_synth_chunk.py` into a private Kaggle Dataset (`<user>/rpgv-work-<slug>`).
- Pushes a private Kaggle Script Kernel (`<user>/rpgv-synth-<slug>`) with `--accelerator NvidiaTeslaT4`
  running `colab/kaggle_synth_worker.py` across BOTH T4 GPUs in native Turing FP16 (`model_fp16 + codec_fp16`).
- Pulls completed `kaggle_part_*.tar` Ogg Vorbis archives via `kaggle kernels output`, atomically extracts
  them into `workspaces/<slug>/audio/`, updates `project.db`, and releases any remaining leases.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import re
import secrets
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable, Iterator, Literal

from rpgv.ai.scene_director import export_director_bundle, import_director_results
from rpgv.config import COLAB_DIR, MODELS_DIR
from rpgv.db import ProjectDB

KAGGLE_STATUS_MAX_CONSECUTIVE_TERMINAL = 3
KAGGLE_STATUS_MAX_CONSECUTIVE_UNKNOWN = 3
KAGGLE_DEADLINE_GRACE_SEC = 1800  # 30m grace beyond max_runtime_sec for queue/install/upload
KAGGLE_POLL_RETRY_BASE_SEC = 5.0
KAGGLE_POLL_RETRY_MAX_SEC = 60.0

_WORKSPACE_LOCKS_GUARD = threading.Lock()
_WORKSPACE_LOCKS: dict[tuple[str, str], threading.Lock] = {}

KAGGLE_T4X2_PROFILE: dict[str, Any] = {
    "accelerator": "NvidiaTeslaT4",
    "instances_per_gpu": 2,
    "max_batch": 12,
    "batch_wait_ms": 25,
    "empty_cache_interval": 400,
    "concurrency": 64,
    "ffmpeg_workers": 4,
    "checkpoint_lines": 1000,
    "max_runtime_sec": 39600,  # 11.0h soft guard (Kaggle hard cap is 12h)
    "shard_size": 4000,
    "ref_pad_bucket": 128,
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_kaggle_slug(raw: str, max_len: int = 44) -> str:
    s = re.sub(r"[^a-z0-9-]+", "-", raw.strip().lower()).strip("-")
    s = re.sub(r"-{2,}", "-", s)
    if not s:
        s = "workspace"
    return s[:max_len].strip("-") or "workspace"


def kaggle_state_path(workspace_dir: Path) -> Path:
    return Path(workspace_dir) / ".kaggle_state.json"


def load_kaggle_state(workspace_dir: Path) -> dict[str, Any] | None:
    p = kaggle_state_path(workspace_dir)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def save_kaggle_state(workspace_dir: Path, state: dict[str, Any]) -> None:
    p = kaggle_state_path(workspace_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


@contextmanager
def _workspace_single_flight_lock(workspace_dir: Path, lock_name: str) -> Iterator[None]:
    """Acquire an in-process + cross-process non-blocking lock to prevent concurrent submits."""
    ws = Path(workspace_dir)
    ws.mkdir(parents=True, exist_ok=True)
    key = (str(ws.resolve()), lock_name)
    with _WORKSPACE_LOCKS_GUARD:
        tlock = _WORKSPACE_LOCKS.setdefault(key, threading.Lock())
    if not tlock.acquire(blocking=False):
        raise RuntimeError(
            f"Another Kaggle operation ({lock_name}) is already in progress for workspace '{ws}'."
        )
    lock_path = ws / lock_name
    fh = None
    file_locked = False
    try:
        fh = lock_path.open("a+b")
        fh.seek(0)
        if sys.platform == "win32":
            import msvcrt

            try:
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                file_locked = True
            except OSError as exc:
                raise RuntimeError(
                    f"Another Kaggle process holds lock '{lock_path}'."
                ) from exc
        else:
            import fcntl

            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                file_locked = True
            except OSError as exc:
                raise RuntimeError(
                    f"Another Kaggle process holds lock '{lock_path}'."
                ) from exc
        yield
    finally:
        if fh is not None:
            try:
                if file_locked:
                    if sys.platform == "win32":
                        import msvcrt

                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
            try:
                fh.close()
            except Exception:
                pass
        tlock.release()


def _norm_resolved_path(p: Path) -> Path:
    s = str(p.resolve())
    if s.startswith("\\\\?\\UNC\\") or s.startswith("//?/UNC/"):
        s = "\\\\" + s[8:]
    elif s.startswith("\\\\?\\") or s.startswith("//?/"):
        s = s[4:]
    return Path(s)


def _safe_relative_tar_path(raw_name: str, target_root_resolved: Path) -> Path:
    """Validate a tar/manifest relative path against traversal and escape outside target_root."""
    if not raw_name or "\x00" in raw_name:
        raise RuntimeError(f"Unsafe archive path: {raw_name!r}")
    norm = raw_name.replace("\\", "/")
    pp = PurePosixPath(norm)
    pw = PureWindowsPath(raw_name)
    if pp.is_absolute() or pw.is_absolute() or pw.drive or norm.startswith("/"):
        raise RuntimeError(f"Absolute archive path rejected: {raw_name!r}")
    if ".." in pp.parts or ".." in pw.parts:
        raise RuntimeError(f"Traversal archive path rejected: {raw_name!r}")
    rel = Path(*[part for part in pp.parts if part not in ("", ".")])
    if not rel.parts:
        raise RuntimeError(f"Empty archive path rejected: {raw_name!r}")
    root_norm = _norm_resolved_path(target_root_resolved)
    resolved = _norm_resolved_path(root_norm / rel)
    if not resolved.is_relative_to(root_norm):
        raise RuntimeError(f"Archive path escapes destination root: {raw_name!r}")
    return rel


def _sleep_with_cancel(
    seconds: float,
    cancel_event: threading.Event | None,
    deadline: float | None = None,
) -> bool:
    """Sleep up to `seconds`, waking early on cancel_event or stopping at deadline.

    Returns True if cancelled during sleep, False otherwise.
    """
    end = time.monotonic() + max(0.0, seconds)
    if deadline is not None:
        end = min(end, deadline)
    while True:
        if cancel_event is not None and cancel_event.is_set():
            return True
        rem = end - time.monotonic()
        if rem <= 0:
            return False
        step = min(rem, 1.0)
        if cancel_event is not None:
            if cancel_event.wait(timeout=step):
                return True
        else:
            time.sleep(step)


def _require_kaggle_bin() -> str:
    kbin = shutil.which("kaggle")
    if not kbin:
        raise RuntimeError(
            "Kaggle CLI (`kaggle`) not found in PATH. Install via `pip install kaggle` or `uv tool install kaggle` "
            "and authenticate (`kaggle auth login` or ~/.kaggle/kaggle.json)."
        )
    return kbin


def _run_kaggle(
    args: list[str],
    *,
    timeout: int = 180,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    kbin = _require_kaggle_bin()
    res = subprocess.run(
        [kbin, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    if check and res.returncode != 0:
        msg = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(f"kaggle {' '.join(args)} failed (rc={res.returncode}): {msg[-800:]}")
    return res


def detect_kaggle_cli() -> dict[str, Any]:
    """Check whether `kaggle` CLI is installed and authenticated (never exposes secrets)."""
    kbin = shutil.which("kaggle")
    if not kbin:
        return {
            "available": False,
            "ready": False,
            "username": "",
            "auth_method": "",
            "version": "",
            "kaggle_bin": "",
            "error": "kaggle CLI not found in PATH",
        }

    version = ""
    try:
        vr = subprocess.run([kbin, "--version"], capture_output=True, text=True, timeout=10, check=False)
        version = (vr.stdout or vr.stderr or "").strip().splitlines()[0] if (vr.stdout or vr.stderr) else ""
    except Exception:
        pass

    username = ""
    auth_method = ""
    error = ""
    try:
        cr = subprocess.run([kbin, "config", "view"], capture_output=True, text=True, timeout=15, check=False)
        combined = (cr.stdout or "") + "\n" + (cr.stderr or "")
        for raw in combined.splitlines():
            ln = raw.strip()
            m_u = re.match(r"^-\s*username:\s*(.+)$", ln, flags=re.IGNORECASE)
            if m_u:
                val = m_u.group(1).strip()
                if val.lower() not in ("none", "null", ""):
                    username = val
            m_a = re.match(r"^-\s*auth_method:\s*(.+)$", ln, flags=re.IGNORECASE)
            if m_a:
                val = m_a.group(1).strip()
                if val.lower() not in ("none", "null", ""):
                    auth_method = val
        if cr.returncode != 0 and not username:
            error = combined.strip()[-300:]
    except Exception as exc:
        error = str(exc)

    ready = bool(username)
    if not ready and not error:
        error = "Kaggle CLI installed but not authenticated (missing username in `kaggle config view`)."

    return {
        "available": True,
        "ready": ready,
        "username": username,
        "auth_method": auth_method,
        "version": version,
        "kaggle_bin": kbin,
        "error": error,
    }


def _parse_kernel_status_text(raw: str) -> str:
    upper = raw.upper()
    if "COMPLETE" in upper:
        return "complete"
    if "RUNNING" in upper:
        return "running"
    if "QUEUED" in upper or "PENDING" in upper:
        return "queued"
    if "CANCEL" in upper:
        return "cancelled"
    if "ERROR" in upper or "FAILED" in upper:
        return "error"
    return "unknown"


def get_kaggle_job_status(
    workspace_dir: Path,
    *,
    kernel_ref: str = "",
    db: ProjectDB | None = None,
) -> dict[str, Any]:
    """Query remote Kaggle kernel status and combine with local state + active Kaggle SQLite leases."""
    st = load_kaggle_state(workspace_dir)
    ref = kernel_ref.strip() or (str(st.get("kernel_ref") or "") if st else "")
    all_leases = db.get_active_synth_leases() if db is not None else []
    # K7: filter active leases to Kaggle workers only so other providers are not mixed in
    leases = [l for l in all_leases if str(l.get("worker_id") or "").startswith("kaggle:")]
    if not ref:
        return {
            "active": False,
            "remote_status": "idle",
            "raw_status": "",
            "is_transient": False,
            "state": st,
            "active_leases": leases,
        }

    raw_out = ""
    remote_status = "unknown"
    is_transient = False
    try:
        res = _run_kaggle(["kernels", "status", ref], timeout=30, check=False)
        raw_out = ((res.stdout or "") + " " + (res.stderr or "")).strip()
        if res.returncode == 0:
            remote_status = _parse_kernel_status_text(raw_out)
        else:
            # K1: non-zero CLI exit (e.g. 429/5xx/network/auth blip) is transient, not kernel failure
            remote_status = "transient_error"
            is_transient = True
    except Exception as exc:
        # K1: CLI timeout / OS error must not masquerade as a terminal kernel error
        raw_out = str(exc)
        remote_status = "transient_error"
        is_transient = True

    if st is not None:
        st["last_checked_at"] = _utc_now()
        if is_transient:
            st["last_poll_error"] = raw_out[-400:]
        else:
            st["remote_status"] = remote_status
            st.pop("last_poll_error", None)
        save_kaggle_state(workspace_dir, st)

    prev_active = bool(st and st.get("remote_status") in ("queued", "running"))
    active = remote_status in ("queued", "running") or (is_transient and prev_active)
    return {
        "active": active,
        "remote_status": remote_status,
        "raw_status": raw_out,
        "is_transient": is_transient,
        "kernel_ref": ref,
        "state": st,
        "active_leases": leases,
    }


def _wait_dataset_ready(dataset_ref: str, *, timeout_sec: int = 120, after_version: bool = False) -> None:
    if after_version:
        # Kaggle returns "ready" for the previous version for several seconds right after `datasets version`
        time.sleep(10.0)
    deadline = time.monotonic() + max(15, timeout_sec)
    last_out = ""
    while time.monotonic() < deadline:
        try:
            res = _run_kaggle(["datasets", "status", dataset_ref], timeout=30, check=False)
        except Exception as exc:
            last_out = str(exc)
            time.sleep(3.0)
            continue
        out = ((res.stdout or "") + " " + (res.stderr or "")).strip()
        last_out = out
        low = out.lower()
        if res.returncode == 0 and "ready" in low:
            return
        # Brand-new private datasets frequently return transient 403/404 for a few seconds during propagation
        if any(tok in low for tok in ("403", "404", "forbidden", "not found", "502", "503", "504", "timeout")):
            time.sleep(3.0)
            continue
        if res.returncode == 0 and ("error" in low or "failed" in low):
            raise RuntimeError(f"Kaggle dataset '{dataset_ref}' entered error state: {out}")
        time.sleep(3.0)
    raise TimeoutError(f"Timed out waiting for Kaggle dataset '{dataset_ref}' to become ready (last='{last_out}').")


def submit_kaggle_shard(
    db: ProjectDB,
    workspace_dir: Path,
    *,
    slug: str = "",
    shard_size: int = 4000,
    order: Literal["asc", "desc"] = "desc",
    tier_filter: str = "all",
    scene_filter: str = "all",
    speaker_filter: str | None = None,
    require_locked_voice: bool = True,
    audio_quality: Literal["balanced", "high"] = "balanced",
    instances_per_gpu: int = 0,
    max_batch: int = 0,
    concurrency: int = 0,
    ffmpeg_workers: int = 0,
    checkpoint_lines: int = 0,
    max_runtime_sec: int = 0,
    worker_id: str = "",
    ttl_minutes: int = 720,
    dataset_slug: str = "",
    kernel_slug: str = "",
    unique_slugs: bool = False,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Lease a non-overlapping shard from project.db, upload private dataset, and push T4x2 Kaggle kernel."""

    def _emit(msg: str) -> None:
        if log_fn:
            log_fn(msg)
        else:
            print(msg, file=sys.stderr, flush=True)

    info = detect_kaggle_cli()
    if not info["ready"]:
        raise RuntimeError(info["error"] or "Kaggle CLI is not authenticated.")
    username = str(info["username"])

    ws = Path(workspace_dir)
    ws_slug = _sanitize_kaggle_slug(slug or ws.name, max_len=24)
    nonce = secrets.token_hex(3)
    shard_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{nonce}"
    eff_worker_id = worker_id.strip() or f"kaggle:{ws_slug}:{shard_id}"
    default_ds = f"rpgv-work-{ws_slug}-{nonce}" if unique_slugs else f"rpgv-work-{ws_slug}"
    default_kn = f"rpgv-synth-{ws_slug}-{nonce}" if unique_slugs else f"rpgv-synth-{ws_slug}"
    eff_ds_slug = _sanitize_kaggle_slug(dataset_slug or default_ds)
    eff_kn_slug = _sanitize_kaggle_slug(kernel_slug or default_kn)
    dataset_ref = f"{username}/{eff_ds_slug}"
    kernel_ref = f"{username}/{eff_kn_slug}"

    with _workspace_single_flight_lock(ws, ".kaggle_synth.lock"):
        # K5: prevent clobbering an active unpulled Kaggle shard sharing the same dataset/kernel ref
        prev_st = load_kaggle_state(ws)
        if (
            prev_st
            and prev_st.get("submitted")
            and not prev_st.get("pulled")
            and prev_st.get("remote_status") in ("queued", "running")
            and (
                str(prev_st.get("kernel_ref") or "") == kernel_ref
                or str(prev_st.get("dataset_ref") or "") == dataset_ref
            )
        ):
            raise RuntimeError(
                f"Previous Kaggle shard '{prev_st.get('kernel_ref')}' is still active/unpulled "
                f"(status={prev_st.get('remote_status')}). Pull or cleanup first, or pass "
                "unique_slugs=True / custom dataset_slug & kernel_slug."
            )

        # 1. Select pending groups (automatically skips lines leased by Colab or another Kaggle worker!)
        all_pending = db.get_pending_synth_groups(
            limit=None,
            speaker_filter=speaker_filter,
            tier_filter=tier_filter,
            scene_filter=scene_filter,
            require_locked_voice=require_locked_voice,
            exclude_leased_for=eff_worker_id,
        )
        if order == "desc":
            all_pending = list(reversed(all_pending))

        eff_shard_size = max(1, int(shard_size)) if shard_size > 0 else len(all_pending)
        selected = all_pending[:eff_shard_size]
        if not selected:
            return {
                "submitted": False,
                "reason": "no_pending_lines",
                "pending_available": 0,
                "worker_id": eff_worker_id,
            }

        # 2. Atomically claim SQLite leases BEFORE uploading so concurrent Colab workers immediately skip them!
        raw_keys = [str(g["dedup_key"]) for g in selected]
        claimed_set = set(db.claim_synth_leases(raw_keys, eff_worker_id, ttl_minutes=ttl_minutes))
        selected = [g for g in selected if str(g["dedup_key"]) in claimed_set]
        if not selected:
            return {
                "submitted": False,
                "reason": "all_candidates_leased_concurrently",
                "pending_available": 0,
                "worker_id": eff_worker_id,
            }

        prof = dict(KAGGLE_T4X2_PROFILE)
        eff_inst = instances_per_gpu if instances_per_gpu > 0 else int(prof["instances_per_gpu"])
        eff_batch = max_batch if max_batch > 0 else int(prof["max_batch"])
        eff_conc = concurrency if concurrency > 0 else int(prof["concurrency"])
        eff_ff = ffmpeg_workers if ffmpeg_workers > 0 else int(prof["ffmpeg_workers"])
        eff_ckpt = checkpoint_lines if checkpoint_lines > 0 else int(prof["checkpoint_lines"])
        eff_max_rt = max_runtime_sec if max_runtime_sec > 0 else int(prof["max_runtime_sec"])

        try:
            speakers_map = {s["speaker_id"]: s for s in db.get_speakers(enabled_only=False)}
            items_payload: list[dict[str, Any]] = []
            needed_sids: set[str] = set()
            for g in selected:
                sid = str(g.get("speaker_id") or "narrator")
                sp = speakers_map.get(sid) or {}
                has_ref = bool(sp.get("ref_audio_path") and (ws / sp["ref_audio_path"]).exists())
                if has_ref:
                    needed_sids.add(sid)
                items_payload.append(
                    {
                        "dedup_key": str(g["dedup_key"]),
                        "speaker_id": sid,
                        "tts_text": str(g["tts_text"]),
                        "style_caption": str(g.get("style_caption") or ""),
                        "voice": sid if has_ref else "none",
                        "voice_caption": "" if has_ref else str(sp.get("voice_caption") or ""),
                    }
                )

            with tempfile.TemporaryDirectory(prefix="rpgv_kaggle_stage_") as td_s:
                td = Path(td_s)
                ds_dir = td / "dataset"
                kn_dir = td / "kernel"
                ds_dir.mkdir(parents=True, exist_ok=True)
                kn_dir.mkdir(parents=True, exist_ok=True)

                # Pack only required reference WAVs (Kaggle auto-unpacks voices.tar -> voices/)
                vtar = ds_dir / "voices.tar"
                voices_packed = 0
                with tarfile.open(vtar, "w") as tf:
                    for sid in sorted(needed_sids):
                        sp = speakers_map.get(sid)
                        if not sp or not sp.get("ref_audio_path"):
                            continue
                        rf = ws / sp["ref_audio_path"]
                        if rf.exists():
                            tf.add(str(rf), arcname=f"{sid}.wav")
                            voices_packed += 1

                payload_obj = {
                    "shard_id": shard_id,
                    "worker_id": eff_worker_id,
                    "audio_quality": audio_quality,
                    "instances_per_gpu": eff_inst,
                    "max_batch": eff_batch,
                    "batch_wait_ms": int(prof["batch_wait_ms"]),
                    "empty_cache_interval": int(prof["empty_cache_interval"]),
                    "concurrency": eff_conc,
                    "ffmpeg_workers": eff_ff,
                    "checkpoint_lines": eff_ckpt,
                    "max_runtime_sec": eff_max_rt,
                    "ref_pad_bucket": int(prof["ref_pad_bucket"]),
                    "items": items_payload,
                }
                (ds_dir / "shard_payload.json").write_text(
                    json.dumps(payload_obj, ensure_ascii=False), encoding="utf-8"
                )
                shutil.copy2(COLAB_DIR / "fast_runtime_patch.py", ds_dir / "fast_runtime_patch.py")
                shutil.copy2(COLAB_DIR / "remote_synth_chunk.py", ds_dir / "remote_synth_chunk.py")
                (ds_dir / "dataset-metadata.json").write_text(
                    json.dumps(
                        {
                            "title": eff_ds_slug,
                            "id": dataset_ref,
                            "licenses": [{"name": "CC0-1.0"}],
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

                vtar_mb = vtar.stat().st_size / (1024 * 1024)
                _emit(
                    f"[kaggle] Uploading private dataset '{dataset_ref}' "
                    f"({len(items_payload)} lines, {voices_packed} voices / {vtar_mb:.1f} MiB)..."
                )
                # Try versioning existing private dataset first; create if not found
                ver_res = _run_kaggle(
                    ["datasets", "version", "-p", str(ds_dir), "-m", f"shard {shard_id}", "-d", "-r", "skip"],
                    timeout=300,
                    check=False,
                )
                was_version = ver_res.returncode == 0
                if not was_version:
                    _run_kaggle(["datasets", "create", "-p", str(ds_dir), "-r", "skip"], timeout=300, check=True)
                # K3: wait after dataset version propagation so kernel never reads the previous shard
                _wait_dataset_ready(dataset_ref, timeout_sec=120, after_version=was_version)
                _emit(f"[kaggle] Dataset '{dataset_ref}' ready.")

                # Stage private Kaggle T4x2 kernel
                shutil.copy2(COLAB_DIR / "kaggle_synth_worker.py", kn_dir / "kaggle_synth_worker.py")
                (kn_dir / "kernel-metadata.json").write_text(
                    json.dumps(
                        {
                            "id": kernel_ref,
                            "title": eff_kn_slug,
                            "code_file": "kaggle_synth_worker.py",
                            "language": "python",
                            "kernel_type": "script",
                            "is_private": True,
                            "enable_gpu": True,
                            "enable_tpu": False,
                            "enable_internet": True,
                            "dataset_sources": [dataset_ref],
                            "competition_sources": [],
                            "kernel_sources": [],
                            "model_sources": [],
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

                _emit(
                    f"[kaggle] Pushing private T4x2 kernel '{kernel_ref}' "
                    f"(accelerator={prof['accelerator']}, inst/gpu={eff_inst}, batch={eff_batch}, conc={eff_conc})..."
                )
                push_res = _run_kaggle(
                    ["kernels", "push", "-p", str(kn_dir), "--accelerator", str(prof["accelerator"])],
                    timeout=120,
                    check=True,
                )
                _emit(f"[kaggle] {(push_res.stdout or '').strip()}")

            state: dict[str, Any] = {
                "submitted": True,
                "shard_id": shard_id,
                "worker_id": eff_worker_id,
                "username": username,
                "dataset_ref": dataset_ref,
                "kernel_ref": kernel_ref,
                "accelerator": str(prof["accelerator"]),
                "shard_size": len(items_payload),
                "voices_packed": voices_packed,
                "audio_quality": audio_quality,
                "order": order,
                "dedup_keys": [it["dedup_key"] for it in items_payload],
                "submitted_at": _utc_now(),
                "remote_status": "queued",
                "pulled": False,
                "cleaned_remote": False,
                "last_summary": None,
            }
            save_kaggle_state(ws, state)
            return state
        except BaseException:
            # Roll back SQLite leases cleanly if dataset upload or kernel push fails or is interrupted!
            db.release_synth_leases(worker_id=eff_worker_id)
            raise


def pull_kaggle_results(
    db: ProjectDB,
    workspace_dir: Path,
    *,
    kernel_ref: str = "",
    model_label: str = "v5-Small-MF",
    gpu_label: str = "Kaggle-T4x2",
    cleanup_remote: bool = False,
    force: bool = False,
    allow_partial: bool = False,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Download completed `kaggle_part_*.tar` Ogg archives from Kaggle, import into audio/ & SQLite, and release leases."""

    def _emit(msg: str) -> None:
        if log_fn:
            log_fn(msg)
        else:
            print(msg, file=sys.stderr, flush=True)

    ws = Path(workspace_dir)
    audio_root = ws / "audio"
    audio_root.mkdir(parents=True, exist_ok=True)
    audio_root_resolved = audio_root.resolve()
    st = load_kaggle_state(ws) or {}
    ref = kernel_ref.strip() or str(st.get("kernel_ref") or "")
    worker_id = str(st.get("worker_id") or "")
    if not ref:
        raise RuntimeError("No Kaggle kernel_ref found in workspace state. Pass --kernel <owner>/<slug> or submit first.")

    # K2: idempotency guard — avoid double-importing / double-counting an already pulled shard
    if (
        not force
        and st.get("pulled")
        and str(st.get("kernel_ref") or "") == ref
        and isinstance(st.get("last_summary"), dict)
    ):
        _emit(f"[kaggle] Shard '{ref}' already pulled; skipping duplicate import.")
        cached = dict(st["last_summary"])
        cached["already_pulled"] = True
        return cached

    with tempfile.TemporaryDirectory(prefix="rpgv_kaggle_pull_") as td_s:
        td = Path(td_s)
        _emit(f"[kaggle] Downloading output archives from '{ref}'...")
        _run_kaggle(
            [
                "kernels",
                "output",
                ref,
                "-p",
                str(td),
                "-o",
                "--file-pattern",
                r"^kaggle_(manifest\.json|part_\d+\.tar)$",
            ],
            timeout=600,
            check=True,
        )

        manifest_path = td / "kaggle_manifest.json"
        remote_manifest: dict[str, Any] = {}
        if manifest_path.exists():
            try:
                parsed_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if not isinstance(parsed_manifest, dict):
                    raise ValueError("kaggle_manifest.json must be a JSON object")
                remote_manifest = parsed_manifest
            except Exception as exc:
                raise RuntimeError(f"Corrupt kaggle_manifest.json for '{ref}': {exc}") from exc

        # K2: reject stale/mismatched pull from a different shard
        if (
            remote_manifest.get("shard_id")
            and st.get("shard_id")
            and str(st.get("kernel_ref") or "") == ref
            and str(remote_manifest["shard_id"]) != str(st["shard_id"])
        ):
            raise RuntimeError(
                f"Manifest shard_id mismatch for '{ref}': "
                f"got '{remote_manifest['shard_id']}', expected '{st['shard_id']}'."
            )

        part_tars = sorted(td.glob("kaggle_part_*.tar"))
        expected_parts = [str(p) for p in (remote_manifest.get("parts") or [])]
        if expected_parts:
            actual_names = {p.name for p in part_tars}
            missing_parts = [p for p in expected_parts if p not in actual_names]
            if missing_parts:
                raise RuntimeError(
                    f"Incomplete Kaggle pull for '{ref}': missing part archive(s) {missing_parts}."
                )

        if not part_tars:
            if not allow_partial:
                raise RuntimeError(f"No kaggle_part_*.tar files found in kernel output for '{ref}'.")
            _emit("[kaggle] Warning: no kaggle_part_*.tar files found in kernel output.")

        # K6: Phase 1 — validate EVERY archive's results.json and member paths BEFORE extracting or touching DB/leases
        all_results: list[dict[str, Any]] = []
        validated_parts: list[tuple[Path, list[tuple[tarfile.TarInfo, Path]]]] = []
        for ptar in part_tars:
            with tarfile.open(ptar, "r") as tf:
                try:
                    results_member = tf.getmember("results.json")
                except KeyError as exc:
                    raise RuntimeError(f"Part archive '{ptar.name}' is missing required results.json.") from exc
                rm = tf.extractfile(results_member)
                if rm is None:
                    raise RuntimeError(f"Part archive '{ptar.name}' has unreadable results.json.")
                try:
                    part_results = json.loads(rm.read().decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                    raise RuntimeError(f"Part archive '{ptar.name}' has corrupt results.json: {exc}") from exc
                if not isinstance(part_results, list):
                    raise RuntimeError(f"Part archive '{ptar.name}' results.json must be a JSON array.")

                for r in part_results:
                    if not isinstance(r, dict):
                        raise RuntimeError(f"Part archive '{ptar.name}' contains non-object entry in results.json.")
                    if r.get("ok") and r.get("relpath"):
                        _safe_relative_tar_path(str(r["relpath"]), audio_root_resolved)

                file_members: list[tuple[tarfile.TarInfo, Path]] = []
                for m in tf.getmembers():
                    if m.name == "results.json" or m.isdir():
                        continue
                    if not m.isfile():
                        raise RuntimeError(
                            f"Part archive '{ptar.name}' contains unsafe non-file member: {m.name!r}"
                        )
                    rel = _safe_relative_tar_path(m.name, audio_root_resolved)
                    file_members.append((m, rel))

                all_results.extend(part_results)
                validated_parts.append((ptar, file_members))

        # K2: verify manifest result count completeness before releasing leases
        if not allow_partial and remote_manifest:
            if "ok" in remote_manifest and "fail" in remote_manifest:
                manifest_total = int(remote_manifest["ok"]) + int(remote_manifest["fail"])
                if manifest_total > 0 and len(all_results) < manifest_total:
                    raise RuntimeError(
                        f"Incomplete Kaggle pull for '{ref}': extracted {len(all_results)} result rows, "
                        f"manifest expects {manifest_total} (ok={remote_manifest['ok']}, fail={remote_manifest['fail']})."
                    )
            if "total_items" in remote_manifest and not remote_manifest.get("stopped_by_time_limit"):
                total_items = int(remote_manifest["total_items"])
                if total_items > 0 and len(all_results) < total_items:
                    raise RuntimeError(
                        f"Incomplete Kaggle pull for '{ref}': extracted {len(all_results)} result rows, "
                        f"expected total_items={total_items}."
                    )

        # Phase 2 — atomically extract validated audio files
        root_norm = _norm_resolved_path(audio_root_resolved)
        extracted_files = 0
        for ptar, file_members in validated_parts:
            with tarfile.open(ptar, "r") as tf:
                for m, rel in file_members:
                    dst = _norm_resolved_path(root_norm / rel)
                    if not dst.is_relative_to(root_norm):
                        raise RuntimeError(f"Unsafe extraction target rejected: {dst}")
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    src_f = tf.extractfile(m)
                    if src_f is not None:
                        tmp_dst = dst.with_name(f"{dst.stem}.kaggle.ogg.tmp")
                        tmp_dst.write_bytes(src_f.read())
                        tmp_dst.replace(dst)
                        extracted_files += 1

    # Commit imported audio rows using lease-aware DB contract (count only actual transitions)
    run_id = db.start_run(phase="synth", model_name=model_label, gpu_type=gpu_label)
    ok_cnt = 0
    fail_cnt = 0
    total_ms = 0
    eff_wid = worker_id or None
    for r in all_results:
        dk = str(r.get("dedup_key") or "")
        if not dk:
            continue
        for db_att in range(1, 6):
            try:
                if r.get("ok"):
                    dur_ms = int(r.get("duration_ms") or 0)
                    relpath = str(r.get("relpath") or "")
                    rc = db.mark_dedup_done(dk, relpath, dur_ms, model_label, worker_id=eff_wid)
                    if rc > 0:
                        ok_cnt += 1
                        total_ms += dur_ms
                else:
                    err_msg = str(r.get("error") or "kaggle_failed")[:500]
                    rc = db.mark_dedup_failed(dk, err_msg, worker_id=eff_wid)
                    if rc > 0:
                        fail_cnt += 1
                break
            except sqlite3.OperationalError as exc:
                if "locked" in str(exc).lower() and db_att < 5:
                    time.sleep(1.5 * db_att)
                    continue
                raise

    # Only release leftover leases for this worker once a complete (non-partial) import finishes
    if worker_id and not allow_partial:
        db.release_synth_leases(worker_id=worker_id)

    db.finish_run(
        run_id,
        succeeded=ok_cnt,
        failed=fail_cnt,
        total_audio_ms=total_ms,
        notes=f"kaggle_pull:{ref}",
    )

    summary: dict[str, Any] = {
        "kernel_ref": ref,
        "parts_imported": len(part_tars),
        "extracted_files": extracted_files,
        "succeeded": ok_cnt,
        "failed": fail_cnt,
        "total_audio_ms": total_ms,
        "remote_manifest": remote_manifest,
        "cleaned_remote": False,
        "already_pulled": False,
    }
    if cleanup_remote:
        clean_res = cleanup_kaggle_resources(
            ws,
            db=db,
            delete_dataset=True,
            delete_kernel=True,
            release_leases=not allow_partial,
        )
        # K7: report cleaned_remote=True only when deletes actually succeeded
        summary["cleaned_remote"] = bool(clean_res.get("cleaned_remote"))
        summary["cleanup"] = clean_res
        st = load_kaggle_state(ws) or st

    if st:
        if not allow_partial:
            st["pulled"] = True
            st["pulled_at"] = _utc_now()
            st["remote_status"] = "pulled"
        st["last_summary"] = summary
        save_kaggle_state(ws, st)

    _emit(
        f"[kaggle] Imported {ok_cnt} ok / {fail_cnt} fail ({extracted_files} Ogg files, "
        f"{total_ms / 1000.0:.1f}s audio) from {len(part_tars)} part archive(s)."
    )
    return summary


def cleanup_kaggle_resources(
    workspace_dir: Path,
    *,
    db: ProjectDB | None = None,
    delete_dataset: bool = True,
    delete_kernel: bool = True,
    release_leases: bool = True,
) -> dict[str, Any]:
    """Release local leases and optionally delete temporary private Kaggle dataset & kernel."""
    ws = Path(workspace_dir)
    st = load_kaggle_state(ws) or {}
    released = 0
    if release_leases and db is not None:
        wid = str(st.get("worker_id") or "")
        if wid:
            released = db.release_synth_leases(worker_id=wid)
    had_kernel = bool(st.get("kernel_ref"))
    had_dataset = bool(st.get("dataset_ref"))
    deleted_kernel = False
    deleted_dataset = False
    errors: list[str] = []

    if delete_kernel and had_kernel:
        try:
            r = _run_kaggle(["kernels", "delete", "-y", str(st["kernel_ref"])], timeout=60, check=False)
            deleted_kernel = r.returncode == 0
            if deleted_kernel:
                # K7: clear ref only after delete succeeds
                st["kernel_ref"] = ""
            else:
                errors.append(f"kernel_delete rc={r.returncode}: {(r.stderr or r.stdout or '').strip()[-200:]}")
        except Exception as exc:
            errors.append(f"kernel_delete: {exc}")

    if delete_dataset and had_dataset:
        try:
            r = _run_kaggle(["datasets", "delete", "-y", str(st["dataset_ref"])], timeout=60, check=False)
            deleted_dataset = r.returncode == 0
            if deleted_dataset:
                st["dataset_ref"] = ""
            else:
                errors.append(f"dataset_delete rc={r.returncode}: {(r.stderr or r.stdout or '').strip()[-200:]}")
        except Exception as exc:
            errors.append(f"dataset_delete: {exc}")

    kernel_ok = (not delete_kernel) or (not had_kernel) or deleted_kernel
    dataset_ok = (not delete_dataset) or (not had_dataset) or deleted_dataset
    cleaned_remote = bool(kernel_ok and dataset_ok and (deleted_kernel or deleted_dataset))
    if st:
        if cleaned_remote:
            st["cleaned_remote"] = True
        if deleted_kernel or deleted_dataset or cleaned_remote:
            save_kaggle_state(ws, st)

    return {
        "released_leases": released,
        "deleted_kernel": deleted_kernel,
        "deleted_dataset": deleted_dataset,
        "cleaned_remote": cleaned_remote,
        "errors": errors,
    }


def run_kaggle_synthesis(
    db: ProjectDB,
    workspace_dir: Path,
    *,
    slug: str = "",
    shard_size: int = 4000,
    max_shards: int = 1,
    loop_all: bool = False,
    order: Literal["asc", "desc"] = "desc",
    tier_filter: str = "all",
    scene_filter: str = "all",
    speaker_filter: str | None = None,
    require_locked_voice: bool = True,
    audio_quality: Literal["balanced", "high"] = "balanced",
    instances_per_gpu: int = 0,
    max_batch: int = 0,
    concurrency: int = 0,
    ffmpeg_workers: int = 0,
    max_runtime_sec: int = 0,
    deadline_grace_sec: int = KAGGLE_DEADLINE_GRACE_SEC,
    max_consecutive_terminal: int = KAGGLE_STATUS_MAX_CONSECUTIVE_TERMINAL,
    max_consecutive_unknown: int = KAGGLE_STATUS_MAX_CONSECUTIVE_UNKNOWN,
    poll_interval: int = 15,
    cleanup_remote: bool = False,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """End-to-end automated Kaggle T4x2 synthesis loop: submit shard -> poll -> auto-pull & import."""

    def _emit(msg: str) -> None:
        if log_fn:
            log_fn(msg)
        else:
            print(msg, file=sys.stderr, flush=True)

    ws = Path(workspace_dir)
    total_succeeded = 0
    total_failed = 0
    total_audio_ms = 0
    shards_completed = 0
    shard_limit = 9999 if loop_all else max(1, int(max_shards))
    eff_max_rt = max_runtime_sec if max_runtime_sec > 0 else int(KAGGLE_T4X2_PROFILE["max_runtime_sec"])
    eff_poll = max(5, int(poll_interval))
    req_terminal = max(1, int(max_consecutive_terminal))
    req_unknown = max(1, int(max_consecutive_unknown))

    while shards_completed < shard_limit:
        if cancel_event is not None and cancel_event.is_set():
            break

        sub = submit_kaggle_shard(
            db,
            ws,
            slug=slug,
            shard_size=shard_size,
            order=order,
            tier_filter=tier_filter,
            scene_filter=scene_filter,
            speaker_filter=speaker_filter,
            require_locked_voice=require_locked_voice,
            audio_quality=audio_quality,
            instances_per_gpu=instances_per_gpu,
            max_batch=max_batch,
            concurrency=concurrency,
            ffmpeg_workers=ffmpeg_workers,
            max_runtime_sec=eff_max_rt,
            log_fn=_emit,
        )
        if not sub.get("submitted"):
            _emit(f"[kaggle] No more unleased pending lines ({sub.get('reason')}).")
            break

        kref = str(sub["kernel_ref"])
        wid = str(sub["worker_id"])
        n_items = int(sub["shard_size"])
        t_wait0 = time.monotonic()
        deadline = t_wait0 + eff_max_rt + max(0, int(deadline_grace_sec))

        if on_progress:
            on_progress(total_succeeded, total_succeeded + n_items, f"Kaggle T4x2 running shard #{shards_completed + 1} ({n_items} lines)...")

        # K1 + K4: bounded poll loop distinguishing transient CLI/network errors,
        # requiring N consecutive terminal readings, and failing on N consecutive unknowns.
        final_status = "unknown"
        consec_terminal = 0
        last_terminal_status = ""
        consec_unknown = 0
        consec_transient = 0
        last_raw_status = ""
        while True:
            if cancel_event is not None and cancel_event.is_set():
                _emit(f"[kaggle] Cancel requested locally (remote kernel '{kref}' may still finish; run `rpgv kaggle pull` later).")
                return {
                    "shards_completed": shards_completed,
                    "succeeded": total_succeeded,
                    "failed": total_failed,
                    "total_audio_ms": total_audio_ms,
                    "cancelled": True,
                    "kernel_ref": kref,
                }
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Kaggle kernel '{kref}' exceeded deadline "
                    f"({eff_max_rt}s + {deadline_grace_sec}s grace; last_status={last_raw_status!r})."
                )
            st = get_kaggle_job_status(ws, kernel_ref=kref, db=db)
            rs = str(st["remote_status"])
            last_raw_status = str(st.get("raw_status") or "")
            el_m = (time.monotonic() - t_wait0) / 60.0

            if rs == "complete":
                _emit(f"[kaggle] shard #{shards_completed + 1} status=complete elapsed={el_m:.1f}m ({kref})")
                final_status = "complete"
                break

            if rs in ("error", "cancelled"):
                consec_unknown = 0
                consec_transient = 0
                if rs == last_terminal_status:
                    consec_terminal += 1
                else:
                    last_terminal_status = rs
                    consec_terminal = 1
                _emit(
                    f"[kaggle] shard #{shards_completed + 1} terminal={rs} "
                    f"({consec_terminal}/{req_terminal}) elapsed={el_m:.1f}m ({kref})"
                )
                if consec_terminal >= req_terminal:
                    final_status = rs
                    break
                wait_s = float(min(eff_poll, 30))
            elif rs == "transient_error":
                consec_terminal = 0
                last_terminal_status = ""
                consec_transient += 1
                wait_s = min(
                    KAGGLE_POLL_RETRY_MAX_SEC,
                    KAGGLE_POLL_RETRY_BASE_SEC * (2 ** min(consec_transient - 1, 5)),
                )
                _emit(
                    f"[kaggle] shard #{shards_completed + 1} transient status error #{consec_transient} "
                    f"elapsed={el_m:.1f}m ({last_raw_status[:200]}); retrying in {wait_s:.0f}s"
                )
            elif rs == "unknown":
                consec_terminal = 0
                last_terminal_status = ""
                consec_transient = 0
                consec_unknown += 1
                _emit(
                    f"[kaggle] shard #{shards_completed + 1} status=unknown "
                    f"({consec_unknown}/{req_unknown}) raw={last_raw_status[:200]!r} elapsed={el_m:.1f}m ({kref})"
                )
                if consec_unknown >= req_unknown:
                    raise RuntimeError(
                        f"Kaggle kernel '{kref}' reported status 'unknown' {consec_unknown} "
                        f"consecutive times (raw={last_raw_status!r})."
                    )
                wait_s = float(eff_poll)
            else:
                consec_terminal = 0
                last_terminal_status = ""
                consec_unknown = 0
                consec_transient = 0
                _emit(f"[kaggle] shard #{shards_completed + 1} status={rs} elapsed={el_m:.1f}m ({kref})")
                wait_s = float(eff_poll)

            if _sleep_with_cancel(wait_s, cancel_event, deadline):
                _emit(f"[kaggle] Cancel requested locally (remote kernel '{kref}' may still finish; run `rpgv kaggle pull` later).")
                return {
                    "shards_completed": shards_completed,
                    "succeeded": total_succeeded,
                    "failed": total_failed,
                    "total_audio_ms": total_audio_ms,
                    "cancelled": True,
                    "kernel_ref": kref,
                }

        if final_status != "complete":
            # Pull any partial checkpoint tars saved before confirmed error/cancel, then release remaining leases
            try:
                pull_res = pull_kaggle_results(
                    db,
                    ws,
                    kernel_ref=kref,
                    allow_partial=True,
                    log_fn=_emit,
                )
                total_succeeded += int(pull_res.get("succeeded") or 0)
                total_failed += int(pull_res.get("failed") or 0)
                total_audio_ms += int(pull_res.get("total_audio_ms") or 0)
            except Exception as pull_exc:
                _emit(f"[kaggle] Partial pull after status={final_status} skipped: {pull_exc}")
            finally:
                db.release_synth_leases(worker_id=wid)
            raise RuntimeError(
                f"Kaggle kernel '{kref}' ended with confirmed status '{final_status}' (raw={last_raw_status!r})."
            )

        pull_res = pull_kaggle_results(
            db,
            ws,
            kernel_ref=kref,
            cleanup_remote=False,
            log_fn=_emit,
        )
        total_succeeded += int(pull_res.get("succeeded") or 0)
        total_failed += int(pull_res.get("failed") or 0)
        total_audio_ms += int(pull_res.get("total_audio_ms") or 0)
        shards_completed += 1
        if on_progress:
            on_progress(
                total_succeeded,
                total_succeeded + total_failed,
                f"Kaggle shard #{shards_completed} imported (+{pull_res.get('succeeded', 0)} ok)",
            )

    if cleanup_remote and shards_completed > 0:
        cleanup_kaggle_resources(ws, db=db, delete_dataset=True, delete_kernel=True, release_leases=True)

    return {
        "shards_completed": shards_completed,
        "succeeded": total_succeeded,
        "failed": total_failed,
        "total_audio_ms": total_audio_ms,
        "cancelled": False,
    }


# ---------------------------------------------------------------------------
# Kaggle Dual-T4 Cloud Scene Director + GPU Emotion Scoring (Stage 5A)
# ---------------------------------------------------------------------------

DIRECTOR_RELEASE_ASSET_URL = (
    "https://github.com/polybeta2/RPGMaker-Voice/releases/download/"
    "models-director-v2/scene_director_qwen3_5_4b_v2_lora.tar.gz"
)
DIRECTOR_RELEASE_SHA256 = "f759a6967a287915bd7c81db88b76bc98778135e561772b3f843779a46cffe0e"

KAGGLE_DIRECTOR_DEFAULTS: dict[str, Any] = {
    "accelerator": "NvidiaTeslaT4",
    "base_model": "Qwen/Qwen3.5-4B",
    "adapter_ref": "",  # Local `models/scene_director_lora`, HF repo id, or GitHub Release .tar.gz URL
    "backend": "auto",  # "auto" (uses llama.cpp CUDA on Linux x86_64 -> ~3x faster on T4x2), "llama", or "hf"
    "gguf_quant": "Q6_K",  # "Q6_K" (near-lossless NSFW+SFW F1), "Q4_K_M" (fastest), or "Q8_0"
    "llama_np": 16,
    "batch_size": 4,
    "max_seq_len": 6144,
    "max_new_tokens": 2048,
    "checkpoint_scenes": 400,
    "max_runtime_sec": 39600,
}


def download_director_lora(
    dest_dir: Path | None = None,
    *,
    url: str = DIRECTOR_RELEASE_ASSET_URL,
    expected_sha256: str = DIRECTOR_RELEASE_SHA256,
    force: bool = False,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Download and verify the pre-trained Scene Director LoRA archive from GitHub Releases."""
    import hashlib
    import httpx

    def _emit(msg: str) -> None:
        if log_fn:
            log_fn(msg)
        else:
            print(msg, file=sys.stderr, flush=True)

    target = Path(dest_dir) if dest_dir is not None else (MODELS_DIR / "scene_director_lora")
    if not force and (target / "adapter_config.json").exists() and (target / "adapter_model.safetensors").exists():
        return {
            "downloaded": False,
            "already_installed": True,
            "path": str(target),
            "base_model": resolve_default_director_model()[0],
        }

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rpgv_lora_dl_", dir=str(target.parent)) as tmp_s:
        tmp = Path(tmp_s)
        tgz_path = tmp / "director_lora.tar.gz"
        _emit(f"[director] Downloading Scene Director LoRA -> {url}")
        h = hashlib.sha256()
        total_bytes = 0
        with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(600.0, connect=30.0)) as client:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                with tgz_path.open("wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
                            h.update(chunk)
                            total_bytes += len(chunk)
        got_sha = h.hexdigest()
        if expected_sha256 and got_sha.lower() != expected_sha256.strip().lower():
            raise ValueError(f"SHA256 mismatch for {url}: got {got_sha}, expected {expected_sha256}")

        stage_dir = tmp / "extracted"
        stage_dir.mkdir(parents=True, exist_ok=True)
        stage_resolved = stage_dir.resolve()
        with tarfile.open(tgz_path, "r:gz") as tf:
            for member in tf.getmembers():
                if not (member.isfile() or member.isdir()):
                    raise ValueError(f"Unsafe member type in LoRA archive: {member.name}")
                _safe_relative_tar_path(member.name, stage_resolved)
            try:
                tf.extractall(path=stage_dir, filter="data")
            except TypeError:
                tf.extractall(path=stage_dir)

        if not (stage_dir / "adapter_config.json").exists():
            # Handle optional single nested top-level folder
            nested = next(stage_dir.rglob("adapter_config.json"), None)
            if nested is None:
                raise ValueError("Downloaded archive does not contain adapter_config.json")
            stage_dir = nested.parent

        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(stage_dir), str(target))

    _emit(f"[director] Installed LoRA ({total_bytes / (1024 * 1024):.1f} MB, sha256={got_sha[:12]}...) -> {target}")
    return {
        "downloaded": True,
        "already_installed": False,
        "path": str(target),
        "bytes": total_bytes,
        "sha256": got_sha,
        "url": url,
    }


def kaggle_director_state_path(workspace_dir: Path) -> Path:
    return Path(workspace_dir) / ".kaggle_director_state.json"


def load_kaggle_director_state(workspace_dir: Path) -> dict[str, Any] | None:
    p = kaggle_director_state_path(workspace_dir)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def save_kaggle_director_state(workspace_dir: Path, state: dict[str, Any]) -> None:
    p = kaggle_director_state_path(workspace_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


def resolve_default_director_model() -> tuple[str, str]:
    """Return `(base_model, adapter_ref)` preferring local `models/scene_director_lora/`, else GitHub Release URL."""
    local_lora = MODELS_DIR / "scene_director_lora"
    meta_file = local_lora / "director_meta.json"
    base_model = str(KAGGLE_DIRECTOR_DEFAULTS["base_model"])
    adapter_ref = str(KAGGLE_DIRECTOR_DEFAULTS["adapter_ref"])
    if meta_file.exists():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if meta.get("base_model"):
                base_model = str(meta["base_model"])
            if meta.get("adapter_ref"):
                adapter_ref = str(meta["adapter_ref"])
        except Exception:
            pass
    if not adapter_ref and (local_lora / "adapter_config.json").exists():
        adapter_ref = str(local_lora)
    if not adapter_ref:
        adapter_ref = DIRECTOR_RELEASE_ASSET_URL
    return base_model, adapter_ref


def get_kaggle_director_status(workspace_dir: Path, *, kernel_ref: str = "") -> dict[str, Any]:
    """Query remote Kaggle Director kernel status."""
    st = load_kaggle_director_state(workspace_dir)
    ref = kernel_ref.strip() or (str(st.get("kernel_ref") or "") if st else "")
    if not ref:
        return {
            "active": False,
            "remote_status": "idle",
            "raw_status": "",
            "is_transient": False,
            "state": st,
        }
    raw = ""
    remote_status = "unknown"
    is_transient = False
    try:
        res = _run_kaggle(["kernels", "status", ref], timeout=30, check=False)
        raw = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        if res.returncode == 0:
            remote_status = _parse_kernel_status_text(raw)
        else:
            # K1: non-zero CLI exit is transient, not confirmed terminal failure
            remote_status = "transient_error"
            is_transient = True
    except Exception as exc:
        raw = str(exc)
        remote_status = "transient_error"
        is_transient = True

    if st is not None:
        st["last_checked_at"] = _utc_now()
        if is_transient:
            st["last_poll_error"] = raw[-400:]
        else:
            st["remote_status"] = remote_status
            st.pop("last_poll_error", None)
        save_kaggle_director_state(workspace_dir, st)

    prev_active = bool(st and st.get("remote_status") in ("queued", "running"))
    active = remote_status in ("queued", "running") or (is_transient and prev_active)
    return {
        "active": active,
        "remote_status": remote_status,
        "raw_status": raw,
        "is_transient": is_transient,
        "kernel_ref": ref,
        "state": st,
    }


def submit_kaggle_director(
    db: ProjectDB,
    workspace_dir: Path,
    *,
    slug: str,
    base_model: str = "",
    adapter_ref: str = "",
    backend: str = "auto",
    gguf_quant: str = "Q6_K",
    llama_np: int = 0,
    scene_filter: Literal["all", "r18", "non_r18"] = "all",
    tier_filter: str | None = None,
    min_scene_lines: int = 3,
    max_scene_lines: int = 160,
    overwrite: bool = False,
    overwrite_lines: bool = False,
    skip_done: bool = True,
    limit_scenes: int | None = None,
    include_emotion_lines: bool = True,
    batch_size: int | None = None,
    dataset_slug: str = "",
    kernel_slug: str = "",
    unique_slugs: bool = False,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Export compact gzipped scenes (~3-10 MB) and push a private Kaggle Dual-T4 Scene Director job."""

    def _emit(msg: str) -> None:
        if log_fn:
            log_fn(msg)
        else:
            print(msg, file=sys.stderr, flush=True)

    info = detect_kaggle_cli()
    if not info["ready"]:
        raise RuntimeError(info.get("error") or "Kaggle CLI is not authenticated.")
    username = str(info["username"])

    ws = Path(workspace_dir)
    def_base, def_adapter = resolve_default_director_model()
    eff_base = (base_model or def_base).strip()
    eff_adapter = (adapter_ref or def_adapter).strip()
    eff_backend = (backend or str(KAGGLE_DIRECTOR_DEFAULTS["backend"])).strip().lower()
    eff_quant = (gguf_quant or str(KAGGLE_DIRECTOR_DEFAULTS["gguf_quant"])).strip().upper()
    eff_np = int(llama_np or KAGGLE_DIRECTOR_DEFAULTS["llama_np"])
    eff_bs = int(batch_size or KAGGLE_DIRECTOR_DEFAULTS["batch_size"])

    # Avoid uploading 260 MB local v2 LoRA from home broadband when Kaggle can pull the exact GitHub Release in ~10s
    if not adapter_ref and eff_adapter and Path(eff_adapter).resolve() == (MODELS_DIR / "scene_director_lora").resolve():
        meta_f = Path(eff_adapter) / "director_meta.json"
        if meta_f.exists():
            try:
                meta_obj = json.loads(meta_f.read_text(encoding="utf-8"))
                if str(meta_obj.get("version") or "").startswith("v2") or meta_obj.get("run_tag") == "qwen3_5_4b_v2_p1":
                    eff_adapter = DIRECTOR_RELEASE_ASSET_URL
            except Exception:
                pass

    nonce = secrets.token_hex(3)
    job_id = f"dir_{int(time.time())}_{nonce}"
    clean_slug = _sanitize_kaggle_slug(slug, max_len=24)
    default_ds = f"rpgv-dirwork-{clean_slug}-{nonce}" if unique_slugs else f"rpgv-dirwork-{clean_slug}"
    default_kn = f"rpgv-director-{clean_slug}-{nonce}" if unique_slugs else f"rpgv-director-{clean_slug}"
    eff_ds_slug = _sanitize_kaggle_slug(dataset_slug or default_ds)
    eff_kn_slug = _sanitize_kaggle_slug(kernel_slug or default_kn)
    dataset_ref = f"{username}/{eff_ds_slug}"
    kernel_ref = f"{username}/{eff_kn_slug}"

    with _workspace_single_flight_lock(ws, ".kaggle_director.lock"):
        prev_st = load_kaggle_director_state(ws)
        if (
            prev_st
            and prev_st.get("submitted")
            and not prev_st.get("pulled")
            and prev_st.get("remote_status") in ("queued", "running")
            and (
                str(prev_st.get("kernel_ref") or "") == kernel_ref
                or str(prev_st.get("dataset_ref") or "") == dataset_ref
            )
        ):
            raise RuntimeError(
                f"Previous Kaggle director job '{prev_st.get('kernel_ref')}' is still active/unpulled "
                f"(status={prev_st.get('remote_status')}). Pull or cleanup first, or pass "
                "unique_slugs=True / custom dataset_slug & kernel_slug."
            )

        reuse_map_path = ws / ".director_reuse_map.json.gz"

        with tempfile.TemporaryDirectory(prefix="rpgv_kaggle_dir_") as tmp_root:
            tmp = Path(tmp_root)
            ds_dir = tmp / "dataset"
            kn_dir = tmp / "kernel"
            ds_dir.mkdir(parents=True, exist_ok=True)
            kn_dir.mkdir(parents=True, exist_ok=True)

            payload_gz = ds_dir / "director_payload.json.gz"
            exp = export_director_bundle(
                db,
                payload_gz,
                reuse_map_path=reuse_map_path,
                scene_filter=scene_filter,
                tier_filter=tier_filter,
                min_scene_lines=min_scene_lines,
                max_scene_lines=max_scene_lines,
                overwrite=overwrite,
                limit_scenes=limit_scenes,
                include_emotion_lines=include_emotion_lines,
                overwrite_lines=overwrite_lines,
                skip_done=skip_done,
            )
            if exp["canonical_scenes"] == 0:
                return {
                    "submitted": False,
                    "reason": "no_pending_scenes",
                    "export": exp,
                }

            # Pack local LoRA adapter directory into dataset if adapter_ref is a local path
            cfg_adapter_ref = eff_adapter
            if eff_adapter and not eff_adapter.startswith(("http://", "https://")) and Path(eff_adapter).is_dir():
                adapter_tar = ds_dir / "adapter.tar"
                with tarfile.open(adapter_tar, "w") as tf:
                    for fp in sorted(Path(eff_adapter).iterdir()):
                        if fp.is_file():
                            tf.add(str(fp), arcname=fp.name)
                cfg_adapter_ref = ""  # Worker auto-discovers unpacked adapter_config.json under /kaggle/input

            # Optionally pack local ModernBERT-ja-30m ONNX emotion model for fast cloud scoring
            onnx_dir = MODELS_DIR / "universal_style_ja"
            packed_onnx = False
            if include_emotion_lines and (onnx_dir / "model_int8.onnx").exists():
                onnx_tar = ds_dir / "universal_style_ja.tar"
                with tarfile.open(onnx_tar, "w") as tf:
                    for name in ("model_int8.onnx", "tokenizer.json", "labels.json"):
                        fp = onnx_dir / name
                        if fp.exists():
                            tf.add(str(fp), arcname=name)
                packed_onnx = True

            dir_cfg = {
                "job_id": job_id,
                "base_model": eff_base,
                "adapter_ref": cfg_adapter_ref,
                "backend": eff_backend,
                "gguf_quant": eff_quant,
                "llama_np": eff_np,
                "model_used_label": f"kaggle-slm:{eff_base.split('/')[-1]}:{eff_quant}" if eff_backend != "hf" else f"kaggle-slm:{eff_base.split('/')[-1]}",
                "batch_size": eff_bs,
                "max_seq_len": int(KAGGLE_DIRECTOR_DEFAULTS["max_seq_len"]),
                "max_new_tokens": int(KAGGLE_DIRECTOR_DEFAULTS["max_new_tokens"]),
                "checkpoint_scenes": int(KAGGLE_DIRECTOR_DEFAULTS["checkpoint_scenes"]),
                "max_runtime_sec": int(KAGGLE_DIRECTOR_DEFAULTS["max_runtime_sec"]),
            }
            (ds_dir / "director_config.json").write_text(
                json.dumps(dir_cfg, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            (ds_dir / "dataset-metadata.json").write_text(
                json.dumps(
                    {"title": eff_ds_slug, "id": dataset_ref, "licenses": [{"name": "CC0-1.0"}]},
                    indent=2,
                ),
                encoding="utf-8",
            )

            _emit(
                f"[kaggle-director] Uploading private dataset '{dataset_ref}' "
                f"({exp['canonical_scenes']} canonical scenes / {exp['bundle_mb']} MB, "
                f"reuse={exp['reused_scenes_planned']}, emo={exp['emotion_lines']}, onnx={packed_onnx})..."
            )
            ver_res = _run_kaggle(
                ["datasets", "version", "-p", str(ds_dir), "-m", f"director {job_id}", "-d", "-r", "skip"],
                timeout=300,
                check=False,
            )
            was_version = ver_res.returncode == 0
            if not was_version:
                _run_kaggle(["datasets", "create", "-p", str(ds_dir), "-r", "skip"], timeout=300, check=True)
            _wait_dataset_ready(dataset_ref, timeout_sec=120, after_version=was_version)

            shutil.copy2(COLAB_DIR / "cloud_director_worker.py", kn_dir / "cloud_director_worker.py")
            (kn_dir / "kernel-metadata.json").write_text(
                json.dumps(
                    {
                        "id": kernel_ref,
                        "title": eff_kn_slug,
                        "code_file": "cloud_director_worker.py",
                        "language": "python",
                        "kernel_type": "script",
                        "is_private": True,
                        "enable_gpu": True,
                        "enable_tpu": False,
                        "enable_internet": True,
                        "dataset_sources": [dataset_ref],
                        "competition_sources": [],
                        "kernel_sources": [],
                        "model_sources": [],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            _emit(
                f"[kaggle-director] Pushing private T4x2 kernel '{kernel_ref}' "
                f"(model={eff_base}, backend={eff_backend}/{eff_quant}, np={eff_np})..."
            )
            push_res = _run_kaggle(
                ["kernels", "push", "-p", str(kn_dir), "--accelerator", str(KAGGLE_DIRECTOR_DEFAULTS["accelerator"])],
                timeout=120,
                check=True,
            )
            _emit(f"[kaggle-director] {(push_res.stdout or '').strip()}")

        state: dict[str, Any] = {
            "submitted": True,
            "job_id": job_id,
            "username": username,
            "dataset_ref": dataset_ref,
            "kernel_ref": kernel_ref,
            "base_model": eff_base,
            "adapter_ref": eff_adapter,
            "backend": eff_backend,
            "gguf_quant": eff_quant,
            "canonical_scenes": exp["canonical_scenes"],
            "reused_scenes_planned": exp["reused_scenes_planned"],
            "emotion_lines": exp["emotion_lines"],
            "bundle_mb": exp["bundle_mb"],
            "scene_filter": scene_filter,
            "tier_filter": tier_filter,
            "overwrite_lines": overwrite_lines,
            "skip_done": skip_done,
            "submitted_at": _utc_now(),
            "remote_status": "queued",
            "pulled": False,
            "cleaned_remote": False,
        }
        save_kaggle_director_state(ws, state)
        return state


def pull_kaggle_director_results(
    db: ProjectDB,
    workspace_dir: Path,
    *,
    kernel_ref: str = "",
    run_local_fusion: bool = True,
    overwrite_lines: bool = False,
    skip_done: bool | None = None,
    save_raw_dir: Path | None = None,
    cleanup_remote: bool = False,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Download `director_part_*.json.gz` from Kaggle, import Scene Beat Maps, and run local fusion."""

    def _emit(msg: str) -> None:
        if log_fn:
            log_fn(msg)
        else:
            print(msg, file=sys.stderr, flush=True)

    ws = Path(workspace_dir)
    st = load_kaggle_director_state(ws) or {}
    ref = kernel_ref.strip() or str(st.get("kernel_ref") or "")
    if not ref:
        raise RuntimeError("No Kaggle director kernel reference found. Submit a director job first.")
    eff_skip_done = bool(st.get("skip_done", True)) if skip_done is None else bool(skip_done)

    with tempfile.TemporaryDirectory(prefix="rpgv_kaggle_dir_pull_") as tmp_root:
        # K8: always download with -o into a fresh temp dir so stale files in save_raw_dir cannot mix into import
        dl_dir = Path(tmp_root)
        _emit(f"[kaggle-director] Downloading outputs from '{ref}'...")
        _run_kaggle(["kernels", "output", ref, "-p", str(dl_dir), "-o"], timeout=300, check=True)

        if save_raw_dir is not None:
            raw_dest = Path(save_raw_dir)
            raw_dest.mkdir(parents=True, exist_ok=True)
            for item in dl_dir.iterdir():
                target_item = raw_dest / item.name
                if item.is_file():
                    shutil.copy2(item, target_item)
                elif item.is_dir():
                    shutil.copytree(item, target_item, dirs_exist_ok=True)

        reuse_map_path = ws / ".director_reuse_map.json.gz"
        onnx_dir = MODELS_DIR / "universal_style_ja"
        r18_model = MODELS_DIR / "local_style_r18.joblib"
        imp = import_director_results(
            db,
            dl_dir,
            reuse_map_path=reuse_map_path if reuse_map_path.exists() else None,
            model_label=str(st.get("base_model") or "kaggle-slm"),
            run_local_fusion=run_local_fusion,
            scene_filter=st.get("scene_filter") or "all",
            tier_filter=st.get("tier_filter"),
            overwrite_lines=overwrite_lines,
            skip_done=eff_skip_done,
            onnx_model_dir=onnx_dir if onnx_dir.exists() else None,
            model_path=r18_model if r18_model.exists() else None,
        )

    cleaned_remote = False
    if cleanup_remote:
        clean_res = cleanup_kaggle_director(ws)
        cleaned_remote = bool(clean_res.get("cleaned_remote"))
        st = load_kaggle_director_state(ws) or st

    if st and not (cleanup_remote and cleaned_remote):
        st["pulled"] = True
        st["pulled_at"] = _utc_now()
        st["remote_status"] = "pulled"
        st["last_import"] = {
            "imported_scenes": imp["imported_scenes"],
            "reused_scenes": imp["reused_scenes"],
            "beats_created": imp["beats_created"],
            "precomputed_emotion_lines": imp["precomputed_emotion_lines"],
        }
        save_kaggle_director_state(ws, st)

    if isinstance(imp, dict):
        imp["cleaned_remote"] = cleaned_remote

    _emit(
        f"[kaggle-director] Imported {imp['imported_scenes']} scenes "
        f"(+{imp['reused_scenes']} reused, {imp['beats_created']} beats, "
        f"{imp['precomputed_emotion_lines']} cloud emotion probs)."
    )
    return imp


def cleanup_kaggle_director(
    workspace_dir: Path,
    *,
    delete_dataset: bool = True,
    delete_kernel: bool = True,
) -> dict[str, Any]:
    """Delete temporary private Kaggle Director dataset & kernel."""
    ws = Path(workspace_dir)
    st = load_kaggle_director_state(ws) or {}
    ds_ref = str(st.get("dataset_ref") or "")
    kn_ref = str(st.get("kernel_ref") or "")
    had_ds = bool(ds_ref)
    had_kn = bool(kn_ref)
    deleted_ds = False
    deleted_kn = False
    errors: list[str] = []

    if delete_kernel and had_kn:
        try:
            r = _run_kaggle(["kernels", "delete", kn_ref, "--yes"], timeout=60, check=False)
            deleted_kn = r.returncode == 0
            if deleted_kn:
                st["kernel_ref"] = ""
            else:
                errors.append(f"kernel_delete rc={r.returncode}: {(r.stderr or r.stdout or '').strip()[-200:]}")
        except Exception as exc:
            errors.append(f"kernel_delete: {exc}")

    if delete_dataset and had_ds:
        try:
            r = _run_kaggle(["datasets", "delete", ds_ref, "--yes"], timeout=60, check=False)
            deleted_ds = r.returncode == 0
            if deleted_ds:
                st["dataset_ref"] = ""
            else:
                errors.append(f"dataset_delete rc={r.returncode}: {(r.stderr or r.stdout or '').strip()[-200:]}")
        except Exception as exc:
            errors.append(f"dataset_delete: {exc}")

    kernel_ok = (not delete_kernel) or (not had_kn) or deleted_kn
    dataset_ok = (not delete_dataset) or (not had_ds) or deleted_ds
    cleaned_remote = bool(kernel_ok and dataset_ok and (deleted_kn or deleted_ds))

    p = kaggle_director_state_path(ws)
    if p.exists():
        if delete_kernel and delete_dataset and kernel_ok and dataset_ok:
            p.unlink(missing_ok=True)
        elif deleted_kn or deleted_ds or cleaned_remote:
            if cleaned_remote:
                st["cleaned_remote"] = True
            save_kaggle_director_state(ws, st)

    return {
        "dataset_ref": ds_ref,
        "kernel_ref": kn_ref,
        "deleted_dataset": deleted_ds,
        "deleted_kernel": deleted_kn,
        "cleaned_remote": cleaned_remote,
        "errors": errors,
    }


def run_kaggle_director(
    db: ProjectDB,
    workspace_dir: Path,
    *,
    slug: str,
    base_model: str = "",
    adapter_ref: str = "",
    backend: str = "auto",
    gguf_quant: str = "Q6_K",
    llama_np: int = 0,
    scene_filter: Literal["all", "r18", "non_r18"] = "all",
    tier_filter: str | None = None,
    overwrite: bool = False,
    overwrite_lines: bool = False,
    skip_done: bool = True,
    limit_scenes: int | None = None,
    include_emotion_lines: bool = True,
    batch_size: int | None = None,
    poll_interval: int = 20,
    max_runtime_sec: int = 0,
    deadline_grace_sec: int = KAGGLE_DEADLINE_GRACE_SEC,
    max_consecutive_terminal: int = KAGGLE_STATUS_MAX_CONSECUTIVE_TERMINAL,
    max_consecutive_unknown: int = KAGGLE_STATUS_MAX_CONSECUTIVE_UNKNOWN,
    cleanup_remote: bool = True,
    cancel_event: threading.Event | None = None,
    log_fn: Callable[[str], None] | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """One-click End-to-End Free Kaggle Dual-T4 Scene Director + Local Fusion."""

    def _emit(msg: str) -> None:
        if log_fn:
            log_fn(msg)
        else:
            print(msg, file=sys.stderr, flush=True)

    ws = Path(workspace_dir)
    sub = submit_kaggle_director(
        db,
        ws,
        slug=slug,
        base_model=base_model,
        adapter_ref=adapter_ref,
        backend=backend,
        gguf_quant=gguf_quant,
        llama_np=llama_np,
        scene_filter=scene_filter,
        tier_filter=tier_filter,
        overwrite=overwrite,
        overwrite_lines=overwrite_lines,
        skip_done=skip_done,
        limit_scenes=limit_scenes,
        include_emotion_lines=include_emotion_lines,
        batch_size=batch_size,
        log_fn=_emit,
    )
    if not sub.get("submitted"):
        return sub

    kref = str(sub["kernel_ref"])
    n_scenes = int(sub["canonical_scenes"])
    t0 = time.monotonic()
    eff_max_rt = max_runtime_sec if max_runtime_sec > 0 else int(KAGGLE_DIRECTOR_DEFAULTS["max_runtime_sec"])
    deadline = t0 + eff_max_rt + max(0, int(deadline_grace_sec))
    eff_poll = max(5, int(poll_interval))
    req_terminal = max(1, int(max_consecutive_terminal))
    req_unknown = max(1, int(max_consecutive_unknown))

    if on_progress:
        on_progress(0, n_scenes, f"Kaggle T4x2 directing {n_scenes} scenes...")

    # K1 + K4: bounded polling with transient backoff & consecutive terminal/unknown thresholds
    final_status = "unknown"
    consec_terminal = 0
    last_terminal_status = ""
    consec_unknown = 0
    consec_transient = 0
    last_raw_status = ""
    while True:
        if cancel_event is not None and cancel_event.is_set():
            return {"cancelled": True, "kernel_ref": kref}
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Kaggle director kernel '{kref}' exceeded deadline "
                f"({eff_max_rt}s + {deadline_grace_sec}s grace; last_status={last_raw_status!r})."
            )
        st = get_kaggle_director_status(ws, kernel_ref=kref)
        rs = str(st["remote_status"])
        last_raw_status = str(st.get("raw_status") or "")
        el_m = (time.monotonic() - t0) / 60.0

        if rs == "complete":
            _emit(f"[kaggle-director] status=complete elapsed={el_m:.1f}m ({kref})")
            final_status = "complete"
            break

        if rs in ("error", "cancelled"):
            consec_unknown = 0
            consec_transient = 0
            if rs == last_terminal_status:
                consec_terminal += 1
            else:
                last_terminal_status = rs
                consec_terminal = 1
            _emit(
                f"[kaggle-director] terminal={rs} ({consec_terminal}/{req_terminal}) "
                f"elapsed={el_m:.1f}m ({kref})"
            )
            if consec_terminal >= req_terminal:
                final_status = rs
                break
            wait_s = float(min(eff_poll, 30))
        elif rs == "transient_error":
            consec_terminal = 0
            last_terminal_status = ""
            consec_transient += 1
            wait_s = min(
                KAGGLE_POLL_RETRY_MAX_SEC,
                KAGGLE_POLL_RETRY_BASE_SEC * (2 ** min(consec_transient - 1, 5)),
            )
            _emit(
                f"[kaggle-director] transient status error #{consec_transient} "
                f"elapsed={el_m:.1f}m ({last_raw_status[:200]}); retrying in {wait_s:.0f}s"
            )
        elif rs == "unknown":
            consec_terminal = 0
            last_terminal_status = ""
            consec_transient = 0
            consec_unknown += 1
            _emit(
                f"[kaggle-director] status=unknown ({consec_unknown}/{req_unknown}) "
                f"raw={last_raw_status[:200]!r} elapsed={el_m:.1f}m ({kref})"
            )
            if consec_unknown >= req_unknown:
                raise RuntimeError(
                    f"Kaggle director kernel '{kref}' reported status 'unknown' {consec_unknown} "
                    f"consecutive times (raw={last_raw_status!r})."
                )
            wait_s = float(eff_poll)
        else:
            consec_terminal = 0
            last_terminal_status = ""
            consec_unknown = 0
            consec_transient = 0
            _emit(f"[kaggle-director] status={rs} elapsed={el_m:.1f}m ({kref})")
            wait_s = float(eff_poll)

        if _sleep_with_cancel(wait_s, cancel_event, deadline):
            return {"cancelled": True, "kernel_ref": kref}

    # K8: import ONLY on confirmed complete status — never silently treat non-complete as partial success
    if final_status != "complete":
        raise RuntimeError(
            f"Kaggle director kernel '{kref}' ended with confirmed status '{final_status}' "
            f"(raw={last_raw_status!r})."
        )

    try:
        imp = pull_kaggle_director_results(
            db,
            ws,
            kernel_ref=kref,
            run_local_fusion=True,
            overwrite_lines=overwrite_lines,
            skip_done=skip_done,
            cleanup_remote=cleanup_remote,
            log_fn=_emit,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to pull completed Kaggle director kernel '{kref}': {exc}"
        ) from exc

    if on_progress:
        on_progress(n_scenes, n_scenes, f"Imported {imp['imported_scenes']} scenes & fused styles")
    return imp
