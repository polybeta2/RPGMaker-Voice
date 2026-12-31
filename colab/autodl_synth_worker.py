"""Self-contained AutoDL / Generic SSH Linux GPU Multi-Instance TTS Worker.

Runs on any rented or self-hosted Linux NVIDIA GPU machine (default `/root/autodl-tmp/rpgv_synth/`):
  - Auto-detects preinstalled PyTorch CUDA (e.g. AutoDL PyTorch 2.8+cu128) and installs only missing
    Irodori-TTS packages via Tsinghua mirror / `uv` without overwriting CUDA PyTorch.
  - Checks local HF cache (`local_files_only=True`) first for instant multi-wave reuse, then falls
    back to `hf-mirror.com` / `huggingface.co` with `HF_XET_HIGH_PERFORMANCE=1` & optional `HF_TOKEN`.
  - Supports both fast Opus-compressed voice packs (`voices_opus.tar`, 5-6x smaller upload, decoded
    to 48kHz PCM16 WAV in parallel via ffmpeg) and raw `voices.tar`.
  - Auto-tunes multi-instance `Irodori-TTS v5-Small-MF` (`fast_runtime_patch` + `fp16` DACVAE):
      * >= 44 GB VRAM (A100-80GB/G4/H100):  4x16 (conc=96)
      * >= 22 GB VRAM (4090/5090/3090/L4):  4x12 (conc=80) -> measured 115x-169x RTF on RTX 4090!
      * >= 15 GB VRAM (4080/5080/T4):       2x12 (conc=48)
      * >= 11 GB VRAM (3080Ti/4070):        2x10 (conc=40)
  - Saves atomic `autodl_part_NNNN.tar` checkpoints every `checkpoint_lines` (default 2,000)
    so the local PC streams them down & commits to SQLite while the GPU stays busy.
  - Prints live throughput (`lines/s`, `RTF`, GPU util/VRAM/power/temp, ETA) with ZERO dialogue text.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath, PureWindowsPath

T_START = time.time()


def _parse_base_dir(raw: str = "") -> Path:
    if raw.strip():
        return Path(raw.strip())
    env_dir = (os.environ.get("RPGV_REMOTE_BASE") or "").strip()
    if env_dir:
        return Path(env_dir)
    if Path("/root/autodl-tmp").exists():
        return Path("/root/autodl-tmp/rpgv_synth")
    return Path.home() / "rpgv_synth"


def _load_network_turbo_env() -> dict[str, str]:
    """Parse AutoDL `/etc/network_turbo` proxy exports into an env dict (if present)."""
    env = os.environ.copy()
    turbo = Path("/etc/network_turbo")
    if turbo.exists():
        try:
            r = subprocess.run(
                ["bash", "-lc", "source /etc/network_turbo >/dev/null 2>&1 && env"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if r.returncode == 0:
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        if k in (
                            "http_proxy",
                            "https_proxy",
                            "HTTP_PROXY",
                            "HTTPS_PROXY",
                            "no_proxy",
                            "NO_PROXY",
                            "all_proxy",
                            "ALL_PROXY",
                        ):
                            env[k] = v
                print("[autodl-worker] Enabled /etc/network_turbo proxy.", flush=True)
        except Exception as exc:
            print(f"[autodl-worker] network_turbo parse skipped: {exc}", flush=True)
    return env


def _run(cmd: list[str], cwd: Path | None = None, check: bool = True, env: dict[str, str] | None = None):
    print(f"+ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=check, env=env)


def _detect_gpus() -> list[tuple[int, str, int, int]]:
    """Return list of (gpu_index, gpu_name, cc_int, vram_mib)."""
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,compute_cap,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    gpus: list[tuple[int, str, int, int]] = []
    if res.returncode == 0:
        for ln in res.stdout.strip().splitlines():
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 4:
                idx = int(parts[0])
                name = parts[1]
                cc = 89
                try:
                    maj, minor = parts[2].split(".")[:2]
                    cc = int(maj) * 10 + int(minor)
                except Exception:
                    pass
                vram = int(float(parts[3]))
                gpus.append((idx, name, cc, vram))
    return gpus or [(0, "NVIDIA GPU", 89, 24564)]


def _gpu_telemetry_str() -> str:
    try:
        r = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r.returncode == 0 and r.stdout.strip():
            parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 5:
                return f"GPU={parts[0]}% VRAM={parts[1]}/{parts[2]}MiB PWR={parts[3]}W TEMP={parts[4]}C"
    except Exception:
        pass
    return ""


def _ensure_work_symlink(base_dir: Path) -> tuple[Path, Path, Path, Path, Path]:
    work_real = base_dir / "work"
    work_link = Path("/tmp/tts_work")
    voices_dir = work_link / "voices"
    srv_dir = base_dir / "Irodori-TTS-Server"
    hf_cache = base_dir / "hf_cache"
    out_dir = base_dir / "out"

    base_dir.mkdir(parents=True, exist_ok=True)
    work_real.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_cache.mkdir(parents=True, exist_ok=True)

    if work_link.is_symlink():
        if work_link.resolve() != work_real.resolve():
            work_link.unlink()
            work_link.symlink_to(work_real)
    elif work_link.exists():
        for item in work_link.iterdir():
            dst = work_real / item.name
            if not dst.exists():
                shutil.move(str(item), str(dst))
        shutil.rmtree(work_link, ignore_errors=True)
        work_link.symlink_to(work_real)
    else:
        work_link.symlink_to(work_real)
    voices_dir.mkdir(parents=True, exist_ok=True)
    return work_link, voices_dir, srv_dir, hf_cache, out_dir


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _atomic_write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _write_pidfile(base_dir: Path, *, shard_id: str = "", worker_id: str = "") -> Path:
    pid = os.getpid()
    pgid = os.getpgrp() if hasattr(os, "getpgrp") else pid
    pid_path = base_dir / "worker.pid"
    info = {
        "pid": pid,
        "pgid": pgid,
        "started_at": T_START,
        "started_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(T_START)),
        "tag": "autodl_synth_worker.py",
        "shard_id": shard_id,
        "worker_id": worker_id,
    }
    _atomic_write_json(pid_path, info)
    return pid_path


def _remove_pidfile(base_dir: Path) -> None:
    pid_path = base_dir / "worker.pid"
    if not pid_path.exists():
        return
    try:
        raw = pid_path.read_text(encoding="utf-8").strip()
        recorded_pid = int(json.loads(raw).get("pid")) if raw.startswith("{") else int(raw)
        if recorded_pid == os.getpid():
            pid_path.unlink(missing_ok=True)
    except Exception:
        pass


def _proc_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        try:
            content = stat_path.read_text(encoding="utf-8", errors="ignore")
            rp = content.rfind(")")
            if rp != -1:
                state = content[rp + 2 : rp + 3]
                if state == "Z":
                    return False
        except OSError:
            return False
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _proc_cmdline_matches(pid: int, tags: tuple[str, ...]) -> bool:
    cmd_path = Path(f"/proc/{pid}/cmdline")
    if not cmd_path.exists():
        return False
    try:
        raw = cmd_path.read_bytes().decode("utf-8", errors="ignore").replace("\x00", " ")
    except OSError:
        return False
    return any(t in raw for t in tags)


def _find_pids_by_tags(tags: tuple[str, ...]) -> list[int]:
    """Scan /proc for matching processes while excluding self and parent shell."""
    proc_root = Path("/proc")
    if not proc_root.exists():
        return []
    exclude = {os.getpid(), os.getppid()}
    hits: list[int] = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid in exclude or not _proc_is_alive(pid):
            continue
        if _proc_cmdline_matches(pid, tags):
            hits.append(pid)
    return hits


def _save_server_pids(work_link: Path, entries: list[dict[str, int]]) -> None:
    _atomic_write_json(work_link / "servers.pid", entries)


def _signal_pid_or_pg(pid: int, pgid: int | None, sig: int) -> None:
    my_pgid = os.getpgrp() if hasattr(os, "getpgrp") else -1
    if hasattr(os, "killpg") and pgid and pgid > 1 and pgid != my_pgid:
        try:
            os.killpg(pgid, sig)
            return
        except ProcessLookupError:
            return
        except PermissionError:
            pass
    try:
        os.kill(pid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _kill_servers(work_link: Path | None = None) -> None:
    tags = ("irodori_openai_tts", "fast_runtime_patch.py")
    targets: dict[int, int | None] = {}

    if work_link is not None:
        sp_path = work_link / "servers.pid"
        if sp_path.exists():
            try:
                rows = json.loads(sp_path.read_text(encoding="utf-8"))
                if isinstance(rows, list):
                    for r in rows:
                        if not isinstance(r, dict):
                            continue
                        pid = int(r.get("pid") or 0)
                        pgid = int(r.get("pgid") or 0) or None
                        if pid > 0 and _proc_is_alive(pid) and _proc_cmdline_matches(pid, tags):
                            targets[pid] = pgid
            except Exception:
                pass

    for pid in _find_pids_by_tags(tags):
        targets.setdefault(pid, None)

    if not targets:
        if work_link is not None:
            (work_link / "servers.pid").unlink(missing_ok=True)
        return

    sig_term = getattr(signal, "SIGTERM", 15)
    sig_kill = getattr(signal, "SIGKILL", 9)

    for pid, pgid in targets.items():
        _signal_pid_or_pg(pid, pgid, sig_term)

    for _ in range(12):
        alive = {pid: pgid for pid, pgid in targets.items() if _proc_is_alive(pid)}
        extra = [p for p in _find_pids_by_tags(tags) if p not in alive]
        if not alive and not extra:
            break
        time.sleep(0.5)
    else:
        for pid, pgid in targets.items():
            if _proc_is_alive(pid):
                _signal_pid_or_pg(pid, pgid, sig_kill)
        for pid in _find_pids_by_tags(tags):
            _signal_pid_or_pg(pid, None, sig_kill)
        time.sleep(1.0)

    if work_link is not None:
        (work_link / "servers.pid").unlink(missing_ok=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _load_voice_hashes(voices_dir: Path) -> dict[str, dict]:
    hp = voices_dir / ".voice_hashes.json"
    if not hp.exists():
        return {}
    try:
        data = json.loads(hp.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_voice_hashes(voices_dir: Path, hashes: dict[str, dict]) -> None:
    _atomic_write_json(voices_dir / ".voice_hashes.json", hashes)


def _validate_tar_relpath(raw_name: str, dest_root: Path) -> Path:
    if "\x00" in raw_name or "\\" in raw_name:
        raise ValueError(f"Unsafe tar member path: {raw_name!r}")
    norm = raw_name
    while norm.startswith("./"):
        norm = norm[2:]
    if not norm or norm == ".":
        return dest_root
    if PurePosixPath(norm).is_absolute() or PureWindowsPath(norm).is_absolute() or Path(norm).is_absolute():
        raise ValueError(f"Absolute tar member path rejected: {raw_name!r}")
    if ".." in PurePosixPath(norm).parts or ".." in Path(norm).parts:
        raise ValueError(f"Traversal tar member path rejected: {raw_name!r}")
    root_res = dest_root.resolve()
    dst = (root_res / norm).resolve()
    if not dst.is_relative_to(root_res):
        raise ValueError(f"Tar member escapes destination root: {raw_name!r}")
    return dst


def _safe_extract_tar(tf: tarfile.TarFile, dest_dir: Path) -> list[Path]:
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    members = tf.getmembers()
    validated: list[tuple[tarfile.TarInfo, Path]] = []
    for m in members:
        if m.issym() or m.islnk() or m.isdev() or m.ischr() or m.isblk() or m.isfifo():
            raise ValueError(f"Unsafe tar member type rejected: {m.name!r}")
        dst = _validate_tar_relpath(m.name, dest_root)
        if m.isfile():
            if hasattr(tarfile, "data_filter"):
                tarfile.data_filter(m, str(dest_root))
            if dst == dest_root:
                raise ValueError(f"Invalid file tar member path: {m.name!r}")
            validated.append((m, dst))
    extracted: list[Path] = []
    for m, dst in validated:
        dst.parent.mkdir(parents=True, exist_ok=True)
        src_f = tf.extractfile(m)
        if src_f is None:
            continue
        tmp_dst = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
        with src_f, tmp_dst.open("wb") as out_f:
            shutil.copyfileobj(src_f, out_f)
        tmp_dst.replace(dst)
        extracted.append(dst)
    return extracted


def _decode_opus_dir_to_wav(
    opus_dir: Path,
    voices_dir: Path,
    workers: int = 16,
    *,
    expected_hashes: dict[str, str] | None = None,
    upload_hashes: dict[str, str] | None = None,
) -> int:
    opus_files = sorted(opus_dir.glob("*.opus"))
    if not opus_files:
        return 0
    exp_map = expected_hashes or {}
    up_map = upload_hashes or {}
    stored_hashes = _load_voice_hashes(voices_dir)
    t0 = time.time()

    def _dec(fp: Path) -> tuple[str, bool, str, str]:
        ckey = fp.stem
        exp_sha = exp_map.get(ckey, "")
        up_sha = up_map.get(ckey, "")
        if exp_sha and up_sha and exp_sha != up_sha:
            return ckey, False, "", f"hash mismatch expected={exp_sha[:12]} uploaded={up_sha[:12]}"
        target_sha = up_sha or exp_sha
        out_wav = voices_dir / f"{ckey}.wav"
        rec_sha = str((stored_hashes.get(ckey) or {}).get("sha256") or "")
        if (
            out_wav.exists()
            and out_wav.stat().st_size > 1000
            and target_sha
            and rec_sha == target_sha
        ):
            fp.unlink(missing_ok=True)
            return ckey, True, target_sha, ""
        tmp_wav = voices_dir / f".{ckey}.{os.getpid()}.wav.tmp"
        tmp_wav.unlink(missing_ok=True)
        r = subprocess.run(
            [
                "ffmpeg", "-nostdin", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(fp), "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le",
                str(tmp_wav),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if r.returncode != 0 or not tmp_wav.exists() or tmp_wav.stat().st_size <= 1000:
            tmp_wav.unlink(missing_ok=True)
            err = (r.stderr or "").strip()[:200] or f"ffmpeg rc={r.returncode}"
            return ckey, False, "", err
        tmp_wav.replace(out_wav)
        fp.unlink(missing_ok=True)
        return ckey, True, target_sha, ""

    with ThreadPoolExecutor(max_workers=max(4, workers)) as ex:
        results = list(ex.map(_dec, opus_files))

    ok = 0
    failed: list[str] = []
    for ckey, is_ok, target_sha, err in results:
        if is_ok:
            ok += 1
            if target_sha:
                stored_hashes[ckey] = {
                    "sha256": target_sha,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
        else:
            failed.append(f"{ckey}: {err}")

    if stored_hashes:
        _save_voice_hashes(voices_dir, stored_hashes)

    print(f"[autodl-worker] Decoded {ok}/{len(opus_files)} Opus voices -> 48kHz WAV in {time.time() - t0:.1f}s", flush=True)
    if failed:
        raise RuntimeError(f"Failed to decode {len(failed)}/{len(opus_files)} Opus voices: {'; '.join(failed[:5])}")
    return ok


def _verify_required_voices(voices_dir: Path, voice_manifest: dict) -> None:
    if not voice_manifest:
        return
    stored_hashes = _load_voice_hashes(voices_dir)
    problems: list[str] = []
    for ckey, meta in voice_manifest.items():
        if not isinstance(meta, dict):
            continue
        exp_sha = str(meta.get("sha256") or "")
        wp = voices_dir / f"{ckey}.wav"
        if not wp.exists() or wp.stat().st_size <= 1000:
            problems.append(f"{ckey}: missing wav")
            continue
        rec_sha = str((stored_hashes.get(ckey) or {}).get("sha256") or "")
        if exp_sha and rec_sha != exp_sha:
            problems.append(f"{ckey}: hash mismatch (cached={rec_sha[:12] or 'none'} expected={exp_sha[:12]})")
    if problems:
        raise RuntimeError(
            f"Voice cache validation failed for {len(problems)}/{len(voice_manifest)} voices: "
            + "; ".join(problems[:8])
        )


def _read_hf_token(base_dir: Path) -> str:
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if tok:
        return tok
    tok_file = base_dir / ".hf_token"
    if tok_file.exists():
        try:
            tok = tok_file.read_text(encoding="utf-8", errors="ignore").strip()
        finally:
            try:
                tok_file.unlink(missing_ok=True)
            except Exception:
                pass
    return tok


def bootstrap_env(base_dir: Path, srv_dir: Path, hf_cache: Path, hf_token: str = "") -> tuple[list[str], str]:
    """Install Irodori-TTS-Server (preserving preinstalled CUDA torch) + ensure weights cached."""
    env_net = _load_network_turbo_env()

    if not shutil.which("ffmpeg"):
        _run(["apt-get", "update", "-qq"], env=env_net)
        _run(["apt-get", "install", "-y", "-qq", "ffmpeg"], env=env_net)

    py_prefix: list[str]
    chk = subprocess.run(
        [sys.executable, "-c", "import torch, irodori_tts, irodori_openai_tts"],
        capture_output=True,
    )
    if chk.returncode == 0:
        py_prefix = [sys.executable]
        install_s = 0.0
    else:
        uv_bin = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
        if not Path(uv_bin).exists() and not shutil.which("uv"):
            _run([sys.executable, "-m", "pip", "install", "-q", "-U", "uv"], env=env_net)
            uv_bin = shutil.which("uv") or "uv"

        t_inst0 = time.time()
        if not (srv_dir / "pyproject.toml").exists():
            if srv_dir.exists():
                shutil.rmtree(srv_dir, ignore_errors=True)
            _run(
                [
                    "git", "-c", "http.version=HTTP/1.1",
                    "clone", "--depth", "1",
                    "https://github.com/Aratako/Irodori-TTS-Server.git",
                    str(srv_dir),
                ],
                env=env_net,
            )
        if not (srv_dir / ".venv" / "bin" / "python").exists():
            env_uv = env_net.copy()
            env_uv.setdefault("UV_LINK_MODE", "copy")
            _run([uv_bin, "sync", "--extra", "cu128"], cwd=srv_dir, env=env_uv)
        install_s = round(time.time() - t_inst0, 1)
        py_prefix = [uv_bin, "run", "--no-sync", "python"]

    # 1) Fast offline cache check first (instant ~0.5s on Wave 2+)
    t_dl0 = time.time()
    offline_script = (
        "from huggingface_hub import snapshot_download; "
        "m=snapshot_download('Aratako/Irodori-TTS-v5-Small-MF', local_files_only=True); "
        "snapshot_download('Aratako/Semantic-DACVAE-Japanese-32dim', local_files_only=True); "
        "print('MODEL_DIR=' + m)"
    )
    model_dir = ""
    r_off = subprocess.run(
        [*py_prefix, "-c", offline_script],
        cwd=str(srv_dir) if srv_dir.exists() else None,
        env={**os.environ, "HF_HOME": str(hf_cache), "HF_HUB_OFFLINE": "1"},
        capture_output=True,
        text=True,
    )
    if r_off.returncode == 0:
        for ln in r_off.stdout.splitlines():
            if ln.startswith("MODEL_DIR="):
                model_dir = ln.split("=", 1)[1].strip()
        if model_dir and (Path(model_dir) / "model.safetensors").exists():
            print(f"[autodl-worker] Weights hit local cache in {time.time() - t_dl0:.1f}s.", flush=True)

    # 2) Otherwise download via hf-mirror / hf-turbo with Xet high performance
    if not model_dir:
        dl_script = (
            "from huggingface_hub import snapshot_download; "
            "m=snapshot_download('Aratako/Irodori-TTS-v5-Small-MF'); "
            "snapshot_download('Aratako/Semantic-DACVAE-Japanese-32dim'); "
            "print('MODEL_DIR=' + m)"
        )
        attempts = [
            (
                "hf-mirror",
                {
                    **os.environ,
                    "HF_HOME": str(hf_cache),
                    "HF_ENDPOINT": "https://hf-mirror.com",
                    "HF_XET_HIGH_PERFORMANCE": "1",
                    "http_proxy": "",
                    "https_proxy": "",
                    "HTTP_PROXY": "",
                    "HTTPS_PROXY": "",
                },
            ),
            (
                "hf-turbo",
                {
                    **env_net,
                    "HF_HOME": str(hf_cache),
                    "HF_ENDPOINT": "https://huggingface.co",
                    "HF_XET_HIGH_PERFORMANCE": "1",
                },
            ),
        ]
        last_err = ""
        for label, env_dl in attempts:
            if hf_token:
                env_dl["HF_TOKEN"] = hf_token
                env_dl["HUGGING_FACE_HUB_TOKEN"] = hf_token
            print(f"[autodl-worker] Downloading TTS weights via {label}...", flush=True)
            r = subprocess.run(
                [*py_prefix, "-c", dl_script],
                cwd=str(srv_dir) if srv_dir.exists() else None,
                env=env_dl,
                capture_output=True,
                text=True,
            )
            if r.returncode == 0:
                for ln in r.stdout.splitlines():
                    if ln.startswith("MODEL_DIR="):
                        model_dir = ln.split("=", 1)[1].strip()
                if model_dir and (Path(model_dir) / "model.safetensors").exists():
                    print(f"[autodl-worker] Weights ready via {label} in {time.time() - t_dl0:.1f}s.", flush=True)
                    break
            last_err = (r.stderr or r.stdout)[-500:]
            print(f"[autodl-worker] {label} failed, trying fallback: {last_err[:180]}", flush=True)

        if not model_dir:
            raise RuntimeError(f"Failed to download TTS weights: {last_err}")

    model_ckpt = str(Path(model_dir) / "model.safetensors")
    print(f"[autodl-worker] Bootstrap complete: install={install_s}s dl={time.time() - t_dl0:.1f}s", flush=True)
    return py_prefix, model_ckpt


def _start_servers(
    *,
    py_prefix: list[str],
    work_link: Path,
    voices_dir: Path,
    srv_dir: Path,
    hf_cache: Path,
    gpus: list[tuple[int, str, int, int]],
    model_ckpt: str,
    api_key: str,
    instances_per_gpu: int,
    max_batch: int,
    batch_wait_ms: int,
    empty_cache_interval: int,
    ref_pad_bucket: int,
    fast_batch_decode: bool = False,
) -> list[int]:
    _kill_servers(work_link)
    use_model_fp16 = any(cc < 80 for _, _, cc, _ in gpus)

    base_env = os.environ.copy()
    base_env["HF_HOME"] = str(hf_cache)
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
    base_env["IRODORI_VOICES_DIR"] = str(voices_dir)
    base_env["IRODORI_ALLOW_NO_REF_VOICE"] = "true"
    base_env["IRODORI_MAX_BATCH_SIZE"] = str(max_batch)
    base_env["IRODORI_BATCH_WAIT_MS"] = str(batch_wait_ms)
    base_env["IRODORI_EMPTY_CACHE_INTERVAL"] = str(empty_cache_interval)
    base_env["IRODORI_MAX_CONCURRENT_SYNTHESIS"] = "1"
    base_env["IRODORI_DEFAULT_RESPONSE_FORMAT"] = "flac"
    base_env["IRODORI_FAST_RUNTIME"] = "1"
    base_env["IRODORI_FAST_BATCH_DP"] = "1"
    base_env["IRODORI_FAST_REUSE_COND"] = "1"
    base_env["IRODORI_FAST_BATCH_DECODE"] = "1" if fast_batch_decode else "0"
    base_env["IRODORI_REF_PAD_BUCKET"] = str(ref_pad_bucket)
    base_env["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "1"
    base_env["NVIDIA_TF32_OVERRIDE"] = "1"
    base_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    patch_script = work_link / "fast_runtime_patch.py"
    ports: list[int] = []
    server_pid_entries: list[dict[str, int]] = []
    next_port = 8088

    for wave in range(max(1, instances_per_gpu)):
        wave_procs: dict[int, tuple[subprocess.Popen, Path, int]] = {}
        for gpu_idx, _, _, _ in gpus:
            p_num = next_port
            next_port += 1
            env = base_env.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
            env["IRODORI_PORT"] = str(p_num)
            lpath = work_link / f"server_g{gpu_idx}_{p_num}.log"
            lf = lpath.open("wb")
            try:
                proc = subprocess.Popen(
                    [*py_prefix, str(patch_script), "--host", "127.0.0.1", "--port", str(p_num)],
                    cwd=str(srv_dir) if srv_dir.exists() else None,
                    env=env,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            finally:
                lf.close()
            server_pid_entries.append({"pid": proc.pid, "pgid": proc.pid, "port": p_num})
            _save_server_pids(work_link, server_pid_entries)
            wave_procs[p_num] = (proc, lpath, gpu_idx)
            ports.append(p_num)

        deadline = time.time() + 240.0
        ready: set[int] = set()
        while time.time() < deadline and len(ready) < len(wave_procs):
            for p_num, (pr, lpath, gid) in wave_procs.items():
                if p_num in ready:
                    continue
                if pr.poll() is not None:
                    tail = lpath.read_text(encoding="utf-8", errors="ignore")[-1500:]
                    raise RuntimeError(f"Server GPU{gid}:{p_num} exited ({pr.returncode}):\n{tail}")
                if _port_open(p_num):
                    r = subprocess.run(
                        ["curl", "-sS", "-m", "5", f"http://127.0.0.1:{p_num}/health"],
                        capture_output=True,
                        text=True,
                    )
                    if r.returncode == 0 and r.stdout.strip().startswith("{"):
                        print(f"[ok] Wave {wave} GPU{gid} ready on 127.0.0.1:{p_num} ({_gpu_telemetry_str()})", flush=True)
                        ready.add(p_num)
            time.sleep(1.0)
        if len(ready) < len(wave_procs):
            raise TimeoutError(f"Timed out waiting for wave {wave}: {list(wave_procs)}")

    return ports


def _warmup_ports(ports: list[int], api_key: str, items: list[dict]) -> None:
    import urllib.request

    sample = items[: max(12, len(ports) * 3)]
    if not sample:
        return

    def _hit(idx_it: tuple[int, dict]) -> None:
        idx, it = idx_it
        port = ports[idx % len(ports)]
        body = json.dumps(
            {
                "model": "irodori-tts",
                "voice": it.get("voice") or it.get("speaker_id") or "none",
                "input": it["tts_text"],
                "response_format": "flac",
                "irodori": {"max_seconds": 10.0},
            },
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/audio/speech",
            data=body,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                _ = resp.read()
        except Exception:
            pass

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(ports) * 3) as ex:
        list(ex.map(_hit, enumerate(sample)))
    print(f"[warmup] {len(sample)} lines across {ports} in {time.perf_counter() - t0:.1f}s ({_gpu_telemetry_str()})", flush=True)


def _auto_profile(gpus: list[tuple[int, str, int, int]]) -> dict[str, int]:
    min_vram = min(v for _, _, _, v in gpus)
    n_gpu = len(gpus)
    if min_vram >= 70000:
        # A100-80GB / H100 / G4 96GB: empirically tuned 8x32 + fast_batch_decode=1 (~39.9GB VRAM, +24% vs 4x16)
        return {
            "instances_per_gpu": 8,
            "max_batch": 32,
            "batch_wait_ms": 20,
            "empty_cache_interval": 400,
            "concurrency": 256 * n_gpu,
            "ffmpeg_workers": min(16, max(8, (os.cpu_count() or 12) - 2)),
            "fast_batch_decode": 1,
        }
    if min_vram >= 36000:
        # A100-40GB / A6000 48GB: 4x32 + fast_batch_decode=1 (~20-24GB VRAM, +12-18% vs 4x16)
        return {
            "instances_per_gpu": 4,
            "max_batch": 32,
            "batch_wait_ms": 20,
            "empty_cache_interval": 400,
            "concurrency": 160 * n_gpu,
            "ffmpeg_workers": min(16, max(8, (os.cpu_count() or 12) - 2)),
            "fast_batch_decode": 1,
        }
    if min_vram >= 22000:
        # RTX 4090 / 5090 / 3090 / L4 (24GB-32GB): 4x12 ~18.4 GB VRAM -> 115x-169x RTF on 4090!
        return {
            "instances_per_gpu": 4,
            "max_batch": 12,
            "batch_wait_ms": 20,
            "empty_cache_interval": 400,
            "concurrency": 80 * n_gpu,
            "ffmpeg_workers": min(16, max(8, (os.cpu_count() or 12) - 2)),
            "fast_batch_decode": 0,
        }
    if min_vram >= 15000:
        return {
            "instances_per_gpu": 2,
            "max_batch": 12,
            "batch_wait_ms": 25,
            "empty_cache_interval": 400,
            "concurrency": 48 * n_gpu,
            "ffmpeg_workers": min(12, max(6, (os.cpu_count() or 8) - 2)),
            "fast_batch_decode": 0,
        }
    return {
        "instances_per_gpu": 2,
        "max_batch": 10,
        "batch_wait_ms": 25,
        "empty_cache_interval": 400,
        "concurrency": 40 * n_gpu,
        "ffmpeg_workers": min(10, max(4, (os.cpu_count() or 8) - 2)),
        "fast_batch_decode": 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default="", help="Remote working directory (default /root/autodl-tmp/rpgv_synth)")
    ap.add_argument("--bootstrap-only", action="store_true", help="Only install env + download weights, then exit")
    ap.add_argument("--payload", default="")
    ap.add_argument("--voices-tar", default="")
    ap.add_argument("--checkpoint-lines", type=int, default=2000)
    ap.add_argument("--instances-per-gpu", type=int, default=0)
    ap.add_argument("--max-batch", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=0)
    ap.add_argument("--ffmpeg-workers", type=int, default=0)
    ap.add_argument("--fast-batch-decode", type=int, default=-1, help="-1=auto by VRAM, 0=off, 1=on")
    ap.add_argument("--resume", action="store_true", help="Resume an interrupted shard preserving existing progress")
    args = ap.parse_args()

    base_dir = _parse_base_dir(args.base_dir)
    work_link, voices_dir, srv_dir, hf_cache, out_dir = _ensure_work_symlink(base_dir)

    if args.bootstrap_only:
        hf_token = _read_hf_token(base_dir)
        bootstrap_env(base_dir, srv_dir, hf_cache, hf_token=hf_token)
        print("RPGV_AUTODL_BOOTSTRAP_OK", flush=True)
        return

    _write_pidfile(base_dir)
    try:
        hf_token = _read_hf_token(base_dir)
        py_prefix, model_ckpt = bootstrap_env(base_dir, srv_dir, hf_cache, hf_token=hf_token)

        for fn in ("fast_runtime_patch.py", "remote_synth_chunk.py"):
            src = base_dir / fn
            if src.exists():
                shutil.copy2(src, work_link / fn)

        payload_p = Path(args.payload) if args.payload else (base_dir / "shard_payload.json.gz")
        if payload_p.suffix == ".gz":
            with gzip.open(payload_p, "rt", encoding="utf-8") as f:
                payload = json.load(f)
        else:
            payload = json.loads(payload_p.read_text(encoding="utf-8"))

        items: list[dict] = list(payload.get("items") or [])
        audio_quality = str(payload.get("audio_quality") or "balanced")
        shard_id = str(payload.get("shard_id") or "autodl")
        worker_id = str(payload.get("worker_id") or "autodl:gpu")
        ref_pad_bucket = int(payload.get("ref_pad_bucket") or 128)
        voice_manifest: dict = payload.get("voice_manifest") or {}
        expected_hashes: dict[str, str] = {
            str(k): str(v.get("sha256") or "")
            for k, v in voice_manifest.items()
            if isinstance(v, dict)
        }
        _write_pidfile(base_dir, shard_id=shard_id, worker_id=worker_id)

        upload_hashes: dict[str, str] = {}
        up_manifest_path = base_dir / "voices_upload_manifest.json"
        if up_manifest_path.exists():
            try:
                raw_up = json.loads(up_manifest_path.read_text(encoding="utf-8"))
                if isinstance(raw_up, dict):
                    upload_hashes = {
                        str(k): str(v.get("sha256") if isinstance(v, dict) else v or "")
                        for k, v in raw_up.items()
                    }
            except Exception as exc:
                raise RuntimeError(f"Corrupt voices_upload_manifest.json: {exc}") from exc

        # Decode any uploaded Opus voice files with hash verification
        opus_dir = base_dir / "voices_opus"
        if opus_dir.exists() and any(opus_dir.glob("*.opus")):
            _decode_opus_dir_to_wav(
                opus_dir,
                voices_dir,
                workers=min(16, max(4, os.cpu_count() or 8)),
                expected_hashes=expected_hashes,
                upload_hashes=upload_hashes,
            )

        # Fallback: extract raw voices.tar safely if present
        vtar = Path(args.voices_tar) if args.voices_tar else (base_dir / "voices.tar")
        if vtar.exists():
            t_v0 = time.time()
            with tarfile.open(vtar, "r") as tf:
                extracted = _safe_extract_tar(tf, voices_dir)
            stored_hashes = _load_voice_hashes(voices_dir)
            for wp in extracted:
                if wp.suffix.lower() != ".wav":
                    continue
                ckey = wp.stem
                actual_sha = _sha256_file(wp)
                exp_sha = expected_hashes.get(ckey) or upload_hashes.get(ckey) or ""
                if exp_sha and actual_sha != exp_sha:
                    wp.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"Voice WAV hash mismatch for {ckey}: got={actual_sha[:12]} expected={exp_sha[:12]}"
                    )
                stored_hashes[ckey] = {
                    "sha256": actual_sha,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
            _save_voice_hashes(voices_dir, stored_hashes)
            vtar.unlink(missing_ok=True)
            print(f"[autodl-worker] Extracted {len(extracted)} voices in {time.time() - t_v0:.1f}s", flush=True)

        # Verify every required voice exists with matching expected content hash before starting servers
        _verify_required_voices(voices_dir, voice_manifest)
        if up_manifest_path.exists():
            up_manifest_path.unlink(missing_ok=True)

        gpus = _detect_gpus()
        prof = _auto_profile(gpus)
        inst = args.instances_per_gpu or int(payload.get("instances_per_gpu") or prof["instances_per_gpu"])
        max_batch = args.max_batch or int(payload.get("max_batch") or prof["max_batch"])
        conc = args.concurrency or int(payload.get("concurrency") or prof["concurrency"])
        ff = args.ffmpeg_workers or int(payload.get("ffmpeg_workers") or prof["ffmpeg_workers"])
        bdec = bool(args.fast_batch_decode) if args.fast_batch_decode in (0, 1) else bool(payload.get("fast_batch_decode", prof.get("fast_batch_decode", 0)))
        ckpt_lines = max(200, int(args.checkpoint_lines or payload.get("checkpoint_lines") or 2000))

        print(
            f"[autodl-worker] shard={shard_id} worker={worker_id} items={len(items)} resume={args.resume} "
            f"gpus={gpus} inst/gpu={inst} batch={max_batch} conc={conc} bdec={int(bdec)} ffmpeg={ff} ckpt={ckpt_lines}",
            flush=True,
        )

        api_key = secrets.token_hex(16)
        ports = _start_servers(
            py_prefix=py_prefix,
            work_link=work_link,
            voices_dir=voices_dir,
            srv_dir=srv_dir,
            hf_cache=hf_cache,
            gpus=gpus,
            model_ckpt=model_ckpt,
            api_key=api_key,
            instances_per_gpu=inst,
            max_batch=max_batch,
            batch_wait_ms=prof["batch_wait_ms"],
            empty_cache_interval=prof["empty_cache_interval"],
            ref_pad_bucket=ref_pad_bucket,
            fast_batch_decode=bdec,
        )
        _warmup_ports(ports, api_key, items)

        prog_path = out_dir / "autodl_progress.json"
        done_path = out_dir / "autodl_done.json"
        done_parts: set[int] = set()
        manifest: dict = {
            "shard_id": shard_id,
            "worker_id": worker_id,
            "gpus": [f"{i}:{n}" for i, n, _, _ in gpus],
            "ports": ports,
            "total_items": len(items),
            "total_parts": (len(items) + ckpt_lines - 1) // ckpt_lines,
            "parts_done": [],
            "ok": 0,
            "fail": 0,
            "total_audio_ms": 0,
            "done": False,
        }
        if prog_path.exists():
            try:
                old = json.loads(prog_path.read_text(encoding="utf-8"))
                if old.get("shard_id") == shard_id:
                    done_parts = {int(x) for x in (old.get("parts_done") or [])}
                    manifest["parts_done"] = sorted(done_parts)
                    manifest["ok"] = int(old.get("ok") or 0)
                    manifest["fail"] = int(old.get("fail") or 0)
                    manifest["total_audio_ms"] = int(old.get("total_audio_ms") or 0)
                    print(f"[autodl-worker] Resuming shard={shard_id}: {len(done_parts)} parts already done.", flush=True)
            except Exception:
                pass
        if args.resume and done_path.exists() and len(done_parts) < manifest["total_parts"]:
            done_path.unlink(missing_ok=True)

        t_synth0 = time.time()
        session_done = 0
        session_audio_ms = 0

        try:
            for part_idx, off in enumerate(range(0, len(items), ckpt_lines)):
                if part_idx in done_parts:
                    continue
                batch_items = items[off : off + ckpt_lines]
                chunk_in = work_link / "chunk_in.json"
                out_tar = work_link / "chunk_out.tar"
                out_tar.unlink(missing_ok=True)
                for sp in work_link.glob("chunk_out.part*"):
                    sp.unlink(missing_ok=True)

                spec = {
                    "api_key": api_key,
                    "tts_ports": ports,
                    "concurrency": conc,
                    "ffmpeg_workers": ff,
                    "audio_quality": audio_quality,
                    "dynamic_max_seconds": True,
                    "length_bucket_sort": True,
                    "items": batch_items,
                }
                chunk_in.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")

                t_ch0 = time.perf_counter()
                proc = subprocess.Popen(
                    [*py_prefix, str(work_link / "remote_synth_chunk.py")],
                    cwd=str(srv_dir) if srv_dir.exists() else None,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                assert proc.stdout is not None
                chunk_res: dict = {}
                for raw_ln in proc.stdout:
                    ln = raw_ln.rstrip("\r\n")
                    if ln and any(k in ln for k in ("RPGV_CHUNK_RESULT=", "[chunk]", "progress", "ERROR", "Error", "Traceback")):
                        print(ln, flush=True)
                    if ln.strip().startswith("RPGV_CHUNK_RESULT="):
                        chunk_res = json.loads(ln.strip().split("=", 1)[1])
                rc = proc.wait()
                ch_wall = round(time.perf_counter() - t_ch0, 2)
                if rc != 0:
                    raise RuntimeError(f"remote_synth_chunk.py failed on part {part_idx} (rc={rc})")

                part_name = f"autodl_part_{part_idx:04d}.tar"
                tmp_dst = out_dir / f".{part_name}.tmp"
                final_dst = out_dir / part_name
                if out_tar.exists():
                    shutil.move(str(out_tar), str(tmp_dst))
                    tmp_dst.replace(final_dst)
                for sp in work_link.glob("chunk_out.part*"):
                    sp.unlink(missing_ok=True)

                ok_n = int(chunk_res.get("ok") or 0)
                fail_n = int(chunk_res.get("fail") or 0)
                ms_n = int(chunk_res.get("total_audio_ms") or 0)
                manifest["ok"] += ok_n
                manifest["fail"] += fail_n
                manifest["total_audio_ms"] += ms_n
                manifest["parts_done"].append(part_idx)
                session_done += ok_n + fail_n
                session_audio_ms += ms_n

                elapsed = max(0.1, time.time() - t_synth0)
                tot_done = manifest["ok"] + manifest["fail"]
                rate = session_done / elapsed
                part_rate = (ok_n + fail_n) / max(0.1, ch_wall)
                rtf = (session_audio_ms / 1000.0) / elapsed
                part_rtf = (ms_n / 1000.0) / max(0.1, ch_wall)
                rem_items = max(0, len(items) - tot_done)
                eta_min = rem_items / max(rate, 0.01) / 60.0
                pct = 100.0 * tot_done / max(1, len(items))
                telem = _gpu_telemetry_str()

                manifest["rate_lines_s"] = round(rate, 2)
                manifest["rtf"] = round(rtf, 2)
                manifest["eta_min"] = round(eta_min, 1)
                manifest["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                _atomic_write_json(prog_path, manifest)

                print(
                    f"[autodl-progress] part={part_idx+1}/{manifest['total_parts']} "
                    f"done={tot_done}/{len(items)} ({pct:.1f}%) ok={manifest['ok']} fail={manifest['fail']} | "
                    f"part={part_rate:.2f} l/s ({part_rtf:.1f}x RTF, {ch_wall:.1f}s) | "
                    f"avg={rate:.2f} l/s ({rtf:.1f}x RTF) | ETA={eta_min:.1f}m | {telem}",
                    flush=True,
                )
        finally:
            _kill_servers(work_link)

        manifest["done"] = True
        manifest["synth_elapsed_s"] = round(time.time() - t_synth0, 2)
        manifest["total_elapsed_s"] = round(time.time() - T_START, 2)
        _atomic_write_json(prog_path, manifest)
        _atomic_write_json(done_path, manifest)
        print("RPGV_AUTODL_DONE=" + json.dumps(manifest, ensure_ascii=False), flush=True)
    finally:
        _remove_pidfile(base_dir)


if __name__ == "__main__":
    main()
