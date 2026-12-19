"""Local NVIDIA GPU and external self-hosted Irodori-TTS-Server lifecycle manager.

Allows users with a capable local GPU (12GB+ VRAM: RTX 3060 12GB / 3090 / 4080 / 4090 / 5090, etc.)
or an existing LAN/Docker/RunPod/Vast.ai Irodori-TTS-Server instance to run Stage 4 (Cast auditioning)
and Stage 5 (Batch synthesis) with zero Google Colab dependency.
"""

from __future__ import annotations

import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Literal
from urllib.parse import urlparse

import httpx

from rpgv.config import COLAB_DIR, DEFAULT_CLOUD_STATE_PATH, ROOT_DIR, TOOLS_DIR, CloudState

DEFAULT_LOCAL_SERVER_DIR = TOOLS_DIR / "Irodori-TTS-Server"
LOCAL_TTS_PID_PATH = ROOT_DIR / ".local_tts.pid"
LOCAL_TTS_LOG_PATH = ROOT_DIR / ".local_tts.log"
IRODORI_SERVER_REPO = "https://github.com/Aratako/Irodori-TTS-Server.git"

MODE_CHECKPOINTS: dict[str, str] = {
    "cast": "Aratako/Irodori-TTS-v5-Small",
    "full": "Aratako/Irodori-TTS-v5-Small",
    "synth": "Aratako/Irodori-TTS-v5-Small-MF",
}


def recommend_local_profile(vram_mb: int) -> dict[str, Any]:
    """Return tuned batch/concurrency settings for a local NVIDIA GPU based on VRAM."""
    if vram_mb >= 46000:
        return {
            "tier": "ultra-48g+",
            "max_batch": 32,
            "synth_concurrency": 64,
            "cast_concurrency": 12,
            "precision": "bf16",
        }
    if vram_mb >= 22000:
        return {
            "tier": "high-24g",
            "max_batch": 12,
            "synth_concurrency": 24,
            "cast_concurrency": 8,
            "precision": "bf16",
        }
    if vram_mb >= 15000:
        return {
            "tier": "mid-16g",
            "max_batch": 6,
            "synth_concurrency": 12,
            "cast_concurrency": 4,
            "precision": "bf16",
        }
    if vram_mb >= 10000:
        return {
            "tier": "entry-12g",
            "max_batch": 3,
            "synth_concurrency": 6,
            "cast_concurrency": 2,
            "precision": "bf16",
        }
    return {
        "tier": "low-vram",
        "max_batch": 1,
        "synth_concurrency": 2,
        "cast_concurrency": 1,
        "precision": "bf16",
    }


def detect_local_gpu(server_dir: Path | None = None) -> dict[str, Any]:
    """Probe local NVIDIA GPUs via `nvidia-smi` and report installation & profile info."""
    sdir = Path(server_dir) if server_dir else DEFAULT_LOCAL_SERVER_DIR
    gpus: list[dict[str, Any]] = []
    error = ""
    nvsmi = shutil.which("nvidia-smi")
    if nvsmi:
        try:
            res = subprocess.run(
                [nvsmi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                check=False,
            )
            if res.returncode == 0:
                for line in res.stdout.splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 2:
                        try:
                            vram = int(float(parts[1]))
                        except ValueError:
                            vram = 0
                        gpus.append({"name": parts[0], "vram_mb": vram})
            else:
                error = (res.stderr or res.stdout or "").strip()
        except Exception as exc:
            error = str(exc)
    else:
        error = "nvidia-smi not found"

    primary = max(gpus, key=lambda g: g["vram_mb"]) if gpus else None
    vram_mb = int(primary["vram_mb"]) if primary else 0
    installed = (sdir / "pyproject.toml").exists() or (sdir / "irodori_openai_tts").exists()
    return {
        "available": bool(gpus),
        "primary_name": primary["name"] if primary else "",
        "vram_mb": vram_mb,
        "vram_gb": round(vram_mb / 1024.0, 1) if vram_mb else 0.0,
        "sufficient_vram": vram_mb >= 10000,
        "gpus": gpus,
        "recommended": recommend_local_profile(vram_mb),
        "server_installed": installed,
        "server_dir": str(sdir),
        "uv_available": bool(shutil.which("uv")),
        "git_available": bool(shutil.which("git")),
        "error": error,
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


def _is_loopback_url(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").strip().lower()
    except Exception:
        return False
    return host in ("127.0.0.1", "localhost", "::1", "0.0.0.0")


def _save_state(state: CloudState, path: Path = DEFAULT_CLOUD_STATE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = state.model_dump_json(indent=2).encode("utf-8")
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    os.replace(tmp_path, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _load_state(path: Path = DEFAULT_CLOUD_STATE_PATH) -> CloudState | None:
    if not path.exists():
        return None
    try:
        return CloudState.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def is_local_process_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            res = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            return str(pid) in (res.stdout or "")
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _read_process_cmdline(pid: int) -> str | None:
    """Return best-effort command line for `pid`, or None if unavailable."""
    if pid <= 0:
        return None
    if os.name == "nt":
        try:
            res = subprocess.run(
                [
                    "pwsh",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Process -Filter \"ProcessId = $env:RPGV_CHECK_PID\" "
                    "-ErrorAction SilentlyContinue).CommandLine",
                ],
                env={**os.environ, "RPGV_CHECK_PID": str(int(pid))},
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=8,
                check=False,
            )
            if res.returncode == 0:
                txt = (res.stdout or "").strip()
                return txt if txt else None
        except Exception:
            return None
        return None
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        return raw.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip() or None
    except Exception:
        return None


_TTS_CMDLINE_HINTS = ("irodori", "fast_runtime_patch", "irodori_openai_tts")


def _pid_matches_tts_server(pid: int, *, expected_port: int | None = None) -> bool:
    """Verify `pid` is alive and appears to belong to our managed Irodori-TTS-Server."""
    if not is_local_process_alive(pid):
        return False
    cmdline = _read_process_cmdline(pid)
    if cmdline is None:
        # Process exited or cmdline inaccessible; refuse blind kill on unrelated PID.
        return False
    low = cmdline.lower()
    if any(h in low for h in _TTS_CMDLINE_HINTS):
        return True
    if expected_port and f"--port {int(expected_port)}" in low:
        return True
    return False


def _terminate_pid(pid: int, *, verify_identity: bool = True, expected_port: int | None = None, wait_timeout: float = 5.0) -> bool:
    if pid <= 0 or pid == os.getpid():
        return False
    if not is_local_process_alive(pid):
        return False
    if verify_identity and not _pid_matches_tts_server(pid, expected_port=expected_port):
        return False
    if os.name == "nt":
        res = subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            capture_output=True,
            timeout=15,
            check=False,
        )
        return res.returncode == 0
    pgid: int | None = None
    try:
        pgid = os.getpgid(pid)
    except OSError:
        pgid = None
    try:
        if pgid is not None:
            os.killpg(pgid, signal.SIGTERM)
        else:
            os.kill(pid, signal.SIGTERM)
    except OSError:
        return False

    deadline = time.monotonic() + max(0.5, float(wait_timeout))
    while time.monotonic() < deadline:
        if not is_local_process_alive(pid):
            return True
        time.sleep(0.1)

    try:
        if pgid is not None:
            os.killpg(pgid, signal.SIGKILL)
        else:
            os.kill(pid, signal.SIGKILL)
    except OSError:
        pass
    time.sleep(0.1)
    return not is_local_process_alive(pid)


def install_local_tts_server(
    server_dir: Path | None = None,
    *,
    update: bool = False,
    log_fn: Callable[[str], None] | None = None,
) -> Path:
    """Clone and install Aratako/Irodori-TTS-Server locally using `git` and `uv sync`."""
    sdir = Path(server_dir) if server_dir else DEFAULT_LOCAL_SERVER_DIR
    git_bin = shutil.which("git")
    uv_bin = shutil.which("uv")
    if not git_bin:
        raise RuntimeError("`git` is required to install Irodori-TTS-Server locally.")
    if not uv_bin:
        raise RuntimeError("`uv` is required to install Irodori-TTS-Server (https://docs.astral.sh/uv/).")

    def _emit(msg: str) -> None:
        if log_fn:
            log_fn(msg)
        else:
            print(msg, file=sys.stderr, flush=True)

    sdir.parent.mkdir(parents=True, exist_ok=True)
    if not sdir.exists():
        _emit(f"[local-tts] Cloning {IRODORI_SERVER_REPO} -> {sdir}...")
        subprocess.run([git_bin, "clone", "--depth", "1", IRODORI_SERVER_REPO, str(sdir)], check=True)
    elif update:
        _emit(f"[local-tts] Updating existing {sdir}...")
        subprocess.run([git_bin, "-C", str(sdir), "pull", "--ff-only"], check=False)

    _emit(f"[local-tts] Installing Python/CUDA dependencies via `uv sync` in {sdir}...")
    subprocess.run([uv_bin, "sync"], cwd=str(sdir), check=True)
    _emit("[local-tts] Installation complete.")
    return sdir


def check_tts_health(url: str, *, api_key: str = "", timeout: float = 5.0) -> dict[str, Any] | None:
    """Return JSON payload from GET /health if reachable, else None."""
    base = url.rstrip("/")
    is_local = _is_loopback_url(base)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        try:
            resp = httpx.get(
                f"{base}/health",
                headers=headers,
                timeout=timeout,
                trust_env=not is_local,
            )
        except httpx.InvalidURL:
            if is_local:
                return None
            resp = httpx.get(
                f"{base}/health",
                headers=headers,
                timeout=timeout,
                trust_env=False,
            )
        if resp.status_code == 200:
            try:
                return resp.json()
            except Exception:
                return {"status": "ok"}
    except Exception:
        return None
    return None


def connect_external_tts(
    url: str,
    *,
    api_key: str = "",
    mode: Literal["cast", "synth", "full"] = "synth",
    gpu_label: str = "external-gpu",
    state_path: Path = DEFAULT_CLOUD_STATE_PATH,
) -> CloudState:
    """Verify and save an already-running local, LAN, Docker, or remote Irodori-TTS-Server."""
    clean_url = url.strip().rstrip("/")
    if not clean_url.startswith(("http://", "https://")):
        clean_url = f"http://{clean_url}"
    health = check_tts_health(clean_url, api_key=api_key, timeout=10.0)
    if health is None:
        raise RuntimeError(
            f"TTS server at {clean_url}/health did not respond with HTTP 200. "
            "Check that Irodori-TTS-Server is running and reachable."
        )
    ckpt = str(health.get("checkpoint") or health.get("model") or MODE_CHECKPOINTS.get(mode, "v5-Small-MF"))
    state = CloudState(
        session="external-tts",
        gpu=gpu_label,
        mode=mode,
        url=clean_url,
        api_key=api_key.strip(),
        checkpoint=ckpt,
        backend="external",
        pid=0,
    )
    _save_state(state, state_path)
    return state


def start_local_tts_server(
    *,
    mode: Literal["cast", "synth", "full"] = "synth",
    host: str = "127.0.0.1",
    port: int = 8088,
    max_batch: int = 0,
    precision: str = "bf16",
    model_path: str = "",
    codec_path: str = "",
    hf_token: str = "",
    server_dir: Path | None = None,
    startup_timeout: int = 240,
    state_path: Path = DEFAULT_CLOUD_STATE_PATH,
    log_fn: Callable[[str], None] | None = None,
) -> CloudState:
    """Start a managed local Irodori-TTS-Server on the user's own NVIDIA GPU."""
    sdir = Path(server_dir) if server_dir else DEFAULT_LOCAL_SERVER_DIR
    if not (sdir / "pyproject.toml").exists() and not (sdir / "irodori_openai_tts").exists():
        raise FileNotFoundError(
            f"Local Irodori-TTS-Server not found at {sdir}. Run `rpgv local install` first."
        )
    uv_bin = shutil.which("uv")
    if not uv_bin:
        raise RuntimeError("`uv` not found in PATH. Install uv from https://docs.astral.sh/uv/ first.")

    def _emit(msg: str) -> None:
        if log_fn:
            log_fn(msg)
        else:
            print(msg, file=sys.stderr, flush=True)

    # Stop any previous managed local server cleanly
    stop_local_tts_server(state_path=state_path, only_if_local=True)

    hw = detect_local_gpu(sdir)
    gpu_name = hw["primary_name"] or "Local-GPU"
    rec = hw["recommended"]
    eff_batch = max_batch if max_batch > 0 else int(rec["max_batch"])
    if mode != "synth":
        eff_batch = min(eff_batch, 4)

    api_key = secrets.token_hex(24)
    voices_dir = Path(tempfile.gettempdir()) / "rpgv_local_tts_voices"
    voices_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    tok = (hf_token or _read_dotenv_hf_token()).strip()
    if tok:
        env["HF_TOKEN"] = tok
        env["HUGGING_FACE_HUB_TOKEN"] = tok

    env["IRODORI_HOST"] = host
    env["IRODORI_PORT"] = str(port)
    env["IRODORI_API_KEY"] = api_key
    if model_path.strip():
        env["IRODORI_CHECKPOINT"] = model_path.strip()
        env.pop("IRODORI_HF_CHECKPOINT", None)
        ckpt_label = Path(model_path.strip()).name
    else:
        hf_ckpt = MODE_CHECKPOINTS.get(mode, MODE_CHECKPOINTS["synth"])
        env["IRODORI_HF_CHECKPOINT"] = hf_ckpt
        env.pop("IRODORI_CHECKPOINT", None)
        ckpt_label = hf_ckpt

    env["IRODORI_CODEC_REPO"] = codec_path.strip() or "Aratako/Semantic-DACVAE-Japanese-32dim"
    # Auto-enable fp16 DiT on Turing (sm_75: T4 / RTX 20xx / GTX 16xx) where bf16 lacks hardware Tensor Cores
    gpu_upper = gpu_name.upper()
    is_turing = any(tok in gpu_upper for tok in ("T4", "RTX 20", "GTX 16", "QUADRO RTX", "TITAN RTX"))
    req_prec = (precision or "").strip().lower()
    use_model_fp16 = (req_prec == "fp16") or (mode == "synth" and is_turing and req_prec in ("", "bf16", "auto"))
    patch_script = COLAB_DIR / "fast_runtime_patch.py"
    use_patch = patch_script.exists()
    env["IRODORI_MODEL_PRECISION"] = "fp32" if (use_model_fp16 and use_patch) else (req_prec if req_prec in ("fp32", "bf16") else "bf16")
    env["IRODORI_MODEL_FP16"] = "1" if (use_model_fp16 and use_patch) else "0"
    env["IRODORI_CODEC_PRECISION"] = "fp32"
    env["IRODORI_CODEC_FP16"] = "1" if (mode == "synth" and use_patch) else "0"
    env["IRODORI_FAST_RUNTIME"] = "1" if use_patch else "0"
    env["IRODORI_FAST_BATCH_DP"] = "1"
    env["IRODORI_FAST_REUSE_COND"] = "1"
    env["IRODORI_FAST_BATCH_DECODE"] = "0"
    env["IRODORI_REF_PAD_BUCKET"] = "128"
    env["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "1"
    env["NVIDIA_TF32_OVERRIDE"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["IRODORI_PRELOAD"] = "true"
    env["IRODORI_VOICES_DIR"] = str(voices_dir)
    env["IRODORI_ALLOW_NO_REF_VOICE"] = "true"
    env["IRODORI_MAX_BATCH_SIZE"] = str(max(1, eff_batch))
    env["IRODORI_BATCH_WAIT_MS"] = "25"
    env["IRODORI_EMPTY_CACHE_INTERVAL"] = "400"
    env["IRODORI_MAX_CONCURRENT_SYNTHESIS"] = "1"
    env["IRODORI_DEFAULT_RESPONSE_FORMAT"] = "flac"

    entry_args = [str(patch_script)] if use_patch else ["-m", "irodori_openai_tts"]
    cmd = [
        uv_bin,
        "run",
        "--no-sync",
        "python",
        *entry_args,
        "--host",
        host,
        "--port",
        str(port),
    ]
    _emit(f"[local-tts] Launching on {gpu_name} (mode={mode}, ckpt={ckpt_label}, batch={eff_batch}, port={port})...")

    log_f = LOCAL_TTS_LOG_PATH.open("wb")
    popen_kwargs: dict[str, Any] = {
        "cwd": str(sdir),
        "env": env,
        "stdout": log_f,
        "stderr": subprocess.STDOUT,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
    else:
        popen_kwargs["start_new_session"] = True

    proc: subprocess.Popen[Any] | None = None
    ready = False
    url = f"http://{host}:{port}"
    try:
        proc = subprocess.Popen(cmd, **popen_kwargs)
        LOCAL_TTS_PID_PATH.write_text(str(proc.pid), encoding="utf-8")

        deadline = time.monotonic() + max(15, startup_timeout)
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                log_f.flush()
                tail = LOCAL_TTS_LOG_PATH.read_text(encoding="utf-8", errors="replace")[-1500:]
                raise RuntimeError(
                    f"Local Irodori-TTS-Server exited early with code {proc.returncode}.\nLog tail:\n{tail}"
                )
            if check_tts_health(url, api_key=api_key, timeout=2.5) is not None:
                ready = True
                break
            time.sleep(2.0)

        if not ready:
            tail = LOCAL_TTS_LOG_PATH.read_text(encoding="utf-8", errors="replace")[-1500:]
            raise TimeoutError(
                f"Local Irodori-TTS-Server did not become healthy within {startup_timeout}s.\nLog tail:\n{tail}"
            )
    finally:
        log_f.close()
        if not ready:
            if proc is not None and proc.poll() is None:
                _terminate_pid(proc.pid, verify_identity=False, expected_port=port)
            LOCAL_TTS_PID_PATH.unlink(missing_ok=True)

    state = CloudState(
        session="local-gpu",
        gpu=gpu_name,
        mode=mode,
        url=url,
        api_key=api_key,
        checkpoint=ckpt_label,
        backend="local",
        pid=proc.pid,
    )
    _save_state(state, state_path)
    _emit(f"[local-tts] Ready at {url} (PID={proc.pid}, gpu={gpu_name}, batch={eff_batch}).")
    return state


def stop_local_tts_server(
    *,
    state_path: Path = DEFAULT_CLOUD_STATE_PATH,
    only_if_local: bool = False,
) -> dict[str, Any]:
    """Stop managed local Irodori-TTS-Server process (or disconnect external server)."""
    st = _load_state(state_path)
    if only_if_local and st and st.backend != "local":
        return {"stopped": False, "reason": f"active backend is {st.backend}"}

    killed_pid = 0
    pid_candidates: list[int] = []
    if st and st.backend == "local" and st.pid > 0:
        pid_candidates.append(st.pid)
    if LOCAL_TTS_PID_PATH.exists():
        txt = LOCAL_TTS_PID_PATH.read_text(encoding="utf-8", errors="ignore").strip()
        if txt.isdigit() and int(txt) not in pid_candidates:
            pid_candidates.append(int(txt))

    expected_port: int | None = None
    if st and st.url:
        try:
            expected_port = urlparse(st.url).port
        except Exception:
            expected_port = None

    for pid in pid_candidates:
        if _terminate_pid(pid, verify_identity=True, expected_port=expected_port):
            killed_pid = pid

    LOCAL_TTS_PID_PATH.unlink(missing_ok=True)
    if st is None or not only_if_local or st.backend in ("local", "external"):
        state_path.unlink(missing_ok=True)

    return {
        "stopped": True,
        "killed_pid": killed_pid,
        "backend": st.backend if st else "local",
    }
