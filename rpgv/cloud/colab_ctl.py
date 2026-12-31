"""Local controller wrapping the `colab` CLI for CPU model caching and L4 TTS server lifecycle."""

from __future__ import annotations

import atexit
import json
import os
import queue as _queue
import re
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Literal

import httpx

from rpgv.config import COLAB_DIR, DEFAULT_CLOUD_STATE_PATH, ROOT_DIR, CloudState

# Tuned per-accelerator profiles for Irodori-TTS v5-Small (cast) & v5-Small-MF (synth)
# Multi-instance loopback (`server_instances`) eliminates Python/DACVAE CPU bubbles on 40GB-96GB GPUs.
GPU_PROFILES: dict[str, dict[str, Any]] = {
    # NVIDIA RTX PRO 6000 Blackwell Server Edition (96GB GDDR7, cu128 native) — Colab's strongest eligible GPU
    "G4": {
        "colab_gpu": "G4",
        "high_mem": False,
        "max_batch": 32,
        "server_instances": 8,
        "instance_batch": 32,
        "batch_wait_ms": 20,
        "empty_cache_interval": 400,
        "synth_concurrency": 256,
        "cast_concurrency": 12,
        "chunk_size": 1200,
        "ffmpeg_workers": 12,
        "dl_workers": 8,
        "micro_part_lines": 120,
        "codec_precision": "fp16",
        "fast_runtime": True,
        "fast_batch_decode": True,
        "ref_pad_bucket": 128,
        "new_timeout": 180,
    },
    # NVIDIA A100 80GB SXM4 (80GB HBM2e, Colab `--gpu A100 --high-mem`)
    # Empirically tuned on 600-line controlled sweep: 8x32 + fast_batch_decode=1 (+24% vs 4x16, 39.9GB VRAM, 0 fail)
    "A100-80GB": {
        "colab_gpu": "A100",
        "high_mem": True,
        "max_batch": 32,
        "server_instances": 8,
        "instance_batch": 32,
        "batch_wait_ms": 20,
        "empty_cache_interval": 400,
        "synth_concurrency": 256,
        "cast_concurrency": 12,
        "chunk_size": 1000,
        "ffmpeg_workers": 12,
        "dl_workers": 8,
        "micro_part_lines": 120,
        "codec_precision": "fp16",
        "fast_runtime": True,
        "fast_batch_decode": True,
        "ref_pad_bucket": 128,
        "new_timeout": 300,
    },
    # NVIDIA A100 40GB SXM4 (40GB HBM2e, Colab `--gpu A100` Standard)
    # Empirically tuned: 4x32 + fast_batch_decode=1 (~20-24GB VRAM, +12-18% vs 4x16, low CPU load)
    "A100-40GB": {
        "colab_gpu": "A100",
        "high_mem": False,
        "max_batch": 32,
        "server_instances": 4,
        "instance_batch": 32,
        "batch_wait_ms": 20,
        "empty_cache_interval": 400,
        "synth_concurrency": 160,
        "cast_concurrency": 8,
        "chunk_size": 800,
        "ffmpeg_workers": 10,
        "dl_workers": 6,
        "micro_part_lines": 100,
        "codec_precision": "fp16",
        "fast_runtime": True,
        "fast_batch_decode": True,
        "ref_pad_bucket": 128,
        "new_timeout": 300,
    },
    # Backwards-compatible alias for A100 40GB Standard
    "A100": {
        "colab_gpu": "A100",
        "high_mem": False,
        "max_batch": 32,
        "server_instances": 4,
        "instance_batch": 32,
        "batch_wait_ms": 20,
        "empty_cache_interval": 400,
        "synth_concurrency": 160,
        "cast_concurrency": 8,
        "chunk_size": 800,
        "ffmpeg_workers": 10,
        "dl_workers": 6,
        "micro_part_lines": 100,
        "codec_precision": "fp16",
        "fast_runtime": True,
        "fast_batch_decode": True,
        "ref_pad_bucket": 128,
        "new_timeout": 300,
    },
    # NVIDIA L4 (24GB GDDR6) — empirically tuned Pareto-optimal profile (6.58 lines/s GPU, 38x RTF, 13.3GB VRAM, 60dB fp16 DACVAE)
    "L4": {
        "colab_gpu": "L4",
        "high_mem": False,
        "max_batch": 12,
        "server_instances": 3,
        "instance_batch": 12,
        "batch_wait_ms": 25,
        "empty_cache_interval": 400,
        "synth_concurrency": 64,
        "cast_concurrency": 8,
        "chunk_size": 800,
        "ffmpeg_workers": 10,
        "dl_workers": 6,
        "micro_part_lines": 100,
        "codec_precision": "fp16",
        "fast_runtime": True,
        "ref_pad_bucket": 128,
        "new_timeout": 240,
    },
    # NVIDIA T4 (16GB, Turing sm_75 — no native bf16 Tensor Cores; fp16 DiT + fp16 DACVAE unlocks 65 TFLOPS)
    "T4": {
        "colab_gpu": "T4",
        "high_mem": False,
        "max_batch": 12,
        "server_instances": 2,
        "instance_batch": 12,
        "batch_wait_ms": 25,
        "empty_cache_interval": 400,
        "synth_concurrency": 32,
        "cast_concurrency": 4,
        "chunk_size": 500,
        "ffmpeg_workers": 4,
        "dl_workers": 4,
        "micro_part_lines": 100,
        "model_fp16": True,
        "codec_precision": "fp16",
        "fast_runtime": True,
        "ref_pad_bucket": 128,
        "new_timeout": 180,
    },
}

_GPU_ALIASES: dict[str, str] = {
    "A100-80GB": "A100-80GB",
    "A100_80GB": "A100-80GB",
    "A100-80G": "A100-80GB",
    "A100_80G": "A100-80GB",
    "A10080GB": "A100-80GB",
    "A10080": "A100-80GB",
    "A100-HIGHMEM": "A100-80GB",
    "A100-40GB": "A100-40GB",
    "A100_40GB": "A100-40GB",
    "A100-40G": "A100-40GB",
    "A100_40G": "A100-40GB",
    "A10040GB": "A100-40GB",
    "A10040": "A100-40GB",
    "A100": "A100",
    "G4": "G4",
    "L4": "L4",
    "T4": "T4",
}


def normalize_gpu_key(gpu: str) -> str:
    raw = gpu.strip().upper().replace(" ", "-")
    return _GPU_ALIASES.get(raw, raw)


def get_gpu_profile(gpu: str) -> dict[str, Any]:
    key = normalize_gpu_key(gpu)
    return dict(GPU_PROFILES.get(key, GPU_PROFILES["L4"]))


def session_state_path(session: str) -> Path:
    safe = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in session.strip()) or "default"
    return DEFAULT_CLOUD_STATE_PATH.parent / f".cloud_state_{safe}.json"


class ColabFastFailError(RuntimeError):
    """Raised when Colab /tun/m/assign immediately rejects allocation (HTTP 503, 412, or ineligible GPU)."""


class ColabRateLimitError(ColabFastFailError):
    """Raised when Colab returns HTTP 429 rate limiting during provisioning."""


_SSH_TUNNELS: dict[str, tuple[subprocess.Popen[Any], int]] = {}


def _cleanup_all_ssh_tunnels() -> None:
    for sess in list(_SSH_TUNNELS.keys()):
        _stop_ssh_tunnel(sess)


atexit.register(_cleanup_all_ssh_tunnels)


def _pick_free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ensure_ephemeral_ssh_key() -> tuple[Path, Path]:
    """Ensure a dedicated passwordless ed25519 keypair exists inside gitignored workspaces/ for Colab SSH."""
    key_priv = DEFAULT_CLOUD_STATE_PATH.parent / ".colab_ssh_ed25519"
    key_pub = DEFAULT_CLOUD_STATE_PATH.parent / ".colab_ssh_ed25519.pub"
    key_priv.parent.mkdir(parents=True, exist_ok=True)
    if key_priv.exists() and key_pub.exists():
        return key_priv, key_pub
    keygen = shutil.which("ssh-keygen")
    if not keygen:
        raise RuntimeError("`ssh-keygen` not found in PATH.")
    if key_priv.exists():
        key_priv.unlink(missing_ok=True)
    if key_pub.exists():
        key_pub.unlink(missing_ok=True)
    subprocess.run(
        [keygen, "-t", "ed25519", "-N", "", "-f", str(key_priv), "-C", "rpgmaker-voice-colab", "-q"],
        check=True,
    )
    return key_priv, key_pub


def _stop_ssh_tunnel(session: str) -> None:
    entry = _SSH_TUNNELS.pop(session, None)
    if not entry:
        return
    proc, _ = entry
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
    except Exception:
        pass


_SAFE_SESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _validate_session_name(session: str) -> str:
    s = (session or "").strip()
    if not _SAFE_SESSION_RE.fullmatch(s) or ".." in s:
        raise ValueError(f"Invalid Colab session name: {session!r}")
    return s


def _quote_proxy_arg(arg: str) -> str:
    if os.name == "nt":
        # OpenSSH on Windows parses ProxyCommand via CreateProcess/cmd rules.
        return subprocess.list2cmdline([arg])
    return shlex.quote(arg)


def _start_ssh_tunnel(session: str, remote_port: int = 8088, timeout_sec: float = 35.0) -> str:
    """Open a local TCP port forward to Colab via `ssh` + `colab ssh --proxy-mode` (zero Cloudflare 429s)."""
    session = _validate_session_name(session)
    existing = _SSH_TUNNELS.get(session)
    if existing:
        proc, lport = existing
        if proc.poll() is None:
            try:
                r = httpx.get(f"http://127.0.0.1:{lport}/health", timeout=4.0, trust_env=False)
                if r.status_code == 200 and r.text.strip().startswith("{"):
                    print(f"[ok] Reusing live Colab SSH tunnel -> http://127.0.0.1:{lport}", file=sys.stderr, flush=True)
                    return f"http://127.0.0.1:{lport}"
            except Exception:
                pass
        _stop_ssh_tunnel(session)

    ssh_bin = shutil.which("ssh")
    if not ssh_bin:
        raise RuntimeError("`ssh` binary not found in PATH.")
    colab_bin = _require_colab()
    key_priv, key_pub = _ensure_ephemeral_ssh_key()
    local_port = _pick_free_local_port()

    colab_fwd = str(colab_bin).replace("\\", "/")
    pub_fwd = str(key_pub).replace("\\", "/")
    proxy_cmd = " ".join(
        [
            _quote_proxy_arg(colab_fwd),
            "ssh",
            "--proxy-mode",
            "-s",
            _quote_proxy_arg(session),
            "-i",
            _quote_proxy_arg(pub_fwd),
        ]
    )
    null_hosts = "NUL" if os.name == "nt" else "/dev/null"

    cmd = [
        ssh_bin,
        "-N",
        "-T",
        "-i",
        str(key_priv),
        "-o",
        "BatchMode=yes",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        f"UserKnownHostsFile={null_hosts}",
        "-o",
        "ServerAliveInterval=25",
        "-o",
        "ServerAliveCountMax=6",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        f"ProxyCommand={proxy_cmd}",
        "-L",
        f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}",
        "root@colab",
    ]
    print(f"=== Opening direct Colab SSH tunnel 127.0.0.1:{local_port} -> {session}:127.0.0.1:{remote_port} ===", file=sys.stderr, flush=True)
    proc = subprocess.Popen(
        cmd,
        env=_colab_env(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    _SSH_TUNNELS[session] = (proc, local_port)

    deadline = time.monotonic() + timeout_sec
    url = f"http://127.0.0.1:{local_port}"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=3)
            _SSH_TUNNELS.pop(session, None)
            raise RuntimeError(
                f"Colab SSH tunnel exited early (rc={proc.returncode}): {(err or out or '').strip()[-600:]}"
            )
        try:
            r = httpx.get(f"{url}/health", timeout=3.0, trust_env=False)
            if r.status_code == 200 and r.text.strip().startswith("{"):
                print(f"[ok] Direct Colab SSH tunnel ready: {url}", file=sys.stderr, flush=True)
                return url
        except Exception:
            pass
        time.sleep(1.0)

    _stop_ssh_tunnel(session)
    raise RuntimeError(f"Timed out waiting {timeout_sec:.0f}s for Colab SSH tunnel at {url}/health.")


def _load_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    env_file = ROOT_DIR / ".env"
    if env_file.exists():
        for raw in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if line.startswith("HF_TOKEN="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def _require_colab() -> str:
    exe = shutil.which("colab")
    if not exe:
        raise RuntimeError("`colab` CLI not found in PATH. Check your Google Colab CLI setup.")
    return exe


def _colab_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    # On Windows, Python urllib3/websockets reads bare `host:port` from the registry as
    # `https://host:port` (TLS-in-TLS -> SSLEOFError). Normalize to explicit `http://` when unset.
    if os.name == "nt" and not (env.get("HTTPS_PROXY") or env.get("https_proxy")):
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Internet Settings",
            ) as k:
                enabled, _ = winreg.QueryValueEx(k, "ProxyEnable")
                server, _ = winreg.QueryValueEx(k, "ProxyServer")
                if int(enabled) == 1 and isinstance(server, str) and server.strip():
                    raw = server.strip()
                    if "=" not in raw:
                        proxy_url = raw if "://" in raw else f"http://{raw}"
                        for var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
                            env.setdefault(var, proxy_url)
        except Exception:
            pass
    return env


def _run_colab(
    args: list[str],
    *,
    capture: bool = False,
    check: bool = True,
    input_text: str | None = None,
    timeout: int | None = None,
) -> subprocess.CompletedProcess[str]:
    colab = _require_colab()
    return subprocess.run(
        [colab, *args],
        env=_colab_env(),
        input=input_text,
        capture_output=capture,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=check,
    )


_RETRYABLE_EXEC_PATTERNS = (
    "connection was lost",
    "connectionclosed",
    "timeout waiting for output",
    "timeouterror",
    "websocket",
    "remotedisconnected",
    "timed out",
    "broken pipe",
)


def _exec_with_retry(
    session: str,
    script_path: Path,
    *,
    exec_timeout: int = 360,
    wall_timeout: int = 420,
    capture: bool = False,
    max_retries: int = 2,
) -> subprocess.CompletedProcess[str]:
    """Run `colab exec -f <script>` with automatic `restart-kernel` retry on transient WebSocket/silence drops."""
    cmd = ["exec", "-s", session, "--timeout", str(exec_timeout), "-f", str(script_path)]
    last_res: subprocess.CompletedProcess[str] | None = None
    for attempt in range(max_retries + 1):
        try:
            # Always capture internally so retryable patterns (Connection was lost / TimeoutError) are detected even when capture=False
            res = _run_colab(cmd, capture=True, check=False, timeout=wall_timeout)
            if res.returncode == 0:
                if not capture:
                    if res.stdout:
                        print(res.stdout, file=sys.stderr, flush=True)
                    if res.stderr:
                        print(res.stderr, file=sys.stderr, flush=True)
                return res
            last_res = res
            combined = ((res.stdout or "") + "\n" + (res.stderr or "")).lower()
            retryable = any(p in combined for p in _RETRYABLE_EXEC_PATTERNS)
            if not retryable or attempt >= max_retries:
                if res.stdout:
                    print(res.stdout, file=sys.stderr, flush=True)
                if res.stderr:
                    print(res.stderr, file=sys.stderr, flush=True)
                raise subprocess.CalledProcessError(res.returncode, cmd, res.stdout, res.stderr)
        except subprocess.TimeoutExpired:
            if attempt >= max_retries:
                raise
        print(
            f"[warn] Colab kernel connection/timeout hiccup on '{session}' "
            f"(attempt {attempt + 1}/{max_retries + 1}); restarting kernel and retrying...",
            file=sys.stderr,
            flush=True,
        )
        _run_colab(["restart-kernel", "-s", session], check=False, timeout=45)
        time.sleep(3.0)

    assert last_res is not None
    raise subprocess.CalledProcessError(last_res.returncode, cmd, last_res.stdout, last_res.stderr)


def parse_server_banner(stdout: str) -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("RPGV_CLOUD_JSON="):
            return json.loads(line.split("=", 1)[1])
    raise RuntimeError(
        "Failed to find RPGV_CLOUD_JSON banner in Colab output. Last lines:\n"
        + "\n".join(stdout.splitlines()[-25:])
    )


def save_cloud_state(state: CloudState, path: Path = DEFAULT_CLOUD_STATE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = state.model_dump_json(indent=2).encode("utf-8")
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = os.open(str(tmp_path), flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    try:
        os.chmod(tmp_path, 0o600)
    except OSError:
        pass
    os.replace(tmp_path, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def load_cloud_state(path: Path = DEFAULT_CLOUD_STATE_PATH) -> CloudState | None:
    if not path.exists():
        return None
    return CloudState.model_validate_json(path.read_text(encoding="utf-8"))


def clear_cloud_state(path: Path = DEFAULT_CLOUD_STATE_PATH) -> None:
    if path.exists():
        path.unlink()


def cache_models_on_cpu(session: str = "rpgvoice-cpu", keep_session: bool = False) -> None:
    """Create a free CPU Colab session, mount Drive, cache all 3 HF repos, and stop the session."""
    print(f"=== [1/4] Creating free CPU Colab session '{session}' ===", file=sys.stderr, flush=True)
    _run_colab(["new", "-s", session])
    print("=== [2/4] Mounting Google Drive (complete browser prompt if shown) ===", file=sys.stderr, flush=True)
    _run_colab(["drivemount", "-s", session])
    print("=== [3/4] Downloading Irodori-TTS v5 models to MyDrive/Irodori-TTS/hf_cache ===", file=sys.stderr, flush=True)
    _run_colab(["exec", "-s", session, "--timeout", "0", "-f", str(COLAB_DIR / "cache_models_cpu.py")])
    if not keep_session:
        print(f"=== [4/4] Stopping CPU session '{session}' ===", file=sys.stderr, flush=True)
        _run_colab(["stop", "-s", session], check=False)


def list_colab_sessions() -> list[dict[str, str]]:
    """Parse active Colab sessions from `colab sessions` output."""
    import re

    res = _run_colab(["sessions"], capture=True, check=False, timeout=30)
    out = (res.stdout or "") + "\n" + (res.stderr or "")
    sessions: list[dict[str, str]] = []
    pat = re.compile(
        r"^\[([^\]]+)\]\s+(\S+)\s+\|\s+Hardware:\s+([^|]+?)\s+\|\s+Shape:\s+([^|]+?)\s+\|\s+Variant:\s+(.+)$"
    )
    for raw in out.splitlines():
        m = pat.match(raw.strip())
        if m:
            sessions.append(
                {
                    "session": m.group(1).strip(),
                    "runtime": m.group(2).strip(),
                    "hardware": m.group(3).strip().upper(),
                    "shape": m.group(4).strip(),
                    "variant": m.group(5).strip().upper(),
                }
            )
    return sessions


def _create_colab_session(
    session: str,
    gpu: str,
    *,
    timeout: int | None = None,
    high_mem: bool | None = None,
    assign_retries: int = 0,
) -> None:
    """Create a Colab GPU session with live stderr monitoring: waits up to `timeout` (e.g. 5 min for A100)
    during normal provisioning, with COLAB_CLI_ASSIGN_RETRIES=0 by default so HTTP 502/503/504/412/429
    fast-fail cleanly and immediately fall back to the next GPU in the chain."""
    key = normalize_gpu_key(gpu)
    prof = get_gpu_profile(key)
    colab_gpu = str(prof["colab_gpu"])
    use_high_mem = bool(prof["high_mem"]) if high_mem is None else bool(high_mem)
    wait_limit = int(timeout if timeout is not None else prof["new_timeout"])
    colab = _require_colab()
    cmd = [colab, "--logtostderr", "new", "-s", session, "--gpu", colab_gpu]
    if use_high_mem:
        cmd.append("--high-mem")

    env = _colab_env()
    env["COLAB_CLI_ASSIGN_RETRIES"] = str(max(0, int(assign_retries)))
    env["COLAB_CLI_RETRY_BACKOFF"] = "0" if assign_retries <= 0 else env.get("COLAB_CLI_RETRY_BACKOFF", "5")

    proc = subprocess.Popen(
        cmd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    line_q: _queue.Queue[str | None] = _queue.Queue()

    def _reader() -> None:
        assert proc.stdout is not None
        try:
            for raw in proc.stdout:
                line_q.put(raw)
        finally:
            line_q.put(None)

    threading.Thread(target=_reader, daemon=True).start()

    def _terminate_proc() -> None:
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        except Exception:
            pass

    deadline = time.monotonic() + wait_limit
    tail_lines: list[str] = []
    eof = False

    while not eof:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _terminate_proc()
            raise subprocess.TimeoutExpired(cmd, wait_limit, output="\n".join(tail_lines[-20:]))
        try:
            line = line_q.get(timeout=min(1.0, remaining))
        except _queue.Empty:
            if proc.poll() is not None:
                break
            continue
        if line is None:
            eof = True
            break
        s = line.rstrip("\r\n")
        if s:
            tail_lines.append(s)
            if len(tail_lines) > 80:
                tail_lines = tail_lines[-80:]
        # Echo concise user-facing lines without spamming full HTTP headers/HTML bodies
        if s.startswith("[colab]") or "WARNING -" in s or "ERROR -" in s or "Session READY" in s:
            print(s, file=sys.stderr, flush=True)

        # Fast-fail immediately on server 502/503/504 / 412 / 429 / Allocation refused
        s_low = s.lower()
        if "response: 429" in s_low or "error 429" in s_low or "too many requests" in s_low:
            _terminate_proc()
            raise ColabRateLimitError(f"Colab server returned HTTP 429 rate-limit for {key} (fast-failed).")
        if (
            "response: 503" in s_low
            or "error 503" in s_low
            or "service unavailable" in s_low
            or "response: 502" in s_low
            or "response: 504" in s_low
            or "bad gateway" in s_low
            or "gateway timeout" in s_low
        ):
            _terminate_proc()
            raise ColabFastFailError(f"Colab server returned HTTP 502/503/504 for {key} (fast-failed, fallback ready).")
        if (
            "allocation refused" in s_low
            or "response: 412" in s_low
            or "not eligible" in s_low
            or "cannot connect to gpu backend" in s_low
            or "out of capacity" in s_low
            or "usage limit" in s_low
        ):
            _terminate_proc()
            raise ColabFastFailError(f"Colab refused allocation for {key}: {s}")

    rc = proc.wait(timeout=10)
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd, output="\n".join(tail_lines[-25:]))


def start_gpu_server(
    *,
    mode: Literal["cast", "synth", "full"] = "synth",
    gpu: str = "L4",
    session: str = "rpgvoice-gpu",
    max_batch_size: int | None = None,
    new_timeout: int | None = None,
    high_mem: bool | None = None,
    reuse_session: bool = False,
    use_drive: bool = False,
    transport: Literal["auto", "ssh", "cloudflare", "loopback"] = "auto",
    state_path: Path = DEFAULT_CLOUD_STATE_PATH,
) -> CloudState:
    """Provision (or reuse) Colab GPU session, install server, and launch Irodori-TTS-Server (+ optional tunnel).

    By default (`use_drive=False`), skips Google Drive OAuth completely and pulls models directly to
    Colab's fast local NVMe SSD using HF_TOKEN (~15s on Colab 10Gbps network, 100% unattended).
    `transport='loopback'` binds 127.0.0.1:8088 inside Colab with zero tunnel overhead (ideal for `synth-remote`).
    `transport='auto'` prefers direct encrypted Colab SSH local port forwarding, falling back to Cloudflare Quick Tunnel.
    """
    gpu_key = normalize_gpu_key(gpu)
    prof = get_gpu_profile(gpu_key)
    eff_batch = int(max_batch_size if max_batch_size is not None else prof["max_batch"])
    use_hm = bool(prof["high_mem"]) if high_mem is None else bool(high_mem)

    if not reuse_session:
        eff_timeout = new_timeout if new_timeout is not None else int(prof["new_timeout"])
        hm_note = " --high-mem" if use_hm else ""
        print(
            f"=== [1/4] Creating Colab {gpu_key} ({prof['colab_gpu']}{hm_note}) session '{session}' "
            f"(timeout={eff_timeout}s, fast-fail on 503/412) ===",
            file=sys.stderr,
            flush=True,
        )
        _create_colab_session(session, gpu_key, timeout=eff_timeout, high_mem=use_hm)
        time.sleep(3.0)  # Let fresh Colab kernel WebSocket settle before first exec
        if use_drive:
            print("=== [2/4] Mounting Google Drive (read-only model cache) ===", file=sys.stderr, flush=True)
            _run_colab(["drivemount", "-s", session])
        else:
            print("=== [2/4] Skipping Google Drive mount (direct NVMe HF download, 0 OAuth clicks) ===", file=sys.stderr, flush=True)
        print("=== [3/4] Installing Irodori-TTS-Server & ffmpeg ===", file=sys.stderr, flush=True)
        _exec_with_retry(session, COLAB_DIR / "install_server.py", exec_timeout=300, wall_timeout=360)
    else:
        # Idempotent check: if adopting a freshly created VM before install finished, ensure server is installed
        print(f"=== [3/4] Verifying Irodori-TTS-Server installation on reused session '{session}' ===", file=sys.stderr, flush=True)
        _exec_with_retry(session, COLAB_DIR / "install_server.py", exec_timeout=300, wall_timeout=360)

    use_loopback = transport == "loopback"
    use_ssh = (not use_loopback) and (
        transport == "ssh" or (transport == "auto" and bool(shutil.which("ssh")) and bool(shutil.which("ssh-keygen")))
    )

    def _launch_remote(*, skip_tunnel: bool) -> dict[str, Any]:
        import tempfile
        eff_instances = int(prof.get("server_instances", 1)) if (use_loopback and mode == "synth") else 1
        eff_inst_batch = (
            int(prof.get("instance_batch", eff_batch))
            if (eff_instances > 1 and max_batch_size is None)
            else (int(prof.get("instance_batch", eff_batch)) if eff_instances > 1 else eff_batch)
        )
        use_fast_rt = bool(prof.get("fast_runtime", True))
        # Use fp16 DACVAE (60dB SNR vs fp32, ~1.8x faster) for batch synth, archival fp32 for cast/full
        eff_codec_prec = str(prof.get("codec_precision", "fp16")) if mode == "synth" else "fp32"
        patch_local = COLAB_DIR / "fast_runtime_patch.py"
        if use_fast_rt and patch_local.exists():
            try:
                _run_colab(
                    ["upload", "-s", session, str(patch_local), "/tmp/tts_work/fast_runtime_patch.py"],
                    check=True,
                    timeout=60,
                )
            except Exception as exc:
                print(f"[warn] Could not upload fast_runtime_patch.py ({exc}); falling back to stock server.", file=sys.stderr, flush=True)
                use_fast_rt = False
                eff_codec_prec = "fp32"
        cfg_payload = json.dumps({
            "mode": mode,
            "max_batch_size": eff_inst_batch,
            "num_instances": eff_instances,
            "batch_wait_ms": int(prof.get("batch_wait_ms", 25)),
            "empty_cache_interval": int(prof.get("empty_cache_interval", 400)),
            "codec_precision": eff_codec_prec,
            "model_fp16": bool(prof.get("model_fp16", False)) if mode == "synth" else False,
            "fast_runtime": use_fast_rt,
            "fast_batch_decode": bool(prof.get("fast_batch_decode", False)) if mode == "synth" else False,
            "ref_pad_bucket": int(prof.get("ref_pad_bucket", 128)),
            "skip_tunnel": skip_tunnel,
            "hf_token": _load_hf_token(),
        })
        start_src = (COLAB_DIR / "start_tts_server.py").read_text(encoding="utf-8")
        combined_src = (
            f"from pathlib import Path as _P\n"
            f"_P('/tmp/rpgv_launch.json').write_text({cfg_payload!r}, encoding='utf-8')\n\n"
            + start_src
        )
        with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=False) as tf:
            tf.write(combined_src)
            tmp_launcher = Path(tf.name)

        if use_loopback:
            label = f"Colab 127.0.0.1 loopback ({eff_instances}x instances, zero tunnel)"
        elif skip_tunnel:
            label = "direct Colab SSH tunnel"
        else:
            label = "Cloudflare HTTP/2 tunnel"
        print(
            f"=== [4/4] Starting Irodori-TTS-Server (mode={mode}, instances={eff_instances}, "
            f"batch/inst={eff_inst_batch}) + {label} ===",
            file=sys.stderr,
            flush=True,
        )
        try:
            res = _exec_with_retry(
                session,
                tmp_launcher,
                exec_timeout=360,
                wall_timeout=420,
                capture=True,
            )
        finally:
            tmp_launcher.unlink(missing_ok=True)
        print(res.stdout, file=sys.stderr, flush=True)
        if res.stderr:
            print(res.stderr, file=sys.stderr, flush=True)
        return parse_server_banner(res.stdout)

    if use_loopback:
        info = _launch_remote(skip_tunnel=True)
    elif use_ssh:
        info = _launch_remote(skip_tunnel=True)
        try:
            local_url = _start_ssh_tunnel(session, remote_port=8088, timeout_sec=40.0)
            info["url"] = local_url
        except Exception as ssh_exc:
            if transport == "ssh":
                raise
            print(f"[warn] Direct Colab SSH tunnel failed ({ssh_exc}); falling back to Cloudflare Quick Tunnel...", file=sys.stderr, flush=True)
            info = _launch_remote(skip_tunnel=False)
    else:
        info = _launch_remote(skip_tunnel=False)

    state = CloudState(
        session=session,
        gpu=gpu_key,
        mode=mode,
        url=info["url"],
        api_key=info["api_key"],
        checkpoint=info.get("checkpoint", ""),
        ports=[int(p) for p in (info.get("ports") or [8088])],
    )
    save_cloud_state(state, state_path)
    return state


def stop_single_session(
    session: str,
    state_path: Path | None = None,
) -> None:
    """Stop ONLY the specified Colab session without disturbing any other active GPU sessions."""
    target = session.strip()
    if not target:
        return
    _stop_ssh_tunnel(target)
    print(f"=== Stopping remote server & wiping /tmp/tts_work on '{target}' ===", file=sys.stderr, flush=True)
    try:
        _run_colab(
            ["exec", "-s", target, "--timeout", "25", "-f", str(COLAB_DIR / "stop_tts_server.py")],
            check=False,
            timeout=35,
        )
    except Exception:
        pass
    print(f"=== Releasing Colab session '{target}' (stopping billing) ===", file=sys.stderr, flush=True)
    try:
        _run_colab(["stop", "-s", target], check=False, timeout=60)
    except Exception as exc:
        print(f"[warn] `colab stop -s {target}` error: {exc}", file=sys.stderr, flush=True)
    if state_path is not None:
        clear_cloud_state(state_path)
    else:
        sp = session_state_path(target)
        clear_cloud_state(sp)
        # Only clear default state if it points to this exact session
        st_def = load_cloud_state(DEFAULT_CLOUD_STATE_PATH)
        if st_def and st_def.session == target:
            clear_cloud_state(DEFAULT_CLOUD_STATE_PATH)


def stop_gpu_server(
    session: str | None = None,
    state_path: Path = DEFAULT_CLOUD_STATE_PATH,
) -> None:
    """Stop active TTS backend (Colab VM, managed local GPU server, or disconnect external server)."""
    st = load_cloud_state(state_path)
    if st and st.backend == "local" and not session:
        from rpgv.cloud.local_tts import stop_local_tts_server

        print("=== Stopping managed local GPU Irodori-TTS-Server ===", file=sys.stderr, flush=True)
        stop_local_tts_server(state_path=state_path)
        return
    if st and st.backend == "external" and not session:
        print(f"=== Disconnecting external TTS server '{st.url}' ===", file=sys.stderr, flush=True)
        clear_cloud_state(state_path)
        return
    target = session or (st.session if st else "rpgvoice-gpu")
    _stop_ssh_tunnel(target)
    print(f"=== Stopping remote server & wiping /tmp/tts_work on '{target}' ===", file=sys.stderr, flush=True)
    try:
        _run_colab(
            ["exec", "-s", target, "--timeout", "30", "-f", str(COLAB_DIR / "stop_tts_server.py")],
            check=False,
            timeout=45,
        )
    except subprocess.TimeoutExpired:
        print("[warn] Remote cleanup exec timed out; proceeding directly to `colab stop`.", file=sys.stderr, flush=True)
    print(f"=== Releasing Colab session '{target}' (stopping billing) ===", file=sys.stderr, flush=True)
    _run_colab(["stop", "-s", target], check=False, timeout=60)
    clear_cloud_state(state_path)


def pool_state_path(index: int) -> Path:
    return DEFAULT_CLOUD_STATE_PATH.parent / f".cloud_state_{index}.json"


def start_gpu_pool(
    *,
    count: int = 2,
    mode: Literal["cast", "synth", "full"] = "synth",
    gpu: str = "L4",
    session_prefix: str = "rpgvoice-gpu",
    max_batch_size: int = 12,
    reuse_sessions: list[str] | None = None,
    use_drive: bool = False,
) -> list[CloudState]:
    """Start or switch `count` Colab GPU instances in parallel (gracefully degrades if a secondary slot is capped)."""
    from concurrent.futures import ThreadPoolExecutor

    if reuse_sessions:
        targets = [(i + 1, sess, True) for i, sess in enumerate(reuse_sessions)]
    else:
        targets = [(i, f"{session_prefix}-{i}", False) for i in range(1, max(1, count) + 1)]

    def _boot(item: tuple[int, str, bool]) -> CloudState:
        idx, sess, reuse = item
        return start_gpu_server(
            mode=mode,
            gpu=gpu,
            session=sess,
            max_batch_size=max_batch_size,
            reuse_session=reuse,
            use_drive=use_drive,
            state_path=pool_state_path(idx),
        )

    states: list[CloudState] = []
    errors: list[tuple[str, Exception]] = []
    with ThreadPoolExecutor(max_workers=len(targets)) as pool:
        futs = [(sess, pool.submit(_boot, item)) for item in targets for sess in (item[1],)]
        for sess, fut in futs:
            try:
                states.append(fut.result())
            except Exception as exc:
                errors.append((sess, exc))
                print(f"[warn] GPU session '{sess}' failed to start ({type(exc).__name__}: {exc}); cleaning up slot...", file=sys.stderr, flush=True)
                try:
                    _run_colab(["stop", "-s", sess], check=False, timeout=45)
                except Exception:
                    pass

    if not states:
        msg = "; ".join(f"{s}: {e}" for s, e in errors)
        raise RuntimeError(f"Failed to start any Colab {gpu} session: {msg}")

    # Mirror first healthy state to default state path so WebUI/status sees active cloud
    save_cloud_state(states[0], DEFAULT_CLOUD_STATE_PATH)
    return states


def stop_gpu_pool(sessions: list[str] | None = None) -> None:
    """Stop all provided Colab sessions and any recorded pool state files in parallel."""
    from concurrent.futures import ThreadPoolExecutor

    state_files: list[Path] = []
    parent = DEFAULT_CLOUD_STATE_PATH.parent
    if parent.exists():
        state_files.extend(sorted(parent.glob(".cloud_state_*.json")))
    if DEFAULT_CLOUD_STATE_PATH.exists():
        state_files.append(DEFAULT_CLOUD_STATE_PATH)

    session_set: list[str] = []
    for s in (sessions or []):
        if s and s not in session_set:
            session_set.append(s)
    for sf in state_files:
        try:
            st = load_cloud_state(sf)
            if st and st.session and st.session not in session_set:
                session_set.append(st.session)
        except Exception:
            pass

    if session_set:
        def _stop_one(sess: str) -> None:
            _stop_ssh_tunnel(sess)
            print(f"=== Stopping & releasing Colab session '{sess}' ===", file=sys.stderr, flush=True)
            try:
                _run_colab(
                    ["exec", "-s", sess, "--timeout", "25", "-f", str(COLAB_DIR / "stop_tts_server.py")],
                    check=False,
                    timeout=35,
                )
            except Exception:
                pass
            try:
                _run_colab(["stop", "-s", sess], check=False, timeout=60)
            except Exception as exc:
                print(f"[warn] `colab stop -s {sess}` error: {exc}", file=sys.stderr, flush=True)

        with ThreadPoolExecutor(max_workers=len(session_set)) as pool:
            list(pool.map(_stop_one, session_set))

    for sf in state_files:
        clear_cloud_state(sf)


def run_colab_director(
    db: Any,
    workspace_dir: Path,
    *,
    gpu: str = "L4",
    session: str = "rpgvoice-director",
    reuse_session: bool = False,
    keep_alive: bool = False,
    base_model: str = "",
    adapter_ref: str = "",
    scene_filter: Literal["all", "r18", "non_r18"] = "all",
    tier_filter: str | None = None,
    overwrite: bool = False,
    overwrite_lines: bool = False,
    limit_scenes: int | None = None,
    include_emotion_lines: bool = True,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Export compact gzipped scenes, run `colab/cloud_director_worker.py` on Colab GPU, download & fuse locally.

    Always stops Colab GPU billing in `finally` unless `keep_alive=True`.
    """
    import tarfile
    import tempfile

    from rpgv.ai.scene_director import export_director_bundle, import_director_results
    from rpgv.cloud.kaggle_ctl import resolve_default_director_model
    from rpgv.config import MODELS_DIR

    ws = Path(workspace_dir)
    def_base, def_adapter = resolve_default_director_model()
    eff_base = (base_model or def_base).strip()
    eff_adapter = (adapter_ref or def_adapter).strip()
    reuse_map_path = ws / ".director_reuse_map.json.gz"

    with tempfile.TemporaryDirectory(prefix="rpgv_colab_dir_") as tmp_root:
        tmp = Path(tmp_root)
        payload_gz = tmp / "director_payload.json.gz"
        exp = export_director_bundle(
            db,
            payload_gz,
            reuse_map_path=reuse_map_path,
            scene_filter=scene_filter,
            tier_filter=tier_filter,
            overwrite=overwrite,
            limit_scenes=limit_scenes,
            include_emotion_lines=include_emotion_lines,
        )
        if exp["canonical_scenes"] == 0:
            return {"ran": False, "reason": "no_pending_scenes", "export": exp}

        # Stage remote files in /tmp/rpgv_director on Colab
        started_new = False
        if not reuse_session:
            print(f"=== Starting Colab {gpu} session '{session}' for Scene Director ===", file=sys.stderr, flush=True)
            _run_colab(["start", "--gpu", gpu, "-s", session], timeout=300)
            started_new = True

        try:
            _run_colab(
                ["exec", "-s", session, "--timeout", "60", "-c", "import os; os.makedirs('/tmp/rpgv_director/out', exist_ok=True)"],
                timeout=90,
            )
            _run_colab(["upload", "-s", session, str(payload_gz), "/tmp/rpgv_director/director_payload.json.gz"], timeout=180)
            _run_colab(["upload", "-s", session, str(COLAB_DIR / "cloud_director_worker.py"), "/tmp/rpgv_director/cloud_director_worker.py"], timeout=90)

            remote_adapter = eff_adapter
            if eff_adapter and Path(eff_adapter).is_dir():
                atar = tmp / "adapter.tar"
                with tarfile.open(atar, "w") as tf:
                    for fp in sorted(Path(eff_adapter).iterdir()):
                        if fp.is_file():
                            tf.add(str(fp), arcname=fp.name)
                _run_colab(["upload", "-s", session, str(atar), "/tmp/rpgv_director/adapter.tar"], timeout=180)
                _run_colab(
                    ["exec", "-s", session, "--timeout", "60", "-c", "import tarfile; tf=tarfile.open('/tmp/rpgv_director/adapter.tar'); tf.extractall('/tmp/rpgv_director/adapter', filter='data') if hasattr(tarfile,'data_filter') else tf.extractall('/tmp/rpgv_director/adapter')"],
                    timeout=90,
                )
                remote_adapter = "/tmp/rpgv_director/adapter"

            onnx_arg = ""
            onnx_dir = MODELS_DIR / "universal_style_ja"
            if include_emotion_lines and (onnx_dir / "model_int8.onnx").exists():
                otar = tmp / "universal_style_ja.tar"
                with tarfile.open(otar, "w") as tf:
                    for name in ("model_int8.onnx", "tokenizer.json", "labels.json"):
                        fp = onnx_dir / name
                        if fp.exists():
                            tf.add(str(fp), arcname=name)
                _run_colab(["upload", "-s", session, str(otar), "/tmp/rpgv_director/onnx.tar"], timeout=180)
                _run_colab(
                    ["exec", "-s", session, "--timeout", "60", "-c", "import tarfile; tf=tarfile.open('/tmp/rpgv_director/onnx.tar'); tf.extractall('/tmp/rpgv_director/onnx', filter='data') if hasattr(tarfile,'data_filter') else tf.extractall('/tmp/rpgv_director/onnx')"],
                    timeout=90,
                )
                onnx_arg = " --onnx-dir /tmp/rpgv_director/onnx"

            cfg_obj = {
                "base_model": eff_base,
                "adapter_ref": remote_adapter,
                "model_used_label": f"colab-slm:{Path(eff_adapter).name if eff_adapter else eff_base.split('/')[-1]}",
                "batch_size": max(1, int(batch_size)),
                "max_seq_len": 4096,
                "max_new_tokens": 1024,
                "checkpoint_scenes": 500,
            }
            cfg_p = tmp / "director_config.json"
            cfg_p.write_text(json.dumps(cfg_obj, indent=2, ensure_ascii=False), encoding="utf-8")
            _run_colab(["upload", "-s", session, str(cfg_p), "/tmp/rpgv_director/director_config.json"], timeout=90)

            hf_tok = _load_hf_token()
            run_code = (
                "import os, subprocess, tarfile\n"
                f"os.environ['HF_TOKEN'] = {hf_tok!r}\n"
                "cmd = 'python3 /tmp/rpgv_director/cloud_director_worker.py "
                "--payload /tmp/rpgv_director/director_payload.json.gz "
                "--config /tmp/rpgv_director/director_config.json "
                f"--out-dir /tmp/rpgv_director/out{onnx_arg}'\n"
                "subprocess.check_call(cmd, shell=True)\n"
                "with tarfile.open('/tmp/rpgv_director/results.tar', 'w') as tf:\n"
                "    tf.add('/tmp/rpgv_director/out', arcname='.')\n"
            )
            print(f"=== Running Scene Director on Colab {gpu} ({exp['canonical_scenes']} scenes / {exp['bundle_mb']} MB) ===", file=sys.stderr, flush=True)
            _run_colab(["exec", "-s", session, "--timeout", "7200", "-c", run_code], timeout=7300)

            res_tar = tmp / "results.tar"
            _run_colab(["download", "-s", session, "/tmp/rpgv_director/results.tar", str(res_tar)], timeout=300)
            res_dir = tmp / "results"
            res_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(res_tar, "r") as tf:
                def _strip_win_ext(p: Path) -> Path:
                    s = str(p.resolve())
                    if s.startswith("\\\\?\\UNC\\") or s.startswith("//?/UNC/"):
                        s = "\\\\" + s[8:]
                    elif s.startswith("\\\\?\\") or s.startswith("//?/"):
                        s = s[4:]
                    return Path(s)
                dest_root = _strip_win_ext(res_dir)
                for m in tf.getmembers():
                    if m.issym() or m.islnk() or not (m.isfile() or m.isdir()):
                        raise ValueError(f"Unsafe tar member type in results.tar: {m.name!r}")
                    target = _strip_win_ext(dest_root / m.name)
                    if not target.is_relative_to(dest_root):
                        raise ValueError(f"Unsafe tar member path traversal in results.tar: {m.name!r}")
                try:
                    tf.extractall(res_dir, filter="data")
                except TypeError:
                    tf.extractall(res_dir)

            r18_model = MODELS_DIR / "local_style_r18.joblib"
            imp = import_director_results(
                db,
                res_dir,
                reuse_map_path=reuse_map_path if reuse_map_path.exists() else None,
                model_label=cfg_obj["model_used_label"],
                run_local_fusion=True,
                scene_filter=scene_filter,
                tier_filter=tier_filter,
                overwrite_lines=overwrite_lines,
                onnx_model_dir=onnx_dir if onnx_dir.exists() else None,
                model_path=r18_model if r18_model.exists() else None,
            )
            return {"ran": True, "export": exp, "import": imp}
        finally:
            if started_new and not keep_alive:
                print(f"=== Stopping Colab director session '{session}' (stopping billing) ===", file=sys.stderr, flush=True)
                _run_colab(["stop", "-s", session], check=False, timeout=60)
