"""AutoDL / Generic SSH Linux GPU streaming TTS orchestrator (`rpgv autodl`).

Connects to an AutoDL (or any SSH Linux NVIDIA GPU host such as RunPod / Vast.ai / LAN workstation)
over SSH/SFTP, syncs reference voices using 4-stream parallel 128kbps Opus compression (~5.6x smaller
than raw 48kHz WAV, content-hash cached across runs/workspaces), runs `colab/autodl_synth_worker.py`
with multi-instance `Irodori-TTS v5-Small-MF` (`4x12` = 115x-169x RTF on RTX 4090), and streams
completed 2,000-line `.tar` checkpoints directly into `workspaces/<slug>/audio/` and `project.db`
with SQLite `synth_leases` coordination (100% parallel-safe with Kaggle T4x2 / Colab / Local GPU).

SECURITY & BILLING HYGIENE:
  - SSH passwords and HF tokens are NEVER written to state files, logs, or git-tracked files.
  - All progress/status output defaults to `sys.stderr` so MCP stdio JSON-RPC is never corrupted.
  - System/user `known_hosts` are loaded; optional `host_key_fingerprint` pinning is enforced when
    provided. Ephemeral host-key fallback logs an explicit warning with the observed fingerprint.
  - Stopping an AutoDL Docker container via `shutdown -h now` does NOT stop host billing; always
    alert the user to click 关机 (Shut Down) in the AutoDL Web Console immediately on completion.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import hmac
import json
import os
import posixpath
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import uuid
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable, Literal

from rpgv.config import COLAB_DIR, ROOT_DIR
from rpgv.db import ProjectDB

DEFAULT_REMOTE_BASE = "/root/autodl-tmp/rpgv_synth"
AUTODL_STATE_FILENAME = "autodl_state.json"
AUTODL_JOBS_DIRNAME = "autodl_jobs"

_RE_SSH_PORT = re.compile(r"(?:^|\s)-p\s*(\d+)")
_RE_SSH_USER_HOST = re.compile(r"([A-Za-z0-9_.-]+)@([A-Za-z0-9_.-]+)")
_RE_SAFE_KEY = re.compile(r"[^A-Za-z0-9._-]")
_SECRET_KEY_PARTS = ("password", "token", "secret", "api_key")


def _default_emit(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _validate_remote_base(remote_base: str) -> str:
    rb = (remote_base or DEFAULT_REMOTE_BASE).strip()
    if not rb or "\x00" in rb or "\n" in rb or "\r" in rb:
        raise ValueError(f"Invalid remote_base path: {remote_base!r}")
    return rb.rstrip("/") or "/"


def _remote_dirname(remote_base: str) -> str:
    rb = _validate_remote_base(remote_base)
    return posixpath.dirname(rb) or "/"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _voice_cache_key(speaker_id: str, sha256_hex: str) -> str:
    safe_sid = _RE_SAFE_KEY.sub("_", (speaker_id or "voice").strip()).strip("._") or "voice"
    return f"{safe_sid}_{sha256_hex[:12]}"


def _validate_safe_relpath(raw_path: str, base_root: Path, *, allow_root: bool = False) -> tuple[str, Path]:
    """Validate a POSIX relative path against traversal, absolute paths, and root escape."""
    if not raw_path or "\x00" in raw_path or "\\" in raw_path:
        raise ValueError(f"Unsafe relative path: {raw_path!r}")
    norm = raw_path
    while norm.startswith("./"):
        norm = norm[2:]
    if not norm or norm == ".":
        if allow_root:
            return ".", base_root.resolve()
        raise ValueError(f"Empty relative path: {raw_path!r}")
    if (
        PurePosixPath(norm).is_absolute()
        or PureWindowsPath(norm).is_absolute()
        or Path(norm).is_absolute()
    ):
        raise ValueError(f"Absolute path rejected: {raw_path!r}")
    if ".." in PurePosixPath(norm).parts or ".." in Path(norm).parts:
        raise ValueError(f"Path traversal rejected: {raw_path!r}")
    root_s = str(base_root.resolve())
    if root_s.startswith("\\\\?\\UNC\\") or root_s.startswith("//?/UNC/"):
        root_s = "\\\\" + root_s[8:]
    elif root_s.startswith("\\\\?\\") or root_s.startswith("//?/"):
        root_s = root_s[4:]
    root_res = Path(root_s)
    dest_s = str((root_res / norm).resolve())
    if dest_s.startswith("\\\\?\\UNC\\") or dest_s.startswith("//?/UNC/"):
        dest_s = "\\\\" + dest_s[8:]
    elif dest_s.startswith("\\\\?\\") or dest_s.startswith("//?/"):
        dest_s = dest_s[4:]
    dest = Path(dest_s)
    if not dest.is_relative_to(root_res) or (not allow_root and dest == root_res):
        raise ValueError(f"Path escapes target root: {raw_path!r}")
    return norm, dest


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
    require_user: bool = False,
) -> tuple[str, int, str]:
    """Parse an AutoDL SSH login command (e.g. `ssh -p 12345 root@connect.example.seetacloud.com`) or host/port/user."""
    raw = (ssh_command or "").strip()
    parsed_host = (host or "").strip()
    parsed_port = int(port or 22)
    explicit_user = (user or "").strip()
    parsed_user = explicit_user if require_user else (explicit_user or "root")

    if raw:
        m_port = _RE_SSH_PORT.search(raw)
        if m_port:
            parsed_port = int(m_port.group(1))
        m_uh = _RE_SSH_USER_HOST.search(raw)
        if m_uh:
            parsed_user = m_uh.group(1)
            parsed_host = m_uh.group(2)
        elif not parsed_host:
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
    if require_user and not parsed_user:
        raise ValueError("SSH user is required (pass --user USER or --ssh 'ssh -p PORT USER@HOST').")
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


def _key_fingerprints(key: Any) -> tuple[str, str]:
    raw = key.asbytes()
    sha = base64.b64encode(hashlib.sha256(raw).digest()).decode("ascii").rstrip("=")
    md5_hex = hashlib.md5(raw).hexdigest()
    md5_colon = ":".join(md5_hex[i : i + 2] for i in range(0, len(md5_hex), 2))
    return f"SHA256:{sha}", md5_colon


def _fingerprint_matches(key: Any, expected: str) -> bool:
    exp = (expected or "").strip()
    if not exp:
        return False
    sha_fp, md5_colon = _key_fingerprints(key)
    if exp.lower().startswith("sha256:"):
        return hmac.compare_digest(sha_fp, f"SHA256:{exp.split(':', 1)[1].strip().rstrip('=')}")
    if exp.lower().startswith("md5:"):
        return hmac.compare_digest(md5_colon.lower(), exp.split(":", 1)[1].strip().lower())
    return hmac.compare_digest(sha_fp.split(":", 1)[1], exp.rstrip("=")) or hmac.compare_digest(
        md5_colon.lower(), exp.lower()
    )


def _ssh_connect(
    host: str,
    port: int,
    user: str,
    password: str,
    timeout: int = 25,
    *,
    host_key_fingerprint: str = "",
    known_hosts_path: Path | None = None,
    allow_unknown_host: bool = True,
    log_fn: Callable[[str], None] | None = None,
):
    try:
        import paramiko  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "paramiko is required for AutoDL / SSH GPU nodes. Install with: pip install -e \".[ssh]\""
        ) from exc

    emit = log_fn or _default_emit
    pinned_fp = (host_key_fingerprint or os.environ.get("AUTODL_HOST_KEY_FINGERPRINT") or "").strip()

    cli = paramiko.SSHClient()
    cli.load_system_host_keys()
    user_kh = known_hosts_path or (Path.home() / ".ssh" / "known_hosts")
    if user_kh.exists():
        try:
            cli.load_host_keys(str(user_kh))
        except Exception as exc:
            emit(f"[autodl-warn] Failed to load known_hosts {user_kh}: {exc}")

    class _PinnedFingerprintPolicy(paramiko.MissingHostKeyPolicy):
        def missing_host_key(self, client, hostname, key):
            if not _fingerprint_matches(key, pinned_fp):
                sha_fp, _ = _key_fingerprints(key)
                raise paramiko.SSHException(
                    f"SSH host key fingerprint mismatch for {hostname} (got {sha_fp}, expected {pinned_fp})."
                )
            client._host_keys.add(hostname, key.get_name(), key)

    class _WarnAutoAddPolicy(paramiko.MissingHostKeyPolicy):
        def missing_host_key(self, client, hostname, key):
            sha_fp, _ = _key_fingerprints(key)
            msg = (
                f"[autodl-warn] Accepting UNVERIFIED host key for ephemeral host {hostname} "
                f"({key.get_name()} {sha_fp}). Pin via AUTODL_HOST_KEY_FINGERPRINT={sha_fp} to protect against MITM."
            )
            emit(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)
            client._host_keys.add(hostname, key.get_name(), key)

    if pinned_fp:
        cli.set_missing_host_key_policy(_PinnedFingerprintPolicy())
    elif not allow_unknown_host:
        cli.set_missing_host_key_policy(paramiko.RejectPolicy())
    else:
        cli.set_missing_host_key_policy(_WarnAutoAddPolicy())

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
        if pinned_fp:
            server_key = tr.get_remote_server_key()
            if not _fingerprint_matches(server_key, pinned_fp):
                sha_fp, _ = _key_fingerprints(server_key)
                cli.close()
                raise paramiko.SSHException(
                    f"SSH host key fingerprint mismatch for {host}:{port} (got {sha_fp}, expected {pinned_fp})."
                )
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


def _jobs_dir(ws: Path) -> Path:
    return ws / AUTODL_JOBS_DIRNAME


def _safe_job_filename(job_id: str) -> str:
    cleaned = _RE_SAFE_KEY.sub("_", (job_id or "").strip()).strip("._")
    return f"{cleaned or 'job'}.json"


def _load_autodl_state(ws: Path, *, job_id: str | None = None) -> dict[str, Any] | None:
    if job_id:
        jp = _jobs_dir(ws) / _safe_job_filename(job_id)
        if not jp.exists():
            return None
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    p = _state_path(ws)
    if not p.exists():
        return None
    try:
        pointer = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(pointer, dict):
        return None
    sf = str(pointer.get("state_file") or "").strip()
    if sf:
        try:
            jobs_root = _jobs_dir(ws).resolve()
            _, target = _validate_safe_relpath(sf, ws.resolve())
            if target.is_relative_to(jobs_root) and target.exists():
                data = json.loads(target.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
    return pointer


def _strip_secrets(st: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v
        for k, v in st.items()
        if not any(part in k.lower() for part in _SECRET_KEY_PARTS)
    }


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _save_autodl_state(ws: Path, st: dict[str, Any], *, job_id: str | None = None) -> None:
    safe = _strip_secrets(st)
    safe["updated_at"] = datetime.now().isoformat(timespec="seconds")
    jid = (job_id or str(safe.get("shard_id") or "") or str(safe.get("worker_id") or "")).strip()
    if jid:
        jdir = _jobs_dir(ws)
        jf = jdir / _safe_job_filename(jid)
        safe["state_file"] = f"{AUTODL_JOBS_DIRNAME}/{jf.name}"
        _atomic_write_json(jf, safe)
    _atomic_write_json(_state_path(ws), safe)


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


def _build_pidfile_check_cmd(remote_base: str) -> str:
    """Return a remote shell command printing DONE, ALIVE:<pid>, or DEAD without self-matching."""
    rb = _validate_remote_base(remote_base)
    py_script = (
        "import json, os, sys; from pathlib import Path\n"
        "base = Path(sys.argv[1])\n"
        "if (base / 'out' / 'autodl_done.json').exists():\n"
        "    print('DONE'); raise SystemExit(0)\n"
        "def alive(pid):\n"
        "    if pid <= 0: return False\n"
        "    st = Path(f'/proc/{pid}/stat')\n"
        "    if not st.exists(): return False\n"
        "    try:\n"
        "        s = st.read_text(errors='ignore')\n"
        "        rp = s.rfind(')')\n"
        "        if rp != -1 and s[rp+2:rp+3] == 'Z': return False\n"
        "    except OSError: return False\n"
        "    return True\n"
        "def matches(pid, tag):\n"
        "    cp = Path(f'/proc/{pid}/cmdline')\n"
        "    try:\n"
        "        txt = cp.read_bytes().decode('utf-8', 'ignore').replace('\\x00', ' ')\n"
        "    except OSError: return False\n"
        "    return tag in txt\n"
        "pf = base / 'worker.pid'\n"
        "if pf.exists():\n"
        "    try:\n"
        "        raw = pf.read_text(encoding='utf-8').strip()\n"
        "        pid = int(json.loads(raw).get('pid')) if raw.startswith('{') else int(raw)\n"
        "    except Exception: pid = 0\n"
        "    if alive(pid) and matches(pid, 'autodl_synth_worker'):\n"
        "        print(f'ALIVE:{pid}'); raise SystemExit(0)\n"
        "    print('DEAD'); raise SystemExit(0)\n"
        "excl = {os.getpid(), os.getppid()}\n"
        "for e in Path('/proc').iterdir():\n"
        "    if not e.name.isdigit(): continue\n"
        "    pid = int(e.name)\n"
        "    if pid in excl or not alive(pid): continue\n"
        "    cp = e / 'cmdline'\n"
        "    try:\n"
        "        argv = [a for a in cp.read_bytes().decode('utf-8', 'ignore').split('\\x00') if a]\n"
        "    except OSError: continue\n"
        "    if any(a.endswith('autodl_synth_worker.py') for a in argv) and not ('-c' in argv[:3]):\n"
        "        print(f'ALIVE:{pid}'); raise SystemExit(0)\n"
        "print('DEAD')\n"
    )
    return f"python3 -c {shlex.quote(py_script)} {shlex.quote(rb)}"


def _build_remote_kill_cmd(remote_base: str) -> str:
    """Return a remote command that kills worker/TTS process groups without self-kill and re-verifies death."""
    rb = _validate_remote_base(remote_base)
    py_script = (
        "import json, os, signal, sys, time; from pathlib import Path\n"
        "base = Path(sys.argv[1])\n"
        "tags = ('autodl_synth_worker.py', 'remote_synth_chunk.py', 'fast_runtime_patch.py', 'irodori_openai_tts')\n"
        "def alive(pid):\n"
        "    if pid <= 0: return False\n"
        "    st = Path(f'/proc/{pid}/stat')\n"
        "    if not st.exists(): return False\n"
        "    try:\n"
        "        s = st.read_text(errors='ignore')\n"
        "        rp = s.rfind(')')\n"
        "        if rp != -1 and s[rp+2:rp+3] == 'Z': return False\n"
        "    except OSError: return False\n"
        "    return True\n"
        "def argv_of(pid):\n"
        "    try:\n"
        "        return [a for a in Path(f'/proc/{pid}/cmdline').read_bytes().decode('utf-8', 'ignore').split('\\x00') if a]\n"
        "    except OSError: return []\n"
        "def ancestors():\n"
        "    s = set(); cur = os.getpid()\n"
        "    while cur > 1 and cur not in s:\n"
        "        s.add(cur)\n"
        "        try:\n"
        "            txt = Path(f'/proc/{cur}/stat').read_text(errors='ignore')\n"
        "            rp = txt.rfind(')')\n"
        "            cur = int(txt[rp+2:].split()[1])\n"
        "        except Exception: break\n"
        "    return s\n"
        "excl = ancestors()\n"
        "my_pgid = os.getpgrp()\n"
        "targets = {}\n"
        "pf = base / 'worker.pid'\n"
        "if pf.exists():\n"
        "    try:\n"
        "        raw = pf.read_text(encoding='utf-8').strip()\n"
        "        obj = json.loads(raw) if raw.startswith('{') else {'pid': int(raw)}\n"
        "        pid = int(obj.get('pid') or 0)\n"
        "        pgid = int(obj.get('pgid') or 0) or None\n"
        "        if pid > 0 and pid not in excl and alive(pid) and any('autodl_synth_worker' in a for a in argv_of(pid)):\n"
        "            targets[pid] = pgid\n"
        "    except Exception: pass\n"
        "sp = base / 'work' / 'servers.pid'\n"
        "if sp.exists():\n"
        "    try:\n"
        "        for r in json.loads(sp.read_text(encoding='utf-8')):\n"
        "            pid = int(r.get('pid') or 0)\n"
        "            pgid = int(r.get('pgid') or 0) or None\n"
        "            if pid > 0 and pid not in excl and alive(pid) and any(('fast_runtime_patch' in a or 'irodori_openai_tts' in a) for a in argv_of(pid)):\n"
        "                targets[pid] = pgid\n"
        "    except Exception: pass\n"
        "for e in Path('/proc').iterdir():\n"
        "    if not e.name.isdigit(): continue\n"
        "    pid = int(e.name)\n"
        "    if pid in excl or not alive(pid): continue\n"
        "    av = argv_of(pid)\n"
        "    if not av:\n"
        "        continue\n"
        "    if '-c' in av[:3]:\n"
        "        continue\n"
        "    if any(any(t in a for t in tags) for a in av):\n"
        "        targets.setdefault(pid, None)\n"
        "def send(pid, pgid, sig):\n"
        "    if pgid and pgid > 1 and pgid != my_pgid:\n"
        "        try: os.killpg(pgid, sig); return\n"
        "        except ProcessLookupError: return\n"
        "        except PermissionError: pass\n"
        "    try: os.kill(pid, sig)\n"
        "    except (ProcessLookupError, PermissionError, OSError): pass\n"
        "had = bool(targets)\n"
        "for pid, pgid in list(targets.items()):\n"
        "    send(pid, pgid, signal.SIGTERM)\n"
        "for _ in range(12):\n"
        "    if not any(alive(p) for p in targets):\n"
        "        break\n"
        "    time.sleep(0.5)\n"
        "else:\n"
        "    for pid, pgid in list(targets.items()):\n"
        "        if alive(pid):\n"
        "            send(pid, pgid, signal.SIGKILL)\n"
        "    for _ in range(6):\n"
        "        if not any(alive(p) for p in targets):\n"
        "            break\n"
        "        time.sleep(0.5)\n"
        "rem = []\n"
        "for e in Path('/proc').iterdir():\n"
        "    if not e.name.isdigit(): continue\n"
        "    pid = int(e.name)\n"
        "    if pid in excl or not alive(pid): continue\n"
        "    av = argv_of(pid)\n"
        "    if not av or '-c' in av[:3]: continue\n"
        "    if any(any(t in a for t in tags) for a in av):\n"
        "        rem.append(pid)\n"
        "survivors = sorted(set([p for p in targets if alive(p)] + rem))\n"
        "if not survivors:\n"
        "    for f in (pf, sp):\n"
        "        try: f.unlink(missing_ok=True)\n"
        "        except Exception: pass\n"
        "print(json.dumps({'ok': len(survivors) == 0, 'killed_pids': sorted(targets.keys()), 'survivors': survivors, 'had_targets': had}))\n"
        "raise SystemExit(0 if not survivors else 1)\n"
    )
    return f"python3 -c {shlex.quote(py_script)} {shlex.quote(rb)}"


def probe_autodl_host(
    *,
    ssh_command: str = "",
    host: str = "",
    port: int = 22,
    user: str = "root",
    password: str = "",
    remote_base: str = DEFAULT_REMOTE_BASE,
    host_key_fingerprint: str = "",
) -> dict[str, Any]:
    """Test SSH connection and inspect remote NVIDIA GPU, VRAM, cached voices & TTS weights."""
    rb = _validate_remote_base(remote_base)
    h, p, u = parse_ssh_command(ssh_command, host=host, port=port, user=user)
    pw = password or os.environ.get("AUTODL_SSH_PASSWORD", "")
    if not pw:
        raise ValueError("SSH password is required (pass --password or set AUTODL_SSH_PASSWORD).")

    q_voices = shlex.quote(f"{rb}/work/voices")
    q_hf = shlex.quote(f"{rb}/hf_cache")
    q_parent = shlex.quote(_remote_dirname(rb))

    cli = _ssh_connect(h, p, u, pw, timeout=20, host_key_fingerprint=host_key_fingerprint)
    try:
        probe_cmd = (
            "export PATH=/root/miniconda3/bin:/usr/local/bin:$PATH; "
            "echo '===GPU==='; nvidia-smi --query-gpu=index,name,memory.total,temperature.gpu --format=csv,noheader,nounits 2>/dev/null || true; "
            f"echo '===VOICES==='; ls -1 {q_voices}/*.wav 2>/dev/null | wc -l; "
            f"echo '===WEIGHTS==='; find {q_hf} -name 'model.safetensors' 2>/dev/null | head -n 3; "
            f"echo '===DISK==='; df -BG {q_parent} 2>/dev/null | tail -n 1 || true; "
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
            "remote_base": rb,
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
    *,
    worker_id: str | None = None,
) -> tuple[int, int, int]:
    """Validate and extract Ogg files from an `autodl_part_NNNN.tar` into `audio/` and commit to SQLite."""
    audio_root_resolved = audio_root.resolve()
    audio_root_resolved.mkdir(parents=True, exist_ok=True)
    ok_cnt = 0
    fail_cnt = 0
    total_ms = 0

    with tarfile.open(tar_path, "r") as tf:
        members = tf.getmembers()
        results_member: tarfile.TarInfo | None = None
        ogg_members: list[tuple[tarfile.TarInfo, Path]] = []

        for m in members:
            if m.issym() or m.islnk() or m.isdev() or m.ischr() or m.isblk() or m.isfifo():
                raise ValueError(f"Unsafe tar member type rejected in {tar_path.name}: {m.name!r}")
            if m.isdir():
                _validate_safe_relpath(m.name, audio_root_resolved, allow_root=True)
                continue
            if not m.isfile():
                continue
            norm_name, dest = _validate_safe_relpath(m.name, audio_root_resolved)
            if hasattr(tarfile, "data_filter"):
                tarfile.data_filter(m, str(audio_root_resolved))
            if norm_name == "results.json":
                results_member = m
            elif norm_name.endswith(".ogg"):
                ogg_members.append((m, dest))

        if results_member is None:
            raise ValueError(f"Corrupt part archive {tar_path.name}: missing results.json")
        rf = tf.extractfile(results_member)
        if rf is None:
            raise ValueError(f"Corrupt part archive {tar_path.name}: unreadable results.json")
        try:
            results_obj = json.loads(rf.read().decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Corrupt results.json in {tar_path.name}: {exc}") from exc
        if not isinstance(results_obj, list):
            raise ValueError(f"Invalid results.json in {tar_path.name}: expected list")

        validated_results: list[dict[str, Any]] = []
        for entry in results_obj:
            if not isinstance(entry, dict):
                raise ValueError(f"Invalid result entry in {tar_path.name}: expected object")
            dk = str(entry.get("dedup_key") or "").strip()
            if not dk:
                continue
            if entry.get("ok"):
                norm_rel, _ = _validate_safe_relpath(str(entry.get("relpath") or ""), audio_root_resolved)
                validated_results.append({
                    "dedup_key": dk,
                    "ok": True,
                    "relpath": norm_rel,
                    "duration_ms": int(entry.get("duration_ms") or 0),
                })
            else:
                validated_results.append({
                    "dedup_key": dk,
                    "ok": False,
                    "error": str(entry.get("error") or "autodl_failed")[:500],
                })

        for m, dest in ogg_members:
            dest.parent.mkdir(parents=True, exist_ok=True)
            src_f = tf.extractfile(m)
            if src_f is None:
                continue
            tmp_dest = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
            with src_f, tmp_dest.open("wb") as out_f:
                shutil.copyfileobj(src_f, out_f)
            tmp_dest.replace(dest)

    for r in validated_results:
        dk = r["dedup_key"]
        for att in range(1, 8):
            try:
                rows = db.conn.execute(
                    "SELECT status FROM lines WHERE dedup_key = ?",
                    (dk,),
                ).fetchall()
                if not rows or all(str(row["status"]) == "done" for row in rows):
                    break
                if r["ok"]:
                    dur_ms = int(r["duration_ms"])
                    rc = db.mark_dedup_done(
                        dk,
                        r["relpath"],
                        dur_ms,
                        model_label,
                        worker_id=worker_id,
                    )
                    if rc and rc > 0:
                        ok_cnt += 1
                        total_ms += dur_ms
                else:
                    rc = db.mark_dedup_failed(
                        dk,
                        r["error"],
                        worker_id=worker_id,
                    )
                    if rc and rc > 0:
                        fail_cnt += 1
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
    voice_files: list[tuple[str, Path, str]],
    streams: int = 4,
    host_key_fingerprint: str = "",
    log_fn: Callable[[str], None],
) -> int:
    """Encode speaker WAVs to 48kHz 128kbps Opus keyed by content hash and upload in parallel.

    Each element of `voice_files` is `(cache_key, wav_path, sha256_hex)`.
    Raises `RuntimeError` immediately if any encode or upload fails (fail-fast per W1).
    """
    if not voice_files:
        return 0
    rb = _validate_remote_base(remote_base)
    q_opus_dir = shlex.quote(f"{rb}/voices_opus")
    q_voices_dir = shlex.quote(f"{rb}/work/voices")
    upload_manifest = {ckey: {"sha256": sha} for ckey, _, sha in voice_files}

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        log_fn(f"[autodl] Local ffmpeg not found; falling back to raw WAV SFTP upload ({len(voice_files)} voices)...")
        with tempfile.TemporaryDirectory(prefix="rpgv_raw_voices_") as td:
            vtar = Path(td) / "voices.tar"
            mpath = Path(td) / "voices_upload_manifest.json"
            mpath.write_text(json.dumps(upload_manifest, ensure_ascii=False), encoding="utf-8")
            with tarfile.open(vtar, "w") as tf:
                for ckey, wp, _ in voice_files:
                    tf.add(str(wp), arcname=f"{ckey}.wav")
            cli = _ssh_connect(host, port, user, password, host_key_fingerprint=host_key_fingerprint, log_fn=log_fn)
            try:
                rc_mk, _, err_mk = _ssh_exec(cli, f"mkdir -p {q_voices_dir}", timeout=20)
                if rc_mk != 0:
                    raise RuntimeError(f"Failed to create remote voices dir (rc={rc_mk}): {err_mk[:200]}")
                sftp = cli.open_sftp()
                try:
                    sftp.put(str(mpath), f"{rb}/voices_upload_manifest.json")
                    sftp.put(str(vtar), f"{rb}/voices.tar")
                finally:
                    sftp.close()
            finally:
                cli.close()
        return len(voice_files)

    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="rpgv_opus_voices_") as td:
        opus_dir = Path(td) / "opus"
        opus_dir.mkdir(parents=True, exist_ok=True)
        mpath = Path(td) / "voices_upload_manifest.json"
        mpath.write_text(json.dumps(upload_manifest, ensure_ascii=False), encoding="utf-8")

        def _enc(triple: tuple[str, Path, str]) -> tuple[str, Path | None, str]:
            ckey, wp, _ = triple
            out_p = opus_dir / f"{ckey}.opus"
            r = subprocess.run(
                [
                    ffmpeg_bin, "-nostdin", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(wp), "-ar", "48000", "-ac", "1", "-c:a", "libopus", "-b:a", "128k",
                    str(out_p),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if r.returncode == 0 and out_p.exists() and out_p.stat().st_size > 0:
                return ckey, out_p, ""
            return ckey, None, (r.stderr or "").strip()[:200] or f"ffmpeg rc={r.returncode}"

        with ThreadPoolExecutor(max_workers=min(12, max(4, os.cpu_count() or 6))) as ex:
            enc_results = list(ex.map(_enc, voice_files))

        encoded: list[Path] = []
        enc_errors: list[str] = []
        for ckey, out_p, err in enc_results:
            if out_p is not None:
                encoded.append(out_p)
            else:
                enc_errors.append(f"{ckey}: {err}")

        if enc_errors or len(encoded) != len(voice_files):
            raise RuntimeError(
                f"Voice Opus encoding failed for {len(enc_errors)}/{len(voice_files)} speakers: "
                + "; ".join(enc_errors[:5])
            )

        total_mb = sum(p.stat().st_size for p in encoded) / (1024 * 1024)
        log_fn(
            f"[autodl] Encoded {len(encoded)}/{len(voice_files)} voices -> Opus 128kbps "
            f"({total_mb:.1f} MiB in {time.time() - t0:.1f}s); uploading via {streams} parallel SSH streams..."
        )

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
            cli_u = _ssh_connect(host, port, user, password, host_key_fingerprint=host_key_fingerprint, log_fn=log_fn)
            try:
                rc_mk, _, err_mk = _ssh_exec(cli_u, f"mkdir -p {q_opus_dir}", timeout=20)
                if rc_mk != 0:
                    raise RuntimeError(f"mkdir voices_opus failed (rc={rc_mk}): {err_mk[:200]}")
                sftp = cli_u.open_sftp()
                try:
                    if idx == 0:
                        sftp.put(str(mpath), f"{rb}/voices_upload_manifest.json")
                    r_tar = f"{rb}/voices_opus/batch_{idx}.tar"
                    sftp.put(str(tar_p), r_tar)
                finally:
                    sftp.close()
                q_rtar = shlex.quote(r_tar)
                rc_ex, _, err_ex = _ssh_exec(
                    cli_u,
                    f"tar -xf {q_rtar} -C {q_opus_dir} && rm -f {q_rtar}",
                    timeout=60,
                )
                if rc_ex != 0:
                    raise RuntimeError(f"Remote opus tar extract failed (rc={rc_ex}): {err_ex[:200]}")
                return len(files)
            finally:
                cli_u.close()

        with ThreadPoolExecutor(max_workers=n_streams) as ex:
            uploaded = sum(ex.map(_upload_bucket, enumerate(buckets)))
        if uploaded != len(voice_files):
            raise RuntimeError(f"Voice upload count mismatch: uploaded={uploaded} expected={len(voice_files)}")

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
    user: str = "",
    password: str = "",
    worker_id: str = "",
    host_key_fingerprint: str = "",
    release_leases: bool = True,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Verify remote AutoDL worker/TTS termination FIRST, then release local SQLite leases."""
    emit = log_fn or _default_emit
    st = _load_autodl_state(ws) or {}
    wid = (worker_id or "").strip() or str(st.get("worker_id") or "").strip()
    eff_remote_base = _validate_remote_base(str(st.get("remote_base") or DEFAULT_REMOTE_BASE))
    eff_fp = (host_key_fingerprint or str(st.get("host_key_fingerprint") or "")).strip()

    pw = password or os.environ.get("AUTODL_SSH_PASSWORD", "")
    eff_ssh = (ssh_command or "").strip()
    eff_host = (host or "").strip() or ("" if eff_ssh else str(st.get("host") or "").strip())
    eff_port = int(port if (host or eff_ssh) else (st.get("port") or 22))
    eff_user = (user or "").strip() or ("" if eff_ssh else str(st.get("user") or "").strip())

    billing_warn = "⚠️ 未能确认远端 AutoDL 进程已停止！租约未释放。请检查 SSH 凭据或直接前往 AutoDL 网页控制台点击【关机】。"

    if not pw:
        err = "SSH password is required to stop remote worker (pass --password or set AUTODL_SSH_PASSWORD)."
        emit(f"[autodl] {err}")
        return {
            "ok": False,
            "remote_killed": False,
            "leases_released": 0,
            "worker_id": wid,
            "error": err,
            "billing_reminder": billing_warn,
        }

    try:
        h, p, u = parse_ssh_command(
            eff_ssh,
            host=eff_host,
            port=eff_port,
            user=eff_user,
            require_user=True,
        )
    except ValueError as exc:
        err = str(exc)
        emit(f"[autodl] {err}")
        return {
            "ok": False,
            "remote_killed": False,
            "leases_released": 0,
            "worker_id": wid,
            "error": err,
            "billing_reminder": billing_warn,
        }

    remote_killed = False
    kill_error: str | None = None
    try:
        cli = _ssh_connect(h, p, u, pw, timeout=15, host_key_fingerprint=eff_fp, log_fn=emit)
        try:
            rc, out, err_s = _ssh_exec(cli, _build_remote_kill_cmd(eff_remote_base), timeout=35)
            kill_info: dict[str, Any] = {}
            for ln in reversed(out.splitlines()):
                s = ln.strip()
                if s.startswith("{") and s.endswith("}"):
                    try:
                        kill_info = json.loads(s)
                        break
                    except Exception:
                        pass
            if rc == 0 and kill_info.get("ok") is True:
                remote_killed = True
                emit("[autodl] Remote worker & TTS server process groups stopped and verified dead.")
            else:
                survivors = kill_info.get("survivors") or []
                kill_error = (
                    f"Remote kill verification failed (rc={rc}, survivors={survivors}): "
                    f"{(err_s or out).strip()[:300]}"
                )
                emit(f"[autodl] {kill_error}")
        finally:
            cli.close()
    except Exception as exc:
        kill_error = f"Remote kill failed: {exc}"
        emit(f"[autodl] {kill_error}")

    if not remote_killed:
        return {
            "ok": False,
            "remote_killed": False,
            "leases_released": 0,
            "worker_id": wid,
            "error": kill_error or "Remote kill could not be verified.",
            "billing_reminder": billing_warn,
        }

    released = 0
    if release_leases and db is not None:
        if wid:
            released = db.release_synth_leases(worker_id=wid)
        else:
            emit("[autodl-warn] No worker_id in state; refusing to blindly release all autodl:* leases.")

    if st:
        st["phase"] = "stopped"
        st["error"] = None
        _save_autodl_state(ws, st)

    return {
        "ok": True,
        "remote_killed": True,
        "leases_released": released,
        "worker_id": wid,
        "error": None,
        "billing_reminder": "⚠️ AutoDL 容器内停进程不会停止计费！请务必前往 AutoDL 网页控制台点击【关机】。",
    }


def _fetch_remote_voice_cache(cli: Any, remote_base: str) -> tuple[set[str], dict[str, str]]:
    """Return `(existing_wav_stems, recorded_sha256_by_cache_key)` from the remote host."""
    rb = _validate_remote_base(remote_base)
    q_voices = shlex.quote(f"{rb}/work/voices")
    q_hashes = shlex.quote(f"{rb}/work/voices/.voice_hashes.json")
    _, existing_out, _ = _ssh_exec(
        cli,
        f"ls -1 {q_voices}/*.wav 2>/dev/null | xargs -r -n1 basename || true",
        timeout=30,
    )
    existing_stems = {Path(x.strip()).stem for x in existing_out.splitlines() if x.strip()}
    rc_h, hash_out, _ = _ssh_exec(
        cli,
        f"cat {q_hashes} 2>/dev/null || echo '{{}}'",
        timeout=20,
    )
    recorded_hashes: dict[str, str] = {}
    if rc_h == 0 and hash_out.strip():
        try:
            obj = json.loads(hash_out.strip())
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(v, dict):
                        recorded_hashes[str(k)] = str(v.get("sha256") or "")
                    elif isinstance(v, str):
                        recorded_hashes[str(k)] = v
        except Exception:
            recorded_hashes = {}
    return existing_stems, recorded_hashes


def _build_launch_cmd(remote_base: str, checkpoint_lines: int, *, resume: bool = False) -> str:
    rb = _validate_remote_base(remote_base)
    q_worker = shlex.quote(f"{rb}/autodl_synth_worker.py")
    q_base = shlex.quote(rb)
    q_payload = shlex.quote(f"{rb}/shard_payload.json.gz")
    q_log = shlex.quote(f"{rb}/worker.log")
    q_pid = shlex.quote(f"{rb}/worker.pid")
    ckpt = max(200, int(checkpoint_lines))
    resume_flag = " --resume" if resume else ""
    return (
        "export PATH=/root/miniconda3/bin:/usr/local/bin:$PATH; "
        f"if command -v setsid >/dev/null 2>&1; then "
        f"setsid python3 -u {q_worker} --base-dir {q_base} --payload {q_payload} "
        f"--checkpoint-lines {ckpt}{resume_flag} > {q_log} 2>&1 < /dev/null & "
        f"else "
        f"nohup python3 -u {q_worker} --base-dir {q_base} --payload {q_payload} "
        f"--checkpoint-lines {ckpt}{resume_flag} > {q_log} 2>&1 < /dev/null & "
        f"fi; "
        "pid=$!; "
        f"printf '{{\"pid\":%s,\"pgid\":%s,\"tag\":\"autodl_synth_worker.py\"}}\\n' \"$pid\" \"$pid\" > {q_pid}; "
        "sleep 0.5; "
        "if ! kill -0 \"$pid\" 2>/dev/null; then echo DEAD_ON_START; exit 1; fi; "
        "echo \"$pid\""
    )


def _save_claimed_keys(job_dir: Path, keys: list[str]) -> Path:
    job_dir.mkdir(parents=True, exist_ok=True)
    p = job_dir / "claimed_keys.json.gz"
    tmp = p.with_suffix(".gz.tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=5) as f:
        json.dump(keys, f)
    tmp.replace(p)
    return p


def _load_claimed_keys(job_dir: Path) -> list[str]:
    p = job_dir / "claimed_keys.json.gz"
    if not p.exists():
        return []
    try:
        with gzip.open(p, "rt", encoding="utf-8") as f:
            obj = json.load(f)
        return [str(k) for k in obj if k] if isinstance(obj, list) else []
    except Exception:
        return []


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
    host_key_fingerprint: str = "",
    resume: bool = False,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run full streaming synthesis on an AutoDL / SSH Linux GPU host with live SQLite checkpoint imports.

    `shard_size=0` claims 100% of remaining unleased pending unique lines in one sweep.
    """
    emit = log_fn or _default_emit
    old_state = _load_autodl_state(ws) if resume else None

    if resume and old_state:
        eff_ssh = (ssh_command or "").strip()
        if eff_ssh:
            h, p, u = parse_ssh_command(eff_ssh, host=host, port=port, user=user)
        elif (host or "").strip():
            eff_user = (user or "").strip() or str(old_state.get("user") or "").strip() or "root"
            h, p, u = parse_ssh_command("", host=host, port=port, user=eff_user)
        else:
            eff_host = str(old_state.get("host") or "").strip()
            eff_port = int(port) if (port and port != 22) else int(old_state.get("port") or 22)
            eff_user = (
                (user or "").strip()
                if (user and user.strip() and user.strip() != "root")
                else (str(old_state.get("user") or "").strip() or (user or "").strip() or "root")
            )
            h, p, u = parse_ssh_command("", host=eff_host, port=eff_port, user=eff_user)
        if remote_base == DEFAULT_REMOTE_BASE and old_state.get("remote_base"):
            rb = _validate_remote_base(str(old_state["remote_base"]))
        else:
            rb = _validate_remote_base(remote_base)
        eff_fp = (host_key_fingerprint or str(old_state.get("host_key_fingerprint") or "")).strip()
    else:
        h, p, u = parse_ssh_command(ssh_command, host=host, port=port, user=user)
        rb = _validate_remote_base(remote_base)
        eff_fp = (host_key_fingerprint or "").strip()

    pw = password or os.environ.get("AUTODL_SSH_PASSWORD", "")
    if not pw:
        raise ValueError("SSH password is required (pass --password or set AUTODL_SSH_PASSWORD).")

    audio_root = ws / "audio"
    audio_root.mkdir(parents=True, exist_ok=True)
    run_uid = uuid.uuid4().hex[:12]

    if resume and old_state and old_state.get("shard_id"):
        st = dict(old_state)
        st["host"] = h
        st["port"] = p
        st["user"] = u
        st["remote_base"] = rb
        if eff_fp:
            st["host_key_fingerprint"] = eff_fp
        wid = worker_id.strip() or str(st.get("worker_id") or f"autodl:{run_uid}")
        st["worker_id"] = wid
        shard_id = str(st["shard_id"])
        stage_dir = Path(str(st.get("stage_dir") or "")) if st.get("stage_dir") else (ws / "autodl_stage" / shard_id)
        if not stage_dir.exists() and (ws / "autodl_stage" / "shard_payload.json.gz").exists():
            stage_dir = ws / "autodl_stage"
    else:
        wid = worker_id.strip() or f"autodl:{run_uid}"
        shard_id = f"autodl_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{run_uid[:6]}"
        stage_dir = ws / "autodl_stage" / shard_id
        st = {
            "shard_id": shard_id,
            "worker_id": wid,
            "host": h,
            "port": p,
            "user": u,
            "remote_base": rb,
            "stage_dir": str(stage_dir),
            "phase": "init",
            "shard_size": 0,
            "imported_parts": [],
            "imported_ok": 0,
            "imported_fail": 0,
            "imported_audio_ms": 0,
            "started_at": datetime.now().isoformat(timespec="seconds"),
        }
        if eff_fp:
            st["host_key_fingerprint"] = eff_fp

    stage_dir.mkdir(parents=True, exist_ok=True)
    dl_tmp = stage_dir / "pulled_tars"
    dl_tmp.mkdir(parents=True, exist_ok=True)

    worker_script = COLAB_DIR / "autodl_synth_worker.py"
    patch_script = COLAB_DIR / "fast_runtime_patch.py"
    chunk_script = COLAB_DIR / "remote_synth_chunk.py"
    for req_f in (worker_script, patch_script, chunk_script):
        if not req_f.exists():
            raise FileNotFoundError(f"Required worker script missing: {req_f}")

    cli_main = None
    claimed_keys: list[str] = []
    leases_active = False
    keep_leases_on_exit = False
    worker_launched = False

    def _upload_scripts_and_sync_voices(
        cli_conn: Any,
        *,
        gz_path: Path,
        voice_manifest: dict[str, dict[str, Any]],
        needed_voices: dict[str, tuple[Path, str]],
        include_payload: bool = True,
    ) -> None:
        q_out = shlex.quote(f"{rb}/out")
        q_voices = shlex.quote(f"{rb}/work/voices")
        rc_mk, _, err_mk = _ssh_exec(cli_conn, f"mkdir -p {q_out} {q_voices}", timeout=20)
        if rc_mk != 0:
            raise RuntimeError(f"Failed to create remote dirs (rc={rc_mk}): {err_mk[:200]}")

        sftp0 = cli_conn.open_sftp()
        try:
            uploads = [
                (worker_script, "autodl_synth_worker.py"),
                (patch_script, "fast_runtime_patch.py"),
                (chunk_script, "remote_synth_chunk.py"),
            ]
            if include_payload:
                uploads.append((gz_path, "shard_payload.json.gz"))
            for lp, rname in uploads:
                sftp0.put(str(lp), f"{rb}/{rname}")
            hf_tok = _read_dotenv_hf_token()
            if hf_tok:
                with sftp0.open(f"{rb}/.hf_token", "w") as tf:
                    tf.write(hf_tok)
                sftp0.chmod(f"{rb}/.hf_token", 0o600)
        finally:
            sftp0.close()

        existing_stems, remote_hashes = _fetch_remote_voice_cache(cli_conn, rb)
        missing_voices: list[tuple[str, Path, str]] = []
        for ckey, (vp, full_sha) in needed_voices.items():
            if ckey in existing_stems and remote_hashes.get(ckey) == full_sha:
                continue
            missing_voices.append((ckey, vp, full_sha))

        boot_err: list[str] = []
        up_err: list[str] = []

        def _do_bootstrap() -> None:
            try:
                c_b = _ssh_connect(h, p, u, pw, host_key_fingerprint=eff_fp, log_fn=emit)
                try:
                    emit("[autodl] Verifying remote Python/CUDA env & HF weights...")
                    rc, out, err = _ssh_exec(
                        c_b,
                        "export PATH=/root/miniconda3/bin:/usr/local/bin:$PATH; "
                        f"python3 -u {shlex.quote(f'{rb}/autodl_synth_worker.py')} "
                        f"--base-dir {shlex.quote(rb)} --bootstrap-only",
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
                    emit(
                        f"[autodl] All {len(needed_voices)} needed voices matched remote content-hash cache — skipping upload!"
                    )
                    return
                emit(
                    f"[autodl] Syncing {len(missing_voices)}/{len(needed_voices)} missing/changed voices "
                    f"({len(needed_voices) - len(missing_voices)} hash-verified cached)..."
                )
                _upload_voices_fast_opus(
                    host=h,
                    port=p,
                    user=u,
                    password=pw,
                    remote_base=rb,
                    voice_files=missing_voices,
                    streams=4,
                    host_key_fingerprint=eff_fp,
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

    try:
        if resume and old_state and old_state.get("shard_id"):
            emit(
                f"[autodl] Resuming shard={shard_id} worker={wid} "
                f"({st.get('imported_ok', 0)}/{st.get('shard_size', 0)} already imported)..."
            )
            saved_keys = _load_claimed_keys(stage_dir)
            if saved_keys:
                # Filter out already-done keys and renew/re-claim remaining shard leases
                rem_keys: list[str] = []
                for off in range(0, len(saved_keys), 500):
                    chunk = saved_keys[off : off + 500]
                    ph = ",".join("?" for _ in chunk)
                    done_rows = {
                        str(r[0])
                        for r in db.conn.execute(
                            f"SELECT dedup_key FROM lines WHERE dedup_key IN ({ph}) AND status = 'done'",
                            chunk,
                        ).fetchall()
                    }
                    rem_keys.extend(k for k in chunk if k not in done_rows)
                if rem_keys:
                    renewed = list(db.claim_synth_leases(rem_keys, wid, ttl_minutes=720))
                    claimed_keys = renewed
                    leases_active = bool(renewed)
                    emit(f"[autodl] Renewed/re-claimed {len(renewed)}/{len(rem_keys)} pending shard leases.")

            cli_main = _ssh_connect(h, p, u, pw, host_key_fingerprint=eff_fp, log_fn=emit)
            _, chk_out, _ = _ssh_exec(cli_main, _build_pidfile_check_cmd(rb), timeout=20)
            chk_word = (chk_out.strip().splitlines() or ["DEAD"])[-1]
            if chk_word.startswith("ALIVE") or chk_word == "DONE":
                worker_launched = True
                emit(f"[autodl] Re-attached to remote worker status={chk_word}.")
            else:
                emit("[autodl] Remote worker is DEAD — relaunching in resume mode preserving existing progress...")
                gz_path = stage_dir / "shard_payload.json.gz"
                rc_pl, _, _ = _ssh_exec(cli_main, f"test -f {shlex.quote(f'{rb}/shard_payload.json.gz')}", timeout=15)
                need_upload_payload = rc_pl != 0
                if need_upload_payload and not gz_path.exists():
                    raise RuntimeError(
                        f"Cannot resume dead remote worker: shard_payload.json.gz missing both remotely and at {gz_path}"
                    )

                needed_voices: dict[str, tuple[Path, str]] = {}
                voice_manifest: dict[str, dict[str, Any]] = {}
                if gz_path.exists():
                    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
                        pl_obj = json.load(f)
                    speakers_map = {s["speaker_id"]: s for s in db.get_speakers(enabled_only=False)}
                    raw_vm = pl_obj.get("voice_manifest") or {}
                    for ckey, meta in raw_vm.items():
                        if not isinstance(meta, dict):
                            continue
                        sid = str(meta.get("speaker_id") or "")
                        sp = speakers_map.get(sid) or {}
                        ref_p = (ws / sp["ref_audio_path"]) if sp.get("ref_audio_path") else None
                        if ref_p and ref_p.exists():
                            full_sha = _sha256_file(ref_p)
                            if full_sha == str(meta.get("sha256") or ""):
                                needed_voices[ckey] = (ref_p, full_sha)
                                voice_manifest[ckey] = meta

                _upload_scripts_and_sync_voices(
                    cli_main,
                    gz_path=gz_path,
                    voice_manifest=voice_manifest,
                    needed_voices=needed_voices,
                    include_payload=need_upload_payload,
                )
                # Remove only stale autodl_done.json; keep autodl_progress.json & autodl_part_*.tar!
                _ssh_exec(cli_main, f"rm -f {shlex.quote(f'{rb}/out/autodl_done.json')}", timeout=15)
                rc_launch, pid_out, err_launch = _ssh_exec(
                    cli_main,
                    _build_launch_cmd(rb, checkpoint_lines, resume=True),
                    timeout=25,
                )
                if rc_launch != 0 or "DEAD_ON_START" in pid_out:
                    raise RuntimeError(
                        f"Failed to relaunch remote worker in resume mode (rc={rc_launch}): {(err_launch or pid_out)[:300]}"
                    )
                st["remote_pid"] = pid_out.strip().splitlines()[-1] if pid_out.strip() else ""
                st["phase"] = "running"
                _save_autodl_state(ws, st)
                worker_launched = True
                emit(f"[autodl] Relaunched remote worker PID={st['remote_pid']} in resume mode!")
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
            claimed = list(db.claim_synth_leases(raw_keys, wid, ttl_minutes=720))
            claimed_set = set(claimed)
            claimed_keys = claimed
            leases_active = bool(claimed_keys)
            selected = [g for g in selected if str(g["dedup_key"]) in claimed_set]
            if not selected:
                leases_active = False
                raise RuntimeError("All candidate lines were leased concurrently by another worker.")

            _save_claimed_keys(stage_dir, claimed_keys)

            speakers_map = {s["speaker_id"]: s for s in db.get_speakers(enabled_only=False)}
            needed_voices = {}
            voice_manifest = {}
            speaker_hash_cache: dict[str, tuple[str, str, Path]] = {}
            items_payload: list[dict[str, Any]] = []
            for g in selected:
                sid = str(g.get("speaker_id") or "narrator")
                sp = speakers_map.get(sid) or {}
                ref_p = (ws / sp["ref_audio_path"]) if sp.get("ref_audio_path") else None
                has_ref = bool(ref_p and ref_p.exists())
                ckey = ""
                full_sha = ""
                if has_ref and ref_p is not None:
                    cached = speaker_hash_cache.get(sid)
                    if cached is None or cached[2] != ref_p:
                        full_sha = _sha256_file(ref_p)
                        ckey = _voice_cache_key(sid, full_sha)
                        speaker_hash_cache[sid] = (ckey, full_sha, ref_p)
                        needed_voices[ckey] = (ref_p, full_sha)
                        voice_manifest[ckey] = {
                            "speaker_id": sid,
                            "sha256": full_sha,
                            "cache_key": ckey,
                            "size": ref_p.stat().st_size,
                        }
                    else:
                        ckey, full_sha, _ = cached
                items_payload.append({
                    "dedup_key": str(g["dedup_key"]),
                    "speaker_id": sid,
                    "tts_text": str(g["tts_text"]),
                    "style_caption": str(g.get("style_caption") or ""),
                    "voice": ckey if has_ref else "none",
                    "voice_hash": full_sha[:12] if has_ref else "",
                    "voice_sha256": full_sha if has_ref else "",
                    "voice_cache_key": ckey if has_ref else "",
                    "voice_caption": "" if has_ref else str(sp.get("voice_caption") or ""),
                })

            payload_obj = {
                "shard_id": shard_id,
                "worker_id": wid,
                "audio_quality": audio_quality,
                "checkpoint_lines": max(200, int(checkpoint_lines)),
                "ref_pad_bucket": 128,
                "voice_manifest": voice_manifest,
                "items": items_payload,
            }
            gz_path = stage_dir / "shard_payload.json.gz"
            with gzip.open(gz_path, "wt", encoding="utf-8", compresslevel=5) as f:
                json.dump(payload_obj, f, ensure_ascii=False, separators=(",", ":"))

            st["shard_size"] = len(items_payload)
            st["claimed_count"] = len(claimed_keys)
            st["phase"] = "uploading_and_bootstrapping"
            _save_autodl_state(ws, st)
            emit(
                f"[autodl] Claimed {len(items_payload)} unique lines ({wid}, order={order}) -> "
                f"{gz_path.stat().st_size / (1024 * 1024):.2f} MiB gzip"
            )

            # 2) Upload scripts + payload + optional HF token + sync content-hashed voices
            cli_main = _ssh_connect(h, p, u, pw, host_key_fingerprint=eff_fp, log_fn=emit)
            _upload_scripts_and_sync_voices(
                cli_main,
                gz_path=gz_path,
                voice_manifest=voice_manifest,
                needed_voices=needed_voices,
                include_payload=True,
            )

            # Clean stale remote checkpoints and launch detached worker in its own process group
            q_out = shlex.quote(f"{rb}/out")
            q_done = shlex.quote(f"{rb}/out/autodl_done.json")
            q_prog = shlex.quote(f"{rb}/out/autodl_progress.json")
            _ssh_exec(
                cli_main,
                f"rm -f {q_out}/autodl_part_*.tar {q_done} {q_prog}",
                timeout=20,
            )
            rc_launch, pid_out, err_launch = _ssh_exec(
                cli_main,
                _build_launch_cmd(rb, checkpoint_lines, resume=False),
                timeout=25,
            )
            if rc_launch != 0 or "DEAD_ON_START" in pid_out:
                raise RuntimeError(
                    f"Failed to launch remote worker (rc={rc_launch}): {(err_launch or pid_out)[:300]}"
                )
            st["remote_pid"] = pid_out.strip().splitlines()[-1] if pid_out.strip() else ""
            st["phase"] = "running"
            _save_autodl_state(ws, st)
            worker_launched = True
            emit(f"[autodl] Launched remote worker PID={st['remote_pid']} for {st['shard_size']} unique lines!")

        # 3) Streaming pull loop: import every finished autodl_part_NNNN.tar live
        imported_set = set(st.get("imported_parts") or [])
        last_log_tail = ""
        poll_count = 0
        q_out = shlex.quote(f"{rb}/out")
        q_log = shlex.quote(f"{rb}/worker.log")
        check_cmd = _build_pidfile_check_cmd(rb)

        while True:
            if cancel_event is not None and cancel_event.is_set():
                emit("[autodl] Cancellation requested — stopping remote worker and releasing remaining leases...")
                stop_res = stop_autodl_worker(
                    ws,
                    db=db,
                    host=h,
                    port=p,
                    user=u,
                    password=pw,
                    worker_id=wid,
                    host_key_fingerprint=eff_fp,
                    release_leases=True,
                    log_fn=emit,
                )
                keep_leases_on_exit = True
                if stop_res.get("ok"):
                    st["phase"] = "cancelled"
                    _save_autodl_state(ws, st)
                return {
                    "ok": False,
                    "cancelled": True,
                    "remote_killed": bool(stop_res.get("remote_killed")),
                    "leases_released": int(stop_res.get("leases_released") or 0),
                    "imported_ok": int(st["imported_ok"]),
                    "imported_fail": int(st["imported_fail"]),
                    "error": stop_res.get("error"),
                    "billing_reminder": "⚠️ 任务已中止。请立即前往 AutoDL 网页控制台点击【关机】停止计费！",
                }

            try:
                if cli_main is None or cli_main.get_transport() is None or not cli_main.get_transport().is_active():
                    cli_main = _ssh_connect(h, p, u, pw, host_key_fingerprint=eff_fp, log_fn=emit)

                _, ls_out, _ = _ssh_exec(
                    cli_main,
                    f"ls -1 {q_out}/autodl_part_*.tar 2>/dev/null | sort || true",
                    timeout=20,
                )
                ready_parts = [Path(x.strip()).name for x in ls_out.splitlines() if x.strip().endswith(".tar")]
                new_parts = [pn for pn in ready_parts if pn not in imported_set]

                if new_parts:
                    sftp = cli_main.open_sftp()
                    try:
                        for pname in new_parts:
                            rpath = f"{rb}/out/{pname}"
                            lpath = dl_tmp / pname
                            t_dl0 = time.time()
                            sftp.get(rpath, str(lpath))
                            dt_dl = max(0.1, time.time() - t_dl0)
                            mb = lpath.stat().st_size / (1024 * 1024)
                            ok_n, fail_n, ms_n = _import_part_tar(
                                db,
                                audio_root,
                                lpath,
                                worker_id=wid,
                            )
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
                                f"Imported {pname} ({mb:.1f} MiB in {dt_dl:.1f}s, {mb / dt_dl:.1f} MiB/s) "
                                f"-> +{ok_n} ok / +{fail_n} fail | {done_tot}/{st['shard_size']}"
                            )
                            emit(f"[autodl-pull] {label}")
                            if on_progress:
                                on_progress(done_tot, max(1, int(st["shard_size"])), label)
                    finally:
                        sftp.close()

                _, done_chk, _ = _ssh_exec(cli_main, check_cmd, timeout=15)
                raw_status = (done_chk.strip().splitlines() or ["ALIVE"])[-1]
                status_word = "ALIVE" if raw_status.startswith("ALIVE") else raw_status

                poll_count += 1
                if poll_count % 3 == 0 or new_parts or status_word != "ALIVE":
                    _, tail_out, _ = _ssh_exec(
                        cli_main,
                        "grep -E 'autodl-progress|autodl-worker|warmup|\\[ok\\]|RPGV_AUTODL_DONE|Traceback|Error' "
                        f"{q_log} 2>/dev/null | tail -n 2 || true",
                        timeout=15,
                    )
                    tail_clean = tail_out.strip()
                    if tail_clean and tail_clean != last_log_tail:
                        last_log_tail = tail_clean
                        for ln in tail_clean.splitlines():
                            emit(f"[autodl-remote] {ln}")

                if status_word == "DONE":
                    _, ls2, _ = _ssh_exec(
                        cli_main,
                        f"ls -1 {q_out}/autodl_part_*.tar 2>/dev/null | sort || true",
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
                    leases_active = False
                    keep_leases_on_exit = True
                    st["phase"] = "complete"
                    st["error"] = None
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
                    _, err_tail, _ = _ssh_exec(cli_main, f"tail -n 30 {q_log} 2>/dev/null || true", timeout=15)
                    db.release_synth_leases(worker_id=wid)
                    leases_active = False
                    keep_leases_on_exit = True
                    st["phase"] = "error"
                    st["error"] = err_tail[-1000:]
                    _save_autodl_state(ws, st)
                    raise RuntimeError(f"Remote AutoDL worker exited unexpectedly:\n{err_tail[-1200:]}")
            except (RuntimeError, ValueError):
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
    except BaseException as exc:
        if leases_active and not keep_leases_on_exit:
            if worker_launched:
                emit("[autodl] Aborting live run — attempting remote stop before releasing leases...")
                stop_res = stop_autodl_worker(
                    ws,
                    db=db,
                    host=h,
                    port=p,
                    user=u,
                    password=pw,
                    worker_id=wid,
                    host_key_fingerprint=eff_fp,
                    release_leases=True,
                    log_fn=emit,
                )
                if not stop_res.get("remote_killed"):
                    emit(
                        "[autodl-warn] Remote worker could not be verified stopped; "
                        "retaining leases so --resume can re-attach or stop can be retried safely."
                    )
                if not isinstance(exc, KeyboardInterrupt) and st.get("phase") not in ("complete", "stopped", "cancelled"):
                    st["phase"] = "error"
                    st["error"] = str(exc)[:1000]
                    try:
                        _save_autodl_state(ws, st)
                    except Exception:
                        pass
            else:
                try:
                    if claimed_keys:
                        released = db.release_synth_leases(worker_id=wid, dedup_keys=claimed_keys)
                    else:
                        released = db.release_synth_leases(worker_id=wid)
                    emit(f"[autodl] Released {released} leases for {wid} after failure/interrupt.")
                except Exception as rel_exc:
                    emit(f"[autodl-warn] Failed to release leases for {wid}: {rel_exc}")
                if st.get("phase") not in ("complete", "stopped", "cancelled"):
                    st["phase"] = "error"
                    st["error"] = str(exc)[:1000]
                    try:
                        _save_autodl_state(ws, st)
                    except Exception:
                        pass
        raise
    finally:
        try:
            if cli_main is not None:
                cli_main.close()
        except Exception:
            pass
