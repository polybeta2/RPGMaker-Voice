"""Detached keepalive daemon for Colab L4 session & local Web Studio across AGY restarts.

Spawned via WMI Win32_Process.Create so it runs completely outside AGY's Windows Job Object.
- Heartbeats Colab session every 45s ONLY when no `synth-remote` is actively running
  (prevents Colab idle timeout & keeps TTS model warm in L4 VRAM without colliding).
- Automatically restarts `python -m rpgv ui --no-open` if port 8765 goes down after AGY closes.
- Auto-exits cleanly if:
    1) `<repo_root>/.keepalive.stop` exists, OR
    2) The Colab session disappears from `colab sessions`, OR
    3) Max TTL (3 hours) expires (safety guard against accidental CU burn).
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG_FILE = ROOT / ".keepalive.log"
PID_FILE = ROOT / ".keepalive.pid"
STOP_FILE = ROOT / ".keepalive.stop"
SESSION_NAME = sys.argv[1] if len(sys.argv) > 1 else "rpgvoice-full-1"
MAX_TTL_SEC = 3 * 3600
INTERVAL_SEC = 45


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}\n"
    try:
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(line)
    except Exception:
        pass


def port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1.5):
            return True
    except OSError:
        return False


def has_active_synth_remote() -> bool:
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*synth-remote*' }).Count",
            ],
            text=True,
            timeout=10,
            creationflags=subprocess.CREATE_NO_WINDOW,
        ).strip()
        return int(out or "0") > 0
    except Exception:
        return False


def ensure_webui() -> None:
    if port_open("127.0.0.1", 8765):
        return
    log("Web Studio port 8765 down (likely AGY restarted); relaunching detached `python -m rpgv ui --no-open`...")
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    subprocess.Popen(
        [sys.executable, "-m", "rpgv", "ui", "--no-open"],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP,
    )


def check_and_heartbeat_colab() -> bool:
    """Return True if session still exists, False if gone."""
    try:
        out = subprocess.check_output(
            ["colab", "sessions"],
            cwd=str(ROOT),
            text=True,
            stderr=subprocess.STDOUT,
            timeout=25,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    except Exception as exc:
        log(f"colab sessions error: {type(exc).__name__}: {exc}")
        return True  # transient network glitch; keep trying

    if f"[{SESSION_NAME}]" not in out:
        log(f"Session [{SESSION_NAME}] no longer active in `colab sessions`. Exiting keepalive.")
        return False

    if has_active_synth_remote():
        log(f"Session [{SESSION_NAME}] active and synth-remote is running; skipping heartbeat.")
        return True

    # Lightweight heartbeat via temp file (`colab exec` requires `-f <file>`)
    hb_file = ROOT / ".keepalive_hb.py"
    hb_code = (
        "import urllib.request, time\n"
        "t = int(time.time())\n"
        "try:\n"
        "    ok = urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).read().decode()[:80]\n"
        "except Exception as e:\n"
        "    ok = str(e)[:60]\n"
        "print('keepalive', t, ok)\n"
    )
    try:
        hb_file.write_text(hb_code, encoding="utf-8")
        res = subprocess.check_output(
            ["colab", "exec", "-s", SESSION_NAME, "--timeout", "25", "-f", str(hb_file)],
            cwd=str(ROOT),
            text=True,
            stderr=subprocess.STDOUT,
            timeout=35,
            creationflags=subprocess.CREATE_NO_WINDOW,
        ).strip()
        log(f"Heartbeat OK [{SESSION_NAME}]: {res.splitlines()[-1] if res else 'ok'}")
    except Exception as exc:
        log(f"Heartbeat warning [{SESSION_NAME}]: {type(exc).__name__}: {exc}")
    return True


def main() -> None:
    STOP_FILE.unlink(missing_ok=True)
    PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
    t0 = time.monotonic()
    log(f"Keepalive started (pid={os.getpid()}, session={SESSION_NAME}, ttl={MAX_TTL_SEC}s)")

    try:
        while True:
            if STOP_FILE.exists():
                log("Stop file detected; exiting cleanly.")
                break
            if time.monotonic() - t0 > MAX_TTL_SEC:
                log("Max TTL reached; exiting cleanly.")
                break

            ensure_webui()
            still_alive = check_and_heartbeat_colab()
            if not still_alive:
                break

            # Sleep in 5s slices so stop file reacts quickly
            for _ in range(INTERVAL_SEC // 5):
                if STOP_FILE.exists():
                    break
                time.sleep(5)
    finally:
        PID_FILE.unlink(missing_ok=True)
        log("Keepalive stopped.")


if __name__ == "__main__":
    main()
