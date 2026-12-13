"""Colab GPU script: install uv, cloudflared, ffmpeg, and Aratako/Irodori-TTS-Server (cu128).

Safe to re-run (idempotent). All runtime artifacts live on local /content & /tmp (never Drive).
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

SERVER_DIR = Path("/content/Irodori-TTS-Server")
CLOUDFLARED_BIN = Path("/usr/local/bin/cloudflared")


def run(cmd: list[str], cwd: Path | None = None, check: bool = True) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=check)


def main() -> None:
    print("=== [1/3] System Tools (ffmpeg + cloudflared + uv) ===", flush=True)
    if not shutil.which("ffmpeg"):
        run(["apt-get", "update", "-qq"])
        run(["apt-get", "install", "-y", "-qq", "ffmpeg"])
    else:
        print("[ok] ffmpeg already installed", flush=True)

    if not shutil.which("cloudflared"):
        run([
            "curl",
            "-fsSL",
            "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
            "-o",
            str(CLOUDFLARED_BIN),
        ])
        CLOUDFLARED_BIN.chmod(0o755)
        print("[ok] cloudflared installed", flush=True)
    else:
        print("[ok] cloudflared already installed", flush=True)

    if not shutil.which("uv"):
        run([sys.executable, "-m", "pip", "install", "-q", "-U", "uv"])
    else:
        print("[ok] uv already installed", flush=True)

    print("\n=== [2/3] Clone Aratako/Irodori-TTS-Server ===", flush=True)
    if not SERVER_DIR.exists():
        run([
            "git",
            "clone",
            "--depth",
            "1",
            "https://github.com/Aratako/Irodori-TTS-Server.git",
            str(SERVER_DIR),
        ])
    else:
        print(f"[ok] {SERVER_DIR} already exists", flush=True)

    print("\n=== [3/3] Sync CUDA 12.8 Python environment (uv sync --extra cu128) ===", flush=True)
    uv_bin = shutil.which("uv") or "uv"
    run([uv_bin, "sync", "--extra", "cu128"], cwd=SERVER_DIR)
    print("\n=== Irodori-TTS-Server Installation Complete ===", flush=True)


if __name__ == "__main__":
    main()
