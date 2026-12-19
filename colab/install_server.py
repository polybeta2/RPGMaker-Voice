"""Colab GPU script: install uv, cloudflared, ffmpeg, and Aratako/Irodori-TTS-Server (cu128).

Safe to re-run (idempotent). All runtime artifacts live on local /content & /tmp (never Drive).
"""

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

SERVER_DIR = Path("/content/Irodori-TTS-Server")
CLOUDFLARED_BIN = Path("/usr/local/bin/cloudflared")

# Explicit version/ref pins (all overridable via environment variables)
CLOUDFLARED_VERSION = os.environ.get("RPGV_CLOUDFLARED_VERSION", "").strip()
CLOUDFLARED_URL = os.environ.get(
    "RPGV_CLOUDFLARED_URL",
    (
        f"https://github.com/cloudflare/cloudflared/releases/download/{CLOUDFLARED_VERSION}/cloudflared-linux-amd64"
        if CLOUDFLARED_VERSION
        else "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
    ),
).strip()
CLOUDFLARED_SHA256 = os.environ.get("RPGV_CLOUDFLARED_SHA256", "").strip().lower()
UV_SPEC = os.environ.get("RPGV_UV_SPEC", "uv>=0.5,<1.0").strip()
SERVER_REPO_URL = os.environ.get(
    "RPGV_SERVER_REPO_URL",
    "https://github.com/Aratako/Irodori-TTS-Server.git",
).strip()
SERVER_REF = os.environ.get("RPGV_SERVER_REF", "").strip()


def run(cmd: list[str], cwd: Path | None = None, check: bool = True) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=check)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def main() -> None:
    print("=== [1/3] System Tools (ffmpeg + cloudflared + uv) ===", flush=True)
    if not shutil.which("ffmpeg"):
        run(["apt-get", "update", "-qq"])
        run(["apt-get", "install", "-y", "-qq", "ffmpeg"])
    else:
        print("[ok] ffmpeg already installed", flush=True)

    if not shutil.which("cloudflared"):
        tmp_cf = CLOUDFLARED_BIN.with_suffix(".tmp")
        try:
            run([
                "curl",
                "-fsSL",
                "--max-time",
                "120",
                CLOUDFLARED_URL,
                "-o",
                str(tmp_cf),
            ])
            actual_sha = _sha256_file(tmp_cf)
            if CLOUDFLARED_SHA256:
                if actual_sha != CLOUDFLARED_SHA256:
                    raise RuntimeError(
                        f"cloudflared SHA256 mismatch: expected {CLOUDFLARED_SHA256}, got {actual_sha}"
                    )
                print(f"[ok] cloudflared SHA256 verified ({actual_sha})", flush=True)
            else:
                print(f"[info] cloudflared SHA256={actual_sha}", flush=True)
            tmp_cf.chmod(0o755)
            os.replace(tmp_cf, CLOUDFLARED_BIN)
            print(f"[ok] cloudflared installed from {CLOUDFLARED_URL}", flush=True)
        except Exception:
            tmp_cf.unlink(missing_ok=True)
            raise
    else:
        print("[ok] cloudflared already installed", flush=True)

    if not shutil.which("uv"):
        run([sys.executable, "-m", "pip", "install", "-q", UV_SPEC])
    else:
        print("[ok] uv already installed", flush=True)

    print("\n=== [2/3] Clone Aratako/Irodori-TTS-Server ===", flush=True)
    if not SERVER_DIR.exists():
        if SERVER_REF:
            run(["git", "clone", "--no-checkout", SERVER_REPO_URL, str(SERVER_DIR)])
            run(["git", "checkout", "--detach", SERVER_REF], cwd=SERVER_DIR)
        else:
            run(["git", "clone", "--depth", "1", SERVER_REPO_URL, str(SERVER_DIR)])
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(SERVER_DIR), capture_output=True, text=True, check=False
        )
        if head.returncode == 0 and head.stdout.strip():
            print(f"[ok] Irodori-TTS-Server commit={head.stdout.strip()}", flush=True)
    else:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(SERVER_DIR), capture_output=True, text=True, check=False
        )
        cur_sha = head.stdout.strip() if head.returncode == 0 else "unknown"
        if SERVER_REF and cur_sha != "unknown" and not cur_sha.startswith(SERVER_REF):
            print(
                f"[warn] {SERVER_DIR} already exists at {cur_sha} (requested RPGV_SERVER_REF={SERVER_REF})",
                flush=True,
            )
        else:
            print(f"[ok] {SERVER_DIR} already exists (commit={cur_sha})", flush=True)

    print("\n=== [3/3] Sync CUDA 12.8 Python environment (uv sync --extra cu128) ===", flush=True)
    uv_bin = shutil.which("uv") or "uv"
    run([uv_bin, "sync", "--extra", "cu128"], cwd=SERVER_DIR)
    print("\n=== Irodori-TTS-Server Installation Complete ===", flush=True)


if __name__ == "__main__":
    main()
