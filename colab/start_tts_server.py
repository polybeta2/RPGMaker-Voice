"""Start Aratako/Irodori-TTS-Server + Cloudflare HTTP/2 Quick Tunnel on a Colab L4 VM.

Copies concrete (symlink-free) model folders from Google Drive to fast local NVMe SSD
(/content/models/) to avoid Google Drive FUSE mmap/symlink issues.
All voices/logs stay strictly in /tmp/tts_work (zero R18 files written to Google Drive).
"""

import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

SERVER_DIR = Path("/content/Irodori-TTS-Server")
DRIVE_MODELS = Path("/content/drive/MyDrive/Irodori-TTS/models")
LOCAL_MODELS = Path("/content/models")
WORK_DIR = Path("/tmp/tts_work")
VOICES_DIR = WORK_DIR / "voices"
SERVER_LOG = WORK_DIR / "server.log"
TUNNEL_LOG = WORK_DIR / "cloudflared.log"
LAUNCH_CFG = Path("/tmp/rpgv_launch.json")
PORT = 8088

MODE_MAP = {
    "cast": ("v5-Small", "Aratako/Irodori-TTS-v5-Small"),
    "full": ("v5-Small", "Aratako/Irodori-TTS-v5-Small"),
    "synth": ("v5-Small-MF", "Aratako/Irodori-TTS-v5-Small-MF"),
}


def port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def find_tunnel_url() -> str | None:
    if not TUNNEL_LOG.exists():
        return None
    text = TUNNEL_LOG.read_text(encoding="utf-8", errors="ignore")
    matches = re.findall(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", text)
    return matches[-1] if matches else None


def stage_model_to_nvme(folder_name: str) -> Path | None:
    src = DRIVE_MODELS / folder_name
    dst = LOCAL_MODELS / folder_name
    if dst.exists() and any(dst.rglob("*.safetensors")):
        print(f"[ok] NVMe model already staged: {dst}", flush=True)
        return dst
    if src.exists() and any(src.rglob("*.safetensors")):
        print(f"[stage] Copying {src} -> {dst} (local NVMe)...", flush=True)
        t0 = time.time()
        LOCAL_MODELS.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(src, dst, symlinks=False)
        print(f"[ok] Staged {folder_name} in {time.time() - t0:.1f}s", flush=True)
        return dst
    return None


def main() -> None:
    if not SERVER_DIR.exists():
        print("[ERROR] /content/Irodori-TTS-Server missing. Run install_server.py first.", file=sys.stderr)
        sys.exit(1)

    cfg = {"mode": "synth", "max_batch_size": 12}
    if LAUNCH_CFG.exists():
        try:
            cfg.update(json.loads(LAUNCH_CFG.read_text(encoding="utf-8")))
        except Exception:
            pass

    mode = cfg.get("mode", "synth")
    max_batch = int(cfg.get("max_batch_size", 12))
    skip_tunnel = bool(cfg.get("skip_tunnel", False))
    hf_token = str(cfg.get("hf_token") or os.environ.get("HF_TOKEN") or "").strip()
    folder_name, hf_checkpoint = MODE_MAP.get(mode, MODE_MAP["synth"])
    api_key = secrets.token_hex(24)

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    VOICES_DIR.mkdir(parents=True, exist_ok=True)

    # Stop previous TTS server cleanly before switching mode/checkpoint,
    # but keep any healthy existing cloudflared quick tunnel alive to avoid trycloudflare 429 rate limits.
    subprocess.run(["pkill", "-f", "irodori_openai_tts"], check=False)
    time.sleep(1.5)

    # Stage models from Drive concrete folder if mounted; otherwise Irodori-TTS-Server downloads to local NVMe fast
    staged_model = stage_model_to_nvme(folder_name)
    staged_codec = stage_model_to_nvme("dacvae")

    env = os.environ.copy()
    env["HF_HOME"] = "/content/hf_local_cache"
    if hf_token:
        env["HF_TOKEN"] = hf_token
        env["HUGGING_FACE_HUB_TOKEN"] = hf_token
    env["IRODORI_HOST"] = "127.0.0.1"
    env["IRODORI_PORT"] = str(PORT)
    env["IRODORI_API_KEY"] = api_key
    if staged_model and (staged_model / "model.safetensors").exists():
        env["IRODORI_CHECKPOINT"] = str(staged_model / "model.safetensors")
        env.pop("IRODORI_HF_CHECKPOINT", None)
    else:
        env["IRODORI_HF_CHECKPOINT"] = hf_checkpoint
        env.pop("IRODORI_CHECKPOINT", None)

    if staged_codec:
        env["IRODORI_CODEC_REPO"] = str(staged_codec)
    else:
        env["IRODORI_CODEC_REPO"] = "Aratako/Semantic-DACVAE-Japanese-32dim"

    env["IRODORI_MODEL_PRECISION"] = "bf16"
    env["IRODORI_CODEC_PRECISION"] = "fp32"
    env["IRODORI_PRELOAD"] = "true"
    env["IRODORI_VOICES_DIR"] = str(VOICES_DIR)
    env["IRODORI_ALLOW_NO_REF_VOICE"] = "true"
    env["IRODORI_MAX_BATCH_SIZE"] = str(max_batch if mode == "synth" else min(max_batch, 4))
    env["IRODORI_BATCH_WAIT_MS"] = "100"
    env["IRODORI_EMPTY_CACHE_INTERVAL"] = "50"
    env["IRODORI_MAX_CONCURRENT_SYNTHESIS"] = "1"
    env["IRODORI_DEFAULT_RESPONSE_FORMAT"] = "flac"
    env.pop("IRODORI_DEFAULT_NUM_STEPS", None)  # Use model default (RF: 40, MF: 4)

    uv_bin = shutil.which("uv") or "uv"
    # Print actual GPU hardware & VRAM so A100-80GB vs A100-40GB vs G4 is immediately visible in logs
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        if smi.returncode == 0 and smi.stdout.strip():
            print(f"[gpu] {smi.stdout.strip()}", flush=True)
    except Exception:
        pass

    ckpt_desc = env.get("IRODORI_CHECKPOINT") or env.get("IRODORI_HF_CHECKPOINT")
    print(f"[1/2] Starting Irodori-TTS-Server (mode={mode}, ckpt={ckpt_desc}, batch={env['IRODORI_MAX_BATCH_SIZE']})...", flush=True)
    log_f = SERVER_LOG.open("wb")
    proc = subprocess.Popen(
        [
            uv_bin,
            "run",
            "--no-sync",
            "python",
            "-m",
            "irodori_openai_tts",
            "--host",
            "127.0.0.1",
            "--port",
            str(PORT),
        ],
        cwd=str(SERVER_DIR),
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    # Wait up to 240s, but fail immediately if server process exits!
    deadline = time.time() + 240
    ready = False
    while time.time() < deadline:
        if proc.poll() is not None:
            print(f"[ERROR] Irodori-TTS-Server exited early with code {proc.returncode}. Log:", file=sys.stderr)
            if SERVER_LOG.exists():
                print(SERVER_LOG.read_text(encoding="utf-8", errors="ignore")[-3000:], file=sys.stderr)
            sys.exit(1)
        if port_open(PORT):
            res = subprocess.run(
                ["curl", "-sS", "-m", "5", f"http://127.0.0.1:{PORT}/health"],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0 and res.stdout.strip().startswith("{"):
                print(f"[ok] Server ready on 127.0.0.1:{PORT}: {res.stdout.strip()[:200]}", flush=True)
                ready = True
                break
        time.sleep(2)

    if not ready:
        print("[ERROR] Irodori-TTS-Server failed to become ready within 240s. Tail log:", file=sys.stderr)
        if SERVER_LOG.exists():
            print(SERVER_LOG.read_text(encoding="utf-8", errors="ignore")[-3000:], file=sys.stderr)
        sys.exit(1)

    if skip_tunnel:
        print(f"[2/2] Skipping Cloudflare Quick Tunnel (using direct Colab SSH local port forward -> 127.0.0.1:{PORT})", flush=True)
        banner = json.dumps(
            {
                "url": f"http://127.0.0.1:{PORT}",
                "api_key": api_key,
                "mode": mode,
                "checkpoint": hf_checkpoint,
                "transport": "ssh",
            },
            ensure_ascii=False,
        )
        print(f"RPGV_CLOUD_JSON={banner}", flush=True)
        return

    def _wait_tunnel_ready(candidate_url: str, max_wait: float = 25.0) -> None:
        deadline_r = time.time() + max_wait
        att = 0
        while time.time() < deadline_r:
            att += 1
            if TUNNEL_LOG.exists():
                ltxt = TUNNEL_LOG.read_text(encoding="utf-8", errors="ignore")
                if "Registered tunnel connection" in ltxt:
                    print(f"[ok] Cloudflare edge registered (attempt {att}): {candidate_url}", flush=True)
                    time.sleep(2)
                    return
            res = subprocess.run(
                ["curl", "-sS", "-m", "8", f"{candidate_url}/health"],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0 and res.stdout.strip().startswith("{"):
                print(f"[ok] External tunnel verified on attempt {att}: {candidate_url}", flush=True)
                return
            time.sleep(2)
        print(f"[info] Proceeding with tunnel URL (DNS may still be warming inside VM): {candidate_url}", flush=True)

    # Reuse live cloudflared tunnel if already running & healthy (zero trycloudflare 429 on cast->synth switch!)
    url = None
    existing_url = find_tunnel_url()
    cf_alive = subprocess.run(["pgrep", "-f", "cloudflared tunnel"], capture_output=True).returncode == 0
    if existing_url and cf_alive:
        url = existing_url
        print(f"[2/2] Reusing live Cloudflare Quick Tunnel: {url}", flush=True)
    else:
        print("[2/2] Starting Cloudflare Quick Tunnel (HTTP/2)...", flush=True)
        for cf_try in range(1, 5):
            subprocess.run(["pkill", "-f", "cloudflared tunnel"], check=False)
            time.sleep(1.0)
            if TUNNEL_LOG.exists():
                TUNNEL_LOG.unlink()
            with TUNNEL_LOG.open("wb") as tlog:
                subprocess.Popen(
                    [
                        "cloudflared",
                        "tunnel",
                        "--protocol",
                        "http2",
                        "--url",
                        f"http://127.0.0.1:{PORT}",
                        "--no-autoupdate",
                    ],
                    stdout=tlog,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )

            deadline = time.time() + 45
            cand = None
            rate_limited = False
            while time.time() < deadline:
                cand = find_tunnel_url()
                if cand:
                    break
                if TUNNEL_LOG.exists():
                    log_txt = TUNNEL_LOG.read_text(encoding="utf-8", errors="ignore")
                    if "status 429" in log_txt or "Tunnelstore request failed" in log_txt:
                        rate_limited = True
                        break
                time.sleep(1)

            if cand:
                _wait_tunnel_ready(cand, max_wait=25.0)
                url = cand
                break
            wait_s = 15 * cf_try
            reason = "429 rate-limit" if rate_limited else "no URL within 45s"
            print(f"[warn] Cloudflare Quick Tunnel attempt {cf_try}/4 failed ({reason}); retrying in {wait_s}s...", flush=True)
            time.sleep(wait_s)

    if not url:
        print("[ERROR] Could not obtain Cloudflare tunnel URL after retries.", file=sys.stderr)
        if TUNNEL_LOG.exists():
            print(TUNNEL_LOG.read_text(encoding="utf-8", errors="ignore")[-1500:], file=sys.stderr)
        sys.exit(1)

    banner = json.dumps(
        {
            "url": url,
            "api_key": api_key,
            "mode": mode,
            "checkpoint": hf_checkpoint,
        },
        ensure_ascii=False,
    )
    print(f"RPGV_CLOUD_JSON={banner}", flush=True)


if __name__ == "__main__":
    main()
