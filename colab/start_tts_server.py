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
import signal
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
    num_instances = max(1, min(4, int(cfg.get("num_instances", 1)))) if (mode == "synth" and skip_tunnel) else 1
    batch_wait_ms = max(10, min(200, int(cfg.get("batch_wait_ms", 50))))
    empty_cache_interval = max(50, int(cfg.get("empty_cache_interval", 200)))
    fast_runtime = bool(cfg.get("fast_runtime", True))
    default_codec_prec = "fp16" if (mode == "synth" and fast_runtime) else "fp32"
    codec_precision = str(cfg.get("codec_precision") or default_codec_prec).strip().lower()
    if codec_precision not in ("fp32", "bf16", "fp16"):
        codec_precision = default_codec_prec
    decode_batch_size = max(1, int(cfg.get("decode_batch_size", 8)))
    torch_compile = bool(cfg.get("torch_compile", False))
    torch_compile_mode = str(cfg.get("torch_compile_mode") or "default").strip() or "default"
    default_num_steps = cfg.get("default_num_steps")
    hf_token = str(cfg.get("hf_token") or os.environ.get("HF_TOKEN") or "").strip()
    folder_name, hf_checkpoint = MODE_MAP.get(mode, MODE_MAP["synth"])
    api_key = secrets.token_hex(24)

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    VOICES_DIR.mkdir(parents=True, exist_ok=True)

    # Stop previous TTS server cleanly before switching mode/checkpoint,
    # but keep any healthy existing cloudflared quick tunnel alive to avoid trycloudflare 429 rate limits.
    subprocess.run(["pkill", "-f", "irodori_openai_tts"], check=False)
    subprocess.run(["pkill", "-f", "fast_runtime_patch.py"], check=False)
    for _ in range(12):
        r1 = subprocess.run(["pgrep", "-f", "irodori_openai_tts"], capture_output=True)
        r2 = subprocess.run(["pgrep", "-f", "fast_runtime_patch.py"], capture_output=True)
        if r1.returncode != 0 and r2.returncode != 0:
            break
        time.sleep(0.5)
    else:
        subprocess.run(["pkill", "-9", "-f", "irodori_openai_tts"], check=False)
        subprocess.run(["pkill", "-9", "-f", "fast_runtime_patch.py"], check=False)
        time.sleep(1.0)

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

    env["IRODORI_MODEL_PRECISION"] = "fp32" if (bool(cfg.get("model_fp16", False)) and fast_runtime) else "bf16"
    env["IRODORI_MODEL_FP16"] = "1" if (bool(cfg.get("model_fp16", False)) and fast_runtime) else "0"
    if codec_precision == "fp16" and fast_runtime:
        # Upstream Irodori-TTS only accepts fp32/bf16 in RuntimeKey; fast_runtime_patch casts DACVAE to float16
        env["IRODORI_CODEC_PRECISION"] = "fp32"
        env["IRODORI_CODEC_FP16"] = "1"
    else:
        env["IRODORI_CODEC_PRECISION"] = "bf16" if codec_precision == "bf16" else "fp32"
        env["IRODORI_CODEC_FP16"] = "0"
    env["IRODORI_PRELOAD"] = "true"
    env["IRODORI_VOICES_DIR"] = str(VOICES_DIR)
    env["IRODORI_ALLOW_NO_REF_VOICE"] = "true"
    env["IRODORI_MAX_BATCH_SIZE"] = str(max_batch if mode == "synth" else min(max_batch, 4))
    env["IRODORI_BATCH_WAIT_MS"] = str(batch_wait_ms)
    env["IRODORI_EMPTY_CACHE_INTERVAL"] = str(empty_cache_interval)
    env["IRODORI_MAX_CONCURRENT_SYNTHESIS"] = "1"
    env["IRODORI_DEFAULT_RESPONSE_FORMAT"] = "flac"
    env["IRODORI_FAST_RUNTIME"] = "1" if fast_runtime else "0"
    env["IRODORI_DECODE_BATCH_SIZE"] = str(decode_batch_size)
    env["IRODORI_TORCH_COMPILE"] = "1" if torch_compile else "0"
    env["IRODORI_TORCH_COMPILE_MODE"] = torch_compile_mode
    if "fast_batch_dp" in cfg:
        env["IRODORI_FAST_BATCH_DP"] = "1" if cfg["fast_batch_dp"] else "0"
    if "fast_reuse_cond" in cfg:
        env["IRODORI_FAST_REUSE_COND"] = "1" if cfg["fast_reuse_cond"] else "0"
    if "fast_batch_decode" in cfg:
        env["IRODORI_FAST_BATCH_DECODE"] = "1" if cfg["fast_batch_decode"] else "0"
    if "ref_pad_bucket" in cfg:
        env["IRODORI_REF_PAD_BUCKET"] = str(int(cfg["ref_pad_bucket"]))
    # Unlock TensorCore TF32 on Ampere/Ada/Hopper/Blackwell (L4/A100/G4) & avoid multi-instance VRAM fragmentation
    env["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "1"
    env["NVIDIA_TF32_OVERRIDE"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    if default_num_steps is not None and int(default_num_steps) > 0:
        env["IRODORI_DEFAULT_NUM_STEPS"] = str(int(default_num_steps))
    else:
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
    ports = [PORT + i for i in range(num_instances)]

    patch_script = WORK_DIR / "fast_runtime_patch.py"
    use_patch = fast_runtime and patch_script.exists()

    def _spawn_instance(port: int, idx: int) -> tuple[subprocess.Popen, Path]:
        inst_env = env.copy()
        inst_env["IRODORI_PORT"] = str(port)
        # Share the primary log path for port 8088 (warm-adopt checks server.log), suffix extra instances
        log_path = SERVER_LOG if idx == 0 else (WORK_DIR / f"server_{port}.log")
        entry_args = (
            [str(patch_script)]
            if use_patch
            else ["-m", "irodori_openai_tts"]
        )
        with log_path.open("wb") as log_f:
            proc = subprocess.Popen(
                [
                    uv_bin,
                    "run",
                    "--no-sync",
                    "python",
                    *entry_args,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                ],
                cwd=str(SERVER_DIR),
                env=inst_env,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        return proc, log_path

    def _terminate_instance(port: int, proc: subprocess.Popen) -> None:
        if proc.poll() is not None:
            return
        print(f"[warn] Terminating unready TTS instance on port {port} (pid={proc.pid})...", file=sys.stderr, flush=True)
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGTERM)
            else:
                proc.terminate()
        except ProcessLookupError:
            return
        except Exception as exc:
            print(f"[warn] SIGTERM failed for port {port} (pid={proc.pid}): {exc}", file=sys.stderr, flush=True)
        try:
            proc.wait(timeout=8.0)
            print(f"[warn] Terminated unready TTS instance on port {port} (rc={proc.returncode})", file=sys.stderr, flush=True)
            return
        except subprocess.TimeoutExpired:
            pass
        print(f"[warn] Escalating to SIGKILL for unready TTS instance on port {port} (pid={proc.pid})", file=sys.stderr, flush=True)
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except ProcessLookupError:
            return
        except Exception as exc:
            print(f"[warn] SIGKILL failed for port {port} (pid={proc.pid}): {exc}", file=sys.stderr, flush=True)
        try:
            proc.wait(timeout=3.0)
        except Exception:
            pass

    def _wait_ports_ready(proc_map: dict[int, tuple[subprocess.Popen, Path]], timeout_sec: float = 240.0) -> list[int]:
        deadline = time.time() + timeout_sec
        ready_set: set[int] = set()
        failed_set: set[int] = set()
        while time.time() < deadline and len(ready_set) + len(failed_set) < len(proc_map):
            for p_num, (pr, lpath) in proc_map.items():
                if p_num in ready_set or p_num in failed_set:
                    continue
                if pr.poll() is not None:
                    print(f"[ERROR] Irodori-TTS-Server on port {p_num} exited early (code={pr.returncode}).", file=sys.stderr)
                    if lpath.exists():
                        print(lpath.read_text(encoding="utf-8", errors="ignore")[-2000:], file=sys.stderr)
                    failed_set.add(p_num)
                    continue
                if port_open(p_num):
                    res = subprocess.run(
                        ["curl", "-sS", "-m", "5", f"http://127.0.0.1:{p_num}/health"],
                        capture_output=True,
                        text=True,
                    )
                    if res.returncode == 0 and res.stdout.strip().startswith("{"):
                        print(f"[ok] Server ready on 127.0.0.1:{p_num}: {res.stdout.strip()[:160]}", flush=True)
                        ready_set.add(p_num)
            if len(ready_set) + len(failed_set) < len(proc_map):
                time.sleep(2)
        return sorted(ready_set)

    print(
        f"[1/2] Starting {num_instances}x Irodori-TTS-Server instance(s) "
        f"(mode={mode}, ckpt={ckpt_desc}, batch/inst={env['IRODORI_MAX_BATCH_SIZE']}, "
        f"wait={batch_wait_ms}ms, ports={ports})...",
        flush=True,
    )

    # Start primary instance 0 first so Hugging Face weights download cleanly to NVMe without race conditions
    proc0, log0 = _spawn_instance(ports[0], 0)
    ready_ports = _wait_ports_ready({ports[0]: (proc0, log0)}, timeout_sec=240.0)
    if ports[0] not in ready_ports:
        _terminate_instance(ports[0], proc0)
        print("[ERROR] Primary Irodori-TTS-Server (port 8088) failed to start.", file=sys.stderr)
        if log0.exists():
            print(log0.read_text(encoding="utf-8", errors="ignore")[-3000:], file=sys.stderr)
        sys.exit(1)

    # Spawn additional parallel instances (1..N-1) from warm local NVMe cache to saturate A100 80GB / G4 96GB!
    if len(ports) > 1:
        extra_procs: dict[int, tuple[subprocess.Popen, Path]] = {}
        for idx in range(1, len(ports)):
            extra_procs[ports[idx]] = _spawn_instance(ports[idx], idx)
        extra_ready = _wait_ports_ready(extra_procs, timeout_sec=120.0)
        unready_extras = sorted(p for p in extra_procs if p not in extra_ready)
        for p_num in unready_extras:
            pr, lpath = extra_procs[p_num]
            _terminate_instance(p_num, pr)
            if lpath.exists():
                tail = lpath.read_text(encoding="utf-8", errors="ignore")[-1500:]
                if tail.strip():
                    print(f"[warn] Unready TTS instance log tail (port {p_num}):\n{tail}", file=sys.stderr, flush=True)
        ready_ports = sorted(set(ready_ports) | set(extra_ready))
        if len(ready_ports) < len(ports):
            print(
                f"[warn] Started {len(ready_ports)}/{len(ports)} TTS instances (active ports={ready_ports}); "
                f"terminated unready ports={unready_extras}; continuing cleanly.",
                flush=True,
            )

    (WORK_DIR / "server_ports.json").write_text(json.dumps({"ports": ready_ports}), encoding="utf-8")

    if skip_tunnel:
        print(
            f"[2/2] Skipping Cloudflare Quick Tunnel (loopback ports={ready_ports})",
            flush=True,
        )
        banner = json.dumps(
            {
                "url": f"http://127.0.0.1:{ready_ports[0]}",
                "ports": ready_ports,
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
