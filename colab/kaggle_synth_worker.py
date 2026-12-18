"""Self-contained Kaggle Dual-T4 (T4x2) batch synthesis worker for RPGMaker-Voice.

Designed to be pushed as a private Kaggle Script Kernel with `--accelerator NvidiaTeslaT4`:
- Auto-discovers the attached private input dataset containing `shard_payload.json`,
  `voices/` (auto-unpacked from `voices.tar`), `fast_runtime_patch.py`, and `remote_synth_chunk.py`.
- Installs Aratako/Irodori-TTS-Server (`uv sync --extra cu128`) & downloads `v5-Small-MF` + `DACVAE` once.
- Auto-detects all GPUs (2x Tesla T4 on Kaggle) and spawns wave-by-wave multi-instance servers across
  both GPUs with `fast_runtime_patch.py` (`fp16` DiT + `fp16` DACVAE on Turing `sm_75` for 65 TFLOPS
  native Tensor Core throughput, zero NaN, ~2x speedup over emulated `bf16`).
- Processes the shard in checkpoint batches (`kaggle_part_000.tar`, ...) saved progressively into
  `/kaggle/working/`, with a graceful 11-hour soft time guard below Kaggle's 12h kernel ceiling.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

T_START = time.time()
WORK_DIR = Path("/tmp/tts_work")
VOICES_DIR = WORK_DIR / "voices"
SRV_DIR = Path("/tmp/Irodori-TTS-Server")
OUT_DIR = Path("/kaggle/working")


def _run(cmd: list[str], cwd: Path | None = None, check: bool = True, env: dict[str, str] | None = None):
    print(f"+ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=check, env=env)


def _find_dataset_dir() -> Path:
    root = Path("/kaggle/input")
    if root.exists():
        for p in root.rglob("shard_payload.json"):
            return p.parent
    raise FileNotFoundError("Could not locate shard_payload.json under /kaggle/input")


def _detect_gpus() -> list[tuple[int, str, int]]:
    """Return list of (gpu_index, gpu_name, cc_major_minor_int) via nvidia-smi."""
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,compute_cap", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    gpus: list[tuple[int, str, int]] = []
    if res.returncode == 0:
        for ln in res.stdout.strip().splitlines():
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 2:
                idx = int(parts[0])
                name = parts[1]
                cc = 75
                if len(parts) >= 3 and parts[2]:
                    try:
                        maj, minor = parts[2].split(".")[:2]
                        cc = int(maj) * 10 + int(minor)
                    except Exception:
                        pass
                gpus.append((idx, name, cc))
    return gpus or [(0, "Tesla T4", 75)]


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _kill_servers() -> None:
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


def _optional_hf_token() -> str:
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if tok:
        return tok
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        val = UserSecretsClient().get_secret("HF_TOKEN")
        if val:
            return str(val).strip()
    except Exception:
        pass
    return ""


def _start_multi_gpu_servers(
    *,
    uv_bin: str,
    gpus: list[tuple[int, str, int]],
    model_ckpt: str,
    api_key: str,
    hf_token: str,
    instances_per_gpu: int,
    max_batch: int,
    batch_wait_ms: int,
    empty_cache_interval: int,
    ref_pad_bucket: int,
) -> list[int]:
    _kill_servers()
    # Turing (sm_75, e.g. Tesla T4) has 65 TFLOPS native FP16 Tensor Cores and NO native BF16 Tensor Cores.
    use_model_fp16 = any(cc < 80 for _, _, cc in gpus)

    base_env = os.environ.copy()
    base_env["HF_HOME"] = "/tmp/hf_cache"
    if hf_token:
        base_env["HF_TOKEN"] = hf_token
        base_env["HUGGING_FACE_HUB_TOKEN"] = hf_token
    base_env["IRODORI_HOST"] = "127.0.0.1"
    base_env["IRODORI_API_KEY"] = api_key
    base_env["IRODORI_CHECKPOINT"] = model_ckpt
    base_env["IRODORI_CODEC_REPO"] = "Aratako/Semantic-DACVAE-Japanese-32dim"
    base_env["IRODORI_MODEL_PRECISION"] = "fp32" if use_model_fp16 else "bf16"
    base_env["IRODORI_MODEL_FP16"] = "1" if use_model_fp16 else "0"
    base_env["IRODORI_CODEC_PRECISION"] = "fp32"
    base_env["IRODORI_CODEC_FP16"] = "1"
    base_env["IRODORI_PRELOAD"] = "true"
    base_env["IRODORI_VOICES_DIR"] = str(VOICES_DIR)
    base_env["IRODORI_ALLOW_NO_REF_VOICE"] = "true"
    base_env["IRODORI_MAX_BATCH_SIZE"] = str(max_batch)
    base_env["IRODORI_BATCH_WAIT_MS"] = str(batch_wait_ms)
    base_env["IRODORI_EMPTY_CACHE_INTERVAL"] = str(empty_cache_interval)
    base_env["IRODORI_MAX_CONCURRENT_SYNTHESIS"] = "1"
    base_env["IRODORI_DEFAULT_RESPONSE_FORMAT"] = "flac"
    base_env["IRODORI_FAST_RUNTIME"] = "1"
    base_env["IRODORI_FAST_BATCH_DP"] = "1"
    base_env["IRODORI_FAST_REUSE_COND"] = "1"
    base_env["IRODORI_FAST_BATCH_DECODE"] = "0"
    base_env["IRODORI_REF_PAD_BUCKET"] = str(ref_pad_bucket)
    base_env["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "1"
    base_env["NVIDIA_TF32_OVERRIDE"] = "1"
    base_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    patch_script = WORK_DIR / "fast_runtime_patch.py"
    ports: list[int] = []
    next_port = 8088

    # Spawn wave-by-wave across all GPUs so two instances on the same 15GB T4 never overlap load peaks.
    for wave in range(max(1, instances_per_gpu)):
        wave_procs: dict[int, tuple[subprocess.Popen, Path, int]] = {}
        for gpu_idx, _, _ in gpus:
            p_num = next_port
            next_port += 1
            env = base_env.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
            env["IRODORI_PORT"] = str(p_num)
            lpath = WORK_DIR / f"server_g{gpu_idx}_{p_num}.log"
            lf = lpath.open("wb")
            proc = subprocess.Popen(
                [uv_bin, "run", "--no-sync", "python", str(patch_script), "--host", "127.0.0.1", "--port", str(p_num)],
                cwd=str(SRV_DIR),
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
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
                        print(f"[ok] Wave {wave} GPU{gid} ready on 127.0.0.1:{p_num}", flush=True)
                        ready.add(p_num)
            time.sleep(1.5)
        if len(ready) < len(wave_procs):
            raise TimeoutError(f"Timed out waiting for wave {wave} servers: {list(wave_procs)}")

    (WORK_DIR / "server_ports.json").write_text(json.dumps({"ports": ports}), encoding="utf-8")
    return ports


def _warmup_ports(ports: list[int], api_key: str, items: list[dict]) -> None:
    import urllib.request

    sample = items[: max(8, len(ports) * 3)]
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
    print(f"[warmup] {len(sample)} lines across {ports} in {time.perf_counter() - t0:.1f}s", flush=True)


def main() -> None:
    ds_dir = _find_dataset_dir()
    payload = json.loads((ds_dir / "shard_payload.json").read_text(encoding="utf-8"))
    items: list[dict] = list(payload.get("items") or [])
    audio_quality = str(payload.get("audio_quality") or "balanced")
    instances_per_gpu = max(1, min(3, int(payload.get("instances_per_gpu", 2))))
    max_batch = max(1, int(payload.get("max_batch", 12)))
    batch_wait_ms = max(10, int(payload.get("batch_wait_ms", 25)))
    empty_cache_interval = max(50, int(payload.get("empty_cache_interval", 400)))
    concurrency = max(4, int(payload.get("concurrency", 64)))
    ffmpeg_workers = max(2, int(payload.get("ffmpeg_workers", 4)))
    checkpoint_lines = max(100, int(payload.get("checkpoint_lines", 1000)))
    max_runtime_sec = max(600, int(payload.get("max_runtime_sec", 39600)))
    ref_pad_bucket = max(0, int(payload.get("ref_pad_bucket", 128)))
    worker_id = str(payload.get("worker_id") or "kaggle-t4x2")
    shard_id = str(payload.get("shard_id") or "shard")

    gpus = _detect_gpus()
    print(
        f"[kaggle-worker] shard={shard_id} worker={worker_id} items={len(items)} "
        f"gpus={gpus} inst/gpu={instances_per_gpu} batch={max_batch} conc={concurrency} "
        f"ffmpeg={ffmpeg_workers} quality={audio_quality}",
        flush=True,
    )

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Copy reference voice WAVs (Kaggle auto-unpacks voices.tar -> voices/)
    if (ds_dir / "voices").is_dir():
        for wf in (ds_dir / "voices").glob("*.wav"):
            shutil.copy2(wf, VOICES_DIR / wf.name)
    elif (ds_dir / "voices.tar").exists():
        with tarfile.open(ds_dir / "voices.tar", "r") as tf:
            tf.extractall(VOICES_DIR)
    print(f"[kaggle-worker] Prepared {len(list(VOICES_DIR.glob('*.wav')))} reference voice WAVs", flush=True)

    shutil.copy2(ds_dir / "fast_runtime_patch.py", WORK_DIR / "fast_runtime_patch.py")
    shutil.copy2(ds_dir / "remote_synth_chunk.py", WORK_DIR / "remote_synth_chunk.py")

    if not shutil.which("ffmpeg"):
        _run(["apt-get", "update", "-qq"])
        _run(["apt-get", "install", "-y", "-qq", "ffmpeg"])
    if not shutil.which("uv"):
        _run([sys.executable, "-m", "pip", "install", "-q", "-U", "uv"])
    uv_bin = shutil.which("uv") or "uv"

    t_inst0 = time.time()
    if not SRV_DIR.exists():
        _run(["git", "clone", "--depth", "1", "https://github.com/Aratako/Irodori-TTS-Server.git", str(SRV_DIR)])
    _run([uv_bin, "sync", "--extra", "cu128"], cwd=SRV_DIR)
    install_s = round(time.time() - t_inst0, 1)

    hf_token = _optional_hf_token()
    env_dl = os.environ.copy()
    env_dl["HF_HOME"] = "/tmp/hf_cache"
    if hf_token:
        env_dl["HF_TOKEN"] = hf_token
        env_dl["HUGGING_FACE_HUB_TOKEN"] = hf_token

    t_dl0 = time.time()
    dl_res = subprocess.run(
        [
            uv_bin,
            "run",
            "--no-sync",
            "python",
            "-c",
            "from huggingface_hub import snapshot_download; "
            "m=snapshot_download('Aratako/Irodori-TTS-v5-Small-MF'); "
            "snapshot_download('Aratako/Semantic-DACVAE-Japanese-32dim'); "
            "print('MODEL_DIR=' + m)",
        ],
        cwd=str(SRV_DIR),
        env=env_dl,
        capture_output=True,
        text=True,
        check=True,
    )
    model_dir = ""
    for ln in dl_res.stdout.splitlines():
        if ln.startswith("MODEL_DIR="):
            model_dir = ln.split("=", 1)[1].strip()
    model_ckpt = str(Path(model_dir) / "model.safetensors")
    hf_dl_s = round(time.time() - t_dl0, 1)
    print(f"[kaggle-worker] Setup done: install={install_s}s hf_dl={hf_dl_s}s", flush=True)

    api_key = secrets.token_hex(16)
    ports = _start_multi_gpu_servers(
        uv_bin=uv_bin,
        gpus=gpus,
        model_ckpt=model_ckpt,
        api_key=api_key,
        hf_token=hf_token,
        instances_per_gpu=instances_per_gpu,
        max_batch=max_batch,
        batch_wait_ms=batch_wait_ms,
        empty_cache_interval=empty_cache_interval,
        ref_pad_bucket=ref_pad_bucket,
    )
    _warmup_ports(ports, api_key, items)

    manifest: dict = {
        "shard_id": shard_id,
        "worker_id": worker_id,
        "gpus": [f"{i}:{n}" for i, n, _ in gpus],
        "ports": ports,
        "total_items": len(items),
        "install_s": install_s,
        "hf_dl_s": hf_dl_s,
        "parts": [],
        "ok": 0,
        "fail": 0,
        "total_audio_ms": 0,
        "stopped_by_time_limit": False,
    }

    t_synth0 = time.time()
    part_idx = 0
    for off in range(0, len(items), checkpoint_lines):
        if (time.time() - T_START) >= max_runtime_sec:
            print(f"[kaggle-worker] Soft time guard ({max_runtime_sec}s) reached; stopping cleanly.", flush=True)
            manifest["stopped_by_time_limit"] = True
            break

        batch_items = items[off : off + checkpoint_lines]
        chunk_in = WORK_DIR / "chunk_in.json"
        out_tar = WORK_DIR / "chunk_out.tar"
        out_tar.unlink(missing_ok=True)
        spec = {
            "api_key": api_key,
            "tts_ports": ports,
            "concurrency": concurrency,
            "ffmpeg_workers": ffmpeg_workers,
            "audio_quality": audio_quality,
            "dynamic_max_seconds": True,
            "length_bucket_sort": True,
            "items": batch_items,
        }
        chunk_in.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")

        t_ch0 = time.perf_counter()
        proc = subprocess.Popen(
            [uv_bin, "run", "--no-sync", "python", str(WORK_DIR / "remote_synth_chunk.py")],
            cwd=str(SRV_DIR),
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
            if ln:
                print(ln, flush=True)
            if ln.strip().startswith("RPGV_CHUNK_RESULT="):
                chunk_res = json.loads(ln.strip().split("=", 1)[1])
        rc = proc.wait()
        ch_wall = round(time.perf_counter() - t_ch0, 2)
        if rc != 0:
            raise RuntimeError(f"remote_synth_chunk.py failed on part {part_idx} (rc={rc})")

        part_name = f"kaggle_part_{part_idx:03d}.tar"
        if out_tar.exists():
            shutil.copy2(out_tar, OUT_DIR / part_name)
            out_tar.unlink(missing_ok=True)
            # Clean any unused split parts in /tmp/tts_work
            for sp in WORK_DIR.glob("chunk_out.part*"):
                sp.unlink(missing_ok=True)
            manifest["parts"].append(part_name)

        ok_n = int(chunk_res.get("ok") or 0)
        fail_n = int(chunk_res.get("fail") or 0)
        ms_n = int(chunk_res.get("total_audio_ms") or 0)
        manifest["ok"] += ok_n
        manifest["fail"] += fail_n
        manifest["total_audio_ms"] += ms_n
        elapsed_synth = max(0.1, time.time() - t_synth0)
        done_total = manifest["ok"] + manifest["fail"]
        rate = done_total / elapsed_synth
        eta_min = max(0, len(items) - done_total) / max(rate, 0.01) / 60.0
        print(
            f"[kaggle-progress] part={part_idx} done={done_total}/{len(items)} "
            f"ok={manifest['ok']} fail={manifest['fail']} part_wall={ch_wall}s "
            f"overall={rate:.2f} lines/s ETA={eta_min:.1f}m",
            flush=True,
        )
        (OUT_DIR / "kaggle_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        part_idx += 1

    _kill_servers()
    manifest["synth_elapsed_s"] = round(time.time() - t_synth0, 2)
    manifest["total_kernel_s"] = round(time.time() - T_START, 2)
    (OUT_DIR / "kaggle_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("RPGV_KAGGLE_DONE=" + json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
