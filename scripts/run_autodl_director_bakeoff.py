"""Automated AutoDL RTX 5090 / 4090 SSH 3-Model Scene Director Bake-Off Runner.

Streams live training/eval progress over SSH (using `/root/autodl-tmp` high-capacity disk +
AutoDL `/etc/network_turbo` academic acceleration), trains all 3 contenders in pure BF16 LoRA
with `max_seq_len=6144` (zero truncation, zero 4-bit quantization loss, zero padding waste),
immediately downloads each finished adapter + held-out predictions to local disk, and updates
`workspaces/director_distill/bakeoff_scoreboard.json`.

NEVER echoes passwords or raw dialogue text.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shlex
import shutil
import sys
import tarfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import paramiko

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.eval_scene_director import evaluate_predictions
from scripts.prepare_sft_dataset import (
    CANONICAL_EVAL_MAX_NEW_TOKENS,
    build_scoreboard_entry,
    detect_bundle_version,
    is_v2_bundle_name,
    update_scoreboard_locked,
)

RUN_TAG_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def validate_run_tag(tag: str) -> str:
    """Validate operator-supplied `--run-tag` against safe shell/path characters (TS-08)."""
    s = (tag or "").strip()
    if not s or s in (".", "..") or not RUN_TAG_RE.match(s):
        raise ValueError(
            f"Invalid --run-tag {tag!r}: must match ^[A-Za-z0-9._-]+$ and not be '.' or '..'."
        )
    return s


def compute_adapter_sha256(adapter_dir: Path) -> str:
    """Compute a deterministic SHA-256 digest over all files in a local LoRA adapter directory (TS-10)."""
    if not adapter_dir.exists() or not adapter_dir.is_dir():
        raise FileNotFoundError(f"Adapter directory does not exist: {adapter_dir}")
    h = hashlib.sha256()
    for fp in sorted(p for p in adapter_dir.rglob("*") if p.is_file()):
        rel = fp.relative_to(adapter_dir).as_posix().encode("utf-8")
        h.update(rel)
        h.update(b"\0")
        with fp.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        h.update(b"\0")
    return h.hexdigest()


def _normalize_fingerprint(fp: str) -> str:
    """Normalize a host-key fingerprint (SHA256 base64 or colon-hex) for comparison."""
    s = (fp or "").strip()
    if s.upper().startswith("SHA256:"):
        return "sha256:" + s[7:].strip().rstrip("=")
    if s.upper().startswith("MD5:"):
        return "md5:" + s[4:].strip().lower().replace(":", "")
    # Bare colon-hex string (assume MD5 if 32 hex chars, SHA256 if 64 hex chars)
    hex_only = s.lower().replace(":", "")
    if re.fullmatch(r"[0-9a-f]{32}", hex_only):
        return "md5:" + hex_only
    if re.fullmatch(r"[0-9a-f]{64}", hex_only):
        return "sha256:" + hex_only
    return "sha256:" + s.rstrip("=")


def _host_key_sha256_b64(key: paramiko.PKey) -> str:
    digest = hashlib.sha256(key.asbytes()).digest()
    return "sha256:" + base64.b64encode(digest).decode("ascii").rstrip("=")


def _host_key_matches_fingerprint(key: paramiko.PKey, expected_fp: str) -> bool:
    norm = _normalize_fingerprint(expected_fp)
    if norm.startswith("md5:"):
        md5_hex = hashlib.md5(key.asbytes()).hexdigest().lower()
        return md5_hex == norm[4:]
    sha_hex = hashlib.sha256(key.asbytes()).hexdigest().lower()
    if norm == "sha256:" + sha_hex:
        return True
    return _host_key_sha256_b64(key) == norm


class _PinnedFingerprintPolicy(paramiko.MissingHostKeyPolicy):
    """Accept an unknown host key ONLY when its fingerprint matches the pinned value (TS-09)."""

    def __init__(self, expected_fingerprint: str) -> None:
        self.expected_fingerprint = expected_fingerprint

    def missing_host_key(self, client: paramiko.SSHClient, hostname: str, key: paramiko.PKey) -> None:
        if not _host_key_matches_fingerprint(key, self.expected_fingerprint):
            actual = _host_key_sha256_b64(key)
            raise paramiko.SSHException(
                f"SSH host key fingerprint mismatch for {hostname}: expected={self.expected_fingerprint!r} got={actual!r}"
            )


def _configure_ssh_host_key_policy(
    client: paramiko.SSHClient,
    *,
    known_hosts: Path | None = None,
    host_key_fingerprint: str = "",
    allow_unknown_host_key: bool = False,
) -> None:
    """Load known_hosts and enforce strict host-key verification (TS-09)."""
    client.load_system_host_keys()
    if known_hosts is not None:
        if not known_hosts.exists():
            raise FileNotFoundError(f"Specified --known-hosts file not found: {known_hosts}")
        client.load_host_keys(str(known_hosts))
    else:
        default_kh = Path.home() / ".ssh" / "known_hosts"
        if default_kh.exists():
            try:
                client.load_host_keys(str(default_kh))
            except Exception:
                pass

    fp = (host_key_fingerprint or "").strip()
    if fp:
        client.set_missing_host_key_policy(_PinnedFingerprintPolicy(fp))
    elif allow_unknown_host_key:
        print(
            "[ssh-warn] --allow-unknown-host-key set: using AutoAddPolicy (insecure against MITM).",
            file=sys.stderr,
            flush=True,
        )
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    else:
        client.set_missing_host_key_policy(paramiko.RejectPolicy())


def _infer_adapter_train_bundle(resume_adapter: Path | None, explicit_bundle: str | None) -> str | None:
    """Infer the training bundle version for an existing/resumed adapter (TS-02)."""
    if explicit_bundle:
        return explicit_bundle.strip()
    if resume_adapter is None:
        return None
    for parent in (resume_adapter.parent, resume_adapter):
        for fname in ("train_summary.json", "train_config.json"):
            fp = parent / fname
            if fp.exists():
                try:
                    data = json.loads(fp.read_text(encoding="utf-8"))
                    tb = str(data.get("train_bundle") or (data.get("config") or {}).get("train_bundle") or "").strip()
                    if tb:
                        return tb
                except Exception:
                    pass
    name_low = resume_adapter.parent.name.lower()
    if "v2" in name_low:
        return "v2_p1_mood_first_balanced"
    if "v1" in name_low:
        return "v1"
    return None

DISTILL_DIR = ROOT_DIR / "workspaces" / "director_distill"
BUNDLE_DIR = DISTILL_DIR / "kaggle_bundle"
TRAIN_SCRIPT = ROOT_DIR / "kaggle" / "train_scene_director" / "train_director.py"
RUNS_DIR = DISTILL_DIR / "runs"

CONTENDERS: dict[str, dict[str, Any]] = {
    "qwen3_5_4b": {
        "model_id": "Qwen/Qwen3.5-4B",
        "run_tag": "qwen3_5_4b",
        "size_b": 4.7,
        "epochs": 3,
        "lr": 1.2e-4,
        "lora_r": 32,
        "lora_alpha": 64,
    },
    "lfm3_1_7b": {
        "model_id": "LiquidAI/LFM3-1.7B",
        "run_tag": "lfm3_1_7b",
        "size_b": 1.7,
        "epochs": 3,
        "lr": 2.0e-4,
        "lora_r": 32,
        "lora_alpha": 64,
    },
    "qwen3_4b_2507": {
        "model_id": "Qwen/Qwen3-4B-Instruct-2507",
        "run_tag": "qwen3_4b_2507",
        "size_b": 4.0,
        "epochs": 3,
        "lr": 1.5e-4,
        "lora_r": 32,
        "lora_alpha": 64,
    },
}


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _ssh_exec(
    client: paramiko.SSHClient,
    cmd: str,
    *,
    stream: bool = True,
    timeout: int = 7200,
) -> tuple[int, str]:
    transport = client.get_transport()
    assert transport is not None
    chan = transport.open_session()
    chan.settimeout(timeout)
    chan.set_combine_stderr(True)
    chan.exec_command(cmd)

    chunks: list[str] = []
    buf = ""
    while True:
        if chan.recv_ready():
            data = chan.recv(4096).decode("utf-8", errors="replace")
            if not data:
                break
            chunks.append(data)
            if stream:
                buf += data
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    # Compress carriage-return progress spam to the latest segment
                    if "\r" in line:
                        line = line.split("\r")[-1]
                    if line.strip():
                        print(line, flush=True)
        elif chan.exit_status_ready():
            # Drain remaining
            while chan.recv_ready():
                data = chan.recv(4096).decode("utf-8", errors="replace")
                if data:
                    chunks.append(data)
                    if stream:
                        buf += data
            break
        else:
            time.sleep(0.1)

    if stream and buf.strip():
        tail = buf.split("\r")[-1].strip()
        if tail:
            print(tail, flush=True)
    rc = chan.recv_exit_status()
    chan.close()
    return rc, "".join(chunks)


def _sftp_mkdir_p(sftp: paramiko.SFTPClient, remote_dir: str) -> None:
    parts = [p for p in remote_dir.split("/") if p]
    cur = ""
    for p in parts:
        cur += "/" + p
        try:
            sftp.stat(cur)
        except OSError:
            sftp.mkdir(cur)


def _build_cfg(spec: dict[str, Any], vram_gb: float, *, train_bundle: str = "v1") -> dict[str, Any]:
    is_small = float(spec.get("size_b", 4.0)) <= 2.2
    # Use batch=1 + grad_accum=16 for 0% padding waste on variable-length RPG scenes (transformers 5.27 dropped group_by_length)
    use_4bit = vram_gb < 21.0
    max_seq = 6144 if vram_gb >= 22.0 else 4096
    use_gc = not (is_small and vram_gb >= 28.0)
    eval_bs = 12 if (is_small and vram_gb >= 28.0) else (8 if vram_gb >= 28.0 else 4)
    return {
        "model_id": spec["model_id"],
        "run_tag": spec["run_tag"],
        "train_bundle": train_bundle,
        "epochs": int(spec.get("epochs", 3)),
        "lr": float(spec.get("lr", 1.5e-4)),
        "lora_r": int(spec.get("lora_r", 32)),
        "lora_alpha": int(spec.get("lora_alpha", 64)),
        "lora_dropout": 0.05,
        "max_seq_len": max_seq,
        "per_device_batch": 1,
        "grad_accum": 16,
        "warmup_ratio": 0.06,
        "weight_decay": 0.01,
        "seed": 42,
        "eval_max_new_tokens": CANONICAL_EVAL_MAX_NEW_TOKENS,
        "eval_batch_size": eval_bs,
        "use_4bit": use_4bit,
        "gradient_checkpointing": use_gc,
    }


def _update_scoreboard(
    tag: str,
    model_id: str,
    gpu_name: str,
    metrics: dict[str, Any],
    train_summary: dict[str, Any],
    throughput: dict[str, Any],
    *,
    train_bundle: str = "v1",
    epochs: float | int | None = None,
    lr: float | None = None,
    eval_max_new_tokens: int = CANONICAL_EVAL_MAX_NEW_TOKENS,
    adapter_sha256: str = "",
    adapter_tag: str = "",
    eval_v2_metrics: dict[str, Any] | None = None,
) -> None:
    sb_path = DISTILL_DIR / "bakeoff_scoreboard.json"
    cfg_d = train_summary.get("config") if isinstance(train_summary.get("config"), dict) else {}
    extra = {"adapter_tag": adapter_tag} if adapter_tag else None
    entry = build_scoreboard_entry(
        runner="autodl",
        model_id=model_id,
        trained_on=gpu_name,
        train_bundle=train_bundle,
        epochs=epochs if epochs is not None else cfg_d.get("epochs"),
        lr=lr if lr is not None else cfg_d.get("lr"),
        eval_max_new_tokens=int(cfg_d.get("eval_max_new_tokens") or eval_max_new_tokens),
        eval_metrics=metrics,
        train_summary=train_summary,
        eval_throughput=throughput,
        eval_v2_r18_metrics=eval_v2_metrics,
        adapter_sha256=adapter_sha256 or str(train_summary.get("adapter_sha256") or throughput.get("adapter_sha256") or ""),
        updated_at=_ts(),
        extra=extra,
    )
    update_scoreboard_locked(sb_path, tag, entry)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Scene Director training/eval on AutoDL RTX 5090/4090 over SSH.")
    ap.add_argument("--host", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--user", default="root")
    ap.add_argument("--password-env", default="AUTODL_SSH_PASSWORD", help="Env var holding SSH password")
    ap.add_argument("--key-file", default="", help="Optional SSH private key path")
    ap.add_argument("--models", default="qwen3_5_4b,lfm3_1_7b,qwen3_4b_2507")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--epochs-override", type=float, default=0.0, help="Override epochs for all selected models (>0)")
    ap.add_argument("--lr-override", type=float, default=0.0, help="Override learning rate for all selected models (>0)")
    ap.add_argument("--bundle-dir", type=Path, default=BUNDLE_DIR, help="Local SFT bundle dir (v1 or v2)")
    ap.add_argument("--resume-adapter", type=Path, default=None, help="Optional local LoRA dir to warm-start or eval-only")
    ap.add_argument("--adapter-train-bundle", default="", help="Optional explicit training bundle version for --resume-adapter")
    ap.add_argument("--eval-only", action="store_true", help="Skip training and only evaluate --resume-adapter")
    ap.add_argument("--run-tag", default="", help="Custom output dir & scoreboard tag (single-model runs)")
    ap.add_argument("--known-hosts", type=Path, default=None, help="Optional SSH known_hosts file path")
    ap.add_argument("--host-key-fingerprint", default="", help="Pinned SSH server host key fingerprint (SHA256:...)")
    ap.add_argument("--allow-unknown-host-key", action="store_true", help="Explicitly opt into insecure AutoAddPolicy")
    ap.add_argument("--keep-model-cache", action="store_true", help="Keep remote NVMe base model weights after run")
    args = ap.parse_args()

    model_tags = [m.strip() for m in args.models.split(",") if m.strip()]
    for tag in model_tags:
        if tag not in CONTENDERS:
            raise ValueError(f"Unknown model tag: {tag}")

    # TS-08: Validate operator-supplied --run-tag before any remote shell interpolation.
    validated_run_tag = ""
    if args.run_tag.strip():
        validated_run_tag = validate_run_tag(args.run_tag)

    # TS-10: Require and validate --resume-adapter locally BEFORE connecting/uploading.
    resume_adapter_path: Path | None = None
    resume_adapter_sha256 = ""
    resume_adapter_tag = ""
    if args.eval_only and args.resume_adapter is None:
        raise SystemExit("--eval-only requires --resume-adapter pointing to a local LoRA adapter directory.")
    if args.resume_adapter is not None:
        resume_adapter_path = Path(args.resume_adapter).resolve()
        if not resume_adapter_path.exists() or not (resume_adapter_path / "adapter_config.json").exists():
            raise SystemExit(
                f"Invalid --resume-adapter path (missing adapter_config.json): {resume_adapter_path}"
            )
        resume_adapter_sha256 = compute_adapter_sha256(resume_adapter_path)
        resume_adapter_tag = resume_adapter_path.parent.name or resume_adapter_path.name
        print(
            f"[{_ts()}] [adapter] Validated local adapter {resume_adapter_path} "
            f"(tag={resume_adapter_tag} sha256={resume_adapter_sha256[:12]}...)",
            flush=True,
        )

    bundle_dir = Path(args.bundle_dir)
    bundle_version = detect_bundle_version(bundle_dir)
    effective_train_bundle = bundle_version
    if args.eval_only:
        inferred_tb = _infer_adapter_train_bundle(
            resume_adapter_path, args.adapter_train_bundle.strip() or None
        )
        effective_train_bundle = inferred_tb or "unknown"
    elif args.adapter_train_bundle.strip():
        effective_train_bundle = args.adapter_train_bundle.strip()

    password = os.environ.get(args.password_env, "").strip() or None
    key_file = args.key_file.strip() or None
    if not password and not key_file:
        raise SystemExit(f"Provide password via env {args.password_env} or --key-file")

    print(f"[{_ts()}] [ssh] Connecting to {args.user}@{args.host}:{args.port} ...", flush=True)
    client = paramiko.SSHClient()
    _configure_ssh_host_key_policy(
        client,
        known_hosts=args.known_hosts,
        host_key_fingerprint=args.host_key_fingerprint,
        allow_unknown_host_key=args.allow_unknown_host_key,
    )
    client.connect(
        hostname=args.host,
        port=args.port,
        username=args.user,
        password=password,
        key_filename=key_file,
        timeout=30,
        banner_timeout=30,
    )
    transport = client.get_transport()
    if transport:
        # TS-09: Verify pinned fingerprint post-connect as well (protects even if known_hosts had a stale entry).
        if args.host_key_fingerprint.strip():
            server_key = transport.get_remote_server_key()
            if not _host_key_matches_fingerprint(server_key, args.host_key_fingerprint):
                client.close()
                raise paramiko.SSHException(
                    f"Pinned SSH host key fingerprint mismatch for {args.host}:{args.port}: "
                    f"expected={args.host_key_fingerprint!r} got={_host_key_sha256_b64(server_key)!r}"
                )
        transport.set_keepalive(30)

    try:
        rc, out = _ssh_exec(
            client,
            "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits && df -h /root/autodl-tmp /",
            stream=False,
            timeout=60,
        )
        if rc != 0:
            raise RuntimeError(f"nvidia-smi failed: {out}")
        first = out.strip().splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        gpu_name = parts[0]
        vram_gb = float(parts[1]) / 1024.0 if len(parts) > 1 else 24.0
        print(f"[{_ts()}] [gpu] Remote GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)", flush=True)

        remote_root = "/root/autodl-tmp/rpgv_bakeoff"
        remote_resume_dir = ""
        # TS-02: Only upload/evaluate sft_eval_v2 for clean v2-only adapters.
        allow_eval_v2 = is_v2_bundle_name(effective_train_bundle)
        ev2_local = bundle_dir / "sft_eval_v2.jsonl.gz"
        upload_ev2 = allow_eval_v2 and ev2_local.exists()
        if ev2_local.exists() and not allow_eval_v2:
            print(
                f"[{_ts()}] [bundle-guard] Skipping sft_eval_v2 upload/scoring because "
                f"train_bundle={effective_train_bundle!r} is not v2-only (prevents TS-02 leakage).",
                flush=True,
            )

        sftp = client.open_sftp()
        try:
            _sftp_mkdir_p(sftp, f"{remote_root}/bundle")
            _sftp_mkdir_p(sftp, f"{remote_root}/out")
            _sftp_mkdir_p(sftp, f"{remote_root}/tmp")
            _sftp_mkdir_p(sftp, "/root/autodl-tmp/hf_cache")
            print(f"[{_ts()}] [upload] Uploading train_director.py & SFT bundle ({bundle_dir.name}, version={bundle_version})...", flush=True)
            sftp.put(str(TRAIN_SCRIPT), f"{remote_root}/train_director.py")
            sftp.put(str(bundle_dir / "sft_train.jsonl.gz"), f"{remote_root}/bundle/sft_train.jsonl.gz")
            sftp.put(str(bundle_dir / "sft_eval.jsonl.gz"), f"{remote_root}/bundle/sft_eval.jsonl.gz")
            if upload_ev2:
                sftp.put(str(ev2_local), f"{remote_root}/bundle/sft_eval_v2.jsonl.gz")
                print(f"[{_ts()}] [upload] Uploaded sft_eval_v2.jsonl.gz (balanced R18 eval v2)", flush=True)
            if resume_adapter_path is not None:
                remote_resume_dir = f"{remote_root}/resume_adapter"
                tmp_tgz = DISTILL_DIR / "_tmp_resume_adapter.tar.gz"
                with tarfile.open(tmp_tgz, "w:gz") as tf:
                    for fp in resume_adapter_path.iterdir():
                        if fp.is_file():
                            tf.add(fp, arcname=fp.name)
                print(f"[{_ts()}] [upload] Uploading warm-start adapter ({tmp_tgz.stat().st_size/1024/1024:.1f} MB)...", flush=True)
                sftp.put(str(tmp_tgz), f"{remote_root}/resume_adapter.tar.gz")
                tmp_tgz.unlink(missing_ok=True)
        finally:
            sftp.close()

        q_root = shlex.quote(remote_root)
        if not upload_ev2:
            _ssh_exec(client, f"rm -f {shlex.quote(f'{remote_root}/bundle/sft_eval_v2.jsonl.gz')}", stream=False, timeout=30)
        if remote_resume_dir:
            q_resume = shlex.quote(remote_resume_dir)
            q_resume_tgz = shlex.quote(f"{remote_root}/resume_adapter.tar.gz")
            _ssh_exec(
                client,
                f"rm -rf {q_resume} && mkdir -p {q_resume} && tar -xzf {q_resume_tgz} -C {q_resume} && rm -f {q_resume_tgz}",
                stream=False,
                timeout=120,
            )

        # Check network_turbo & install deps ONCE without touching PyTorch 2.8 + cu128
        turbo_prefix = (
            "export PATH=/root/miniconda3/bin:/usr/local/bin:$PATH; "
            "unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; "
            "export HF_HOME=/root/autodl-tmp/hf_cache; "
            "export HF_ENDPOINT=https://hf-mirror.com; "
            "export HF_HUB_DISABLE_XET=1; "
            "export TOKENIZERS_PARALLELISM=false; "
            "export HF_HUB_DISABLE_PROGRESS_BARS=1; "
        )
        # Install deps using Tsinghua HTTPS mirror without touching PyTorch cu128
        # Include `flash-linear-attention` (pure Triton kernels -> 15x-25x speedup for Qwen3.5 Gated DeltaNet!)
        print(f"[{_ts()}] [setup] Installing transformers/peft/accelerate/modelscope/flash-linear-attention (keeping PyTorch cu128 untouched)...", flush=True)
        dep_cmd = (
            turbo_prefix
            + "python3 -m pip install -q --upgrade --upgrade-strategy only-if-needed "
            "-i https://pypi.tuna.tsinghua.edu.cn/simple "
            "transformers peft accelerate safetensors huggingface_hub modelscope flash-linear-attention && "
            "python3 -c \"import torch, transformers, peft, modelscope, fla; "
            "print('DEPS_OK:', 'torch='+torch.__version__, 'cuda='+str(torch.version.cuda), "
            "'tf='+transformers.__version__, 'peft='+peft.__version__, 'fla='+getattr(fla,'__version__','ok'), "
            "'gpu='+torch.cuda.get_device_name(0))\""
        )
        rc, _ = _ssh_exec(client, f"bash -lc {shlex.quote(dep_cmd)}", stream=True, timeout=600)
        if rc != 0:
            raise RuntimeError(f"Dependency setup failed with rc={rc}")

        # Kill any stray previous trainer process cleanly, keeping already-downloaded models intact!
        _ssh_exec(client, "pkill -f '[t]rain_director.py' || true", stream=False, timeout=30)

        t_all = time.monotonic()
        for idx, tag in enumerate(model_tags, 1):
            out_tag = validate_run_tag(validated_run_tag if (validated_run_tag and len(model_tags) == 1) else tag)
            local_run_dir = RUNS_DIR / out_tag
            done = (local_run_dir / "eval_metrics.json").exists() and (
                args.eval_only or (local_run_dir / "adapter" / "adapter_config.json").exists()
            )
            if done and not args.force:
                print(f"[{_ts()}] [skip] {out_tag} already completed locally, skipping.", flush=True)
                continue

            spec = CONTENDERS[tag]
            remote_model_dir = f"/root/autodl-tmp/models/{tag}"
            print(f"\n[{_ts()}] ================ [{idx}/{len(model_tags)}] {out_tag} ({spec['model_id']}) ================", flush=True)
            print(f"[{_ts()}] [download] Ensuring {spec['model_id']} ready on NVMe (reuses existing/prefetched files)...", flush=True)
            dl_py = (
                "import glob, os, time\n"
                f"mid = {spec['model_id']!r}\n"
                f"dst = {remote_model_dir!r}\n"
                "os.makedirs(dst, exist_ok=True)\n"
                "done_marker = os.path.join(dst, '.rpgv_download_ok')\n"
                "lock_file = os.path.join(dst, '.rpgv_prefetch_pid')\n"
                "if os.path.exists(lock_file):\n"
                "    try:\n"
                "        pid = int(open(lock_file).read().strip())\n"
                "        while os.path.exists(f'/proc/{pid}'):\n"
                "            print(f'[download] Waiting for background prefetch pid={pid} to finish...', flush=True)\n"
                "            time.sleep(5)\n"
                "    except Exception:\n"
                "        pass\n"
                "has_st = bool(glob.glob(os.path.join(dst, '*.safetensors')))\n"
                "has_inc = bool(glob.glob(os.path.join(dst, '*.incomplete')))\n"
                "if os.path.exists(done_marker) or (has_st and not has_inc and os.path.exists(os.path.join(dst, 'config.json'))):\n"
                "    print(f'[download] Cache HIT -> {dst} (0.0s wait!)', flush=True)\n"
                "else:\n"
                "    t0 = time.monotonic()\n"
                "    ok = False\n"
                "    try:\n"
                "        from modelscope.hub.snapshot_download import snapshot_download as ms_dl\n"
                "        ms_dl(mid, local_dir=dst)\n"
                "        ok = True\n"
                "        print(f'[download] ModelScope OK in {time.monotonic()-t0:.1f}s -> {dst}', flush=True)\n"
                "    except Exception as e:\n"
                "        print(f'[download] ModelScope skipped ({type(e).__name__}: {str(e)[:120]}), using hf-mirror HTTP...', flush=True)\n"
                "    if not ok:\n"
                "        from huggingface_hub import snapshot_download as hf_dl\n"
                "        hf_dl(mid, local_dir=dst, max_workers=8)\n"
                "        print(f'[download] hf-mirror OK in {time.monotonic()-t0:.1f}s -> {dst}', flush=True)\n"
                "    open(done_marker, 'w').write('ok')\n"
            )
            rc_dl, _ = _ssh_exec(
                client,
                f"bash -lc {shlex.quote(turbo_prefix + 'python3 -c ' + shlex.quote(dl_py))}",
                stream=True,
                timeout=1200,
            )
            if rc_dl != 0:
                print(f"[{_ts()}] [ERROR] Download failed for {tag} (rc={rc_dl}); skipping...", flush=True)
                continue

            # Start background CPU prefetch for the NEXT model in queue so GPU has 0s idle time!
            if idx < len(model_tags):
                next_tag = model_tags[idx]
                next_mid = CONTENDERS[next_tag]["model_id"]
                next_dst = f"/root/autodl-tmp/models/{next_tag}"
                pf_py = (
                    "import os\n"
                    f"mid, dst = {next_mid!r}, {next_dst!r}\n"
                    "os.makedirs(dst, exist_ok=True)\n"
                    "marker = os.path.join(dst, '.rpgv_download_ok')\n"
                    "lock = os.path.join(dst, '.rpgv_prefetch_pid')\n"
                    "if not os.path.exists(marker):\n"
                    "    open(lock, 'w').write(str(os.getpid()))\n"
                    "    try:\n"
                    "        ok = False\n"
                    "        try:\n"
                    "            from modelscope.hub.snapshot_download import snapshot_download as ms_dl\n"
                    "            ms_dl(mid, local_dir=dst); ok = True\n"
                    "        except Exception:\n"
                    "            pass\n"
                    "        if not ok:\n"
                    "            from huggingface_hub import snapshot_download as hf_dl\n"
                    "            hf_dl(mid, local_dir=dst, max_workers=8)\n"
                    "        open(marker, 'w').write('ok')\n"
                    "    finally:\n"
                    "        if os.path.exists(lock): os.remove(lock)\n"
                )
                pf_cmd = (
                    turbo_prefix
                    + f"nohup python3 -c {shlex.quote(pf_py)} >{shlex.quote(f'/root/autodl-tmp/prefetch_{next_tag}.log')} 2>&1 </dev/null &"
                )
                _ssh_exec(client, f"bash -lc {shlex.quote(pf_cmd)}", stream=False, timeout=30)
                print(f"[{_ts()}] [prefetch] Started background CPU prefetch for next model '{next_tag}' while GPU trains!", flush=True)

            cfg = _build_cfg(spec, vram_gb, train_bundle=effective_train_bundle)
            cfg["run_tag"] = out_tag
            if args.epochs_override > 0:
                cfg["epochs"] = args.epochs_override
            if args.lr_override > 0:
                cfg["lr"] = args.lr_override
            if remote_resume_dir:
                cfg["resume_adapter_dir"] = remote_resume_dir
                cfg["resume_adapter_sha256"] = resume_adapter_sha256
                cfg["resume_adapter_tag"] = resume_adapter_tag
            if args.eval_only:
                cfg["eval_only"] = True
            cfg["model_id"] = remote_model_dir  # Train directly from fast local NVMe directory!
            local_run_dir.mkdir(parents=True, exist_ok=True)
            cfg_local = local_run_dir / "train_config.json"
            cfg_local.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

            sftp = client.open_sftp()
            try:
                sftp.put(str(cfg_local), f"{remote_root}/bundle/train_config.json")
            finally:
                sftp.close()

            print(
                f"cfg: tag={out_tag} bundle={effective_train_bundle} max_seq={cfg['max_seq_len']} max_new={cfg['eval_max_new_tokens']} "
                f"bs={cfg['per_device_batch']}x{cfg['grad_accum']} ep={cfg['epochs']} lr={cfg['lr']} "
                f"4bit={cfg['use_4bit']} gc={cfg['gradient_checkpointing']} eval_bs={cfg['eval_batch_size']} "
                f"resume={bool(remote_resume_dir)} eval_only={bool(args.eval_only)}",
                flush=True,
            )

            remote_out = f"{remote_root}/out/{out_tag}"
            remote_tmp = f"{remote_root}/tmp/{out_tag}"
            remote_tgz = f"{remote_root}/{out_tag}_result.tar.gz"
            q_out = shlex.quote(remote_out)
            q_tmp = shlex.quote(remote_tmp)
            q_tgz = shlex.quote(remote_tgz)
            q_bundle = shlex.quote(f"{remote_root}/bundle")
            q_script = shlex.quote(f"{remote_root}/train_director.py")
            run_cmd = (
                turbo_prefix
                + f"rm -rf {q_out} {q_tmp} {q_tgz} && mkdir -p {q_out} {q_tmp} && "
                f"DIRECTOR_BUNDLE_DIR={q_bundle} "
                f"DIRECTOR_OUT_DIR={q_out} "
                f"DIRECTOR_TMP_DIR={q_tmp} "
                f"RPGV_DEPS_READY=1 "
                f"python3 -u {q_script} && "
                f"tar -czf {q_tgz} -C {q_out} . && ls -lh {q_tgz}"
            )
            t0 = time.monotonic()
            rc, _ = _ssh_exec(client, f"bash -lc {shlex.quote(run_cmd)}", stream=True, timeout=7200)
            elapsed = time.monotonic() - t0
            if rc != 0:
                print(f"[{_ts()}] [ERROR] {out_tag} failed after {elapsed:.1f}s (rc={rc}); continuing to next contender...", flush=True)
                continue

            local_tgz = local_run_dir / f"{out_tag}_result.tar.gz"
            print(f"[{_ts()}] [pull] Downloading {out_tag}_result.tar.gz ...", flush=True)
            sftp = client.open_sftp()
            try:
                sftp.get(remote_tgz, str(local_tgz))
            finally:
                sftp.close()

            adapter_dir = local_run_dir / "adapter"
            if not args.eval_only and adapter_dir.exists():
                shutil.rmtree(adapter_dir)
            with tarfile.open(local_tgz, "r:gz") as tf:
                tf.extractall(path=local_run_dir)
            local_tgz.unlink(missing_ok=True)

            # Rewrite base_model_name_or_path to canonical HF repo ID so adapter is 100% portable
            acfg_p = adapter_dir / "adapter_config.json"
            if acfg_p.exists():
                try:
                    acfg = json.loads(acfg_p.read_text(encoding="utf-8"))
                    acfg["base_model_name_or_path"] = spec["model_id"]
                    acfg_p.write_text(json.dumps(acfg, indent=2, ensure_ascii=False), encoding="utf-8")
                except Exception:
                    pass

            # Free disk cache before next contender (unless --keep-model-cache)
            rm_list = [shlex.quote(remote_tmp), shlex.quote(remote_out), shlex.quote(remote_tgz)]
            if not args.keep_model_cache:
                rm_list.append(shlex.quote(remote_model_dir))
                rm_list.append("/root/autodl-tmp/hf_cache/hub/models--*")
            _ssh_exec(client, f"rm -rf {' '.join(rm_list)}", stream=False, timeout=120)

            pred_path = local_run_dir / "eval_pred.jsonl"
            pred_v2_path = local_run_dir / "eval_v2_pred.jsonl"
            summary_path = local_run_dir / "train_summary.json"
            tp_path = local_run_dir / "eval_throughput.json"
            train_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
            throughput = json.loads(tp_path.read_text(encoding="utf-8")) if tp_path.exists() else {}

            adapter_sha = resume_adapter_sha256 if args.eval_only else (
                compute_adapter_sha256(adapter_dir) if adapter_dir.exists() else str(train_summary.get("adapter_sha256") or "")
            )
            adapter_tag = resume_adapter_tag if args.eval_only else out_tag

            metrics_v2: dict[str, Any] | None = None
            ev2_man = DISTILL_DIR / "eval_v2_r18_manifest.json"
            ev2_gold = DISTILL_DIR / "eval_v2_r18_teacher.jsonl"
            if allow_eval_v2 and pred_v2_path.exists() and ev2_man.exists() and ev2_gold.exists():
                metrics_v2 = evaluate_predictions(
                    ev2_man,
                    ev2_gold,
                    pred_v2_path,
                    eval_split="eval_v2_r18",
                    adapter_train_bundle=effective_train_bundle,
                )
                (local_run_dir / "eval_v2_metrics.json").write_text(
                    json.dumps(metrics_v2, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                print(
                    f"[{_ts()}] [SCORE-V2-R18] {out_tag}: json={metrics_v2['json_valid_rate']:.3f} "
                    f"cn0={metrics_v2['zero_cn_leak_rate']:.3f} alias={metrics_v2['alias_compliance_rate']:.3f} "
                    f"mood_f1={metrics_v2['mood_tag_macro_f1']:.4f} mood_acc={metrics_v2['mood_tag_accuracy']:.4f} "
                    f"bound_f1={metrics_v2['beat_boundary_f1']:.4f}",
                    flush=True,
                )

            if pred_path.exists():
                metrics = evaluate_predictions(
                    DISTILL_DIR / "eval_manifest.json",
                    DISTILL_DIR / "eval_teacher.jsonl",
                    pred_path,
                    eval_split="eval_v1",
                    adapter_train_bundle=effective_train_bundle,
                )
                (local_run_dir / "eval_metrics.json").write_text(
                    json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                _update_scoreboard(
                    out_tag,
                    spec["model_id"],
                    gpu_name,
                    metrics,
                    train_summary,
                    throughput,
                    train_bundle=effective_train_bundle,
                    epochs=cfg["epochs"],
                    lr=cfg["lr"],
                    eval_max_new_tokens=int(cfg["eval_max_new_tokens"]),
                    adapter_sha256=adapter_sha,
                    adapter_tag=adapter_tag,
                    eval_v2_metrics=metrics_v2,
                )
                print(
                    f"[{_ts()}] [SCORE-V1] {out_tag}: json={metrics['json_valid_rate']:.3f} cn0={metrics['zero_cn_leak_rate']:.3f} "
                    f"alias={metrics['alias_compliance_rate']:.3f} mood_f1={metrics['mood_tag_macro_f1']:.4f} "
                    f"bound_f1={metrics['beat_boundary_f1']:.4f} archaic={metrics['archaic_non_harsh_rate']:.3f} "
                    f"sfw_f1={metrics['sfw']['mood_macro_f1']:.4f} nsfw_f1={metrics['nsfw']['mood_macro_f1']:.4f} "
                    f"nsfw_valid={metrics['nsfw']['valid_rate']:.3f} "
                    f"| tok/s={throughput.get('combined_tok_per_sec')} train_s={train_summary.get('train_elapsed_sec')}",
                    flush=True,
                )
            else:
                print(f"[{_ts()}] [WARN] Missing eval_pred.jsonl for {out_tag}", flush=True)

        total_min = (time.monotonic() - t_all) / 60.0
        print(
            f"\n[{_ts()}] ================= ALL AUTODL MODELS DONE ({total_min:.1f} min) =================\n"
            f"Scoreboard -> {DISTILL_DIR / 'bakeoff_scoreboard.json'}\n"
            f">>> REMEMBER TO SHUT DOWN THE AUTODL INSTANCE IN WEB CONSOLE NOW TO STOP BILLING! <<<",
            flush=True,
        )
    finally:
        client.close()


if __name__ == "__main__":
    main()
