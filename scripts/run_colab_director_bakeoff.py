"""Automated Colab High-Tier GPU (`G4 -> A100-80GB -> A100-40GB`) 3-Model Scene Director Bake-Off.

Supports both immediate run and zero-cost background sniping (`--snipe`, probing every 10 min
normally and every 90s during hot windows `2-4,6-8` local time, never touching L4).
Automatically skips any contender whose `eval_metrics.json` & `adapter/` already exist locally
(making it seamless to combine with concurrent Kaggle T4x2 runs!).

Always stops the Colab session in a `finally` block so zero CU is wasted.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rpgv.cloud.colab_ctl import (
    ColabFastFailError,
    _create_colab_session,
    _run_colab,
    list_colab_sessions,
    normalize_gpu_key,
    stop_single_session,
)
from rpgv.cloud.gpu_sniper import is_in_hot_window, parse_hot_windows
from scripts.eval_scene_director import evaluate_predictions
from scripts.prepare_sft_dataset import (
    CANONICAL_EVAL_MAX_NEW_TOKENS,
    build_scoreboard_entry,
    detect_bundle_version,
    update_scoreboard_locked,
)

# TS-14: Pin core ML package versions for reproducible Colab bake-off runs.
PINNED_ML_PACKAGES: tuple[str, ...] = (
    "transformers==4.57.3",
    "peft==0.17.1",
    "accelerate==1.10.1",
    "bitsandbytes==0.48.1",
    "safetensors==0.6.2",
    "huggingface_hub==0.35.3",
)

DISTILL_DIR = ROOT_DIR / "workspaces" / "director_distill"
BUNDLE_DIR = DISTILL_DIR / "kaggle_bundle"
TRAIN_SCRIPT = ROOT_DIR / "kaggle" / "train_scene_director" / "train_director.py"
RUNS_DIR = DISTILL_DIR / "runs"

CONTENDERS: dict[str, dict[str, Any]] = {
    "qwen3_4b_2507": {
        "model_id": "Qwen/Qwen3-4B-Instruct-2507",
        "run_tag": "qwen3_4b_2507",
        "size_b": 4.0,
        "epochs": 3,
        "lr": 1.5e-4,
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
    "qwen3_5_4b": {
        "model_id": "Qwen/Qwen3.5-4B",
        "run_tag": "qwen3_5_4b",
        "size_b": 4.7,
        "epochs": 3,
        "lr": 1.2e-4,
        "lora_r": 32,
        "lora_alpha": 64,
    },
}


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _colab_exec_py(session: str, py_code: str, *, timeout: int = 7200, stream: bool = False) -> subprocess.CompletedProcess[str]:
    cmd = ["colab", "exec", "-s", session, "--timeout", str(timeout), "-c", py_code]
    env = dict(os.environ, PYTHONUTF8="1")
    if stream:
        proc = subprocess.Popen(cmd, env=env)
        rc = proc.wait(timeout=timeout + 120)
        return subprocess.CompletedProcess(cmd, rc, "", "")
    return subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout + 120, check=False)


def _colab_upload(session: str, local_path: Path, remote_path: str, *, timeout: int = 300) -> None:
    _run_colab(["upload", "-s", session, str(local_path), remote_path], timeout=timeout)


def _colab_download(session: str, remote_path: str, local_path: Path, *, timeout: int = 600) -> None:
    _run_colab(["download", "-s", session, remote_path, str(local_path)], timeout=timeout)


def _pending_models(model_tags: list[str], *, force: bool = False) -> list[str]:
    if force:
        return list(model_tags)
    out = []
    for tag in model_tags:
        run_dir = RUNS_DIR / tag
        done = (run_dir / "eval_metrics.json").exists() and (run_dir / "adapter" / "adapter_config.json").exists()
        if not done:
            out.append(tag)
    return out


def _acquire_session(
    session: str,
    gpu_chain: list[str],
    *,
    reuse_existing: bool,
    snipe: bool,
    interval_sec: int,
    hot_interval_sec: int,
    hot_windows: list[tuple[int, int]],
    model_tags: list[str],
    force: bool,
) -> str | None:
    active = {s["session"]: s for s in list_colab_sessions()}
    if reuse_existing and session in active:
        print(f"[{_ts()}] [colab] Reusing existing live session '{session}'", flush=True)
        return session

    round_num = 0
    while True:
        if not _pending_models(model_tags, force=force):
            print(f"[{_ts()}] [colab] All target models already completed locally; exiting sniper.", flush=True)
            return None

        round_num += 1
        print(f"[{_ts()}] [snipe] Round #{round_num} probing {gpu_chain} ...", flush=True)
        for gpu in gpu_chain:
            key = normalize_gpu_key(gpu)
            try:
                _create_colab_session(session, key, assign_retries=0)
                print(f"[{_ts()}] [colab] ACQUIRED {key} -> session '{session}'!", flush=True)
                return session
            except Exception as exc:
                raw_msg = getattr(exc, "output", "") or str(exc)
                lines = [ln.strip() for ln in str(raw_msg).splitlines() if ln.strip()]
                short = lines[-1] if lines else type(exc).__name__
                print(f"[{_ts()}] [snipe] {key} unavailable: {short[:180]}", flush=True)

        if not snipe:
            raise RuntimeError(f"No Colab GPU available from chain: {gpu_chain}")

        now_hr = datetime.now().hour
        in_hot = is_in_hot_window(now_hr, hot_windows)
        sleep_s = hot_interval_sec if in_hot else interval_sec
        print(
            f"[{_ts()}] [snipe] Round #{round_num} all unavailable "
            f"({'HOT' if in_hot else 'normal'} window, sleeping {sleep_s}s)...",
            flush=True,
        )
        time.sleep(sleep_s)


def _probe_remote_gpu(session: str) -> tuple[str, float]:
    r = _colab_exec_py(
        session,
        "import subprocess; print(subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader,nounits'], text=True).strip())",
        timeout=60,
    )
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError(f"nvidia-smi failed: {r.stderr}")
    line = [ln.strip() for ln in r.stdout.strip().splitlines() if "," in ln][-1]
    parts = [p.strip() for p in line.split(",")]
    name = parts[0]
    vram_gb = float(parts[1]) / 1024.0 if len(parts) > 1 else 40.0
    print(f"[{_ts()}] [colab] Remote GPU: {name} ({vram_gb:.1f} GB VRAM)", flush=True)
    return name, vram_gb


def _build_remote_cfg(spec: dict[str, Any], vram_gb: float, *, train_bundle: str = "v1") -> dict[str, Any]:
    is_small = float(spec.get("size_b", 4.0)) <= 2.2
    if vram_gb >= 70.0:
        per_dev = 8 if is_small else 4
        grad_accum = 2 if is_small else 4
        use_gc = not is_small
        eval_bs = 16 if is_small else 12
        max_seq = 6144
        use_4bit = False
    elif vram_gb >= 35.0:
        per_dev = 4 if is_small else 2
        grad_accum = 4 if is_small else 8
        use_gc = True
        eval_bs = 12 if is_small else 8
        max_seq = 6144
        use_4bit = False
    elif vram_gb >= 21.0:
        # L4 (24GB, ~22.5GB usable): pure BF16 LoRA + Sparse lm_head + 6144 ctx (~15GB peak VRAM)
        per_dev = 2 if is_small else 1
        grad_accum = 8 if is_small else 16
        use_gc = True
        eval_bs = 8 if is_small else 4
        max_seq = 6144
        use_4bit = False
    else:
        per_dev = 2 if is_small else 1
        grad_accum = 8 if is_small else 16
        use_gc = True
        eval_bs = 6 if is_small else 4
        max_seq = 4096
        use_4bit = True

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
        "per_device_batch": per_dev,
        "grad_accum": grad_accum,
        "warmup_ratio": 0.06,
        "weight_decay": 0.01,
        "seed": 42,
        "eval_max_new_tokens": CANONICAL_EVAL_MAX_NEW_TOKENS,
        "eval_batch_size": eval_bs,
        "use_4bit": use_4bit,
        "gradient_checkpointing": use_gc,
    }


def _parse_installed_versions(output: str) -> dict[str, str]:
    for line in (output or "").splitlines():
        if "INSTALLED_VERSIONS_JSON:" in line:
            raw = line.split("INSTALLED_VERSIONS_JSON:", 1)[1].strip()
            try:
                data = json.loads(raw)
                if isinstance(data, dict):
                    return {str(k): str(v) for k, v in data.items()}
            except Exception:
                pass
    return {}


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
    installed_versions: dict[str, str] | None = None,
) -> None:
    sb_path = DISTILL_DIR / "bakeoff_scoreboard.json"
    cfg_d = train_summary.get("config") if isinstance(train_summary.get("config"), dict) else {}
    entry = build_scoreboard_entry(
        runner="colab",
        model_id=model_id,
        trained_on=gpu_name,
        train_bundle=train_bundle,
        epochs=epochs if epochs is not None else cfg_d.get("epochs"),
        lr=lr if lr is not None else cfg_d.get("lr"),
        eval_max_new_tokens=int(cfg_d.get("eval_max_new_tokens") or eval_max_new_tokens),
        eval_metrics=metrics,
        train_summary=train_summary,
        eval_throughput=throughput,
        adapter_sha256=str(train_summary.get("adapter_sha256") or throughput.get("adapter_sha256") or ""),
        installed_versions=installed_versions,
        updated_at=_ts(),
    )
    update_scoreboard_locked(sb_path, tag, entry)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 3-model Scene Director bake-off on Colab G4/A100.")
    ap.add_argument("--session", default="rpgv-director-train")
    ap.add_argument("--reuse-session", action="store_true")
    ap.add_argument("--gpu-chain", default="G4,A100-80GB,A100-40GB")
    ap.add_argument("--models", default="qwen3_4b_2507,lfm3_1_7b,qwen3_5_4b")
    ap.add_argument("--snipe", action="store_true", help="Loop until G4/A100 is acquired")
    ap.add_argument("--interval-sec", type=int, default=600, help="Normal sniper interval (default 600s)")
    ap.add_argument("--hot-interval-sec", type=int, default=90, help="Hot window sniper interval (default 90s)")
    ap.add_argument("--hot-windows", default="2-4,6-8", help="Local hour windows for faster sniping")
    ap.add_argument("--force", action="store_true", help="Retrain even if already completed locally")
    ap.add_argument("--keep-session", action="store_true", help="Do not stop Colab session on exit")
    args = ap.parse_args()

    model_tags = [m.strip() for m in args.models.split(",") if m.strip()]
    for tag in model_tags:
        if tag not in CONTENDERS:
            raise ValueError(f"Unknown model tag: {tag}")

    gpu_chain = [g.strip() for g in args.gpu_chain.split(",") if g.strip()]
    hot_wins = parse_hot_windows(args.hot_windows)

    session = _acquire_session(
        args.session,
        gpu_chain,
        reuse_existing=args.reuse_session,
        snipe=args.snipe,
        interval_sec=max(30, args.interval_sec),
        hot_interval_sec=max(30, args.hot_interval_sec),
        hot_windows=hot_wins,
        model_tags=model_tags,
        force=args.force,
    )
    if session is None:
        return

    try:
        gpu_name, vram_gb = _probe_remote_gpu(session)
        todo = _pending_models(model_tags, force=args.force)
        if not todo:
            print(f"[{_ts()}] All models already completed locally.", flush=True)
            return

        print(f"[{_ts()}] [setup] Staging workspace & uploading 5.3MB dataset bundle...", flush=True)
        _colab_exec_py(
            session,
            "import os; [os.makedirs(p, exist_ok=True) for p in ('/tmp/rpgv_bakeoff/bundle','/tmp/rpgv_bakeoff/out','/tmp/rpgv_bakeoff/tmp')]",
            timeout=60,
        )
        _colab_upload(session, TRAIN_SCRIPT, "/tmp/rpgv_bakeoff/train_director.py")
        _colab_upload(session, BUNDLE_DIR / "sft_train.jsonl.gz", "/tmp/rpgv_bakeoff/bundle/sft_train.jsonl.gz")
        _colab_upload(session, BUNDLE_DIR / "sft_eval.jsonl.gz", "/tmp/rpgv_bakeoff/bundle/sft_eval.jsonl.gz")

        print(f"[{_ts()}] [setup] Installing pinned ML packages: {list(PINNED_ML_PACKAGES)} ...", flush=True)
        dep_py = (
            "import json, subprocess, sys\n"
            f"pkgs = {list(PINNED_ML_PACKAGES)!r}\n"
            "cmd = [sys.executable, '-m', 'pip', 'install', '-q', '--upgrade-strategy', 'only-if-needed', *pkgs]\n"
            "subprocess.check_call(cmd)\n"
            "import accelerate, bitsandbytes, huggingface_hub, peft, safetensors, torch, transformers\n"
            "vers = {\n"
            "    'torch': torch.__version__,\n"
            "    'transformers': transformers.__version__,\n"
            "    'peft': peft.__version__,\n"
            "    'accelerate': accelerate.__version__,\n"
            "    'bitsandbytes': bitsandbytes.__version__,\n"
            "    'safetensors': safetensors.__version__,\n"
            "    'huggingface_hub': huggingface_hub.__version__,\n"
            "}\n"
            "print('INSTALLED_VERSIONS_JSON:', json.dumps(vers), flush=True)\n"
            "print('DEPS_OK:', vers, torch.cuda.get_device_name(0), flush=True)\n"
        )
        r_dep = _colab_exec_py(session, dep_py, timeout=600, stream=False)
        if r_dep.stdout:
            print(r_dep.stdout, end="", flush=True)
        if r_dep.returncode != 0:
            raise RuntimeError(f"Remote dependency install failed with rc={r_dep.returncode}: {r_dep.stderr}")
        installed_versions = _parse_installed_versions(r_dep.stdout)
        train_bundle = detect_bundle_version(BUNDLE_DIR)

        for idx, tag in enumerate(todo, 1):
            # Re-check right before starting in case concurrent Kaggle run just finished it
            if not args.force and tag not in _pending_models([tag], force=False):
                print(f"[{_ts()}] [skip] {tag} already completed locally, skipping.", flush=True)
                continue

            spec = CONTENDERS[tag]
            cfg = _build_remote_cfg(spec, vram_gb, train_bundle=train_bundle)
            print(
                f"\n[{_ts()}] ================ [{idx}/{len(todo)}] {tag} ({spec['model_id']}) ================\n"
                f"cfg: max_seq={cfg['max_seq_len']} bs={cfg['per_device_batch']}x{cfg['grad_accum']} "
                f"4bit={cfg['use_4bit']} gc={cfg['gradient_checkpointing']} eval_bs={cfg['eval_batch_size']}",
                flush=True,
            )

            local_run_dir = RUNS_DIR / tag
            local_run_dir.mkdir(parents=True, exist_ok=True)
            cfg_local = local_run_dir / "train_config.json"
            cfg_local.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
            _colab_upload(session, cfg_local, "/tmp/rpgv_bakeoff/bundle/train_config.json")

            remote_out = f"/tmp/rpgv_bakeoff/out/{tag}"
            remote_tmp = f"/tmp/rpgv_bakeoff/tmp/{tag}"
            remote_tgz = f"/tmp/rpgv_bakeoff/{tag}_result.tar.gz"
            run_py = (
                "import os, shutil, subprocess, sys, tarfile\n"
                f"for p in ({remote_out!r}, {remote_tmp!r}):\n"
                "    shutil.rmtree(p, ignore_errors=True)\n"
                "    os.makedirs(p, exist_ok=True)\n"
                "env = dict(os.environ)\n"
                "env['DIRECTOR_BUNDLE_DIR'] = '/tmp/rpgv_bakeoff/bundle'\n"
                f"env['DIRECTOR_OUT_DIR'] = {remote_out!r}\n"
                f"env['DIRECTOR_TMP_DIR'] = {remote_tmp!r}\n"
                "env['RPGV_DEPS_READY'] = '1'\n"
                "env['TOKENIZERS_PARALLELISM'] = 'false'\n"
                "env['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'\n"
                "subprocess.check_call([sys.executable, '-u', '/tmp/rpgv_bakeoff/train_director.py'], env=env)\n"
                f"with tarfile.open({remote_tgz!r}, 'w:gz') as tf:\n"
                f"    tf.add({remote_out!r}, arcname='.')\n"
                f"print('PACKED_MB:', round(os.path.getsize({remote_tgz!r}) / 1e6, 2), flush=True)\n"
            )
            t0 = time.monotonic()
            r_run = _colab_exec_py(session, run_py, timeout=14400, stream=True)
            elapsed = time.monotonic() - t0
            if r_run.returncode != 0:
                print(f"[{_ts()}] [ERROR] {tag} failed after {elapsed:.1f}s (rc={r_run.returncode}); continuing...", flush=True)
                continue

            local_tgz = local_run_dir / f"{tag}_result.tar.gz"
            _colab_download(session, remote_tgz, local_tgz)

            adapter_dir = local_run_dir / "adapter"
            if adapter_dir.exists():
                shutil.rmtree(adapter_dir)
            with tarfile.open(local_tgz, "r:gz") as tf:
                tf.extractall(path=local_run_dir)
            local_tgz.unlink(missing_ok=True)

            # Clear remote model cache before next model so disk stays spacious
            _colab_exec_py(
                session,
                f"import glob, os, shutil\n"
                f"for p in ({remote_tmp!r}, {remote_out!r}, {remote_tgz!r}):\n"
                "    shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) else (os.remove(p) if os.path.exists(p) else None)\n"
                "for d in glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--*')):\n"
                "    shutil.rmtree(d, ignore_errors=True)\n",
                timeout=120,
            )

            pred_path = local_run_dir / "eval_pred.jsonl"
            summary_path = local_run_dir / "train_summary.json"
            tp_path = local_run_dir / "eval_throughput.json"
            train_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
            throughput = json.loads(tp_path.read_text(encoding="utf-8")) if tp_path.exists() else {}

            if pred_path.exists():
                metrics = evaluate_predictions(
                    DISTILL_DIR / "eval_manifest.json",
                    DISTILL_DIR / "eval_teacher.jsonl",
                    pred_path,
                    eval_split="eval_v1",
                    adapter_train_bundle=train_bundle,
                )
                (local_run_dir / "eval_metrics.json").write_text(
                    json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                _update_scoreboard(
                    tag,
                    spec["model_id"],
                    gpu_name,
                    metrics,
                    train_summary,
                    throughput,
                    train_bundle=train_bundle,
                    epochs=cfg["epochs"],
                    lr=cfg["lr"],
                    eval_max_new_tokens=int(cfg["eval_max_new_tokens"]),
                    installed_versions=installed_versions,
                )
                sfw_f1 = (metrics.get("sfw") or {}).get("mood_macro_f1", 0.0)
                nsfw_f1 = (metrics.get("nsfw") or {}).get("mood_macro_f1", 0.0)
                print(
                    f"[{_ts()}] [SCORE] {tag}: json={metrics['json_valid_rate']:.3f} cn0={metrics['zero_cn_leak_rate']:.3f} "
                    f"alias={metrics['alias_compliance_rate']:.3f} mood_f1={metrics['mood_tag_macro_f1']:.4f} "
                    f"bound_f1={metrics['beat_boundary_f1']:.4f} archaic={metrics['archaic_non_harsh_rate']:.3f} "
                    f"sfw_f1={sfw_f1:.4f} nsfw_f1={nsfw_f1:.4f} "
                    f"| tok/s={throughput.get('combined_tok_per_sec')} train_s={train_summary.get('train_elapsed_sec')}",
                    flush=True,
                )
            else:
                print(f"[{_ts()}] [WARN] Missing eval_pred.jsonl for {tag}", flush=True)

        print(f"\n[{_ts()}] [DONE] Scoreboard -> {DISTILL_DIR / 'bakeoff_scoreboard.json'}", flush=True)
    finally:
        if not args.keep_session:
            print(f"[{_ts()}] [cleanup] Stopping Colab session '{session}' to stop CU billing...", flush=True)
            try:
                stop_single_session(session)
            except Exception as exc:
                print(f"[cleanup] warn stopping session: {exc}", flush=True)
            try:
                u = _run_colab(["usage"], capture=True, check=False, timeout=30)
                print((u.stdout or "").strip(), flush=True)
            except Exception:
                pass


if __name__ == "__main__":
    main()
