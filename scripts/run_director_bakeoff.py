"""Automated 3-Contender Kaggle Dual-T4 (T4x2) QLoRA Bake-Off Orchestrator.

Runs end-to-end private Kaggle Dual-T4 training + held-out 100-scene evaluation for:
  1. `qwen3_4b_2507` : Qwen/Qwen3-4B-Instruct-2507  (pure Transformer, native non-thinking)
  2. `lfm3_1_7b`     : LiquidAI/LFM3-1.7B           (Oct 2026 1.73B structured-output specialist)
  3. `qwen3_5_4b`    : Qwen/Qwen3.5-4B              (Gated DeltaNet 4B Japanese flagship)

Strictly private Kaggle datasets/kernels; deletes temporary Kaggle resources on `--cleanup`.
Zero raw dialogue text printed to stdout.
"""

from __future__ import annotations

import argparse
import json
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rpgv.cloud.kaggle_ctl import _parse_kernel_status_text, _run_kaggle, _wait_dataset_ready, detect_kaggle_cli
from scripts.eval_scene_director import evaluate_predictions
from scripts.prepare_sft_dataset import build_sft_bundle

CONTENDERS: dict[str, dict[str, Any]] = {
    "qwen3_4b_2507": {
        "model_id": "Qwen/Qwen3-4B-Instruct-2507",
        "run_tag": "qwen3_4b_2507",
        "epochs": 2,
        "lr": 1.5e-4,
        "lora_r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.05,
        "max_seq_len": 4096,
        "per_device_batch": 1,
        "grad_accum": 8,
        "eval_batch_size": 4,
        "eval_max_new_tokens": 1024,
        "use_4bit": True,
    },
    "lfm3_1_7b": {
        "model_id": "LiquidAI/LFM3-1.7B",
        "run_tag": "lfm3_1_7b",
        "epochs": 3,
        "lr": 2.0e-4,
        "lora_r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.05,
        "max_seq_len": 4096,
        "per_device_batch": 1,
        "grad_accum": 8,
        "eval_batch_size": 4,
        "eval_max_new_tokens": 1024,
        "use_4bit": False,
    },
    "qwen3_5_4b": {
        "model_id": "Qwen/Qwen3.5-4B",
        "run_tag": "qwen3_5_4b",
        "epochs": 2,
        "lr": 1.0e-4,
        "lora_r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.05,
        "max_seq_len": 4096,
        "per_device_batch": 1,
        "grad_accum": 8,
        "eval_batch_size": 4,
        "eval_max_new_tokens": 1024,
        "use_4bit": True,
    },
}


def run_one_contender(
    tag: str,
    *,
    username: str,
    distill_dir: Path,
    bundle_dir: Path,
    poll_interval: int = 30,
    cleanup: bool = False,
) -> dict[str, Any]:
    cfg = dict(CONTENDERS[tag])
    nonce = secrets.token_hex(2)
    ds_slug = f"rpgv-dir-sft-{tag.replace('_', '-')}-{nonce}"
    kn_slug = f"rpgv-dir-train-{tag.replace('_', '-')}-{nonce}"
    ds_ref = f"{username}/{ds_slug}"
    kn_ref = f"{username}/{kn_slug}"
    out_run_dir = distill_dir / "runs" / tag
    out_run_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"rpgv_bake_{tag}_") as tmp_root:
        tmp = Path(tmp_root)
        ds_stage = tmp / "dataset"
        kn_stage = tmp / "kernel"
        ds_stage.mkdir(parents=True, exist_ok=True)
        kn_stage.mkdir(parents=True, exist_ok=True)

        for name in ("sft_train.jsonl.gz", "sft_eval.jsonl.gz"):
            shutil.copy2(bundle_dir / name, ds_stage / name)
        (ds_stage / "train_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        (ds_stage / "dataset-metadata.json").write_text(
            json.dumps({"title": ds_slug, "id": ds_ref, "licenses": [{"name": "CC0-1.0"}]}, indent=2),
            encoding="utf-8",
        )

        print(f"[{tag}] Uploading private training dataset '{ds_ref}'...", flush=True)
        ver = _run_kaggle(["datasets", "version", "-p", str(ds_stage), "-m", f"sft {tag}", "-d", "-r", "skip"], timeout=300, check=False)
        if ver.returncode != 0:
            _run_kaggle(["datasets", "create", "-p", str(ds_stage), "-r", "skip"], timeout=300, check=True)
        _wait_dataset_ready(ds_ref, timeout_sec=120)

        train_script = ROOT / "kaggle" / "train_scene_director" / "train_director.py"
        shutil.copy2(train_script, kn_stage / "train_director.py")
        (kn_stage / "kernel-metadata.json").write_text(
            json.dumps(
                {
                    "id": kn_ref,
                    "title": kn_slug,
                    "code_file": "train_director.py",
                    "language": "python",
                    "kernel_type": "script",
                    "is_private": True,
                    "enable_gpu": True,
                    "enable_tpu": False,
                    "enable_internet": True,
                    "dataset_sources": [ds_ref],
                    "competition_sources": [],
                    "kernel_sources": [],
                    "model_sources": [],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        print(f"[{tag}] Pushing private Kaggle T4x2 kernel '{kn_ref}' ({cfg['model_id']})...", flush=True)
        push = _run_kaggle(["kernels", "push", "-p", str(kn_stage), "--accelerator", "NvidiaTeslaT4"], timeout=120, check=True)
        print(f"[{tag}] {(push.stdout or '').strip()}", flush=True)

    t0 = time.monotonic()
    final_status = "unknown"
    while True:
        time.sleep(max(10, int(poll_interval)))
        res = _run_kaggle(["kernels", "status", kn_ref], timeout=30, check=False)
        raw = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        st = _parse_kernel_status_text(raw) if res.returncode == 0 else "error"
        el_m = (time.monotonic() - t0) / 60.0
        print(f"[{tag}] status={st} elapsed={el_m:.1f}m ({kn_ref})", flush=True)
        if st in ("complete", "error", "cancelled"):
            final_status = st
            break

    # Wait briefly for Kaggle to finalize kernel logs before downloading outputs
    time.sleep(8)
    for _attempt in range(3):
        dl = _run_kaggle(["kernels", "output", kn_ref, "-p", str(out_run_dir)], timeout=300, check=False)
        if dl.returncode == 0 and any(out_run_dir.glob(f"*{kn_slug}*.log")):
            break
        time.sleep(5)

    result: dict[str, Any] = {
        "tag": tag,
        "model_id": cfg["model_id"],
        "kernel_ref": kn_ref,
        "dataset_ref": ds_ref,
        "status": final_status,
        "wall_minutes": round((time.monotonic() - t0) / 60.0, 2),
    }
    ts_p = out_run_dir / "train_summary.json"
    tp_p = out_run_dir / "eval_throughput.json"
    pred_p = out_run_dir / "eval_pred.jsonl"
    if ts_p.exists():
        result["train_summary"] = json.loads(ts_p.read_text(encoding="utf-8"))
    if tp_p.exists():
        result["eval_throughput"] = json.loads(tp_p.read_text(encoding="utf-8"))
    if pred_p.exists():
        eval_metrics = evaluate_predictions(
            distill_dir / "eval_manifest.json",
            distill_dir / "eval_teacher.jsonl",
            pred_p,
        )
        result["eval_metrics"] = eval_metrics
        (out_run_dir / "eval_metrics.json").write_text(
            json.dumps(eval_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    print(f"[{tag}] RESULT: {json.dumps(result, ensure_ascii=False)}", flush=True)
    if cleanup:
        _run_kaggle(["kernels", "delete", kn_ref, "--yes"], timeout=60, check=False)
        _run_kaggle(["datasets", "delete", ds_ref, "--yes"], timeout=60, check=False)
        print(f"[{tag}] Cleaned up Kaggle kernel '{kn_ref}' and dataset '{ds_ref}'", flush=True)
    return result


def cleanup_contender(username: str, tag: str) -> None:
    ds_ref = f"{username}/rpgv-dir-sft-{tag.replace('_', '-')}"
    kn_ref = f"{username}/rpgv-dir-train-{tag.replace('_', '-')}"
    _run_kaggle(["kernels", "delete", kn_ref, "--yes"], timeout=60, check=False)
    _run_kaggle(["datasets", "delete", ds_ref, "--yes"], timeout=60, check=False)
    print(f"[{tag}] Cleaned up Kaggle kernel '{kn_ref}' and dataset '{ds_ref}'", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 3-contender Kaggle T4x2 Scene Director bake-off")
    ap.add_argument("--distill-dir", type=Path, default=ROOT / "workspaces" / "director_distill")
    ap.add_argument("--models", type=str, default="qwen3_4b_2507,lfm3_1_7b,qwen3_5_4b")
    ap.add_argument("--poll-interval", type=int, default=30)
    ap.add_argument("--cleanup", action="store_true")
    ap.add_argument("--force", action="store_true", help="Retrain even if adapter + eval_metrics already exist")
    ap.add_argument("--rebuild-bundle", action="store_true", help="Force rebuilding sft_train.jsonl.gz")
    args = ap.parse_args()

    info = detect_kaggle_cli()
    if not info["ready"]:
        raise SystemExit(f"Kaggle CLI not ready: {info}")
    username = str(info["username"])

    bundle_dir = args.distill_dir / "kaggle_bundle"
    if args.rebuild_bundle or not (bundle_dir / "sft_train.jsonl.gz").exists():
        print("[bakeoff] Packaging private SFT bundle...", flush=True)
        bstats = build_sft_bundle(args.distill_dir, bundle_dir)
        print(f"[bakeoff] Bundle ready: {json.dumps(bstats, ensure_ascii=False)}", flush=True)
    else:
        print(f"[bakeoff] Reusing existing SFT bundle in {bundle_dir}", flush=True)

    sb_path = args.distill_dir / "bakeoff_scoreboard.json"
    scoreboard: dict[str, Any] = {}
    if sb_path.exists():
        try:
            scoreboard = json.loads(sb_path.read_text(encoding="utf-8"))
        except Exception:
            scoreboard = {}

    base_pred = args.distill_dir / "eval_baseline_nothink.jsonl"
    if base_pred.exists() and "deepseek_v4_1_flash_nothink" not in scoreboard:
        scoreboard["deepseek_v4_1_flash_nothink"] = {
            "eval_metrics": evaluate_predictions(
                args.distill_dir / "eval_manifest.json",
                args.distill_dir / "eval_teacher.jsonl",
                base_pred,
            )
        }
        print(f"[bakeoff] DeepSeek No-Think Baseline: {json.dumps(scoreboard['deepseek_v4_1_flash_nothink'], ensure_ascii=False)}", flush=True)

    tags = [t.strip() for t in args.models.split(",") if t.strip() in CONTENDERS]
    for tag in tags:
        out_run_dir = args.distill_dir / "runs" / tag
        already_done = (out_run_dir / "eval_metrics.json").exists() and (out_run_dir / "adapter" / "adapter_config.json").exists()
        if already_done and not args.force:
            print(f"[{tag}] Already completed locally -> skipping Kaggle run.", flush=True)
            continue

        res = run_one_contender(
            tag,
            username=username,
            distill_dir=args.distill_dir,
            bundle_dir=bundle_dir,
            poll_interval=args.poll_interval,
            cleanup=args.cleanup,
        )
        # Re-read scoreboard before writing so concurrent Colab results are never clobbered
        if sb_path.exists():
            try:
                scoreboard = json.loads(sb_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        scoreboard[tag] = res
        sb_path.write_text(json.dumps(scoreboard, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[bakeoff] ALL DONE -> {sb_path}", flush=True)


if __name__ == "__main__":
    main()
