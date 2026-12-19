"""Universal Multi-GPU Scene Director + Emotion Worker (Kaggle T4x2 / Colab / Local GPU).

Runs our distilled Japanese RPG Scene Director SLM (base model + LoRA adapter) across all
available GPUs in parallel (2x Tesla T4 data-parallel on Kaggle, L4/A100 on Colab, or local
NVIDIA GPU with auto 4-bit NF4 fallback on <10 GB VRAM).

Inputs (auto-discovered under `/kaggle/input/` or passed via CLI flags):
  - `director_payload.json.gz` : canonical deduplicated scenes + optional `emotion_lines`
  - `director_config.json`     : `base_model`, `adapter_ref`, `batch_size`, `max_seq_len`, etc.
  - Optional `adapter/` folder : local/bundled LoRA weights (if `adapter_ref` is not a HF repo)
  - Optional `universal_style_ja/` folder : ONNX emotion model for fast cloud emotion scoring

Outputs (`--out-dir`, default `/kaggle/working` on Kaggle):
  - `director_part_000.json.gz`, ... : progressive checkpoint results containing `scenes`
    (with `raw_json` beats) + optional quantized `emotion_probs` (uint16 0..10000).
  - `director_summary.json`          : numeric timing, throughput & validity summary.

STRICT ZERO-TEXT LOGGING: Never prints raw dialogue or beat text to stdout/logs.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

T_START = time.time()
TMP_DIR = Path("/tmp/rpgv_cloud_director")
TMP_DIR.mkdir(parents=True, exist_ok=True)


def _load_json_auto(path: Path) -> Any:
    """Load JSON whether gzipped or auto-decompressed by Kaggle Datasets."""
    with path.open("rb") as fb:
        magic = fb.read(2)
    if magic == b"\x1f\x8b":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    with path.open("rt", encoding="utf-8") as f:
        return json.load(f)


def _find_input_file(filename: str) -> Path | None:
    root = Path("/kaggle/input")
    if root.exists():
        for p in root.rglob(filename):
            return p
    return None


def _ensure_deps(base_model: str, has_emotion_onnx: bool = False) -> None:
    if os.environ.get("RPGV_DIR_DEPS_READY") == "1":
        return
    need: list[str] = []
    for pkg, min_spec in [
        ("transformers", "transformers>=5.0.0" if ("Qwen3.5" in base_model or "LFM3" in base_model) else "transformers>=4.51.0"),
        ("peft", "peft>=0.14.0"),
        ("accelerate", "accelerate>=1.3.0"),
        ("safetensors", "safetensors>=0.4.5"),
    ]:
        try:
            __import__(pkg)
            if pkg == "transformers" and ("Qwen3.5" in base_model or "LFM3" in base_model):
                import transformers

                maj = int(str(transformers.__version__).split(".")[0])
                if maj < 5:
                    need.append("transformers")
        except Exception:
            need.append(min_spec)

    if has_emotion_onnx:
        for pkg in ("onnxruntime", "tokenizers"):
            try:
                __import__(pkg)
            except Exception:
                need.append(pkg)

    if need:
        # Use pip `--upgrade-strategy only-if-needed` so pre-installed torch/torchvision ABI is never broken
        cmd = [sys.executable, "-m", "pip", "install", "-q", "--upgrade", "--upgrade-strategy", "only-if-needed", *need]
        print(f"[director-setup] Installing/upgrading: {need}", flush=True)
        subprocess.check_call(cmd)
    if "Qwen3.5" in base_model:
        try:
            __import__("fla")
        except Exception:
            try:
                subprocess.check_call(
                    [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "flash-linear-attention"],
                    timeout=180,
                )
            except Exception:
                pass
    os.environ["RPGV_DIR_DEPS_READY"] = "1"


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


def _apply_chat_no_think(tokenizer: Any, system_prompt: str, user_prompt: str) -> str:
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _inject_prev_mood(user_prompt: str, rolling_mood: str) -> str:
    if not rolling_mood:
        return user_prompt
    lines = user_prompt.splitlines()
    if not lines:
        return user_prompt
    return "\n".join([lines[0], f"PREV_MOOD: {rolling_mood}", *lines[1:]])


def _salvage_truncated_beat_json(raw: str) -> dict[str, Any] | None:
    """Recover completed beat objects if a mega-scene truncated mid-JSON near max_new_tokens."""
    m_beats = re.search(r'"beats"\s*:\s*\[', raw)
    if not m_beats:
        return None
    pos = m_beats.end()
    n = len(raw)
    beats: list[dict[str, Any]] = []
    i = pos
    while i < n:
        ch = raw[i]
        if ch in " \t\r\n,":
            i += 1
            continue
        if ch == "]":
            break
        if ch != "{":
            i += 1
            continue
        depth = 0
        in_str = False
        esc = False
        start = i
        end = -1
        for j in range(i, n):
            c = raw[j]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    end = j
                    break
        if end < 0:
            break
        try:
            obj = json.loads(raw[start : end + 1])
            if isinstance(obj, dict) and ("mood_tag" in obj or "start_line_id" in obj):
                beats.append(obj)
        except json.JSONDecodeError:
            pass
        i = end + 1
    if not beats:
        return None
    scene_mood = ""
    m_sm = re.search(r'"scene_mood"\s*:\s*"((?:\\.|[^"\\])*)"', raw[: m_beats.start()])
    if m_sm:
        try:
            scene_mood = json.loads(f'"{m_sm.group(1)}"')
        except Exception:
            scene_mood = m_sm.group(1)
    return {"scene_mood": scene_mood, "beats": beats}


def _extract_json_obj(raw: str) -> dict[str, Any] | None:
    s = (raw or "").strip()
    if not s:
        return None
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", s, re.IGNORECASE)
    if m:
        s = m.group(1).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    i, j = s.find("{"), s.rfind("}")
    if i >= 0 and j > i:
        try:
            obj = json.loads(s[i : j + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return _salvage_truncated_beat_json(s)


def _rolling_summary_from_obj(obj: dict[str, Any] | None) -> str:
    if not isinstance(obj, dict):
        return ""
    s_mood = str(obj.get("scene_mood") or "").strip()
    beats = obj.get("beats") or []
    last_b = beats[-1] if isinstance(beats, list) and beats and isinstance(beats[-1], dict) else {}
    mtag = str(last_b.get("mood_tag") or "").strip()
    mja = str(last_b.get("mood_ja") or "").strip()
    if s_mood and (mtag or mja):
        return f"{s_mood} ({mtag}: {mja})".strip()
    return s_mood or mja


def _resolve_adapter_url(adapter_ref: str) -> str:
    """If `adapter_ref` is an HTTP(S) .tar.gz URL (e.g. GitHub Release), download & extract once into TMP_DIR."""
    ref = (adapter_ref or "").strip()
    if not ref.startswith(("http://", "https://")):
        return ref
    dst = TMP_DIR / "downloaded_adapter"
    if (dst / "adapter_config.json").exists():
        return str(dst)
    import tarfile
    import urllib.request

    dst.mkdir(parents=True, exist_ok=True)
    tgz = TMP_DIR / "downloaded_adapter.tar.gz"
    print(f"[cloud-director] Downloading LoRA archive from {ref} ...", flush=True)
    urllib.request.urlretrieve(ref, str(tgz))
    with tarfile.open(tgz, "r:gz") as tf:
        for m in tf.getmembers():
            mp = Path(m.name)
            if mp.is_absolute() or ".." in mp.parts:
                raise ValueError(f"Unsafe archive member: {m.name}")
        tf.extractall(path=dst)
    tgz.unlink(missing_ok=True)
    if not (dst / "adapter_config.json").exists():
        nested = next(dst.rglob("adapter_config.json"), None)
        if nested is not None:
            return str(nested.parent)
    return str(dst)


def _load_director_model(
    base_model: str,
    adapter_ref: str,
    gpu_idx: int,
    *,
    force_4bit: bool = False,
):
    import torch
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    torch.cuda.set_device(gpu_idx)
    props = torch.cuda.get_device_properties(gpu_idx)
    vram_gb = props.total_memory / (1024 ** 3)
    cc_major = props.major
    compute_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    use_4bit = force_4bit or (vram_gb < 10.5)

    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    cfg = AutoConfig.from_pretrained(base_model, trust_remote_code=True)
    archs = [str(a) for a in (getattr(cfg, "architectures", None) or [])]
    is_vlm = any("ConditionalGeneration" in a for a in archs)

    load_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "device_map": {"": gpu_idx},
        "use_kernels": False,
    }
    if use_4bit:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    else:
        load_kwargs["torch_dtype"] = compute_dtype

    def _try_load(kwargs: dict[str, Any]):
        if is_vlm:
            try:
                from transformers import AutoModelForImageTextToText

                return AutoModelForImageTextToText.from_pretrained(base_model, **kwargs)
            except Exception:
                return AutoModelForCausalLM.from_pretrained(base_model, **kwargs)
        return AutoModelForCausalLM.from_pretrained(base_model, **kwargs)

    try:
        model = _try_load(load_kwargs)
    except TypeError:
        load_kwargs.pop("use_kernels", None)
        model = _try_load(load_kwargs)

    if adapter_ref:
        adapter_ref = _resolve_adapter_url(adapter_ref)
        model = PeftModel.from_pretrained(model, adapter_ref)
        if not use_4bit:
            try:
                model = model.merge_and_unload()
            except Exception:
                pass

    model.eval()
    print(
        f"[gpu{gpu_idx}] Loaded {base_model} + adapter={bool(adapter_ref)} "
        f"(vram={vram_gb:.1f}GB dtype={'4bit' if use_4bit else str(compute_dtype).split('.')[-1]})",
        flush=True,
    )
    return model, tok


def _run_gpu_shard(
    payload_path: Path,
    cfg: dict[str, Any],
    out_dir: Path,
    *,
    gpu_idx: int,
    shard_idx: int,
    num_shards: int,
) -> None:
    import torch

    payload = _load_json_auto(payload_path)

    system_prompt = str(payload["system_prompt"])
    all_scenes = list(payload.get("canonical_scenes") or [])
    # Sort by first-window prompt length for tight padding, then stripe across GPUs for 50/50 balance
    all_scenes.sort(key=lambda sc: len((sc.get("windows") or [{}])[0].get("user_prompt") or ""))
    my_scenes = all_scenes[shard_idx::num_shards]

    base_model = str(cfg["base_model"])
    adapter_ref = str(cfg.get("adapter_ref") or "")
    batch_size = max(1, int(cfg.get("batch_size") or 4))
    max_seq_len = int(cfg.get("max_seq_len") or 6144)
    max_new_tokens = int(cfg.get("max_new_tokens") or 2048)
    checkpoint_scenes = max(50, int(cfg.get("checkpoint_scenes") or 500))
    max_runtime_sec = float(cfg.get("max_runtime_sec") or 39600)
    model_used_label = str(cfg.get("model_used_label") or f"slm:{Path(adapter_ref).name or base_model}")

    model, tok = _load_director_model(
        base_model,
        adapter_ref,
        gpu_idx,
        force_4bit=bool(cfg.get("force_4bit", False)),
    )

    def _generate_batch(user_prompts: list[str]) -> tuple[list[dict[str, Any] | None], int]:
        chat_prompts = [_apply_chat_no_think(tok, system_prompt, up) for up in user_prompts]
        enc = tok(
            chat_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_seq_len,
        )
        enc = {k: v.to(f"cuda:{gpu_idx}") for k, v in enc.items()}
        in_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        objs: list[dict[str, Any] | None] = []
        gen_toks = 0
        for bi in range(len(user_prompts)):
            out_ids = gen[bi][in_len:]
            gen_toks += int((out_ids != tok.pad_token_id).sum().item())
            raw_txt = tok.decode(out_ids, skip_special_tokens=True)
            objs.append(_extract_json_obj(raw_txt))
        return objs, gen_toks

    t0 = time.monotonic()
    single_win_scenes = [sc for sc in my_scenes if len(sc.get("windows") or []) == 1]
    multi_win_scenes = [sc for sc in my_scenes if len(sc.get("windows") or []) > 1]

    completed_buf: list[dict[str, Any]] = []
    part_idx = 0
    total_done = 0
    total_ok = 0
    total_gen_tokens = 0
    stopped_early = False

    def _flush_part() -> None:
        nonlocal part_idx, completed_buf
        if not completed_buf:
            return
        part_name = f"director_part_g{shard_idx}_{part_idx:03d}.json.gz"
        out_p = out_dir / part_name
        with gzip.open(out_p, "wt", encoding="utf-8", compresslevel=6) as f:
            json.dump(
                {
                    "schema_version": 1,
                    "model_used": model_used_label,
                    "gpu_idx": gpu_idx,
                    "scenes": completed_buf,
                },
                f,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        part_idx += 1
        completed_buf = []

    # 1. Fast batched pass over all single-window scenes (~95%+ of any RPG)
    for start in range(0, len(single_win_scenes), batch_size):
        if time.time() - T_START >= max_runtime_sec:
            stopped_early = True
            break
        batch = single_win_scenes[start : start + batch_size]
        prompts = [sc["windows"][0]["user_prompt"] for sc in batch]
        objs, gtoks = _generate_batch(prompts)
        total_gen_tokens += gtoks

        for sc, obj in zip(batch, objs):
            w0 = sc["windows"][0]
            ok = isinstance(obj, dict) and bool(obj.get("beats"))
            if ok:
                total_ok += 1
            total_done += 1
            completed_buf.append({
                "scene_key": sc["scene_key"],
                "source_file": sc["source_file"],
                "event_id": sc["event_id"],
                "page_index": sc["page_index"],
                "windows": [
                    {
                        "window_idx": 0,
                        "alias_to_spk": w0["alias_to_spk"],
                        "line_ids": w0["line_ids"],
                        "raw_json": obj if ok else None,
                    }
                ],
            })

        if len(completed_buf) >= checkpoint_scenes:
            _flush_part()
        if total_done % 100 < batch_size or total_done == len(single_win_scenes):
            dt = max(0.1, time.monotonic() - t0)
            print(
                f"[gpu{gpu_idx}] scenes={total_done}/{len(my_scenes)} ok={total_ok} "
                f"rate={total_done/dt:.2f} sc/s ({total_gen_tokens/dt:.0f} tok/s)",
                flush=True,
            )

    # 2. Sequential rolling PREV_MOOD pass for long multi-window scenes
    for sc in multi_win_scenes:
        if time.time() - T_START >= max_runtime_sec:
            stopped_early = True
            break
        rolling = ""
        w_out: list[dict[str, Any]] = []
        sc_ok = True
        for w in sc["windows"]:
            prompt = _inject_prev_mood(w["user_prompt"], rolling)
            objs, gtoks = _generate_batch([prompt])
            total_gen_tokens += gtoks
            obj = objs[0]
            ok = isinstance(obj, dict) and bool(obj.get("beats"))
            if not ok:
                sc_ok = False
            else:
                rolling = _rolling_summary_from_obj(obj)
            w_out.append({
                "window_idx": w["window_idx"],
                "alias_to_spk": w["alias_to_spk"],
                "line_ids": w["line_ids"],
                "raw_json": obj if ok else None,
            })
        if sc_ok:
            total_ok += 1
        total_done += 1
        completed_buf.append({
            "scene_key": sc["scene_key"],
            "source_file": sc["source_file"],
            "event_id": sc["event_id"],
            "page_index": sc["page_index"],
            "windows": w_out,
        })
        if len(completed_buf) >= checkpoint_scenes:
            _flush_part()

    _flush_part()
    elapsed = max(0.1, time.monotonic() - t0)
    shard_stats = {
        "gpu_idx": gpu_idx,
        "scenes_assigned": len(my_scenes),
        "scenes_done": total_done,
        "scenes_ok": total_ok,
        "gen_tokens": total_gen_tokens,
        "elapsed_sec": round(elapsed, 2),
        "scenes_per_sec": round(total_done / elapsed, 3),
        "tok_per_sec": round(total_gen_tokens / elapsed, 1),
        "stopped_early": stopped_early,
    }
    (TMP_DIR / f"shard_stats_{shard_idx}.json").write_text(
        json.dumps(shard_stats, indent=2), encoding="utf-8"
    )
    print(f"[gpu{gpu_idx}] FINISHED: {json.dumps(shard_stats)}", flush=True)


def _run_cloud_emotion_onnx(payload_path: Path, onnx_dir: Path, out_dir: Path) -> dict[str, Any] | None:
    """Optionally score `emotion_lines` with ModernBERT-ja-30m ONNX and save compact uint16 probs."""
    model_file = onnx_dir / "model_int8.onnx"
    tok_file = onnx_dir / "tokenizer.json"
    lbl_file = onnx_dir / "labels.json"
    if not (model_file.exists() and tok_file.exists() and lbl_file.exists()):
        return None

    payload = _load_json_auto(payload_path)
    emo_lines = payload.get("emotion_lines") or []
    if not emo_lines:
        return None

    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    t0 = time.monotonic()
    meta = json.loads(lbl_file.read_text(encoding="utf-8"))
    id2label = {int(k): v for k, v in (meta.get("id2label") or {}).items()}
    labels = [id2label[i] for i in range(len(id2label))]
    max_len = int(meta.get("max_length") or 96)
    fixed_seq = meta.get("fixed_seq_len")
    pad_id = int(meta.get("pad_token_id") or 0)

    tok = Tokenizer.from_file(str(tok_file))
    tok.enable_truncation(max_length=max_len)
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = min(8, os.cpu_count() or 4)
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(model_file), sess_opts, providers=providers)

    probs_out: dict[str, list[int]] = {}
    bs = 128
    for i in range(0, len(emo_lines), bs):
        chunk = emo_lines[i : i + bs]
        lids = [int(x[0]) for x in chunk]
        txts = [str(x[1]) for x in chunk]
        encs = tok.encode_batch(txts)
        seq_l = int(fixed_seq) if fixed_seq else min(max_len, max((len(e.ids) for e in encs), default=8))
        ids = np.full((len(encs), seq_l), pad_id, dtype=np.int64)
        mask = np.zeros((len(encs), seq_l), dtype=np.int64)
        for bi, e in enumerate(encs):
            n = min(len(e.ids), seq_l)
            if n > 0:
                ids[bi, :n] = e.ids[:n]
                mask[bi, :n] = 1
        logits = sess.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        logits = logits - logits.max(axis=-1, keepdims=True)
        exps = np.exp(logits)
        probs = exps / np.clip(exps.sum(axis=-1, keepdims=True), 1e-9, None)
        for lid, pvec in zip(lids, probs):
            probs_out[str(lid)] = [int(round(float(v) * 10000)) for v in pvec]

    out_p = out_dir / "director_part_emotion.json.gz"
    with gzip.open(out_p, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(
            {
                "schema_version": 1,
                "scenes": [],
                "emotion_labels": labels,
                "emotion_probs": probs_out,
            },
            f,
            ensure_ascii=False,
            separators=(",", ":"),
        )
    elapsed = max(0.1, time.monotonic() - t0)
    res = {
        "emotion_lines_scored": len(probs_out),
        "elapsed_sec": round(elapsed, 2),
        "lines_per_sec": round(len(probs_out) / elapsed, 1),
    }
    print(f"[emotion] DONE: {json.dumps(res)}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Universal Cloud/Local GPU Scene Director Worker")
    ap.add_argument("--payload", type=Path, default=None)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--onnx-dir", type=Path, default=None)
    ap.add_argument("--shard-gpu", type=int, default=-1)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    payload_path = (
        args.payload
        or _find_input_file("director_payload.json.gz")
        or _find_input_file("director_payload.json")
    )
    if not payload_path or not payload_path.exists():
        raise FileNotFoundError("Missing director_payload.json(.gz)")

    cfg_path = args.config or _find_input_file("director_config.json")
    cfg: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8")) if (cfg_path and cfg_path.exists()) else {}
    cfg.setdefault("base_model", os.environ.get("RPGV_DIRECTOR_BASE_MODEL", "Qwen/Qwen3.5-4B"))

    # Auto-discover bundled local adapter folder inside Kaggle input if adapter_ref not explicitly a HF repo
    if not cfg.get("adapter_ref"):
        cand_adapter = _find_input_file("adapter_config.json")
        if cand_adapter:
            cfg["adapter_ref"] = str(cand_adapter.parent)

    out_dir = args.out_dir or (Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./director_out"))
    out_dir.mkdir(parents=True, exist_ok=True)

    hf_tok = _optional_hf_token()
    if hf_tok:
        os.environ["HF_TOKEN"] = hf_tok

    if args.shard_gpu >= 0:
        _run_gpu_shard(
            payload_path,
            cfg,
            out_dir,
            gpu_idx=args.shard_gpu,
            shard_idx=args.shard_idx,
            num_shards=args.num_shards,
        )
        return

    onnx_dir = args.onnx_dir
    if onnx_dir is None:
        cand_onnx = _find_input_file("model_int8.onnx")
        if cand_onnx:
            onnx_dir = cand_onnx.parent

    _ensure_deps(str(cfg["base_model"]), has_emotion_onnx=onnx_dir is not None)

    import torch

    n_gpus = max(1, torch.cuda.device_count())
    print(f"[cloud-director] Starting on {n_gpus} GPU(s) | base={cfg['base_model']} adapter={cfg.get('adapter_ref')}", flush=True)

    # Pre-warm HF cache & optional HTTP LoRA archive once before spawning multi-GPU shard workers
    if cfg.get("adapter_ref"):
        cfg["adapter_ref"] = _resolve_adapter_url(str(cfg["adapter_ref"]))
    from transformers import AutoTokenizer

    AutoTokenizer.from_pretrained(str(cfg["base_model"]), trust_remote_code=True)

    procs = []
    for gi in range(n_gpus):
        env = dict(os.environ)
        env["RPGV_DIR_DEPS_READY"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        cmd = [
            sys.executable,
            __file__,
            "--payload",
            str(payload_path),
            "--out-dir",
            str(out_dir),
            "--shard-gpu",
            str(gi),
            "--shard-idx",
            str(gi),
            "--num-shards",
            str(n_gpus),
        ]
        if cfg_path and cfg_path.exists():
            cmd.extend(["--config", str(cfg_path)])
        procs.append(subprocess.Popen(cmd, env=env))

    for p in procs:
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"Director GPU shard failed with rc={rc}")

    emo_res = _run_cloud_emotion_onnx(payload_path, onnx_dir, out_dir) if onnx_dir else None

    shard_summaries = []
    for si in range(n_gpus):
        sp = TMP_DIR / f"shard_stats_{si}.json"
        if sp.exists():
            shard_summaries.append(json.loads(sp.read_text(encoding="utf-8")))

    summary = {
        "base_model": cfg["base_model"],
        "adapter_ref": cfg.get("adapter_ref") or "",
        "n_gpus": n_gpus,
        "scenes_done": sum(int(s.get("scenes_done", 0)) for s in shard_summaries),
        "scenes_ok": sum(int(s.get("scenes_ok", 0)) for s in shard_summaries),
        "gen_tokens": sum(int(s.get("gen_tokens", 0)) for s in shard_summaries),
        "wall_elapsed_sec": round(time.time() - T_START, 1),
        "shards": shard_summaries,
        "emotion": emo_res,
    }
    (out_dir / "director_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[cloud-director] COMPLETE: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
