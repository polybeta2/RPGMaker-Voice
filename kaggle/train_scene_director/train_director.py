"""Dual-T4 (T4x2) QLoRA SFT Trainer & Held-Out Evaluator for RPGMaker-Voice Scene Director.

Supports all three 2026 contender backbones seamlessly via `train_config.json` in the attached
private Kaggle dataset:
  1. `Qwen/Qwen3.5-4B`             (Qwen3_5ForConditionalGeneration, Gated DeltaNet hybrid, Apache 2.0)
  2. `LiquidAI/LFM3-1.7B`          (Lfm3ForCausalLM, 1.73B ultra-fast structured-output hybrid)
  3. `Qwen/Qwen3-4B-Instruct-2507` (Qwen3ForCausalLM, native non-thinking pure Transformer, Apache 2.0)

Key Engineering Features:
- Assistant-ONLY completion loss masking (zero loss on RPG dialogue prompts -> higher JSON accuracy,
  zero memorization of game scripts).
- 4-bit NF4 QLoRA + gradient checkpointing + Turing `sm_75` FP16 stability guards (`max_grad_norm=0.5`,
  `fp16=True` on T4 / `bf16=True` on L4/A100, freezes vision tower on VLM backbones).
- Multi-GPU 2x T4 DDP training via `torchrun --nproc_per_node=2` (self-spawns worker subprocesses
  when launched as a single Kaggle script!).
- Immediately after training, merges or attaches LoRA on BOTH T4 GPUs in parallel (2 independent
  FP16 inference workers) to benchmark real T4x2 throughput and generate `eval_pred.jsonl` on the
  100-scene held-out evaluation set.
- STRICT ZERO-TEXT LOGGING: Never prints raw dialogue or beat text to stdout/logs.
"""

from __future__ import annotations

import gzip
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

OUT_DIR = Path(os.environ.get("DIRECTOR_OUT_DIR", "/kaggle/working"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR = Path(os.environ.get("DIRECTOR_TMP_DIR", "/tmp/rpgv_director_train"))
TMP_DIR.mkdir(parents=True, exist_ok=True)


def _open_text_auto(path: Path):
    """Open plain UTF-8 text or gzip-compressed UTF-8 text transparently (Kaggle auto-extracts .gz datasets)."""
    with path.open("rb") as fb:
        magic = fb.read(2)
    if magic == b"\x1f\x8b":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("rt", encoding="utf-8")


def _resolve_split_file(bundle_dir: Path, stem: str) -> Path:
    for cand in (bundle_dir / f"{stem}.jsonl.gz", bundle_dir / f"{stem}.jsonl"):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Could not locate {stem}.jsonl(.gz) under {bundle_dir}")


def _find_bundle_dir() -> Path:
    local_override = os.environ.get("DIRECTOR_BUNDLE_DIR", "").strip()
    if local_override and Path(local_override).exists():
        return Path(local_override)
    root = Path("/kaggle/input")
    if root.exists():
        for pat in ("sft_train.jsonl.gz", "sft_train.jsonl"):
            for p in root.rglob(pat):
                return p.parent
        # Diagnostic listing (filenames only, never contents)
        found = [str(p) for p in list(root.rglob("*"))[:30]]
        print(f"[diag] /kaggle/input entries: {found}", flush=True)
    raise FileNotFoundError("Could not locate sft_train.jsonl(.gz) under /kaggle/input")


def _load_config(bundle_dir: Path) -> dict[str, Any]:
    cfg_path = bundle_dir / "train_config.json"
    cfg: dict[str, Any] = {
        "model_id": os.environ.get("DIRECTOR_BASE_MODEL", "Qwen/Qwen3.5-4B"),
        "run_tag": os.environ.get("DIRECTOR_RUN_TAG", "qwen3_5_4b"),
        "epochs": 3,
        "lr": 1.5e-4,
        "lora_r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.05,
        "max_seq_len": 4096,
        "per_device_batch": 1,
        "grad_accum": 8,
        "warmup_ratio": 0.06,
        "weight_decay": 0.01,
        "seed": 42,
        "eval_max_new_tokens": 2048,
        "eval_batch_size": 4,
        "use_4bit": None,  # None = auto (4-bit on <22GB VRAM like T4; pure BF16 LoRA on >=22GB like L4/A100/G4)
        "gradient_checkpointing": None,  # None = auto
        "resume_adapter_dir": "",  # Optional warm-start LoRA adapter path (e.g. P1 v2 incremental fine-tuning)
        "eval_only": False,  # Skip training and evaluate `resume_adapter_dir` directly
    }
    if cfg_path.exists():
        cfg.update(json.loads(cfg_path.read_text(encoding="utf-8")))
    return cfg


def _ensure_deps(model_id: str) -> None:
    """Install modern transformers / peft / bitsandbytes / accelerate without touching pre-installed torch/torchvision."""
    if os.environ.get("RPGV_DEPS_READY") == "1":
        return
    pkgs = [
        "transformers>=4.57.0" if "Qwen3.5" not in model_id and "LFM3" not in model_id else "transformers>=5.0.0",
        "peft>=0.14.0",
        "accelerate>=1.3.0",
        "bitsandbytes>=0.45.0",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.28.0",
    ]
    if "Qwen3.5" in model_id or "LFM3" in model_id:
        pkgs[0] = "transformers"
    # IMPORTANT: Never use `uv pip install --upgrade` here because it eagerly upgrades `torch`
    # and breaks Kaggle/Colab's pre-installed `torchvision` C++ ABI (`torchvision::nms`).
    cmd = [sys.executable, "-m", "pip", "install", "-q", "--upgrade", "--upgrade-strategy", "only-if-needed", *pkgs]
    print(f"[setup] Installing/upgrading deps for {model_id}: {pkgs}", flush=True)
    subprocess.check_call(cmd)
    # Smoke-test imports immediately before launching multi-GPU torchrun
    import torch
    import transformers
    import peft

    print(
        f"[setup] Versions: torch={torch.__version__} transformers={transformers.__version__} peft={peft.__version__}",
        flush=True,
    )
    os.environ["RPGV_DEPS_READY"] = "1"


def _apply_chat_no_think(tokenizer: Any, messages: list[dict[str, str]], *, add_generation_prompt: bool) -> str:
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    # Try passing enable_thinking=False (supported by Qwen3.5, Qwen3, LFM3 templates)
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def _load_model_and_tokenizer(
    model_id: str,
    *,
    for_training: bool,
    device_map: Any,
    compute_dtype: Any,
    use_4bit: bool = True,
):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right" if for_training else "left"

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    archs = [str(a) for a in (getattr(cfg, "architectures", None) or [])]
    is_vlm = any("ConditionalGeneration" in a for a in archs)

    load_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "device_map": device_map,
        "attn_implementation": "sdpa",
        "use_kernels": False,
    }
    if use_4bit:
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

                return AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
            except Exception:
                return AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        return AutoModelForCausalLM.from_pretrained(model_id, **kwargs)

    try:
        model = _try_load(load_kwargs)
    except Exception:
        load_kwargs.pop("attn_implementation", None)
        try:
            model = _try_load(load_kwargs)
        except TypeError:
            load_kwargs.pop("use_kernels", None)
            model = _try_load(load_kwargs)

    # Disable KV cache during training for gradient checkpointing compatibility
    if for_training:
        if hasattr(model, "config"):
            model.config.use_cache = False
        if hasattr(model, "language_model") and hasattr(model.language_model, "config"):
            model.language_model.config.use_cache = False

    return model, tok, is_vlm


def _find_lora_target_modules(model: Any, *, is_vlm: bool = False) -> list[str] | str:
    """Discover all language-model linear projection names (strictly excluding vision/lm_head)."""
    import torch.nn as nn

    candidate_names: set[str] = set()
    has_lm_prefix = False
    preferred = {
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "w1", "w2", "w3",
        "in_proj", "out_proj", "in_proj_qkv", "in_proj_qkvz", "in_proj_ba", "in_proj_z", "in_proj_b", "in_proj_a",
    }
    for full_name, mod in model.named_modules():
        low = full_name.lower()
        if any(skip in low for skip in ("visual", "vision", "mm_projector", "lm_head", "embed_tokens")):
            continue
        cls_name = type(mod).__name__
        if isinstance(mod, nn.Linear) or "Linear4bit" in cls_name or "Linear8bit" in cls_name:
            leaf = full_name.split(".")[-1]
            if leaf in preferred:
                candidate_names.add(leaf)
                if "language_model." in full_name:
                    has_lm_prefix = True
    names = sorted(candidate_names) if candidate_names else [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
    ]
    if is_vlm and has_lm_prefix:
        return r".*language_model\..*\.(" + "|".join(re.escape(n) for n in names) + r")$"
    return names


def _compute_adapter_sha256(adapter_dir: Path) -> str:
    """Compute a deterministic SHA-256 digest over files in a LoRA adapter directory."""
    if not adapter_dir.exists() or not adapter_dir.is_dir():
        return ""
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


def _count_split_windows_and_scenes(split_path: Path) -> tuple[int, int]:
    """Return `(expected_windows, expected_scenes)` from an eval JSONL(.gz) split file."""
    n_win = 0
    scenes: set[str] = set()
    with _open_text_auto(split_path) as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            n_win += 1
            uid = str(rec.get("scene_uid") or "")
            if uid:
                scenes.add(uid)
    return n_win, len(scenes)


def _build_tokenized_samples(
    jsonl_gz: Path,
    tokenizer: Any,
    max_seq_len: int,
    *,
    stats_out: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Tokenize samples with strict assistant-only loss masking (-100 on system+user prompt tokens).

    TS-07: Never silently truncate training samples mid-JSON without EOS; skip over-long samples
    instead and record exact `truncated_or_skipped_count` so labels never teach broken JSON.
    """
    items: list[dict[str, Any]] = []
    skipped_overlong_cnt = 0
    skipped_empty_cnt = 0

    with _open_text_auto(jsonl_gz) as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            prompt_msgs = [
                {"role": "system", "content": rec["system"]},
                {"role": "user", "content": rec["user"]},
            ]
            full_msgs = prompt_msgs + [{"role": "assistant", "content": rec["assistant"]}]
            prompt_str = _apply_chat_no_think(tokenizer, prompt_msgs, add_generation_prompt=True)
            full_str = _apply_chat_no_think(tokenizer, full_msgs, add_generation_prompt=False)

            p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
            f_ids = tokenizer(full_str, add_special_tokens=False)["input_ids"]

            # Ensure EOS at the end so the model learns crisp termination
            if tokenizer.eos_token_id is not None and (not f_ids or f_ids[-1] != tokenizer.eos_token_id):
                f_ids.append(int(tokenizer.eos_token_id))

            if len(f_ids) > max_seq_len:
                # TS-07: Do NOT truncate mid-JSON or drop EOS — skip over-long sample cleanly.
                skipped_overlong_cnt += 1
                continue

            prompt_len = min(len(p_ids), len(f_ids))
            labels = [-100] * prompt_len + f_ids[prompt_len:]
            if all(x == -100 for x in labels):
                skipped_empty_cnt += 1
                continue
            items.append({"input_ids": f_ids, "labels": labels})

    truncated_or_skipped_count = skipped_overlong_cnt + skipped_empty_cnt
    if stats_out is not None:
        stats_out.update({
            "kept": len(items),
            "truncated": 0,
            "skipped_overlong": skipped_overlong_cnt,
            "skipped_empty_labels": skipped_empty_cnt,
            "truncated_or_skipped_count": truncated_or_skipped_count,
        })

    if int(os.environ.get("LOCAL_RANK", "0")) == 0:
        lens = sorted(len(x["input_ids"]) for x in items)
        p50 = lens[len(lens) // 2] if lens else 0
        p95 = lens[int(len(lens) * 0.95)] if lens else 0
        print(
            f"[data] Tokenized {jsonl_gz.name}: kept={len(items)} truncated=0 "
            f"skipped_overlong={skipped_overlong_cnt} skipped_empty={skipped_empty_cnt} "
            f"truncated_or_skipped_count={truncated_or_skipped_count} | "
            f"seq_len p50={p50} p95={p95} max={lens[-1] if lens else 0}",
            flush=True,
        )
    return items


def run_ddp_train() -> None:
    import torch
    import torch.distributed as dist
    import torch.nn as nn
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import Dataset
    from transformers import Trainer, TrainerCallback, TrainingArguments

    bundle_dir = _find_bundle_dir()
    cfg = _load_config(bundle_dir)

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_main = local_rank == 0
    torch.cuda.set_device(local_rank)
    cc_major, cc_minor = torch.cuda.get_device_capability(local_rank)
    vram_gb = torch.cuda.get_device_properties(local_rank).total_memory / (1024 ** 3)
    use_bf16 = cc_major >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    if use_bf16:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        # CRITICAL TURING (sm_75 / Tesla T4) FIX:
        # PyTorch's O(T) mem_efficient_sdp rejects `enable_gqa=True` on sm_75 and silently falls back
        # to O(T^2) Math SDPA, which allocates ~8-10 GiB of (B, H, 4096, 4096) FP32 attention tensors!
        # Expanding K/V to match Q heads + `enable_gqa=False` unlocks true O(T) xFormers SDPA on T4 (~3x faster, -9GB VRAM).
        _orig_sdpa = F.scaled_dot_product_attention

        def _t4_gqa_mem_efficient_sdpa(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            attn_mask: torch.Tensor | None = None,
            dropout_p: float = 0.0,
            is_causal: bool = False,
            scale: float | None = None,
            enable_gqa: bool = False,
            **kwargs: Any,
        ) -> torch.Tensor:
            if enable_gqa and query.dim() == 4 and key.dim() == 4 and query.shape[1] != key.shape[1]:
                rep = query.shape[1] // key.shape[1]
                key = key.repeat_interleave(rep, dim=1)
                value = value.repeat_interleave(rep, dim=1)
                enable_gqa = False
            # Ensure float16 inputs on T4 when autocast didn't cast them (mem_efficient_sdp requires fp16/bf16)
            if query.dtype == torch.float32 and key.dtype == torch.float32 and value.dtype == torch.float32:
                out = _orig_sdpa(
                    query.to(torch.float16),
                    key.to(torch.float16),
                    value.to(torch.float16),
                    attn_mask=attn_mask.to(torch.float16) if (attn_mask is not None and attn_mask.is_floating_point()) else attn_mask,
                    dropout_p=dropout_p,
                    is_causal=is_causal,
                    scale=scale,
                    enable_gqa=enable_gqa,
                    **kwargs,
                )
                return out.to(torch.float32)
            return _orig_sdpa(
                query,
                key,
                value,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
                scale=scale,
                enable_gqa=enable_gqa,
                **kwargs,
            )

        F.scaled_dot_product_attention = _t4_gqa_mem_efficient_sdpa
        if is_main:
            print("[train] Patched F.scaled_dot_product_attention for Turing sm_75 O(T) GQA mem_efficient_sdp", flush=True)

    use_4bit_cfg = cfg.get("use_4bit")
    use_4bit = (vram_gb < 22.0) if use_4bit_cfg is None else bool(use_4bit_cfg)
    gc_cfg = cfg.get("gradient_checkpointing")
    use_gc = True if gc_cfg is None else bool(gc_cfg)

    if is_main:
        print(
            f"[train] model={cfg['model_id']} tag={cfg['run_tag']} world={world_size} "
            f"gpu={torch.cuda.get_device_name(local_rank)} ({vram_gb:.1f}GB sm={cc_major}{cc_minor}) "
            f"dtype={'bf16' if use_bf16 else 'fp16'} 4bit={use_4bit} gc={use_gc} max_seq={cfg['max_seq_len']}",
            flush=True,
        )

    model, tok, is_vlm = _load_model_and_tokenizer(
        cfg["model_id"],
        for_training=True,
        device_map={"": local_rank},
        compute_dtype=compute_dtype,
        use_4bit=use_4bit,
    )

    if use_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=use_gc)
    elif use_gc:
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    target_modules = _find_lora_target_modules(model, is_vlm=is_vlm)
    if is_main:
        print(f"[train] is_vlm={is_vlm} lora_targets={target_modules}", flush=True)

    lora_cfg = LoraConfig(
        r=int(cfg["lora_r"]),
        lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=float(cfg["lora_dropout"]),
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    resume_dir = str(cfg.get("resume_adapter_dir") or "").strip()
    if resume_dir and (Path(resume_dir) / "adapter_config.json").exists():
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, resume_dir, is_trainable=True)
        if is_main:
            print(f"[train] Warm-started trainable LoRA from {resume_dir}", flush=True)
    else:
        model = get_peft_model(model, lora_cfg)
    # PyTorch AMP GradScaler (fp16=True on T4) requires trainable LoRA params to be FP32
    if not use_bf16:
        for p in model.parameters():
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.float()
    if is_main:
        model.print_trainable_parameters()

    train_tok_stats: dict[str, int] = {}
    eval_tok_stats: dict[str, int] = {}
    train_items = _build_tokenized_samples(
        _resolve_split_file(bundle_dir, "sft_train"), tok, int(cfg["max_seq_len"]), stats_out=train_tok_stats
    )
    eval_items = _build_tokenized_samples(
        _resolve_split_file(bundle_dir, "sft_eval"), tok, int(cfg["max_seq_len"]), stats_out=eval_tok_stats
    )

    class _ListDS(Dataset):
        def __init__(self, data: list[dict[str, Any]]) -> None:
            self.data = data

        def __len__(self) -> int:
            return len(self.data)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            return self.data[idx]

    pad_id = int(tok.pad_token_id)

    def _collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        if len(batch) == 1:
            # Zero padding for batch=1 so attention_mask is all-1s -> triggers O(T) Memory-Efficient
            # is_causal=True SDPA on T4 instead of 2.0 GiB O(T^2) 4D-mask Math fallback!
            x = batch[0]
            return {
                "input_ids": torch.tensor([x["input_ids"]], dtype=torch.long),
                "labels": torch.tensor([x["labels"]], dtype=torch.long),
            }
        max_l = max(len(x["input_ids"]) for x in batch)
        # Pad to multiple of 8 for Tensor Core efficiency
        max_l = ((max_l + 7) // 8) * 8
        in_ids, masks, lbls = [], [], []
        for x in batch:
            n = len(x["input_ids"])
            pad_n = max_l - n
            in_ids.append(x["input_ids"] + [pad_id] * pad_n)
            masks.append([1] * n + [0] * pad_n)
            lbls.append(x["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(in_ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
            "labels": torch.tensor(lbls, dtype=torch.long),
        }

    # Adjust grad_accum by world_size so global batch stays constant (~16)
    per_dev_bs = max(1, int(cfg["per_device_batch"]))
    eff_target_bs = max(world_size, per_dev_bs * int(cfg["grad_accum"]))
    grad_accum = max(1, eff_target_bs // (per_dev_bs * world_size))
    global_bs = max(1, per_dev_bs * grad_accum * world_size)
    total_steps = max(1, int(math.ceil(len(train_items) / global_bs * float(cfg["epochs"]))))
    warmup_steps = max(1, int(round(total_steps * float(cfg["warmup_ratio"]))))

    ta_sig = inspect.signature(TrainingArguments.__init__).parameters
    ta_kwargs: dict[str, Any] = dict(
        output_dir=str(TMP_DIR / "checkpoints"),
        num_train_epochs=float(cfg["epochs"]),
        per_device_train_batch_size=per_dev_bs,
        per_device_eval_batch_size=per_dev_bs,
        gradient_accumulation_steps=grad_accum,
        learning_rate=float(cfg["lr"]),
        weight_decay=float(cfg["weight_decay"]),
        warmup_steps=warmup_steps,
        lr_scheduler_type="cosine",
        max_grad_norm=0.5,
        fp16=not use_bf16,
        bf16=use_bf16,
        tf32=use_bf16,
        optim="adamw_torch_fused" if use_bf16 else "adamw_torch",
        logging_steps=1,
        disable_tqdm=True,
        save_strategy="epoch",
        save_total_limit=1,
        report_to="none",
        seed=int(cfg["seed"]),
        dataloader_num_workers=2,
        group_by_length=per_dev_bs > 1,
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        gradient_checkpointing=use_gc,
    )
    if use_gc:
        ta_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    # Transformers 4.x vs 5.x naming compatibility (`eval_strategy` vs `evaluation_strategy`)
    if "eval_strategy" in ta_sig:
        ta_kwargs["eval_strategy"] = "epoch"
    else:
        ta_kwargs["evaluation_strategy"] = "epoch"
    if "load_best_model_at_end" in ta_sig:
        ta_kwargs["load_best_model_at_end"] = True
        ta_kwargs["metric_for_best_model"] = "eval_loss"
        ta_kwargs["greater_is_better"] = False
    # Drop any kwargs removed in newer/older transformers versions
    dropped = [k for k in list(ta_kwargs.keys()) if k not in ta_sig]
    for k in dropped:
        ta_kwargs.pop(k, None)
    if is_main:
        print(f"[train] global_bs={global_bs} total_steps={total_steps} warmup_steps={warmup_steps} dropped_args={dropped}", flush=True)

    # Wrap lm_head so only active assistant tokens (~15% of seq) are projected to vocab size.
    # Cuts peak logits VRAM from ~7.5GB down to ~0.4GB on 151k-vocab models (Qwen3/Qwen3.5) and speeds up training ~30%.
    _active_mask_box: list[torch.Tensor | None] = [None]

    class _SparseLMHead(nn.Module):
        def __init__(self, orig: nn.Module) -> None:
            super().__init__()
            self.orig = orig

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            mask = _active_mask_box[0]
            if (
                mask is not None
                and hidden_states.dim() == 3
                and mask.shape == (hidden_states.shape[0], hidden_states.shape[1] - 1)
            ):
                # Select shifted positions whose next token is an active assistant label
                h_active = hidden_states[:, :-1, :][mask.to(hidden_states.device)]
                return self.orig(h_active)
            return self.orig(hidden_states)

    def _find_lm_head_owner(root: nn.Module) -> tuple[nn.Module, nn.Module] | None:
        # Match only the actual module owning `lm_head` as a direct child submodule (not PEFT __getattr__ proxies)
        for mod in root.modules():
            children = getattr(mod, "_modules", {})
            if "lm_head" in children and isinstance(children["lm_head"], nn.Module):
                return mod, children["lm_head"]
        return None

    lm_owner_pair = _find_lm_head_owner(model)
    if lm_owner_pair is not None:
        lm_owner, orig_lm_head = lm_owner_pair
        lm_owner.lm_head = _SparseLMHead(orig_lm_head)
        if is_main:
            print("[train] Enabled sparse assistant-only lm_head loss (15x lower logits VRAM)", flush=True)
    else:
        lm_owner, orig_lm_head = None, None

    class _SparseAssistantTrainer(Trainer):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            # Standard grad_accum division (`loss / gradient_accumulation_steps`)
            self.model_accepts_loss_kwargs = False

        def compute_loss(self, model: nn.Module, inputs: dict[str, Any], return_outputs: bool = False, **kwargs: Any):
            if lm_owner is None or "labels" not in inputs:
                return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
            labels = inputs["labels"]
            shift_labels = labels[:, 1:]
            keep_mask = shift_labels.ne(-100)
            fwd_inputs = {k: v for k, v in inputs.items() if k != "labels"}
            if "attention_mask" in fwd_inputs and bool(fwd_inputs["attention_mask"].all().item()):
                # All-1 mask can be omitted so transformers invokes O(T) causal SDPA (no 4D mask)
                fwd_inputs.pop("attention_mask")
            _active_mask_box[0] = keep_mask
            try:
                outputs = model(**fwd_inputs)
            finally:
                _active_mask_box[0] = None

            active_logits = outputs.logits  # (N_active, vocab_size)
            active_labels = shift_labels[keep_mask]
            if active_labels.numel() == 0:
                loss = active_logits.sum() * 0.0
            else:
                loss = F.cross_entropy(active_logits.float(), active_labels)
            return (loss, {"loss": loss.detach()}) if return_outputs else loss

        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
            inputs = self._prepare_inputs(inputs)
            ctx = (
                self.compute_loss_context_manager()
                if hasattr(self, "compute_loss_context_manager")
                else torch.amp.autocast("cuda", dtype=compute_dtype)
            )
            with torch.no_grad():
                with ctx:
                    loss = self.compute_loss(model, inputs, return_outputs=False)
                loss = loss.detach().mean()
            return (loss, None, None)

    class _LiveStepEtaCallback(TrainerCallback):
        """Emit flushed single-line progress + ETA on every optimizer step (works cleanly over SSH/Kaggle)."""

        def __init__(self) -> None:
            self._t_start = time.monotonic()
            self._last_loss: float | None = None

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not is_main or not logs:
                return
            if "loss" in logs:
                try:
                    self._last_loss = float(logs["loss"])
                except Exception:
                    pass
            if "eval_loss" in logs:
                el_m = (time.monotonic() - self._t_start) / 60.0
                print(
                    f"[eval-epoch] epoch={state.epoch:.2f} eval_loss={float(logs['eval_loss']):.4f} elapsed={el_m:.1f}m",
                    flush=True,
                )

        def on_step_end(self, args, state, control, **kwargs):
            if not is_main:
                return
            step = int(state.global_step)
            tot = max(1, int(state.max_steps))
            if step <= 0:
                return
            elapsed = max(0.1, time.monotonic() - self._t_start)
            sec_per_step = elapsed / step
            eta_min = (tot - step) * sec_per_step / 60.0
            pct = step / tot * 100.0
            loss_s = f"loss={self._last_loss:.4f}" if self._last_loss is not None else "loss=..."
            print(
                f"[progress] step {step}/{tot} ({pct:.1f}%) | {loss_s} | {sec_per_step:.1f}s/step | "
                f"elapsed={elapsed/60.0:.1f}m | ETA={eta_min:.1f}m",
                flush=True,
            )

    t0 = time.monotonic()
    trainer = _SparseAssistantTrainer(
        model=model,
        args=TrainingArguments(**ta_kwargs),
        train_dataset=_ListDS(train_items),
        eval_dataset=_ListDS(eval_items),
        data_collator=_collate,
        callbacks=[_LiveStepEtaCallback()],
    )
    train_res = trainer.train()
    eval_res = trainer.evaluate()

    # Restore original lm_head cleanly before saving adapter
    if lm_owner is not None and orig_lm_head is not None:
        lm_owner.lm_head = orig_lm_head

    if is_main:
        adapter_dir = OUT_DIR / "adapter"
        if adapter_dir.exists():
            shutil.rmtree(adapter_dir)
        model.save_pretrained(str(adapter_dir))
        tok.save_pretrained(str(adapter_dir))
        train_meta = {
            "model_id": cfg["model_id"],
            "run_tag": cfg["run_tag"],
            "train_bundle": str(cfg.get("train_bundle") or ""),
            "train_windows": len(train_items),
            "eval_windows": len(eval_items),
            "train_truncated_or_skipped_count": train_tok_stats.get("truncated_or_skipped_count", 0),
            "eval_truncated_or_skipped_count": eval_tok_stats.get("truncated_or_skipped_count", 0),
            "train_loss": round(float(train_res.training_loss), 4),
            "eval_loss": round(float(eval_res.get("eval_loss", 0.0)), 4),
            "train_elapsed_sec": round(time.monotonic() - t0, 1),
            "lora_targets": target_modules,
            "adapter_sha256": _compute_adapter_sha256(adapter_dir),
            "config": cfg,
        }
        (OUT_DIR / "train_summary.json").write_text(
            json.dumps(train_meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[train] DONE: {json.dumps(train_meta, ensure_ascii=False)}", flush=True)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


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


def _extract_json_strict(raw: str) -> dict[str, Any]:
    """Strict runtime-compatible JSON object extractor (mirrors `rpgv.ai.provider.extract_json_object`).

    Does NOT accept truncated/salvaged JSON fragments.
    """
    s = (raw or "").strip()
    if not s:
        raise ValueError("Empty JSON output")
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", s, re.IGNORECASE)
    if m:
        fenced = m.group(1).strip()
        try:
            obj = json.loads(fenced)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    # Outermost {...} strict parse (matching provider.py)
    i, j = s.find("{"), s.rfind("}")
    if i >= 0 and j > i:
        try:
            obj = json.loads(s[i : j + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    raise ValueError("Invalid JSON")


def _extract_json_obj_with_meta(raw: str) -> tuple[dict[str, Any] | None, bool, bool]:
    """Return `(parsed_obj, parse_ok_strict, salvaged)` distinguishing strict runtime-valid JSON from salvage."""
    try:
        obj = _extract_json_strict(raw)
        return obj, True, False
    except ValueError:
        pass
    s = (raw or "").strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", s, re.IGNORECASE)
    if m:
        s = m.group(1).strip()
    salvaged = _salvage_truncated_beat_json(s)
    if salvaged is not None:
        return salvaged, False, True
    return None, False, False


def _extract_json_obj(raw: str, *, allow_salvage: bool = False) -> dict[str, Any]:
    """Extract JSON object strictly by default (aligned with production runtime).

    Pass `allow_salvage=True` only for diagnostic recovery inspection.
    """
    parsed, strict_ok, is_salvaged = _extract_json_obj_with_meta(raw)
    if strict_ok and parsed is not None:
        return parsed
    if allow_salvage and is_salvaged and parsed is not None:
        return parsed
    raise ValueError("Invalid JSON")


def _try_resolve_optional_split(bundle_dir: Path, stem: str) -> Path | None:
    for cand in (bundle_dir / f"{stem}.jsonl.gz", bundle_dir / f"{stem}.jsonl"):
        if cand.exists():
            return cand
    return None


def _run_eval_split_with_loaded_model(
    model: Any,
    tok: Any,
    split_path: Path,
    cfg: dict[str, Any],
    *,
    gpu_idx: int,
    shard_idx: int,
    num_shards: int,
    out_prefix: str,
) -> None:
    import torch

    with _open_text_auto(split_path) as f:
        all_eval = [json.loads(ln) for ln in f if ln.strip()]

    # Sort by prompt length for tight batch padding, then stripe across GPUs for 50/50 load balance
    all_eval.sort(key=lambda x: len(x["user"]))
    my_items = all_eval[shard_idx::num_shards]

    bs = max(1, int(cfg.get("eval_batch_size", 4)))
    max_new = int(cfg.get("eval_max_new_tokens", 2048))
    out_rows: list[dict[str, Any]] = []
    total_gen_tokens = 0
    t0 = time.monotonic()

    with torch.inference_mode():
        for i in range(0, len(my_items), bs):
            batch = my_items[i : i + bs]
            prompts = [
                _apply_chat_no_think(
                    tok,
                    [{"role": "system", "content": it["system"]}, {"role": "user", "content": it["user"]}],
                    add_generation_prompt=True,
                )
                for it in batch
            ]
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=int(cfg["max_seq_len"]))
            enc = {k: v.to(f"cuda:{gpu_idx}") for k, v in enc.items()}
            in_len = enc["input_ids"].shape[1]

            gen = model.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            for bi, it in enumerate(batch):
                out_ids = gen[bi][in_len:]
                gen_toks = int((out_ids != tok.pad_token_id).sum().item())
                total_gen_tokens += gen_toks
                raw_text = tok.decode(out_ids, skip_special_tokens=True)
                parsed, strict_ok, is_salvaged = _extract_json_obj_with_meta(raw_text)
                has_beats = isinstance(parsed, dict) and bool(parsed.get("beats"))
                parse_ok_strict = bool(strict_ok and has_beats)
                salvaged_flag = bool(is_salvaged and has_beats)
                row: dict[str, Any] = {
                    "scene_uid": it["scene_uid"],
                    "window_idx": it["window_idx"],
                    "is_r18": it["is_r18"],
                    "n_lines": it["n_lines"],
                    "alias_to_spk": it["alias_to_spk"],
                    "parse_ok": parse_ok_strict,
                    "parse_ok_strict": parse_ok_strict,
                    "salvaged": salvaged_flag,
                    "assistant_json": parsed if parse_ok_strict else {},
                    "gen_tokens": gen_toks,
                }
                if salvaged_flag and parsed is not None:
                    row["salvaged_json"] = parsed
                out_rows.append(row)

            done_w = min(len(my_items), i + len(batch))
            el_ev = max(0.1, time.monotonic() - t0)
            eta_ev = (len(my_items) - done_w) * (el_ev / max(1, done_w))
            print(
                f"[{out_prefix}-gpu{gpu_idx}] {done_w}/{len(my_items)} ({done_w/max(1,len(my_items))*100:.0f}%) "
                f"| tok={total_gen_tokens} ({total_gen_tokens/el_ev:.1f} tok/s) | ETA={eta_ev:.0f}s",
                flush=True,
            )

    elapsed = max(0.1, time.monotonic() - t0)
    strict_cnt = sum(1 for r in out_rows if r["parse_ok_strict"])
    salvaged_cnt = sum(1 for r in out_rows if r["salvaged"])
    shard_out = TMP_DIR / f"{out_prefix}_shard_{shard_idx}.json"
    shard_out.write_text(
        json.dumps(
            {
                "gpu_idx": gpu_idx,
                "windows": len(out_rows),
                "parse_ok": strict_cnt,
                "parse_ok_strict": strict_cnt,
                "salvaged": salvaged_cnt,
                "gen_tokens": total_gen_tokens,
                "elapsed_sec": round(elapsed, 2),
                "tok_per_sec": round(total_gen_tokens / elapsed, 1),
                "rows": out_rows,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(
        f"[{out_prefix}-gpu{gpu_idx}] windows={len(out_rows)} strict={strict_cnt}/{len(out_rows)} "
        f"salvaged={salvaged_cnt} gen_tok={total_gen_tokens} elapsed={elapsed:.1f}s ({total_gen_tokens/elapsed:.1f} tok/s)",
        flush=True,
    )


def _resolve_eval_adapter_dir(cfg: dict[str, Any]) -> Path:
    """Resolve and validate the LoRA adapter directory for evaluation (TS-10)."""
    eval_only = bool(cfg.get("eval_only", False))
    res_dir_raw = str(cfg.get("resume_adapter_dir") or "").strip()
    if eval_only:
        if not res_dir_raw:
            raise ValueError("eval_only=True requires `resume_adapter_dir` to be set.")
        res_dir = Path(res_dir_raw)
        if not (res_dir / "adapter_config.json").exists():
            raise FileNotFoundError(
                f"eval_only=True adapter missing adapter_config.json: {res_dir}"
            )
        return res_dir

    adapter_dir = OUT_DIR / "adapter"
    if (adapter_dir / "adapter_config.json").exists():
        return adapter_dir
    if res_dir_raw and (Path(res_dir_raw) / "adapter_config.json").exists():
        return Path(res_dir_raw)
    raise FileNotFoundError(f"Could not find LoRA adapter_config.json in {adapter_dir} or resume_adapter_dir={res_dir_raw!r}")


def run_eval_shard(gpu_idx: int, shard_idx: int, num_shards: int) -> None:
    """Run FP16/BF16 inference on 1/num_shards of sft_eval (and optional sft_eval_v2) in ONE model load."""
    import torch
    from peft import PeftModel

    bundle_dir = _find_bundle_dir()
    cfg = _load_config(bundle_dir)
    adapter_dir = _resolve_eval_adapter_dir(cfg)

    torch.cuda.set_device(gpu_idx)
    cc_major, _ = torch.cuda.get_device_capability(gpu_idx)
    compute_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16

    model, tok, _ = _load_model_and_tokenizer(
        cfg["model_id"],
        for_training=False,
        device_map={"": gpu_idx},
        compute_dtype=compute_dtype,
        use_4bit=False,
    )
    model = PeftModel.from_pretrained(model, str(adapter_dir))
    try:
        model = model.merge_and_unload()
    except Exception:
        pass
    model.eval()

    _run_eval_split_with_loaded_model(
        model,
        tok,
        _resolve_split_file(bundle_dir, "sft_eval"),
        cfg,
        gpu_idx=gpu_idx,
        shard_idx=shard_idx,
        num_shards=num_shards,
        out_prefix="eval",
    )
    ev2_path = _try_resolve_optional_split(bundle_dir, "sft_eval_v2")
    if ev2_path is not None:
        _run_eval_split_with_loaded_model(
            model,
            tok,
            ev2_path,
            cfg,
            gpu_idx=gpu_idx,
            shard_idx=shard_idx,
            num_shards=num_shards,
            out_prefix="eval_v2",
        )


def _merge_eval_shards(
    num_shards: int,
    *,
    out_prefix: str = "eval",
    expected_windows: int | None = None,
    expected_scenes: int | None = None,
    adapter_sha256: str = "",
) -> dict[str, Any]:
    """Merge eval shards 0..num_shards-1 strictly.

    TS-01: Preserve per-record `gen_tokens`, `salvaged`, and `parse_ok_strict` flags; align primary
    `ok` / `parse_ok_rate` / `json_valid_rate` with runtime strict JSON extraction.
    TS-05: Fail loudly if ANY expected shard is missing, duplicate windows exist, or merged counts
    mismatch the eval split manifest.
    """
    missing_shards = [
        str(TMP_DIR / f"{out_prefix}_shard_{si}.json")
        for si in range(num_shards)
        if not (TMP_DIR / f"{out_prefix}_shard_{si}.json").exists()
    ]
    if missing_shards:
        raise FileNotFoundError(
            f"Missing expected eval shard(s) for '{out_prefix}' (expected {num_shards}): {missing_shards}"
        )

    by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_keys: set[tuple[str, int]] = set()
    total_tok = 0
    max_elapsed = 0.0
    total_win = 0
    strict_ok_win = 0
    salvaged_win = 0

    for si in range(num_shards):
        sp = TMP_DIR / f"{out_prefix}_shard_{si}.json"
        d = json.loads(sp.read_text(encoding="utf-8"))
        total_tok += int(d.get("gen_tokens") or 0)
        max_elapsed = max(max_elapsed, float(d.get("elapsed_sec") or 0.0))
        rows = d.get("rows") or []
        total_win += len(rows)
        for r in rows:
            key = (str(r["scene_uid"]), int(r["window_idx"]))
            if key in seen_keys:
                raise ValueError(f"Duplicate eval window across shards for '{out_prefix}': {key}")
            seen_keys.add(key)
            r_strict = bool(r["parse_ok_strict"]) if "parse_ok_strict" in r else bool(r.get("parse_ok"))
            r_salvaged = bool(r.get("salvaged", False))
            if r_strict:
                strict_ok_win += 1
            if r_salvaged:
                salvaged_win += 1
            by_scene[key[0]].append(r)

    if expected_windows is not None and total_win != expected_windows:
        raise ValueError(
            f"Eval shard merge window count mismatch for '{out_prefix}': got={total_win} expected={expected_windows}"
        )
    if expected_scenes is not None and len(by_scene) != expected_scenes:
        raise ValueError(
            f"Eval shard merge scene count mismatch for '{out_prefix}': got={len(by_scene)} expected={expected_scenes}"
        )

    pred_path = OUT_DIR / f"{out_prefix}_pred.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for uid, wins in sorted(by_scene.items()):
            wins.sort(key=lambda w: int(w["window_idx"]))
            win_out: list[dict[str, Any]] = []
            for w in wins:
                w_strict = bool(w["parse_ok_strict"]) if "parse_ok_strict" in w else bool(w.get("parse_ok"))
                w_salvaged = bool(w.get("salvaged", False))
                w_item: dict[str, Any] = {
                    "window_idx": w["window_idx"],
                    "n_lines": w["n_lines"],
                    "alias_to_spk": w["alias_to_spk"],
                    "gen_tokens": int(w.get("gen_tokens") or 0),
                    "parse_ok": w_strict,
                    "parse_ok_strict": w_strict,
                    "salvaged": w_salvaged,
                    "assistant_json": w["assistant_json"] if w_strict else {},
                }
                if w_salvaged and w.get("salvaged_json"):
                    w_item["salvaged_json"] = w["salvaged_json"]
                win_out.append(w_item)
            all_strict_ok = all(w["parse_ok_strict"] for w in win_out)
            salvaged_any = any(w["salvaged"] for w in win_out)
            rec = {
                "scene_uid": uid,
                "ok": all_strict_ok,
                "parse_ok_strict": all_strict_ok,
                "salvaged_any": salvaged_any,
                "windows": win_out,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    strict_rate = round(strict_ok_win / max(1, total_win), 4)
    bench: dict[str, Any] = {
        "total_windows": total_win,
        "total_scenes": len(by_scene),
        "parse_ok_windows": strict_ok_win,
        "parse_ok_strict_windows": strict_ok_win,
        "salvaged_windows": salvaged_win,
        "parse_ok_rate": strict_rate,
        "parse_ok_strict_rate": strict_rate,
        "json_valid_rate": strict_rate,
        "salvaged_rate": round(salvaged_win / max(1, total_win), 4),
        "total_gen_tokens": total_tok,
        "wall_elapsed_sec": round(max_elapsed, 2),
        "combined_tok_per_sec": round(total_tok / max(0.1, max_elapsed), 1),
        "windows_per_sec": round(total_win / max(0.1, max_elapsed), 3),
    }
    if adapter_sha256:
        bench["adapter_sha256"] = adapter_sha256
    (OUT_DIR / f"{out_prefix}_throughput.json").write_text(json.dumps(bench, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{out_prefix}] MERGED: {json.dumps(bench, ensure_ascii=False)}", flush=True)
    return bench


def main() -> None:
    mode = os.environ.get("RPGV_WORKER_MODE", "orchestrate")
    if mode == "ddp_train":
        run_ddp_train()
        return
    if mode == "eval_shard":
        run_eval_shard(
            int(os.environ["RPGV_GPU_IDX"]),
            int(os.environ["RPGV_SHARD_IDX"]),
            int(os.environ["RPGV_NUM_SHARDS"]),
        )
        return

    # Top-level Kaggle orchestrator
    t_all = time.monotonic()
    bundle_dir = _find_bundle_dir()
    cfg = _load_config(bundle_dir)
    _ensure_deps(cfg["model_id"])

    import torch

    n_gpus = max(1, torch.cuda.device_count())
    print(f"[orchestrator] Detected {n_gpus} GPUs for {cfg['model_id']} ({cfg['run_tag']})", flush=True)

    # 1. Launch DDP training across all GPUs (unless eval_only=True)
    if not bool(cfg.get("eval_only", False)):
        # Disable NCCL P2P/IB on Kaggle PCIe dual-T4 + avoid expandable_segments (known cu130/bnb illegal memory access triggers)
        train_env = dict(os.environ)
        train_env["RPGV_WORKER_MODE"] = "ddp_train"
        train_env["RPGV_DEPS_READY"] = "1"
        train_env["PYTHONUNBUFFERED"] = "1"
        train_env["TOKENIZERS_PARALLELISM"] = "false"
        train_env.setdefault("NCCL_P2P_DISABLE", "1")
        train_env.setdefault("NCCL_IB_DISABLE", "1")
        train_env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        if n_gpus > 1:
            cmd = ["torchrun", "--standalone", f"--nproc_per_node={n_gpus}", __file__]
        else:
            cmd = [sys.executable, "-u", __file__]
        subprocess.check_call(cmd, env=train_env)
    else:
        # TS-10: Fail fast before spawning eval workers if resume_adapter_dir is missing/invalid.
        eval_adapter = _resolve_eval_adapter_dir(cfg)
        print(f"[orchestrator] eval_only=True -> skipping training, evaluating {eval_adapter}", flush=True)

    # 2. Launch parallel FP16/BF16 held-out evaluation across all GPUs
    eval_adapter_dir = _resolve_eval_adapter_dir(cfg)
    adapter_sha = _compute_adapter_sha256(eval_adapter_dir)
    procs = []
    for gi in range(n_gpus):
        ev_env = dict(os.environ)
        ev_env["RPGV_WORKER_MODE"] = "eval_shard"
        ev_env["RPGV_DEPS_READY"] = "1"
        ev_env["PYTHONUNBUFFERED"] = "1"
        ev_env["RPGV_GPU_IDX"] = str(gi)
        ev_env["RPGV_SHARD_IDX"] = str(gi)
        ev_env["RPGV_NUM_SHARDS"] = str(n_gpus)
        ev_env["TOKENIZERS_PARALLELISM"] = "false"
        procs.append(subprocess.Popen([sys.executable, "-u", __file__], env=ev_env))
    for p in procs:
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"Eval shard failed with rc={rc}")

    ev1_path = _resolve_split_file(bundle_dir, "sft_eval")
    ev1_win, ev1_scenes = _count_split_windows_and_scenes(ev1_path)
    _merge_eval_shards(
        n_gpus,
        out_prefix="eval",
        expected_windows=ev1_win,
        expected_scenes=ev1_scenes,
        adapter_sha256=adapter_sha,
    )
    ev2_path = _try_resolve_optional_split(bundle_dir, "sft_eval_v2")
    if ev2_path is not None:
        ev2_win, ev2_scenes = _count_split_windows_and_scenes(ev2_path)
        _merge_eval_shards(
            n_gpus,
            out_prefix="eval_v2",
            expected_windows=ev2_win,
            expected_scenes=ev2_scenes,
            adapter_sha256=adapter_sha,
        )
    print(f"[orchestrator] ALL DONE in {time.monotonic() - t_all:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
