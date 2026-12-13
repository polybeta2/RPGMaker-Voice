"""Universal Japanese Anime/RPG Dialogue Emotion Classifier Training & INT8 ONNX Export.

Trained on Kaggle Free GPU (T4 x2) using strictly public datasets:
  1. litagin/Galgame_Speech_SER_16kHz (12 evenly spaced WebDataset shards streamed
     audio-free; GPL-3.0 / non-commercial personal use only)
  2. ids-cv/wrime (wrime-ver2.tsv, everyday Japanese SFW sentences)

Backbone: sbintuitions/modernbert-ja-30m (same ModernBERT-ja family/tokenizer as
Irodori-TTS v5, 10x smaller -> ~36 MB INT8 ONNX for fast CPU-only inference).

Zero raw dialogue text is printed to stdout/logs; only numeric counts and metrics.
"""

from __future__ import annotations

import csv
import inspect
import io
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# ---------------------------------------------------------------------------
# 0. Ensure required modern packages (transformers>=4.48 for ModernBERT + ONNX)
# ---------------------------------------------------------------------------
def ensure_deps() -> None:
    need: list[str] = []
    try:
        import transformers
        parts = tuple(int(x) for x in transformers.__version__.split(".")[:2])
        if parts < (4, 48):
            need.append("transformers>=4.48.3")
    except Exception:
        need.append("transformers>=4.48.3")

    for pkg in ("onnx", "onnxruntime", "onnxscript", "tokenizers"):
        try:
            __import__(pkg)
        except Exception:
            need.append(pkg)

    if need:
        print(f"[setup] Installing/upgrading: {need}", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "--upgrade", *need]
        )


ensure_deps()

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

# ---------------------------------------------------------------------------
# 1. Configuration & Exact Label Schema
# ---------------------------------------------------------------------------
SEED = 42
BACKBONE = "sbintuitions/modernbert-ja-30m"
MAX_LENGTH = 96
EPOCHS = 3
LR = 5e-5
WEIGHT_DECAY = 0.02
WARMUP_RATIO = 0.08
LABEL_SMOOTHING = 0.05
PER_GPU_BATCH = 128

# Verified exact cls integer -> label mapping from litagin/Galgame_Speech_SER_16kHz README
ID2LABEL: dict[int, str] = {
    0: "Angry",
    1: "Disgusted",
    2: "Embarrassed",
    3: "Fearful",
    4: "Happy",
    5: "Sad",
    6: "Surprised",
    7: "Neutral",
    8: "Sexual1",
    9: "Sexual2",
}
LABEL2ID: dict[str, int] = {v: k for k, v in ID2LABEL.items()}

GALGAME_SHARDS = list(range(0, 112, 7))  # 16 evenly spaced shards across the full corpus
GALGAME_CAP_PER_CLASS = 18000
WRIME_URL = "https://raw.githubusercontent.com/ids-cv/wrime/master/wrime-ver2.tsv"
WRIME_NEUTRAL_CAP = 4000

OUT_DIR = Path("/kaggle/working")
TMP_DIR = Path("/tmp/rpgv_train")
TMP_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 2. Audio-Free Streaming Loader for Galgame_Speech_SER_16kHz + WRIME v2
# ---------------------------------------------------------------------------
def _clean_text(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n").strip()
    # Collapse excessive whitespace while preserving Japanese punctuation & line breaks
    lines = [ln.strip() for ln in s.split("\n") if ln.strip()]
    return "\n".join(lines)


def stream_galgame_shard(shard_idx: int) -> list[tuple[str, int]]:
    """Stream one WebDataset .tar shard directly over HTTP, skipping all .ogg audio."""
    url = (
        f"https://huggingface.co/datasets/litagin/Galgame_Speech_SER_16kHz/"
        f"resolve/main/data/galgame-speech-ser-16kHz-train-{shard_idx:06d}.tar"
    )
    pairs: list[tuple[str, int]] = []
    pending_cls: dict[str, int] = {}
    pending_txt: dict[str, str] = {}

    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "rpgv-trainer/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                with tarfile.open(fileobj=resp, mode="r|") as tf:
                    for member in tf:
                        name = member.name
                        if name.endswith(".cls"):
                            stem = name[:-4]
                            f = tf.extractfile(member)
                            if f is None:
                                continue
                            raw_cls = f.read().decode("ascii", errors="ignore").strip()
                            if raw_cls.isdigit():
                                lbl = int(raw_cls)
                                if 0 <= lbl <= 9:
                                    if stem in pending_txt:
                                        pairs.append((pending_txt.pop(stem), lbl))
                                    else:
                                        pending_cls[stem] = lbl
                        elif name.endswith(".txt"):
                            stem = name[:-4]
                            f = tf.extractfile(member)
                            if f is None:
                                continue
                            txt = _clean_text(f.read().decode("utf-8", errors="ignore"))
                            if 2 <= len(txt) <= 220:
                                if stem in pending_cls:
                                    pairs.append((txt, pending_cls.pop(stem)))
                                else:
                                    pending_txt[stem] = txt
                        # .ogg members are skipped by tarfile stream reader without reading into RAM
            return pairs
        except Exception as exc:
            print(f"[data] Shard {shard_idx:06d} attempt {attempt+1} failed: {type(exc).__name__}", flush=True)
            time.sleep(3 * (attempt + 1))
    return pairs


def load_wrime() -> list[tuple[str, int]]:
    """Download WRIME v2 everyday Japanese emotion dataset and map high-agreement rows."""
    req = urllib.request.Request(WRIME_URL, headers={"User-Agent": "rpgv-trainer/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw_text = resp.read().decode("utf-8")

    reader = csv.DictReader(io.StringIO(raw_text), delimiter="\t")
    emo_cols = [
        ("Avg. Readers_Anger", LABEL2ID["Angry"]),
        ("Avg. Readers_Disgust", LABEL2ID["Disgusted"]),
        ("Avg. Readers_Fear", LABEL2ID["Fearful"]),
        ("Avg. Readers_Joy", LABEL2ID["Happy"]),
        ("Avg. Readers_Sadness", LABEL2ID["Sad"]),
        ("Avg. Readers_Surprise", LABEL2ID["Surprised"]),
    ]
    all_8_cols = [c for c, _ in emo_cols] + [
        "Avg. Readers_Anticipation",
        "Avg. Readers_Trust",
    ]

    rows: list[tuple[str, int]] = []
    neutral_rows: list[tuple[str, int]] = []

    for row in reader:
        txt = _clean_text(row.get("Sentence", ""))
        if not (3 <= len(txt) <= 220):
            continue
        try:
            all_vals = [float(row[c]) for c in all_8_cols]
            scored = [(float(row[c]), lbl) for c, lbl in emo_cols]
        except Exception:
            continue

        scored.sort(key=lambda x: x[0], reverse=True)
        top_v, top_lbl = scored[0]
        sec_v, _ = scored[1]

        if top_v >= 1.0 and (top_v - sec_v >= 0.34 or top_v >= 1.67):
            rows.append((txt, top_lbl))
        elif max(all_vals) <= 0.34:
            neutral_rows.append((txt, LABEL2ID["Neutral"]))

    rng = random.Random(SEED)
    rng.shuffle(neutral_rows)
    rows.extend(neutral_rows[:WRIME_NEUTRAL_CAP])
    return rows


def build_dataset() -> tuple[list[str], list[int], list[str]]:
    """Return deduplicated (texts, labels, domains) combining Galgame + WRIME."""
    t0 = time.monotonic()
    print(f"[data] Streaming {len(GALGAME_SHARDS)} Galgame_Speech_SER shards (audio-free)...", flush=True)
    gal_by_cls: dict[int, list[str]] = defaultdict(list)
    seen_texts: set[str] = set()

    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(stream_galgame_shard, s): s for s in GALGAME_SHARDS}
        for fut in as_completed(futs):
            s = futs[fut]
            shard_pairs = fut.result()
            added = 0
            for txt, lbl in shard_pairs:
                if txt not in seen_texts:
                    seen_texts.add(txt)
                    gal_by_cls[lbl].append(txt)
                    added += 1
            print(f"[data] Shard {s:06d}: {len(shard_pairs)} raw, {added} unique", flush=True)

    rng = random.Random(SEED)
    texts: list[str] = []
    labels: list[int] = []
    domains: list[str] = []

    gal_counts: dict[str, int] = {}
    for lbl in range(10):
        bucket = gal_by_cls[lbl]
        rng.shuffle(bucket)
        kept = bucket[:GALGAME_CAP_PER_CLASS]
        gal_counts[ID2LABEL[lbl]] = len(kept)
        for txt in kept:
            texts.append(txt)
            labels.append(lbl)
            domains.append("galgame")

    print(f"[data] Galgame capped counts: {gal_counts}", flush=True)

    print("[data] Downloading WRIME v2 (everyday Japanese SFW)...", flush=True)
    wrime_pairs = load_wrime()
    wrime_counts: Counter[str] = Counter()
    for txt, lbl in wrime_pairs:
        if txt not in seen_texts:
            seen_texts.add(txt)
            texts.append(txt)
            labels.append(lbl)
            domains.append("wrime")
            wrime_counts[ID2LABEL[lbl]] += 1

    print(f"[data] WRIME counts: {dict(wrime_counts)}", flush=True)
    total_counts = {ID2LABEL[k]: v for k, v in sorted(Counter(labels).items())}
    print(
        f"[data] Total dataset: {len(texts)} samples in {time.monotonic() - t0:.1f}s | {total_counts}",
        flush=True,
    )
    return texts, labels, domains


# ---------------------------------------------------------------------------
# 3. PyTorch Dataset & Dynamic Padding Collator
# ---------------------------------------------------------------------------
class TextClsDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int]) -> None:
        self.texts = texts
        self.labels = labels

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> tuple[str, int]:
        return self.texts[idx], self.labels[idx]


def make_collate_fn(tokenizer, max_length: int):
    def collate(batch: list[tuple[str, int]]):
        txts = [b[0] for b in batch]
        lbls = torch.tensor([b[1] for b in batch], dtype=torch.long)
        enc = tokenizer(
            txts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return enc["input_ids"], enc["attention_mask"], lbls

    return collate


# ---------------------------------------------------------------------------
# 4. Evaluation Helper
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_preds: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    for input_ids, attention_mask, lbls in loader:
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        preds = logits.argmax(dim=-1).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(lbls.numpy())
    return np.concatenate(all_labels), np.concatenate(all_preds)


# ---------------------------------------------------------------------------
# 5. ONNX Export + INT8 Quantization + Parity Benchmark
# ---------------------------------------------------------------------------
class OnnxWrapper(nn.Module):
    def __init__(self, hf_model: nn.Module) -> None:
        super().__init__()
        self.hf_model = hf_model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.hf_model(input_ids=input_ids, attention_mask=attention_mask).logits


def _verify_onnx_multi_length(
    wrapper: nn.Module,
    onnx_path: Path,
    pad_id: int,
    fixed_seq_len: int | None,
) -> float:
    """Verify ONNX matches PyTorch across multiple batch sizes & sequence lengths."""
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(onnx_path), sess_opts, providers=["CPUExecutionProvider"])
    test_shapes = [(1, 8), (4, 24), (8, 64)] if fixed_seq_len is None else [(1, fixed_seq_len), (8, fixed_seq_len)]
    worst_diff = 0.0
    rng = np.random.default_rng(123)
    for bs, seq_l in test_shapes:
        ids = rng.integers(10, 5000, size=(bs, seq_l), dtype=np.int64)
        mask = np.ones((bs, seq_l), dtype=np.int64)
        if seq_l >= 8:
            ids[:, -3:] = pad_id
            mask[:, -3:] = 0
        with torch.no_grad():
            pt_out = wrapper(torch.from_numpy(ids), torch.from_numpy(mask)).numpy()
        ort_out = sess.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        diff = float(np.max(np.abs(pt_out - ort_out)))
        worst_diff = max(worst_diff, diff)
    return worst_diff


def export_and_verify_onnx(
    model: nn.Module,
    tokenizer,
    val_texts: list[str],
    val_labels: list[int],
    best_pt_val_preds: np.ndarray,
) -> tuple[dict, int | None]:
    model_cpu = model.module if isinstance(model, nn.DataParallel) else model
    model_cpu = model_cpu.to("cpu").eval()
    wrapper = OnnxWrapper(model_cpu).eval()
    pad_id = int(tokenizer.pad_token_id)

    dummy_enc = tokenizer(
        ["こんにちは、今日もよろしくね！", "ちょっと待って、そんなの聞いてないよ！？"],
        padding="max_length",
        truncation=True,
        max_length=32,
        return_tensors="pt",
    )

    fp32_onnx = TMP_DIR / "model_fp32.onnx"
    fixed_seq_len: int | None = None
    fp32_max_diff = 999.0

    # Strategy A: PyTorch 2.x dynamo=True symbolic export (true dynamic batch + seq length for ModernBERT!)
    try:
        print("[onnx] Trying dynamo=True dynamic-shape ONNX export (opset 18)...", flush=True)
        batch_dim = torch.export.Dim("batch", min=1, max=256)
        seq_dim = torch.export.Dim("seq", min=2, max=MAX_LENGTH)
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                (dummy_enc["input_ids"], dummy_enc["attention_mask"]),
                str(fp32_onnx),
                input_names=["input_ids", "attention_mask"],
                output_names=["logits"],
                dynamic_shapes={
                    "input_ids": {0: batch_dim, 1: seq_dim},
                    "attention_mask": {0: batch_dim, 1: seq_dim},
                },
                opset_version=18,
                dynamo=True,
            )
        # Consolidate external data into a single self-contained ONNX file if created
        onnx_m = onnx.load(str(fp32_onnx), load_external_data=True)
        onnx.save_model(onnx_m, str(fp32_onnx), save_as_external_data=False)
        for ext in fp32_onnx.parent.glob("model_fp32.onnx.data*"):
            ext.unlink(missing_ok=True)
        fp32_max_diff = _verify_onnx_multi_length(wrapper, fp32_onnx, pad_id, fixed_seq_len=None)
        print(f"[onnx] dynamo=True multi-length FP32 max_abs_diff={fp32_max_diff:.6f}", flush=True)
    except Exception as exc:
        print(f"[onnx] dynamo=True export failed ({type(exc).__name__}: {exc}), trying fixed-seq fallback...", flush=True)
        fp32_max_diff = 999.0

    # Strategy B: Guaranteed exact fallback — legacy TorchScript export with fixed seq_len=64 (dynamic batch)
    if fp32_max_diff > 1e-3:
        fixed_seq_len = 64
        print(f"[onnx] Using exact fixed_seq_len={fixed_seq_len} (dynamic batch) ONNX export...", flush=True)
        dummy_fixed = tokenizer(
            ["こんにちは、今日もよろしくね！", "ちょっと待って、そんなの聞いてないよ！？"],
            padding="max_length",
            truncation=True,
            max_length=fixed_seq_len,
            return_tensors="pt",
        )
        export_kwargs = dict(
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch"},
                "attention_mask": {0: "batch"},
                "logits": {0: "batch"},
            },
            opset_version=17,
            do_constant_folding=True,
        )
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            export_kwargs["dynamo"] = False
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                (dummy_fixed["input_ids"], dummy_fixed["attention_mask"]),
                str(fp32_onnx),
                **export_kwargs,
            )
        fp32_max_diff = _verify_onnx_multi_length(wrapper, fp32_onnx, pad_id, fixed_seq_len=fixed_seq_len)
        print(f"[onnx] fixed_seq={fixed_seq_len} FP32 max_abs_diff={fp32_max_diff:.6f}", flush=True)
        assert fp32_max_diff < 1e-3, f"FP32 ONNX verification failed: diff={fp32_max_diff}"

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4

    # Try compact full INT8 (MatMul + Gemm + Gather -> ~36 MB) first, then MatMul + Gemm, then FP32
    candidates: list[tuple[str, list[str] | None]] = [
        ("int8_full", ["MatMul", "Gemm", "Gather"]),
        ("int8_linear", ["MatMul", "Gemm"]),
        ("fp32", None),
    ]

    sample_n = min(1000, len(val_texts))
    sub_texts = val_texts[:sample_n]
    sub_labels = np.array(val_labels[:sample_n])
    sub_pt_preds = best_pt_val_preds[:sample_n]
    pt_sub_f1 = float(f1_score(sub_labels, sub_pt_preds, average="macro"))

    chosen_path: Path | None = None
    chosen_stats: dict = {}

    for tag, op_types in candidates:
        q_path = fp32_onnx if op_types is None else (TMP_DIR / f"model_{tag}.onnx")
        print(f"[onnx] Testing candidate={tag} ops={op_types} fixed_seq={fixed_seq_len}...", flush=True)
        try:
            if op_types is not None:
                quantize_dynamic(
                    model_input=str(fp32_onnx),
                    model_output=str(q_path),
                    weight_type=QuantType.QInt8,
                    op_types_to_quantize=op_types,
                )
            sess = ort.InferenceSession(str(q_path), sess_opts, providers=["CPUExecutionProvider"])
            preds_list: list[np.ndarray] = []
            t0 = time.monotonic()
            bs = 32
            for i in range(0, sample_n, bs):
                enc = tokenizer(
                    sub_texts[i : i + bs],
                    padding="max_length" if fixed_seq_len is not None else True,
                    truncation=True,
                    max_length=fixed_seq_len if fixed_seq_len is not None else MAX_LENGTH,
                    return_tensors="np",
                )
                logits = sess.run(
                    None,
                    {
                        "input_ids": enc["input_ids"].astype(np.int64),
                        "attention_mask": enc["attention_mask"].astype(np.int64),
                    },
                )[0]
                preds_list.append(logits.argmax(axis=-1))
            elapsed = max(1e-4, time.monotonic() - t0)
            q_preds = np.concatenate(preds_list)
            agree = float(np.mean(q_preds == sub_pt_preds))
            q_f1 = float(f1_score(sub_labels, q_preds, average="macro"))
            q_acc = float(accuracy_score(sub_labels, q_preds))
            size_mb = q_path.stat().st_size / (1024 * 1024)
            stats = {
                "variant": tag,
                "fixed_seq_len": fixed_seq_len,
                "size_mb": round(size_mb, 2),
                "fp32_max_diff": round(fp32_max_diff, 6),
                "pt_top1_agreement": round(agree, 4),
                "pt_subset_macro_f1": round(pt_sub_f1, 4),
                "onnx_subset_macro_f1": round(q_f1, 4),
                "onnx_subset_accuracy": round(q_acc, 4),
                "cpu_lines_per_sec_bs32": round(sample_n / elapsed, 1),
            }
            print(f"[onnx] Candidate {tag} stats: {stats}", flush=True)
            if agree >= 0.960 and (pt_sub_f1 - q_f1) <= 0.015:
                chosen_path = q_path
                chosen_stats = stats
                break
            if chosen_path is None or q_f1 > chosen_stats.get("onnx_subset_macro_f1", -1.0):
                chosen_path = q_path
                chosen_stats = stats
        except Exception as exc:
            print(f"[onnx] Candidate {tag} failed: {type(exc).__name__}: {exc}", flush=True)

    assert chosen_path is not None, "ONNX export failed for all candidates"
    final_onnx = OUT_DIR / "model_int8.onnx"
    shutil.copy2(chosen_path, final_onnx)
    print(f"[onnx] Saved final model: {final_onnx} ({chosen_stats['size_mb']} MB, agree={chosen_stats['pt_top1_agreement']})", flush=True)
    return chosen_stats, fixed_seq_len


# ---------------------------------------------------------------------------
# 6. Main Training Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    t_start = time.monotonic()
    set_seed(SEED)

    n_gpus = torch.cuda.device_count()
    device = torch.device("cuda" if n_gpus > 0 else "cpu")
    print(
        f"[env] Python={sys.version.split()[0]} Torch={torch.__version__} "
        f"GPUs={n_gpus} ({[torch.cuda.get_device_name(i) for i in range(n_gpus)]})",
        flush=True,
    )

    texts, labels, domains = build_dataset()

    indices = np.arange(len(texts))
    tr_idx, val_idx = train_test_split(
        indices, test_size=0.08, random_state=SEED, stratify=labels
    )
    tr_texts = [texts[i] for i in tr_idx]
    tr_labels = [labels[i] for i in tr_idx]
    val_texts = [texts[i] for i in val_idx]
    val_labels = [labels[i] for i in val_idx]
    val_domains = [domains[i] for i in val_idx]

    print(f"[split] train={len(tr_texts)} val={len(val_texts)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(BACKBONE)
    config = AutoConfig.from_pretrained(
        BACKBONE,
        num_labels=len(ID2LABEL),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        classifier_pooling="mean",
        classifier_dropout=0.15,
        reference_compile=False,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        BACKBONE,
        config=config,
        attn_implementation="eager",
    )

    # Smooth inverse-frequency class weights (power 0.35 balances rare & common classes cleanly)
    tr_counts = Counter(tr_labels)
    total_tr = float(len(tr_labels))
    raw_w = np.array([(total_tr / max(1, tr_counts[c])) ** 0.35 for c in range(len(ID2LABEL))], dtype=np.float32)
    raw_w = raw_w / raw_w.mean()
    class_weights = torch.tensor(raw_w, dtype=torch.float32, device=device)
    print(f"[train] Class weights: {[round(float(x), 3) for x in raw_w]}", flush=True)

    eff_batch = PER_GPU_BATCH * max(1, n_gpus)
    grad_accum = 2 if n_gpus <= 1 else 1
    collate = make_collate_fn(tokenizer, MAX_LENGTH)
    tr_loader = DataLoader(
        TextClsDataset(tr_texts, tr_labels),
        batch_size=eff_batch,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        TextClsDataset(val_texts, val_labels),
        batch_size=eff_batch * 2,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        collate_fn=collate,
    )

    model.to(device)
    if n_gpus > 1:
        model = nn.DataParallel(model)

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = math.ceil(len(tr_loader) / grad_accum) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_f1 = -1.0
    best_state_path = TMP_DIR / "best_model.pt"
    best_val_preds: np.ndarray | None = None
    history: list[dict] = []

    print(
        f"[train] Starting {EPOCHS} epochs | eff_batch={eff_batch} grad_accum={grad_accum} total_steps={total_steps}",
        flush=True,
    )

    for epoch in range(1, EPOCHS + 1):
        t_ep = time.monotonic()
        model.train()
        running_loss = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)

        for step, (input_ids, attention_mask, lbls) in enumerate(tr_loader, start=1):
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = attention_mask.to(device, non_blocking=True)
            lbls = lbls.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = criterion(logits, lbls) / grad_accum

            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * grad_accum
            n_batches += 1

            if step % grad_accum == 0 or step == len(tr_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale() >= old_scale:
                    scheduler.step()

            if step % 200 == 0 or step == len(tr_loader):
                print(
                    f"[train] Ep {epoch}/{EPOCHS} step {step}/{len(tr_loader)} "
                    f"loss={running_loss / n_batches:.4f} lr={scheduler.get_last_lr()[0]:.2e}",
                    flush=True,
                )

        y_true, y_pred = evaluate(model, val_loader, device)
        acc = float(accuracy_score(y_true, y_pred))
        f1_mac = float(f1_score(y_true, y_pred, average="macro"))
        f1_w = float(f1_score(y_true, y_pred, average="weighted"))
        ep_sec = time.monotonic() - t_ep

        ep_rec = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, n_batches), 4),
            "val_accuracy": round(acc, 4),
            "val_macro_f1": round(f1_mac, 4),
            "val_weighted_f1": round(f1_w, 4),
            "elapsed_sec": round(ep_sec, 1),
        }
        history.append(ep_rec)
        print(f"[eval] {ep_rec}", flush=True)

        if f1_mac > best_f1:
            best_f1 = f1_mac
            best_val_preds = y_pred
            raw_mod = model.module if isinstance(model, nn.DataParallel) else model
            torch.save(raw_mod.state_dict(), best_state_path)

    # Reload best weights & compute full numeric report (strictly zero sample text)
    raw_mod = model.module if isinstance(model, nn.DataParallel) else model
    raw_mod.load_state_dict(torch.load(best_state_path, map_location=device))
    y_true, y_pred = evaluate(raw_mod, val_loader, device)
    best_val_preds = y_pred

    target_names = [ID2LABEL[i] for i in range(len(ID2LABEL))]
    report_dict = classification_report(
        y_true, y_pred, target_names=target_names, output_dict=True, zero_division=0
    )
    print(
        classification_report(
            y_true, y_pred, target_names=target_names, digits=4, zero_division=0
        ),
        flush=True,
    )

    # Separate domain accuracy/F1 (Galgame vs WRIME everyday Japanese)
    domain_metrics: dict[str, dict] = {}
    val_dom_arr = np.array(val_domains)
    for dom in ("galgame", "wrime"):
        mask = val_dom_arr == dom
        if mask.any():
            domain_metrics[dom] = {
                "samples": int(mask.sum()),
                "accuracy": round(float(accuracy_score(y_true[mask], y_pred[mask])), 4),
                "macro_f1": round(float(f1_score(y_true[mask], y_pred[mask], average="macro", zero_division=0)), 4),
                "weighted_f1": round(float(f1_score(y_true[mask], y_pred[mask], average="weighted", zero_division=0)), 4),
            }
    print(f"[eval] Domain metrics: {domain_metrics}", flush=True)

    # Export ONNX + INT8 + verify multi-length parity
    onnx_stats, fixed_seq_len = export_and_verify_onnx(raw_mod, tokenizer, val_texts, val_labels, best_val_preds)

    # Save tokenizer.json & metadata JSONs to /kaggle/working/
    tok_tmp = TMP_DIR / "tok"
    tokenizer.save_pretrained(str(tok_tmp))
    tok_json = tok_tmp / "tokenizer.json"
    assert tok_json.exists(), "tokenizer.json not generated!"
    shutil.copy2(tok_json, OUT_DIR / "tokenizer.json")

    labels_meta = {
        "backbone": BACKBONE,
        "classifier_pooling": "mean",
        "max_length": fixed_seq_len if fixed_seq_len is not None else MAX_LENGTH,
        "fixed_seq_len": fixed_seq_len,
        "pad_token_id": int(tokenizer.pad_token_id),
        "bos_token_id": int(tokenizer.bos_token_id) if tokenizer.bos_token_id is not None else 1,
        "eos_token_id": int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else 2,
        "id2label": {str(k): v for k, v in ID2LABEL.items()},
        "label2id": LABEL2ID,
        "datasets": [
            f"litagin/Galgame_Speech_SER_16kHz ({len(GALGAME_SHARDS)} shards, GPL-3.0 / non-commercial personal use)",
            "ids-cv/wrime (wrime-ver2.tsv)",
        ],
    }
    (OUT_DIR / "labels.json").write_text(
        json.dumps(labels_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    metrics_meta = {
        "total_samples": len(texts),
        "train_samples": len(tr_texts),
        "val_samples": len(val_texts),
        "best_val_macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "best_val_weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
        "best_val_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "domain_metrics": domain_metrics,
        "per_class": {
            k: {m: round(float(v), 4) for m, v in report_dict[k].items()}
            for k in target_names
        },
        "history": history,
        "onnx": onnx_stats,
        "total_elapsed_sec": round(time.monotonic() - t_start, 1),
    }
    (OUT_DIR / "metrics.json").write_text(
        json.dumps(metrics_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(
        f"[done] Artifacts ready in {OUT_DIR}: {[p.name for p in sorted(OUT_DIR.iterdir())]} "
        f"in {metrics_meta['total_elapsed_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
