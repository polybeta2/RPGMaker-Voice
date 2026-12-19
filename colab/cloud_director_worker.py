"""Universal Multi-GPU Scene Director + Emotion Worker (Kaggle T4x2 / Colab / Local GPU).

Runs our distilled Japanese RPG Scene Director SLM (base model + LoRA adapter) across all
available GPUs in parallel (2x Tesla T4 data-parallel on Kaggle, L4/A100 on Colab, or local
NVIDIA GPU with auto 4-bit NF4 fallback on <10 GB VRAM).

Backends (`director_config.json` -> `backend`):
  - `auto` / `llama` (default on Linux CUDA GPUs): Merges base + LoRA once into GGUF
    (`Q6_K` by default — virtually lossless NSFW/SFW F1 with 2.9x-3.3x speedup on T4x2),
    launches 1 `llama-server` per GPU with continuous batching + FlashAttention + Q8 KV +
    System Prompt prefix caching + two-pass length-bucketed context (6,144/slot for ~97%
    normal scenes, 12,288/slot for ultra-long & multi-window scenes) + shared dynamic queue.
  - `hf`: Native HuggingFace Transformers FP16/BF16 (or 4-bit NF4 on <10.5 GB VRAM) worker
    with automatic fallback if llama.cpp CUDA binaries cannot run.

Inputs (auto-discovered under `/kaggle/input/` or passed via CLI flags):
  - `director_payload.json.gz` : canonical deduplicated scenes + optional `emotion_lines`
  - `director_config.json`     : `base_model`, `adapter_ref`, `backend`, `gguf_quant`, etc.
  - Optional `adapter/` folder : local/bundled LoRA weights (if `adapter_ref` is not a HF/HTTP ref)
  - Optional `universal_style_ja/` folder : ONNX emotion model (auto multi-GPU CUDA accelerated)

Outputs (`--out-dir`, default `/kaggle/working` on Kaggle):
  - `director_part_*.json.gz`  : progressive checkpoint results (`scenes` + optional `emotion_probs`)
  - `director_summary.json`    : numeric timing, throughput & validity summary.

STRICT ZERO-TEXT LOGGING: Never prints raw dialogue or beat text to stdout/logs.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import gzip
import inspect
import json
import os
import platform
import queue
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Any

T_START = time.time()
TMP_DIR = Path("/tmp/rpgv_cloud_director")
TMP_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_LLAMA_TAG = "b13494"
DEFAULT_LLAMA_BIN_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/{DEFAULT_LLAMA_TAG}/"
    f"llama-{DEFAULT_LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
)
DEFAULT_LLAMA_CUDART_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/{DEFAULT_LLAMA_TAG}/"
    f"cudart-llama-{DEFAULT_LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
)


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
            if p.is_file():
                return p
            if p.is_dir():
                inner = next((c for c in p.rglob("*") if c.is_file()), None)
                if inner is not None:
                    return inner
    return None


def _ensure_deps(base_model: str, has_emotion_onnx: bool = False, need_gguf: bool = False) -> None:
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

    if need_gguf:
        for pkg in ("gguf", "sentencepiece", "protobuf"):
            try:
                __import__(pkg)
            except Exception:
                need.append(pkg)

    if need:
        cmd = [sys.executable, "-m", "pip", "install", "-q", "--upgrade", "--upgrade-strategy", "only-if-needed", *need]
        print(f"[director-setup] Installing/upgrading: {need}", flush=True)
        subprocess.check_call(cmd)

    # Guard against stale pre-installed torchao (e.g. Kaggle torchao 0.10.0) that crashes peft.dispatch_torchao
    try:
        import importlib.metadata as _ilm

        tao_ver = _ilm.version("torchao")
        parts = [int(x) for x in re.findall(r"\d+", tao_ver)[:2]]
        if len(parts) >= 2 and (parts[0], parts[1]) < (0, 16):
            print(f"[director-setup] Removing incompatible pre-installed torchao=={tao_ver}", flush=True)
            subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
    except Exception:
        pass

    if has_emotion_onnx:
        # Prefer GPU-accelerated onnxruntime-gpu on CUDA hosts (~7x-14x faster than CPU)
        has_cuda_ort = False
        try:
            import onnxruntime as ort

            has_cuda_ort = "CUDAExecutionProvider" in ort.get_available_providers()
        except Exception:
            pass
        if not has_cuda_ort:
            try:
                import torch

                if torch.cuda.is_available():
                    subprocess.check_call(
                        [sys.executable, "-m", "pip", "install", "-q", "onnxruntime-gpu", "tokenizers"],
                        timeout=240,
                    )
                    has_cuda_ort = True
            except Exception:
                pass
        if not has_cuda_ort:
            try:
                __import__("onnxruntime")
                __import__("tokenizers")
            except Exception:
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "onnxruntime", "tokenizers"], timeout=180)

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


def _adaptive_max_new(n_lines: int, cap: int = 2048) -> int:
    """Right-size output token cap by scene length so short scenes cannot waste tokens on loops."""
    return min(cap, max(384, int(n_lines) * 32 + 256))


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


def _safe_extract_tar(tf: tarfile.TarFile, dest: Path) -> None:
    """Safely extract a tar archive, preventing path traversal and special files."""
    if "filter" in inspect.signature(tf.extractall).parameters:
        tf.extractall(path=dest, filter="data")
        return
    dest_resolved = dest.resolve()
    safe_members: list[tarfile.TarInfo] = []
    for m in tf.getmembers():
        if m.issym() or m.islnk() or m.isdev() or m.isfifo() or not (m.isfile() or m.isdir()):
            raise ValueError(f"Unsafe archive member type: {m.name}")
        if m.linkname:
            raise ValueError(f"Unsafe archive link target on member: {m.name}")
        mp = Path(m.name)
        pp = PurePosixPath(m.name)
        if mp.is_absolute() or pp.is_absolute() or ".." in mp.parts or ".." in pp.parts:
            raise ValueError(f"Unsafe archive member path: {m.name}")
        target = (dest_resolved / m.name).resolve()
        if not target.is_relative_to(dest_resolved):
            raise ValueError(f"Archive member escapes destination: {m.name}")
        safe_members.append(m)
    tf.extractall(path=dest, members=safe_members)


def _write_json_gz_atomic(out_p: Path, payload: dict[str, Any], compresslevel: int = 6) -> None:
    """Atomically write a gzipped JSON file via sibling `.tmp` + `os.replace`."""
    tmp_p = out_p.with_name(f"{out_p.name}.tmp")
    try:
        with gzip.open(tmp_p, "wt", encoding="utf-8", compresslevel=compresslevel) as f:
            json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
        os.replace(tmp_p, out_p)
    except Exception:
        tmp_p.unlink(missing_ok=True)
        raise


def _write_json_atomic(out_p: Path, payload: Any, *, indent: int | None = None) -> None:
    """Atomically write a JSON file via sibling `.tmp` + `os.replace`."""
    tmp_p = out_p.with_name(f"{out_p.name}.tmp")
    try:
        tmp_p.write_text(json.dumps(payload, indent=indent, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_p, out_p)
    except Exception:
        tmp_p.unlink(missing_ok=True)
        raise


def _resolve_adapter_url(adapter_ref: str) -> str:
    """If `adapter_ref` is an HTTP(S) .tar.gz URL (e.g. GitHub Release), download & extract once into TMP_DIR."""
    ref = (adapter_ref or "").strip()
    if not ref.startswith(("http://", "https://")):
        return ref
    dst = TMP_DIR / "downloaded_adapter"
    if (dst / "adapter_config.json").exists():
        return str(dst)

    dst.mkdir(parents=True, exist_ok=True)
    tgz = TMP_DIR / "downloaded_adapter.tar.gz"
    print(f"[cloud-director] Downloading LoRA archive from {ref} ...", flush=True)
    t0 = time.monotonic()
    urllib.request.urlretrieve(ref, str(tgz))
    with tarfile.open(tgz, "r:gz") as tf:
        _safe_extract_tar(tf, dst)
    tgz.unlink(missing_ok=True)
    print(f"[cloud-director] Extracted LoRA archive in {time.monotonic() - t0:.1f}s", flush=True)
    if not (dst / "adapter_config.json").exists():
        nested = next(dst.rglob("adapter_config.json"), None)
        if nested is not None:
            return str(nested.parent)
    return str(dst)


# ---------------------------------------------------------------------------
# Fast Multi-GPU llama.cpp Continuous-Batching Backend (~3x faster on T4x2)
# ---------------------------------------------------------------------------

def _prepare_llama_cpp_and_gguf(base_model: str, adapter_ref: str, gguf_quant: str) -> tuple[Path, Path]:
    """Download prebuilt llama.cpp CUDA binaries, merge base + LoRA on CPU, and quantize GGUF."""
    bin_root = TMP_DIR / "llama_bin"
    bin_root.mkdir(parents=True, exist_ok=True)
    srv = next(bin_root.rglob("llama-server"), None)
    if srv is None:
        t0 = time.monotonic()
        for url, name in [(DEFAULT_LLAMA_BIN_URL, "llama.tar.gz"), (DEFAULT_LLAMA_CUDART_URL, "cudart.tar.gz")]:
            p = TMP_DIR / name
            urllib.request.urlretrieve(url, str(p))
            with tarfile.open(p, "r:gz") as tf:
                _safe_extract_tar(tf, bin_root)
            p.unlink(missing_ok=True)
        srv = next(bin_root.rglob("llama-server"), None)
        if srv is None:
            raise FileNotFoundError("llama-server missing from downloaded archive")
        bin_dir = srv.parent
        for so in bin_root.rglob("*.so*"):
            if so.parent != bin_dir:
                dst = bin_dir / so.name
                if not dst.exists():
                    try:
                        os.symlink(so, dst)
                    except Exception:
                        pass
        print(f"[llama-setup] CUDA binaries ready in {time.monotonic() - t0:.1f}s", flush=True)
    else:
        bin_dir = srv.parent

    # Check if a pre-built GGUF was bundled in /kaggle/input or already exists in TMP_DIR
    q_norm = gguf_quant.strip().upper() or "Q6_K"
    gguf_dst = TMP_DIR / f"director_{q_norm.lower()}.gguf"
    if gguf_dst.exists():
        return bin_dir, gguf_dst
    bundled_gguf = _find_input_file(f"*{q_norm.lower()}*.gguf") or _find_input_file("*.gguf")
    if bundled_gguf and bundled_gguf.exists():
        print(f"[llama-setup] Using bundled GGUF: {bundled_gguf.name}", flush=True)
        return bin_dir, bundled_gguf

    # Clone converter (shallow)
    repo_dir = TMP_DIR / "llama_repo"
    if not (repo_dir / "convert_hf_to_gguf.py").exists():
        t0 = time.monotonic()
        subprocess.check_call(
            ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(repo_dir)],
            timeout=180,
        )
        print(f"[llama-setup] Cloned converter in {time.monotonic() - t0:.1f}s", flush=True)

    # Merge base + LoRA on CPU in FP16
    import torch
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    merged_dir = TMP_DIR / "merged_fp16"
    t0 = time.monotonic()
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(base_model, trust_remote_code=True)
    is_vlm = any("ConditionalGeneration" in str(a) for a in (getattr(cfg, "architectures", None) or []))
    kw: dict[str, Any] = {"trust_remote_code": True, "torch_dtype": torch.float16, "device_map": "cpu"}
    if is_vlm:
        try:
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(base_model, **kw)
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(base_model, **kw)
    else:
        model = AutoModelForCausalLM.from_pretrained(base_model, **kw)
    if adapter_ref:
        resolved = _resolve_adapter_url(adapter_ref)
        model = PeftModel.from_pretrained(model, resolved).merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(merged_dir), safe_serialization=True)
    tok.save_pretrained(str(merged_dir))
    del model
    gc.collect()
    print(f"[llama-setup] Merged FP16 model saved in {time.monotonic() - t0:.1f}s", flush=True)

    # Convert merged HF -> F16 GGUF -> Target Quant (deleting intermediates immediately!)
    f16_gguf = TMP_DIR / "director_f16.gguf"
    t0 = time.monotonic()
    subprocess.check_call(
        [
            sys.executable,
            str(repo_dir / "convert_hf_to_gguf.py"),
            str(merged_dir),
            "--outfile",
            str(f16_gguf),
            "--outtype",
            "f16",
        ],
        timeout=300,
    )
    print(f"[llama-setup] Converted F16 GGUF ({f16_gguf.stat().st_size / 1e9:.2f}GB) in {time.monotonic() - t0:.1f}s", flush=True)
    shutil.rmtree(merged_dir, ignore_errors=True)

    if q_norm == "F16":
        f16_gguf.replace(gguf_dst)
        return bin_dir, gguf_dst

    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    t0 = time.monotonic()
    subprocess.check_call(
        [str(bin_dir / "llama-quantize"), str(f16_gguf), str(gguf_dst), q_norm, str(os.cpu_count() or 4)],
        env=env,
        timeout=360,
    )
    print(f"[llama-setup] Quantized {q_norm} ({gguf_dst.stat().st_size / 1e9:.2f}GB) in {time.monotonic() - t0:.1f}s", flush=True)
    f16_gguf.unlink(missing_ok=True)
    return bin_dir, gguf_dst


class _LlamaServerPool:
    """Manages `n_gpus` independent CUDA llama-server processes with clean lifecycle."""

    def __init__(
        self,
        bin_dir: Path,
        gguf_path: Path,
        *,
        n_gpus: int,
        n_parallel: int,
        ctx_size: int,
        base_port: int = 18200,
        kv_quant: str = "q8_0",
        tag: str = "pass1",
    ) -> None:
        self.bin_dir = bin_dir
        self.gguf_path = gguf_path
        self.n_gpus = n_gpus
        self.n_parallel = n_parallel
        self.ctx_size = ctx_size
        self.ports = [base_port + gi for gi in range(n_gpus)]
        self.kv_quant = kv_quant
        self.tag = tag
        self.procs: list[subprocess.Popen[Any]] = []
        self.log_fs: list[Any] = []

    def __enter__(self) -> "_LlamaServerPool":
        t0 = time.monotonic()
        for gi, port in enumerate(self.ports):
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(gi)
            env["LD_LIBRARY_PATH"] = f"{self.bin_dir}:{env.get('LD_LIBRARY_PATH', '')}"
            cmd = [
                str(self.bin_dir / "llama-server"),
                "-m", str(self.gguf_path),
                "-ngl", "99",
                "-c", str(self.ctx_size),
                "-np", str(self.n_parallel),
                "-fa", "on",
                "-ctk", self.kv_quant,
                "-ctv", self.kv_quant,
                "-b", "4096",
                "-ub", "1024",
                "--cache-reuse", "256",
                "--host", "127.0.0.1",
                "--port", str(port),
                "--reasoning-budget", "0",
            ]
            lf = (TMP_DIR / f"llama_{self.tag}_g{gi}.log").open("w", encoding="utf-8")
            self.log_fs.append(lf)
            self.procs.append(subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT))

        ready = [False] * self.n_gpus
        deadline = time.monotonic() + 240.0
        while time.monotonic() < deadline and not all(ready):
            for gi, (p, port) in enumerate(zip(self.procs, self.ports)):
                if ready[gi]:
                    continue
                if p.poll() is not None:
                    self.__exit__(None, None, None)
                    lp = TMP_DIR / f"llama_{self.tag}_g{gi}.log"
                    tail = lp.read_text(encoding="utf-8", errors="replace")[-800:] if lp.exists() else ""
                    raise RuntimeError(f"llama-server g{gi} exited early rc={p.returncode}: {tail}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                        if r.status == 200:
                            ready[gi] = True
                except Exception:
                    pass
            if not all(ready):
                time.sleep(0.5)
        if not all(ready):
            self.__exit__(None, None, None)
            raise TimeoutError(f"llama-server pool ({self.tag}) failed health check within 240s")
        print(
            f"[llama-pool:{self.tag}] {self.n_gpus} GPU(s) ready in {time.monotonic() - t0:.1f}s "
            f"(np={self.n_parallel}/gpu, ctx={self.ctx_size}/gpu, slot={self.ctx_size // self.n_parallel} tok)",
            flush=True,
        )
        return self

    def __exit__(self, *args: Any) -> None:
        for p in self.procs:
            if p.poll() is None:
                p.terminate()
        for p in self.procs:
            try:
                p.wait(timeout=8)
            except Exception:
                p.kill()
        for lf in self.log_fs:
            try:
                lf.close()
            except Exception:
                pass
        self.procs.clear()
        self.log_fs.clear()

    def complete(
        self,
        port: int,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        *,
        timeout_sec: float = 600.0,
    ) -> tuple[dict[str, Any] | None, int, str]:
        body = json.dumps(
            {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.0,
                "max_tokens": int(max_tokens),
                "cache_prompt": True,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw_txt = data["choices"][0]["message"].get("content") or ""
            ctoks = int((data.get("usage") or {}).get("completion_tokens") or 0)
            return _extract_json_obj(raw_txt), ctoks, ""
        except urllib.error.HTTPError as he:
            err_body = he.read().decode("utf-8", errors="replace")[:200]
            if he.code == 400 and "exceed_context_size_error" in err_body:
                return None, 0, "exceed_ctx"
            return None, 0, f"HTTP_{he.code}"
        except Exception as exc:
            return None, 0, type(exc).__name__


def _run_llama_director(
    payload_path: Path,
    cfg: dict[str, Any],
    out_dir: Path,
    *,
    n_gpus: int,
) -> list[dict[str, Any]]:
    """Run all canonical scenes across `n_gpus` via two-pass length-bucketed llama-server pools."""
    payload = _load_json_auto(payload_path)
    system_prompt = str(payload["system_prompt"])
    all_scenes = list(payload.get("canonical_scenes") or [])

    base_model = str(cfg["base_model"])
    adapter_ref = str(cfg.get("adapter_ref") or "")
    gguf_quant = str(cfg.get("gguf_quant") or "Q6_K").strip().upper()
    max_new_cap = int(cfg.get("max_new_tokens") or 2048)
    checkpoint_scenes = max(50, int(cfg.get("checkpoint_scenes") or 400))
    max_runtime_sec = float(cfg.get("max_runtime_sec") or 39600)
    np_pass1 = max(2, int(cfg.get("llama_np") or 16))
    ctx_pass1 = max(np_pass1 * 4096, int(cfg.get("llama_ctx") or (np_pass1 * 6144)))
    long_char_thresh = int(cfg.get("long_char_threshold") or 5200)
    model_used_label = str(cfg.get("model_used_label") or f"slm:{Path(adapter_ref).name or base_model}:{gguf_quant}")

    bin_dir, gguf_path = _prepare_llama_cpp_and_gguf(base_model, adapter_ref, gguf_quant)

    single_scenes = [sc for sc in all_scenes if len(sc.get("windows") or []) == 1]
    multi_scenes = [sc for sc in all_scenes if len(sc.get("windows") or []) > 1]

    normal_single = [
        sc for sc in single_scenes if len((sc["windows"][0].get("user_prompt") or "")) <= long_char_thresh
    ]
    long_single = [
        sc for sc in single_scenes if len((sc["windows"][0].get("user_prompt") or "")) > long_char_thresh
    ]
    # Longest-first ordering eliminates tail stragglers!
    normal_single.sort(key=lambda sc: -len(sc["windows"][0].get("user_prompt") or ""))
    long_single.sort(key=lambda sc: -len(sc["windows"][0].get("user_prompt") or ""))

    print(
        f"[llama-director] Plan: total={len(all_scenes)} scenes "
        f"(pass1_normal={len(normal_single)}, pass2_long={len(long_single)}, pass2_multi={len(multi_scenes)}) "
        f"| quant={gguf_quant} gpus={n_gpus}",
        flush=True,
    )

    t0 = time.monotonic()
    completed_buf: list[dict[str, Any]] = []
    part_idx = 0
    total_done = 0
    total_ok = 0
    total_fail = 0
    total_gen_tokens = 0
    overflow_retries: list[dict[str, Any]] = []
    stopped_early = False

    def _flush_part() -> None:
        nonlocal part_idx, completed_buf
        if not completed_buf:
            return
        out_p = out_dir / f"director_part_llama_{part_idx:04d}.json.gz"
        _write_json_gz_atomic(
            out_p,
            {
                "schema_version": 1,
                "model_used": model_used_label,
                "backend": f"llama.cpp:{gguf_quant}",
                "scenes": completed_buf,
            },
            compresslevel=6,
        )
        part_idx += 1
        completed_buf = []

    def _run_single_pass(
        scenes_list: list[dict[str, Any]],
        *,
        np_per_gpu: int,
        ctx_per_gpu: int,
        tag: str,
        base_port: int,
        defer_ctx_overflow: bool,
    ) -> None:
        nonlocal total_done, total_ok, total_fail, total_gen_tokens, stopped_early
        if not scenes_list or stopped_early:
            return

        work_q: queue.Queue[dict[str, Any] | None] = queue.Queue()
        for sc in scenes_list:
            work_q.put(sc)
        res_q: queue.Queue[tuple[dict[str, Any], dict[str, Any] | None, int, str]] = queue.Queue()

        with _LlamaServerPool(
            bin_dir,
            gguf_path,
            n_gpus=n_gpus,
            n_parallel=np_per_gpu,
            ctx_size=ctx_per_gpu,
            base_port=base_port,
            tag=tag,
        ) as pool:
            # Warmup shortest scene once per GPU to populate system-prompt KV prefix cache
            warm_sc = scenes_list[-1]
            for port in pool.ports:
                pool.complete(port, system_prompt, warm_sc["windows"][0]["user_prompt"], 16, timeout_sec=60.0)

            stop_flag = [False]

            def _worker(port: int) -> None:
                while not stop_flag[0]:
                    try:
                        sc = work_q.get_nowait()
                    except queue.Empty:
                        return
                    if time.time() - T_START >= max_runtime_sec:
                        stop_flag[0] = True
                        work_q.task_done()
                        return
                    ctoks = 0
                    obj: dict[str, Any] | None = None
                    err = ""
                    try:
                        w0 = sc["windows"][0]
                        mnew = _adaptive_max_new(
                            int(sc.get("n_lines") or len(w0.get("line_ids") or [])), cap=max_new_cap
                        )
                        obj, ctoks, err = pool.complete(port, system_prompt, w0["user_prompt"], mnew, timeout_sec=600.0)
                        # Single fast retry on transient error (not exceed_ctx)
                        if (obj is None or not obj.get("beats")) and err != "exceed_ctx":
                            obj2, ctoks2, err2 = pool.complete(
                                port, system_prompt, w0["user_prompt"], min(max_new_cap, mnew + 256), timeout_sec=600.0
                            )
                            ctoks += ctoks2
                            if isinstance(obj2, dict) and obj2.get("beats"):
                                obj, err = obj2, ""
                            else:
                                err = err2 or err
                    except Exception as exc:
                        obj = None
                        err = f"worker_exc:{type(exc).__name__}:{str(exc)[:160]}"
                    finally:
                        res_q.put((sc, obj, ctoks, err))
                        work_q.task_done()

            threads_total = n_gpus * np_per_gpu
            ex = concurrent.futures.ThreadPoolExecutor(max_workers=threads_total)
            futs: list[concurrent.futures.Future[None]] = []
            try:
                for gi, port in enumerate(pool.ports):
                    for _ in range(np_per_gpu):
                        futs.append(ex.submit(_worker, port))

                expected = len(scenes_list)
                received = 0
                last_log = time.monotonic()
                while received < expected:
                    if stop_flag[0] and all(f.done() for f in futs) and res_q.empty():
                        stopped_early = True
                        break
                    try:
                        sc, obj, ctoks, err = res_q.get(timeout=2.0)
                    except queue.Empty:
                        if all(f.done() for f in futs) and res_q.empty():
                            break
                        continue
                    received += 1
                    total_gen_tokens += ctoks

                    if err == "exceed_ctx" and defer_ctx_overflow:
                        overflow_retries.append(sc)
                        continue

                    w0 = sc["windows"][0]
                    ok = isinstance(obj, dict) and bool(obj.get("beats"))
                    if ok:
                        total_ok += 1
                    else:
                        total_fail += 1
                    total_done += 1
                    win_entry: dict[str, Any] = {
                        "window_idx": 0,
                        "alias_to_spk": w0["alias_to_spk"],
                        "line_ids": w0["line_ids"],
                        "raw_json": obj if ok else None,
                    }
                    if not ok and err:
                        win_entry["error"] = err
                    completed_buf.append({
                        "scene_key": sc["scene_key"],
                        "source_file": sc["source_file"],
                        "event_id": sc["event_id"],
                        "page_index": sc["page_index"],
                        "windows": [win_entry],
                    })
                    if len(completed_buf) >= checkpoint_scenes:
                        _flush_part()
                    now = time.monotonic()
                    if now - last_log >= 30.0 or total_done == len(all_scenes):
                        last_log = now
                        dt = max(0.1, now - t0)
                        rate = total_done / dt
                        tok_rate = total_gen_tokens / dt
                        rem_min = max(0.0, (len(all_scenes) - total_done) / max(1e-6, rate) / 60.0)
                        print(
                            f"[llama:{tag}] scenes={total_done}/{len(all_scenes)} ok={total_ok} fail={total_fail} "
                            f"({100.0 * total_ok / max(1, total_done):.1f}%) | "
                            f"rate={rate:.3f} sc/s ({tok_rate:.1f} tok/s) | ETA={rem_min:.1f}m",
                            flush=True,
                        )
                        try:
                            _write_json_atomic(
                                out_dir / "director_progress.json",
                                {
                                    "stage": tag,
                                    "scenes_done": total_done,
                                    "scenes_total": len(all_scenes),
                                    "scenes_ok": total_ok,
                                    "scenes_failed": total_fail,
                                    "gen_tokens": total_gen_tokens,
                                    "elapsed_sec": round(dt, 1),
                                    "scenes_per_sec": round(rate, 3),
                                    "tok_per_sec": round(tok_rate, 1),
                                    "eta_min": round(rem_min, 1),
                                    "updated_epoch": round(time.time(), 1),
                                },
                            )
                        except Exception:
                            pass
                if not stopped_early and received < expected:
                    print(
                        f"[llama:{tag}] WARNING: received {received}/{expected} scenes before workers exited",
                        flush=True,
                    )
            finally:
                ex.shutdown(wait=True)
                fut_errors: list[str] = []
                for f in futs:
                    if f.done():
                        exc = f.exception()
                        if exc is not None:
                            fut_errors.append(f"{type(exc).__name__}: {exc}")
                if fut_errors:
                    print(
                        f"[llama:{tag}] WARNING: {len(fut_errors)} worker future exception(s): {fut_errors[:3]}",
                        flush=True,
                    )

    # Pass 1: High-concurrency 6,144-tok/slot pass over ~97% normal single-window scenes
    _run_single_pass(
        normal_single,
        np_per_gpu=np_pass1,
        ctx_per_gpu=ctx_pass1,
        tag="pass1",
        base_port=18200,
        defer_ctx_overflow=True,
    )

    # Pass 2: 12,288-tok/slot pass over ultra-long single scenes + overflow retries + wave-batched multi-window scenes
    pass2_singles = list(long_single) + list(overflow_retries)
    pass2_singles.sort(key=lambda sc: -len(sc["windows"][0].get("user_prompt") or ""))
    if (pass2_singles or multi_scenes) and not stopped_early:
        np_p2 = max(2, min(6, np_pass1))
        ctx_p2 = np_p2 * 12288
        if pass2_singles:
            _run_single_pass(
                pass2_singles,
                np_per_gpu=np_p2,
                ctx_per_gpu=ctx_p2,
                tag="pass2_long",
                base_port=18220,
                defer_ctx_overflow=False,
            )

        # Wave-batched multi-window scenes (all scenes' window 0 in parallel, then window 1 with PREV_MOOD, etc.)
        if multi_scenes and not stopped_early:
            with _LlamaServerPool(
                bin_dir,
                gguf_path,
                n_gpus=n_gpus,
                n_parallel=np_p2,
                ctx_size=ctx_p2,
                base_port=18240,
                tag="pass2_multi",
            ) as pool:
                max_waves = max(len(sc["windows"]) for sc in multi_scenes)
                rolling_by_key: dict[str, str] = {sc["scene_key"]: "" for sc in multi_scenes}
                w_out_by_key: dict[str, list[dict[str, Any]]] = {sc["scene_key"]: [] for sc in multi_scenes}
                ok_by_key: dict[str, bool] = {sc["scene_key"]: True for sc in multi_scenes}

                for wi in range(max_waves):
                    if time.time() - T_START >= max_runtime_sec:
                        stopped_early = True
                        break
                    wave_scs = [sc for sc in multi_scenes if wi < len(sc["windows"])]
                    if not wave_scs:
                        continue

                    def _run_wave_item(
                        idx_sc: tuple[int, dict[str, Any]],
                    ) -> tuple[dict[str, Any], dict[str, Any] | None, int, str]:
                        idx, sc = idx_sc
                        ctoks = 0
                        try:
                            port = pool.ports[idx % len(pool.ports)]
                            w = sc["windows"][wi]
                            prompt = _inject_prev_mood(w["user_prompt"], rolling_by_key[sc["scene_key"]])
                            mnew = _adaptive_max_new(len(w.get("line_ids") or []), cap=max_new_cap)
                            obj, ctoks, err = pool.complete(port, system_prompt, prompt, mnew, timeout_sec=600.0)
                            if not (isinstance(obj, dict) and obj.get("beats")):
                                obj2, ctoks2, err2 = pool.complete(
                                    port, system_prompt, prompt, max_new_cap, timeout_sec=600.0
                                )
                                ctoks += ctoks2
                                if isinstance(obj2, dict) and obj2.get("beats"):
                                    obj, err = obj2, ""
                                else:
                                    err = err2 or err
                            return sc, obj, ctoks, err
                        except Exception as exc:
                            return sc, None, ctoks, f"wave_exc:{type(exc).__name__}:{str(exc)[:160]}"

                    with concurrent.futures.ThreadPoolExecutor(max_workers=n_gpus * np_p2) as ex:
                        fut_to_sc = {
                            ex.submit(_run_wave_item, pair): pair[1] for pair in enumerate(wave_scs)
                        }
                        for fut in concurrent.futures.as_completed(fut_to_sc):
                            sc_fallback = fut_to_sc[fut]
                            try:
                                sc, obj, ctoks, err = fut.result()
                            except Exception as exc:
                                sc, obj, ctoks, err = (
                                    sc_fallback,
                                    None,
                                    0,
                                    f"wave_fut_exc:{type(exc).__name__}:{str(exc)[:160]}",
                                )
                            total_gen_tokens += ctoks
                            skey = sc["scene_key"]
                            w = sc["windows"][wi]
                            ok = isinstance(obj, dict) and bool(obj.get("beats"))
                            if ok:
                                rolling_by_key[skey] = _rolling_summary_from_obj(obj)
                            else:
                                ok_by_key[skey] = False
                            w_entry: dict[str, Any] = {
                                "window_idx": w["window_idx"],
                                "alias_to_spk": w["alias_to_spk"],
                                "line_ids": w["line_ids"],
                                "raw_json": obj if ok else None,
                            }
                            if not ok and err:
                                w_entry["error"] = err
                            w_out_by_key[skey].append(w_entry)

                for sc in multi_scenes:
                    skey = sc["scene_key"]
                    if not w_out_by_key[skey]:
                        continue
                    if ok_by_key[skey]:
                        total_ok += 1
                    else:
                        total_fail += 1
                    total_done += 1
                    completed_buf.append({
                        "scene_key": skey,
                        "source_file": sc["source_file"],
                        "event_id": sc["event_id"],
                        "page_index": sc["page_index"],
                        "windows": w_out_by_key[skey],
                    })
                    if len(completed_buf) >= checkpoint_scenes:
                        _flush_part()

    _flush_part()
    elapsed = max(0.1, time.monotonic() - t0)
    stats = {
        "backend": f"llama.cpp:{gguf_quant}",
        "n_gpus": n_gpus,
        "scenes_assigned": len(all_scenes),
        "scenes_done": total_done,
        "scenes_ok": total_ok,
        "scenes_failed": total_fail,
        "gen_tokens": total_gen_tokens,
        "elapsed_sec": round(elapsed, 2),
        "scenes_per_sec": round(total_done / elapsed, 3),
        "tok_per_sec": round(total_gen_tokens / elapsed, 1),
        "overflow_retried": len(overflow_retries),
        "stopped_early": stopped_early,
    }
    print(f"[llama-director] FINISHED: {json.dumps(stats)}", flush=True)
    return [stats]


# ---------------------------------------------------------------------------
# HuggingFace Transformers Fallback Backend (works on any GPU / Windows / Colab)
# ---------------------------------------------------------------------------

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

    def _generate_batch(user_prompts: list[str], mnew: int = max_new_tokens) -> tuple[list[dict[str, Any] | None], int]:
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
                max_new_tokens=mnew,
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
    total_fail = 0
    total_gen_tokens = 0
    stopped_early = False

    def _flush_part() -> None:
        nonlocal part_idx, completed_buf
        if not completed_buf:
            return
        part_name = f"director_part_g{shard_idx}_{part_idx:03d}.json.gz"
        out_p = out_dir / part_name
        _write_json_gz_atomic(
            out_p,
            {
                "schema_version": 1,
                "model_used": model_used_label,
                "gpu_idx": gpu_idx,
                "scenes": completed_buf,
            },
            compresslevel=6,
        )
        part_idx += 1
        completed_buf = []

    for start in range(0, len(single_win_scenes), batch_size):
        if time.time() - T_START >= max_runtime_sec:
            stopped_early = True
            break
        batch = single_win_scenes[start : start + batch_size]
        prompts = [sc["windows"][0]["user_prompt"] for sc in batch]
        mnew = max(_adaptive_max_new(int(sc.get("n_lines") or 30), cap=max_new_tokens) for sc in batch)
        batch_errs: list[str] = [""] * len(batch)
        try:
            objs, gtoks = _generate_batch(prompts, mnew=mnew)
            total_gen_tokens += gtoks
        except Exception as exc:
            print(
                f"[gpu{gpu_idx}] Batch failed ({type(exc).__name__}: {str(exc)[:160]}), retrying per-scene...",
                flush=True,
            )
            objs = []
            batch_errs = []
            for sc in batch:
                try:
                    sc_mnew = _adaptive_max_new(int(sc.get("n_lines") or 30), cap=max_new_tokens)
                    one_objs, one_toks = _generate_batch([sc["windows"][0]["user_prompt"]], mnew=sc_mnew)
                    total_gen_tokens += one_toks
                    objs.append(one_objs[0])
                    batch_errs.append("")
                except Exception as sc_exc:
                    objs.append(None)
                    batch_errs.append(f"hf_exc:{type(sc_exc).__name__}:{str(sc_exc)[:160]}")

        for sc, obj, err in zip(batch, objs, batch_errs):
            w0 = sc["windows"][0]
            ok = isinstance(obj, dict) and bool(obj.get("beats"))
            if ok:
                total_ok += 1
            else:
                total_fail += 1
            total_done += 1
            win_entry: dict[str, Any] = {
                "window_idx": 0,
                "alias_to_spk": w0["alias_to_spk"],
                "line_ids": w0["line_ids"],
                "raw_json": obj if ok else None,
            }
            if not ok and err:
                win_entry["error"] = err
            completed_buf.append({
                "scene_key": sc["scene_key"],
                "source_file": sc["source_file"],
                "event_id": sc["event_id"],
                "page_index": sc["page_index"],
                "windows": [win_entry],
            })

        if len(completed_buf) >= checkpoint_scenes:
            _flush_part()
        if total_done % 100 < batch_size or total_done == len(single_win_scenes):
            dt = max(0.1, time.monotonic() - t0)
            print(
                f"[gpu{gpu_idx}] scenes={total_done}/{len(my_scenes)} ok={total_ok} fail={total_fail} "
                f"rate={total_done/dt:.2f} sc/s ({total_gen_tokens/dt:.0f} tok/s)",
                flush=True,
            )

    for sc in multi_win_scenes:
        if time.time() - T_START >= max_runtime_sec:
            stopped_early = True
            break
        rolling = ""
        w_out: list[dict[str, Any]] = []
        sc_ok = True
        for w in sc["windows"]:
            prompt = _inject_prev_mood(w["user_prompt"], rolling)
            err = ""
            try:
                objs, gtoks = _generate_batch([prompt], mnew=max_new_tokens)
                total_gen_tokens += gtoks
                obj = objs[0]
            except Exception as exc:
                obj = None
                err = f"hf_exc:{type(exc).__name__}:{str(exc)[:160]}"
            ok = isinstance(obj, dict) and bool(obj.get("beats"))
            if not ok:
                sc_ok = False
            else:
                rolling = _rolling_summary_from_obj(obj)
            w_entry = {
                "window_idx": w["window_idx"],
                "alias_to_spk": w["alias_to_spk"],
                "line_ids": w["line_ids"],
                "raw_json": obj if ok else None,
            }
            if not ok and err:
                w_entry["error"] = err
            w_out.append(w_entry)
        if sc_ok:
            total_ok += 1
        else:
            total_fail += 1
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
        "scenes_failed": total_fail,
        "gen_tokens": total_gen_tokens,
        "elapsed_sec": round(elapsed, 2),
        "scenes_per_sec": round(total_done / elapsed, 3),
        "tok_per_sec": round(total_gen_tokens / elapsed, 1),
        "stopped_early": stopped_early,
    }
    _write_json_atomic(TMP_DIR / f"shard_stats_{shard_idx}.json", shard_stats, indent=2)
    print(f"[gpu{gpu_idx}] FINISHED: {json.dumps(shard_stats)}", flush=True)


# ---------------------------------------------------------------------------
# Multi-GPU CUDA ONNX Emotion Scoring (~2,500+ lines/s on Dual-T4)
# ---------------------------------------------------------------------------

def _score_onnx_chunk(
    model_file: Path,
    tok_file: Path,
    meta: dict[str, Any],
    items: list[list[Any]],
    *,
    gpu_idx: int | None,
) -> dict[str, list[int]]:
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    max_len = int(meta.get("max_length") or 96)
    fixed_seq = meta.get("fixed_seq_len")
    pad_id = int(meta.get("pad_token_id") or 0)

    tok = Tokenizer.from_file(str(tok_file))
    tok.enable_truncation(max_length=max_len)
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = min(4, os.cpu_count() or 4)
    avail = ort.get_available_providers()
    if gpu_idx is not None and "CUDAExecutionProvider" in avail:
        providers: list[Any] = [("CUDAExecutionProvider", {"device_id": int(gpu_idx)}), "CPUExecutionProvider"]
        bs = 256
    else:
        providers = ["CPUExecutionProvider"]
        bs = 128
    sess = ort.InferenceSession(str(model_file), sess_opts, providers=providers)

    probs_out: dict[str, list[int]] = {}
    for i in range(0, len(items), bs):
        chunk = items[i : i + bs]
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
    return probs_out


def _run_cloud_emotion_onnx(payload_path: Path, onnx_dir: Path, out_dir: Path, *, n_gpus: int = 1) -> dict[str, Any] | None:
    """Score `emotion_lines` with ModernBERT-ja-30m ONNX across all CUDA GPUs in parallel."""
    model_file = onnx_dir / "model_int8.onnx"
    tok_file = onnx_dir / "tokenizer.json"
    lbl_file = onnx_dir / "labels.json"
    if not (model_file.exists() and tok_file.exists() and lbl_file.exists()):
        return None

    payload = _load_json_auto(payload_path)
    emo_lines = payload.get("emotion_lines") or []
    if not emo_lines:
        return None

    import onnxruntime as ort

    t0 = time.monotonic()
    meta = json.loads(lbl_file.read_text(encoding="utf-8"))
    id2label = {int(k): v for k, v in (meta.get("id2label") or {}).items()}
    labels = [id2label[i] for i in range(len(id2label))]

    use_cuda = "CUDAExecutionProvider" in ort.get_available_providers() and n_gpus >= 1
    probs_out: dict[str, list[int]] = {}
    if use_cuda and n_gpus > 1 and len(emo_lines) >= 2000:
        shards = [emo_lines[gi::n_gpus] for gi in range(n_gpus)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_gpus) as ex:
            futs = [ex.submit(_score_onnx_chunk, model_file, tok_file, meta, sh, gpu_idx=gi) for gi, sh in enumerate(shards)]
            for fut in futs:
                probs_out.update(fut.result())
    else:
        probs_out = _score_onnx_chunk(model_file, tok_file, meta, emo_lines, gpu_idx=0 if use_cuda else None)

    out_p = out_dir / "director_part_emotion.json.gz"
    _write_json_gz_atomic(
        out_p,
        {
            "schema_version": 1,
            "scenes": [],
            "emotion_labels": labels,
            "emotion_probs": probs_out,
        },
        compresslevel=6,
    )
    elapsed = max(0.1, time.monotonic() - t0)
    res = {
        "emotion_lines_scored": len(probs_out),
        "provider": f"cuda_x{n_gpus}" if use_cuda else "cpu",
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
    cfg.setdefault("backend", "auto")
    cfg.setdefault("gguf_quant", "Q6_K")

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

    req_backend = str(cfg.get("backend") or "auto").strip().lower()
    can_use_llama = (platform.system().lower() == "linux" and platform.machine().lower() in ("x86_64", "amd64"))
    use_llama = (req_backend == "llama") or (req_backend == "auto" and can_use_llama)

    _ensure_deps(str(cfg["base_model"]), has_emotion_onnx=onnx_dir is not None, need_gguf=use_llama)

    import torch

    n_gpus = max(1, torch.cuda.device_count())
    print(
        f"[cloud-director] Starting on {n_gpus} GPU(s) | backend={req_backend} (llama={use_llama}, quant={cfg.get('gguf_quant')}) "
        f"| base={cfg['base_model']} adapter={bool(cfg.get('adapter_ref'))}",
        flush=True,
    )

    if cfg.get("adapter_ref"):
        cfg["adapter_ref"] = _resolve_adapter_url(str(cfg["adapter_ref"]))

    # Run ONNX emotion scoring FIRST (~90s on Dual-T4 CUDA) so even if a 12h timeout ever happened,
    # all 252k neural emotion probs are already safely persisted in director_part_emotion.json.gz!
    emo_res = _run_cloud_emotion_onnx(payload_path, onnx_dir, out_dir, n_gpus=n_gpus) if onnx_dir else None
    if emo_res is not None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    shard_summaries: list[dict[str, Any]] = []
    ran_llama = False
    if use_llama and torch.cuda.is_available():
        try:
            shard_summaries = _run_llama_director(payload_path, cfg, out_dir, n_gpus=n_gpus)
            ran_llama = True
        except Exception as exc:
            if req_backend == "llama":
                raise
            # Isolate partial llama parts so HF fallback never mixes or double-counts them
            partial_llama = list(out_dir.glob("director_part_llama_*.json.gz*"))
            if partial_llama:
                quarantine_dir = TMP_DIR / f"aborted_llama_parts_{int(time.time())}"
                quarantine_dir.mkdir(parents=True, exist_ok=True)
                for p in partial_llama:
                    try:
                        shutil.move(str(p), str(quarantine_dir / p.name))
                    except Exception:
                        p.unlink(missing_ok=True)
                print(
                    f"[cloud-director] Quarantined {len(partial_llama)} partial llama part(s) "
                    f"to {quarantine_dir} before HF fallback",
                    flush=True,
                )
            print(
                f"[cloud-director] llama.cpp backend failed ({type(exc).__name__}: {str(exc)[:300]}), falling back to HF...",
                flush=True,
            )

    if not ran_llama:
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
                "--payload", str(payload_path),
                "--out-dir", str(out_dir),
                "--shard-gpu", str(gi),
                "--shard-idx", str(gi),
                "--num-shards", str(n_gpus),
            ]
            if cfg_path and cfg_path.exists():
                cmd.extend(["--config", str(cfg_path)])
            procs.append(subprocess.Popen(cmd, env=env))
        for p in procs:
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"Director GPU shard failed with rc={rc}")
        for si in range(n_gpus):
            sp = TMP_DIR / f"shard_stats_{si}.json"
            if sp.exists():
                shard_summaries.append(json.loads(sp.read_text(encoding="utf-8")))

    summary = {
        "base_model": cfg["base_model"],
        "adapter_ref": cfg.get("adapter_ref") or "",
        "backend": f"llama.cpp:{cfg.get('gguf_quant')}" if ran_llama else "hf",
        "n_gpus": n_gpus,
        "scenes_done": sum(int(s.get("scenes_done", 0)) for s in shard_summaries),
        "scenes_ok": sum(int(s.get("scenes_ok", 0)) for s in shard_summaries),
        "scenes_failed": sum(int(s.get("scenes_failed", 0)) for s in shard_summaries),
        "gen_tokens": sum(int(s.get("gen_tokens", 0)) for s in shard_summaries),
        "wall_elapsed_sec": round(time.time() - T_START, 1),
        "shards": shard_summaries,
        "emotion": emo_res,
    }
    _write_json_atomic(out_dir / "director_summary.json", summary, indent=2)
    print(f"[cloud-director] COMPLETE: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
