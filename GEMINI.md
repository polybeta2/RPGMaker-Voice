# GEMINI.md — RPGMaker-Voice

Project-level engineering guide for AI agents maintaining, extending, or operating **RPGMaker-Voice** — a reusable 5-stage AI voice-acting studio, CLI, and MCP server for RPG Maker games (XP / VX / VX Ace / MV / MZ) powered by **Aratako/Irodori-TTS v5-Small + v5-Small-MF**, supporting **Local NVIDIA GPUs (12GB+ VRAM / self-hosted LAN/Docker)**, **AutoDL / Generic SSH Cloud GPUs (RTX 4090 empirically 115x–169x RTF, ~¥2/hr)**, **Free Kaggle Dual-T4 (`T4x2`, 30h/week)**, and **Google Colab GPUs (L4 / A100-40GB / A100-80GB / G4)** running concurrently with zero duplicate synthesis via SQLite shard leasing (`synth_leases`).

> **Full Design & Plan:** See `docs/superpowers/specs/2026-12-12-rpgmaker-voice-design.md` and `docs/superpowers/plans/2026-12-12-studio-pipeline-mcp-plan.md`.

---

## 1. Architecture Overview

```text
Game Dir (Read-Only until inject)
  │
  ├─[1. init]    detect.py       -> Engine detect (MV/MZ/VXAce/VX/XP) + optional LynxShu/uuksu decrypt
  ├─[2. extract] extract/        -> Read-only JSON or Ruby Marshal 4.8 -> SQLite `project.db`
  ├─[3. prepare] script/         -> Speaker clustering + Native/Mirror/MTool JP resolve + AI JSONL chunks
  ├─[4. cast]    cloud/ + colab/ -> Colab L4 `v5-Small` (40-step) voice_caption -> lock `cast/<spk>.wav`
  ├─[5. synth]   cloud/ + colab/ -> Colab L4 `v5-Small-MF` (4-step, 3x12 loopback + `fast_runtime_patch` + `fp16` DACVAE = **6.58 lines/s / 38x RTF**) -> in-memory PCM16 + stdin-pipe `.ogg`
  └─[6. inject]  inject/         -> Non-destructive plugin (`RPGVoicePlayer.js`/`.rb`) + `voice_manifest.json` + `.rpgv.bak`
```

- **Local PC** owns all state (`workspaces/<slug>/project.db`), cast WAVs, scripts, local ONNX emotion tagging, ffmpeg post-processing, and audio files.
- **Four TTS Backends + N-Worker Concurrent Shard Leasing**:
  1. **Local NVIDIA GPU / Self-Hosted (`rpgv local ...` or `--tts-url`)**: Auto-detects VRAM via `nvidia-smi` (12GB–96GB profiles), clones & installs `Aratako/Irodori-TTS-Server` locally (`rpgv local install`), launches managed background server (`rpgv local start --mode cast|synth`) with `colab/fast_runtime_patch.py` (`fp16` DACVAE + `ref_pad_bucket=128` + automatic Turing `sm_75` `fp16` DiT), or attaches to any existing LAN/Docker/RunPod/Vast.ai server (`rpgv local connect --url ...`).
  2. **AutoDL / Generic SSH Cloud GPU (`rpgv autodl ...`, Best Cost/Speed Ratio for Mega RPGs)**: Connects via `paramiko` (`pip install -e ".[ssh]"`) using a pasted AutoDL SSH string (`ssh -p PORT root@HOST`). Encodes missing speaker WAVs to 48kHz 128kbps Opus and uploads over 4 parallel SSH streams (`657 MiB / 22m -> 117 MiB / 51s`, skipping already-cached remote voices), runs `colab/autodl_synth_worker.py` (`4x12` on 24GB+ GPUs, empirically **25–33 lines/s / 115x–169x RTF** on RTX 4090 at `18.4 GB VRAM`, `51°C`, `99.998%` OK across 172k lines), and streams 2,000-line `.tar` checkpoints live into `audio/` & SQLite with `synth_leases`. **CRITICAL**: Docker `shutdown` does NOT stop AutoDL host billing — agents MUST alert the user to click 关机 in AutoDL's web console immediately on completion.
  3. **Free Kaggle Dual-T4 (`T4x2`, 30h/week, `rpgv kaggle ...`)**: Uses 100% official `kaggle` CLI (`datasets create/version` -> private `kernels push --accelerator NvidiaTeslaT4` -> `kernels output`). Runs `colab/kaggle_synth_worker.py` across BOTH T4 GPUs (`4x12` = 2 instances/GPU, `model_fp16 + codec_fp16` unlocking Turing 65 TFLOPS native FP16 Tensor Cores), empirically achieving **5.88 lines/s / 34.07x RTF** (`759/759 OK, 0 fail, 8.5 GB VRAM/GPU`, ~600k lines/week free). For Scene Director, `colab/cloud_director_worker.py` uses multi-GPU `llama.cpp` GGUF + CUDA ONNX (**3.2x speedup** on T4x2). Uses SQLite `synth_leases` (`db.claim_synth_leases`) so AutoDL + Colab + Kaggle T4x2 + Local GPU synthesize non-overlapping lines concurrently with zero duplication.
  4. **Google Colab Cloud GPU (`rpgv cloud ...` / `rpgv cloud snipe`)**: Supports single or multi-GPU reverse chunking (`asc` + `desc` with live SQLite deduplication & lease awareness), multi-instance loopback servers (`3x12` on L4 24GB achieving **6.58 lines/s / 38.0x RTF / 13.3 GB VRAM**, `2x` on A100-40GB/80GB, `3x` on G4 96GB with TF32 + HTTP/1.1 Keep-Alive), opt-in zero-loss runtime accelerator (`colab/fast_runtime_patch.py`), length-bucketed LPT scheduling + dynamic `max_seconds` long-tail guard, decoupled Producer-Consumer GPU/CPU queues with in-memory PCM16 trim/normalize/QC + single-pass stdin-pipe FFmpeg (`balanced` 24kHz q3 default / `high` 44.1kHz q5), live Streaming Micro-Parts (`stream_<job>_m*.tar`) downloaded concurrently over a persistent TLS `httpx.Client` pool, 12-min Jupyter kernel keepalive, and adaptive time-window GPU sniping (`G4 -> A100-80GB -> A100-40GB`).
- **Four-Tier Scene-Aware Emotion/Style Tagging (Stage 5A)**:
  1. **Distilled Cloud/Local Scene Director SLM (`rpgv kaggle director` / `rpgv cloud director` / `rpgv local director` / Web UI `annotate_cloud_director`, Recommended · 0 API Token)**: Exports only compact gzipped scene text (~3–10 MB) + bundled LoRA (`models/scene_director_lora/`, winner **`Qwen/Qwen3.5-4B v2` P0+P1 BF16 LoRA**, Apache 2.0, **`100.0%`** SFW & NSFW JSON valid / **`0.7704`** Beat Boundary F1 = 98% of Thinking-Teacher ceiling / **`0.4290`** NSFW Mood Macro F1 & **`57.95%`** NSFW Mood Accuracy — **surpassing DeepSeek-V4.1-Flash's `0.4187` NSFW F1** / `204 tok/s` on RTX 5090, paired with `max_new_tokens=2048` + truncated-JSON beat salvage + ONNX R18 `serious` soft calibration) + optional `ModernBERT-30m` INT8 ONNX to run on Free Kaggle Dual-T4, Colab, or Local GPU, then imports `scene_beats` + `emotion_probs` back into SQLite and synthesizes final `style_caption`s.
  2. **Local Scene-Smoothed Model (`rpgv prepare auto-style` / Web UI `annotate_local`, 0 Token CPU)**: Preserves full 10-class CPU `ModernBERT-30m` INT8 ONNX softmax distributions and runs `smooth_scene_emotions()` across `(source_file, event_id, page_index)` with `(face_name, face_index)` expression-lock inertia, narrator/BGM/Balloon/Shake/Flash priors, and archaic-register vs emotion decoupling.
  3. **Hybrid LLM Scene Director (`rpgv prepare direct-scenes` + `rpgv prepare hybrid-style` / Web UI `annotate_hybrid`)**: External LLM reads each complete scene once and persists compact `scene_beats` Beat Maps (~10–20× fewer output tokens than per-line JSON), fused locally with `annotate_lines_locally()`.
  4. **Full LLM Scene-Aware Director (`rpgv prepare annotate` / Web UI `annotate_style`)**: Runs scenes concurrently while executing chunks *within* a long scene sequentially with rolling `scene_state`, read-only narrator context, face-change flags, and `context_overlap` continuity anchors.
- **Non-Destructive Injection & Protagonist Toggle**: VX Ace emits both `Data/voice_manifest.json` and C-native `Data/voice_manifest.rvdata2` (sub-second `Marshal.load` for 250k+ lines), automatically inserts `RPGVoicePlayer` before the first active `rgss_main` wrapper, and supports a dedicated protagonist mute toggle (`F5` hotkey + toast + persistent prefs + native `Window_SoundConfig` UI option).

---

## 2. Repository Layout & Module Boundaries

| Path | Responsibility | Key Interfaces |
| --- | --- | --- |
| `rpgv/config.py` | Pydantic models & path constants | `WorkspaceConfig`, `CloudState`, `CastEntry`, `workspace_dir()` |
| `rpgv/db.py` | SQLite WAL state machine (`speakers`, `lines`, `scene_beats`, `runs`) | `ProjectDB` (`insert_lines`, `upsert_scene_beat`, `get_pending_synth_groups`, `mark_dedup_done`) |
| `rpgv/detect.py` | Engine detection & external decrypter routing | `detect_game()`, `decrypt_if_needed()` (LynxShu MV/MZ, uuksu RGSS) |
| `rpgv/extract/common.py` | Control-code stripping, `101+401` grouping, cross-lang hash | `ExtractedLine`, `fnv1a_djb2_hash()`, `clean_rpg_text()`, `extract_command_list()` |
| `rpgv/extract/mv_mz.py` | MV / MZ JSON read-only extractor | `extract_mv_mz()` |
| `rpgv/extract/rgss.py` | Pure-Python Ruby Marshal 4.8 read-only extractor | `extract_rgss()` (recursively scans `Data/**/Map*.rvdata2`) |
| `rpgv/script/speaker.py` | Priority speaker ID & `cast/cast.json` sync | `detect_speaker_from_line()`, `assign_speakers_in_db()`, `build_cast_file()` |
| `rpgv/script/jp_resolver.py` | Native JP check, JP mirror align, MTool reverse lookup | `is_japanese_text()`, `resolve_japanese()` |
| `rpgv/script/chunks.py` | Context-windowed AI JSONL export, tag validation, import | `validate_irodori_tags()`, `export_ai_chunks()`, `import_ai_chunks()`, `compute_dedup_key()` |
| `rpgv/cloud/audio_post.py` | Local `ffmpeg` silence trim, `-16 LUFS` loudnorm, Ogg/M4A, quality gate | `process_wav_to_ogg()`, `check_audio_quality()`, `generate_mock_ogg()` |
| `rpgv/cloud/tts_client.py` | Async HTTP client for `Irodori-TTS-Server`, retries, `--dry-run` | `IrodoriTTSClient`, `run_cast_generation()`, `run_batch_synthesis()` |
| `rpgv/cloud/colab_ctl.py` | `colab` CLI orchestrator with kernel-restart retry & timeouts | `cache_models_on_cpu()`, `start_gpu_server()`, `stop_gpu_server()` |
| `rpgv/cloud/autodl_ctl.py` | AutoDL / SSH Linux GPU streaming controller (`paramiko`, 4-stream Opus sync, SQLite leases) | `parse_ssh_command()`, `probe_autodl_host()`, `run_autodl_synthesis()`, `stop_autodl_worker()` |
| `rpgv/cloud/kaggle_ctl.py` | `kaggle` CLI Dual-T4 batch worker controller & shard lease coordinator | `detect_kaggle_cli()`, `submit_kaggle_shard()`, `pull_kaggle_results()`, `run_kaggle_synthesis()` |
| `rpgv/inject/manifest.py` | Build `voice_manifest.json` (`by_loc` + dual-language `by_hash`) | `build_manifest()`, `write_manifest()` |
| `rpgv/inject/mv_mz_inject.py` | MV/MZ plugin & `plugins.js` patcher + rollback | `inject_mv_mz()`, `uninstall_mv_mz()` |
| `rpgv/inject/vxace_inject.py` | VX Ace binary-safe Marshal `Scripts.rvdata2` patcher + rollback | `BinarySafeReader`, `BinarySafeWriter`, `inject_vxace()`, `uninstall_vxace()` |
| `rpgv/pipeline.py` | Shared high-level pipeline ops (list/overview, ready-from-JP, candidate/custom WAV lock) | `list_workspaces()`, `get_workspace_overview()`, `prepare_ready_from_jp()`, `lock_speaker_candidate()` |
| `rpgv/assets/portraits.py` | Read-only MV/MZ XOR image decoder, 4×2 face cropper, `231` portrait heuristic ranker | `decrypt_mv_mz_image_bytes()`, `crop_face_image()`, `extract_workspace_assets()` |
| `rpgv/ai/` | Dual-mode VLM/LLM provider, dossier, character analyzer, scene-aware local/hybrid/LLM scripters | `LLMClient`, `analyze_speakers_with_llm()`, `annotate_lines_locally()`, `direct_scenes_with_llm()`, `run_hybrid_scene_annotation()`, `script_lines_with_llm()` |
| `rpgv/server/` | Local Starlette + Uvicorn REST/SSE studio backend & async `JobManager` (`127.0.0.1:8765`) | `create_app()`, `run_studio_server()`, `EventHub`, `JobManager` |
| `rpgv/mcp_server.py` | Lightweight 11-tool `FastMCP` stdio server (`rpgv mcp`) synced live with Web Studio | `workspace_manage`, `speaker_inspect`, `speaker_update`, `lines_query/update`, `cloud_control`, `cast_manage`, `synth_run`, `game_inject` |
| `web/` | Node.js React 19 + Vite 6 + TypeScript + Tailwind 4 visual 5-stage Web Studio (`web/dist/`) | Run `rpgv ui` (or `cd web && npm run dev`) |
| `rpgv/cli.py` | Click CLI (`rpgv` / `python -m rpgv`) | `init`, `extract`, `assets`, `analyze`, `prepare`, `cast`, `cloud`, `synth`, `inject`, `uninstall`, `status`, `ui`, `mcp` |
| `colab/*.py` | Remote scripts pushed to Colab/Kaggle/AutoDL VMs | `cache_models_cpu.py`, `install_server.py`, `start_tts_server.py`, `fast_runtime_patch.py`, `remote_synth_chunk.py`, `kaggle_synth_worker.py`, `autodl_synth_worker.py`, `cloud_director_worker.py`, `stop_tts_server.py` |
| `kaggle/train_scene_director/` | Multi-GPU / RTX 5090 Scene Director SLM LoRA trainer (`SparseLMHead`, BF16/4-bit) | `train_director.py` (orchestrated by `scripts/run_autodl_director_bakeoff.py` / `run_colab_director_bakeoff.py` / `run_director_bakeoff.py`) |
| `templates/RPGVoicePlayer.js` | MV/MZ standalone `WebAudio` voice player (`F7` mute, `F8` vol) | Hooks `Game_Interpreter.setup/command117/command101`, `Window_Message` |
| `templates/RPGVoicePlayer.rb` | VX Ace RGSS3 Ruby 1.9.2 hook + flat JSON parser (`F7`/`F8`) | Hooks `Game_Interpreter#setup/command_117/command_101`, `Scene_Base#update` |
| `tests/` | pytest suite (22 tests covering all modules + Node JS hash parity) | Run `pytest -v` |
| `workspaces/` *(gitignored)* | Per-game isolated DB, cast WAVs, chunks, synthesized `.ogg` | Never commit |
| `.env` *(gitignored)* | Holds read-only `HF_TOKEN=...` for fast zero-click HF pulls | **NEVER commit or echo secrets** |

---

## 3. Hard Invariants (DO NOT Violate)

1. **Zero R18 content on Google Drive**: Game scripts, cast reference WAVs, and generated voice clips live ONLY on local disk (`workspaces/`) and Colab ephemeral `/tmp/tts_work` (wiped on stop). Drive is never mounted by default (`use_drive=False`); when `--use-drive` is used, Drive stores ONLY public HF model weights.
2. **Never modify game map/event data files**: `Map*.json`, `Map*.rvdata2`, `CommonEvents.*` are strictly read-only. Only `inject` writes into the game directory (`RPGVoicePlayer.*`, `voice_manifest.json`, `audio/voice/` or `Audio/Voice/`), and MUST create `.rpgv.bak` on first inject (never overwrite an existing `.rpgv.bak`) so `uninstall` restores byte-identically.
3. **Always stop paid cloud GPU billing**: Every automated Colab workflow MUST wrap execution in `try / finally` calling `rpgv cloud stop` (with wall-clock timeout guards). For **AutoDL / rented SSH Docker GPUs**, stopping container processes does NOT stop host billing — agents MUST actively monitor completion and alert the user immediately to click **关机** in the AutoDL web console. Never store or echo SSH passwords or API keys.
4. **Strict Irodori-TTS v5 tag grammar**:
   - Allowed scoped tags ONLY (must be balanced): `<whisper>`, `<emphasis>`, `<soft>`, `<fast>`, `<slow>`, `<stress>`, `<forceful>`.
   - Free-form delivery/non-verbal cues use English in square brackets: `[pause]`, `[soft breathy giggle]`, `[gasp]`, `[panting softly]`, `[breathy moan]`.
   - Never leave RPG Maker control codes (`\C[n]`, `\N[n]`, `\V[n]`, `\.`, `\|`) in `tts_text`.
5. **Do not commit secrets or runtime files**: `.env`, `.cloud_state.json`, `workspaces/`, `tools/lynxshu/`, `tools/uuksu/` are gitignored.

---

## 4. Real-World Pitfalls Already Solved (Do Not Regress!)

These bugs were discovered against real games and live Colab VMs. Keep all regression tests intact when editing related modules:

1. **Cross-Language `text_hash` Parity (`common.py` / `RPGVoicePlayer.js` / `RPGVoicePlayer.rb`)**
   - RGSS3 Ruby 1.9.2 does NOT bundle `digest/sha1`. All 3 runtimes compute `fnv1a32 (8 hex) + djb2_32 (8 hex)` over UTF-8 bytes of `normalize_for_hash(text)`.
   - In JS, MUST use `Math.imul(fnv ^ b, 0x01000193) >>> 0` (plain `*` loses precision above 2^53). Verified by `tests/test_inject.py::test_js_and_python_hash_parity` running Node.js.
2. **VX Ace `Scripts.rvdata2` ivar-wrapped Zlib Bytes (`vxace_inject.py`)**
   - Real RGSS3 `Scripts.rvdata2` files often store `0x78 0xda` zlib blobs inside Ruby 1.9 `I"` (`ivar`-encoded) strings. Stock `rubymarshal.reader.loads` crashes trying to UTF-8 decode them.
   - `BinarySafeReader` & `BinarySafeWriter` preserve raw `bytes` inside `RubyString` untouched; verified 100% lossless on 10.7 MB `Monmusu Quest! RPG(3.06)` (308 scripts) and `勇者大战魔物娘20220930` (136 scripts).
3. **Chinese Translations Borrowing `ー` and `・` (`jp_resolver.py`)**
   - `is_japanese_text()` MUST exclude `\u30fb` (`・`) and `\u30fc` (`ー`) from `_RE_KANA` (`[\u3041-\u3096\u30a1-\u30fa]`) and strip leading `【Name】`, otherwise Chinese lines like `救救我啊ー！` misclassify as Japanese.
4. **Speaker-Prefixed Empty Punctuation Lines (`speaker.py`)**
   - Lines like `【村民】\n……………………` only become punctuation-only *after* stripping the speaker prefix. `assign_speakers_in_db()` checks `_RE_NON_CONTENT` on the stripped `body` and marks them `skipped`.
5. **MTool `*_translated.json` Punctuation Stripping (`jp_resolver.py`)**
   - MTool strips trailing `。！？!?……` from keys/values. `_build_mtool_reverse_dict()` indexes both full normalized strings and trailing-punctuation-stripped cores, and `_lookup_mtool()` falls back to line-by-line + quote-unwrapped matching (raising `mq_rpg_306` reverse-lookup hit rate from 2.2% to **80.8% / 161,118 lines**).
6. **Google Drive FUSE Breaks HF Hub Symlinks (`colab/start_tts_server.py`, `colab/cache_models_cpu.py`)**
   - Storing Hugging Face `cache_dir` on Google Drive FUSE corrupts `snapshots/* -> ../../blobs/*` symlinks (`safetensors_rust.SafetensorError: header too large`).
   - Fix: Default `rpgv cloud start` skips Drive mount entirely (`use_drive=False`, zero OAuth clicks) and pulls directly to Colab NVMe `/content/hf_local_cache` using `.env`'s `HF_TOKEN` (~15s). Optional `--use-drive` uses concrete symlink-free `local_dir` folders staged to `/content/models/`.
7. **Colab CLI Transient Kernel Drops (`colab_ctl.py`)**
   - `colab exec` can drop its WebSocket (`RuntimeError: Connection was lost.`). `_exec_with_retry()` auto-recovers via `colab restart-kernel`, merges config + `start_tts_server.py` into one exec, and `start_tts_server.py` checks `proc.poll()` to fail fast on server errors.
8. **Irodori-TTS L4 Inference Bottlenecks (`colab/fast_runtime_patch.py`, `colab/start_tts_server.py`)**
   - **Never enable `torch.backends.cudnn.benchmark = True`** with DACVAE: variable-length 1D audio convolutions trigger multi-minute cuDNN autotuning stalls on every unique frame length.
   - **Pad `ref_latent` to a fixed multiple (`ref_pad_bucket=128`, `ref_mask=False`)**: PyTorch 2.10 `LatentEncoder` stalls ~1,250ms whenever batch `max(ref_T)` changes; bucket padding eliminates the stall (~16× faster `predict_duration_batched`) with bit-equivalent masked output.
   - **Prefer `fp16` over `bf16` for DACVAE (`codec_precision="fp16"`)**: `bf16` (7-bit mantissa) degrades reference encoding cosine similarity to `0.958–0.983` and adds `+7.5%` Vorbis noise bloat, whereas `fp16` (10-bit mantissa) preserves `0.9985–0.9994` cosine similarity, `58.7–61.2 dB` decode SNR, `0.00 dB` HF shift, and the full `1.81×` codec speedup (`2.36 -> 6.58 lines/s` on Colab L4). Keep `bs=1` sequential DACVAE decode (faster per item and `3×` lower VRAM than batched conv1d decode) and keep `num_steps=4` (3 steps adds only `+0.15%` speed while degrading Mel fidelity).

9. **Tesla T4 (`sm_75` Turing) Precision & Kaggle Quirk (`colab/fast_runtime_patch.py`, `colab/kaggle_synth_worker.py`)**
   - Turing `sm_75` (Tesla T4 / RTX 20xx) has **NO native `bf16` Tensor Cores** (`torch.cuda.is_bf16_supported(including_emulation=False) == False`), so upstream `bf16` runs slower than `fp32` (`2.25 lines/s` vs `2.61 lines/s`). Setting `IRODORI_MODEL_FP16=1` + `IRODORI_CODEC_FP16=1` unlocks T4's 65 TFLOPS native FP16 Tensor Cores (`3.80 lines/s` single-card = **1.69× faster**, `5.88 lines/s` / `34.1× RTF` on Kaggle T4×2 `4×12`, **0 NaN**, `Mel L1 = 0.284 dB` & `0.05%` duration drift vs T4 `fp32/fp16`).
   - Kaggle automatically unpacks `.tar` files uploaded inside Kaggle Datasets directly into directories (e.g., `voices.tar` -> `/kaggle/input/<slug>/voices/`). Always handle both unpacked directory and `.tar` fallback.
   - `remote_synth_chunk.py` discovers multi-instance loopback ports via `"tts_ports"` (now also accepts `"ports"` as fallback). Always pass all GPU ports (`[8088, 8089, 8090, 8091]`) so both T4s balance 50/50.

10. **Scene Director SLM Training & Inference Pitfalls (`kaggle/train_scene_director/train_director.py`, `colab/cloud_director_worker.py`)**
    - **Sparse Assistant-Only `_SparseLMHead`**: Projecting only `labels != -100` tokens (~15% of sequence) cuts 151k-vocab logits VRAM ~15× (from ~7.5 GB to ~0.4 GB) and speeds up LoRA training ~30% with zero mathematical difference.
    - **`transformers 5.x` Compatibility**: Pass `use_kernels=False` on `from_pretrained` (avoids broken `kernels-community/mamba-ssm` Hub kernel dispatch), compute explicit `warmup_steps` (`warmup_ratio` removed in 5.27), filter `TrainingArguments` kwargs via `inspect.signature`, and install packages with `pip install --upgrade --upgrade-strategy only-if-needed` so pre-installed `torch`/`torchvision` CUDA ABI stays intact.
    - **`Qwen/Qwen3.5-4B` (Winning Director Model)**: Requires `transformers>=5.0.0`, loads via `AutoModelForImageTextToText` (`ConditionalGeneration` VLM architecture, targeting `.*language_model\..*` projections for LoRA), and benefits massively (~20× faster Gated DeltaNet) from pure-Triton `flash-linear-attention` (`--no-deps`).
    - **`LiquidAI/LFM3-1.7B` Batched Eval Caveat**: Left-padded `eval_batch_size > 1` interacts poorly with LFM3's recurrent conv attention mask during generation (hitting `max_new_tokens` without EOS); use `batch_size=1` if evaluating LFM3.

11. **AutoDL SSH & Cloudflare Quick Tunnel Pitfalls (`rpgv/cloud/autodl_ctl.py`, `colab/autodl_synth_worker.py`)**
    - **Non-interactive SSH PATH**: AutoDL non-interactive SSH shells do NOT source conda init; always prepend `export PATH=/root/miniconda3/bin:/usr/local/bin:$PATH`.
    - **Single-stream raw WAV upload bottleneck**: Uploading 1,444 raw 48kHz WAVs (`657 MiB`) over single Paramiko SFTP runs at ~0.5 MiB/s (~22 min). Compressing to 48kHz 128kbps Opus (`117 MiB`) + 4 parallel SSH uploads + 16-core remote `ffmpeg` decode finishes in **~51 seconds** (and subsequent waves skip already-cached voices).
    - **HF weight download throttling & offline cache reuse**: Always check `snapshot_download(..., local_files_only=True)` first; when downloading fresh, pass `HF_XET_HIGH_PERFORMANCE=1` + optional `HF_TOKEN` (via `chmod 600` temp file immediately unlinked).
    - **Cloudflare Quick Tunnel (`trycloudflare.com`) Egress Cap & Plan E Colab Web Bridge (`colab/colab_web_bridge.py`, `rpgv/cloud/colab_web_ctl.py`)**: A single raw QUIC `trycloudflare.com` tunnel uploading uncompressed WAVs hits Cloudflare's 100 MB body cap, 100s timeout (`Errno 104`), and ~`0.11 MiB/s` egress throttling. Plan E (`rpgv colab-web`, full-stack across CLI / REST / Web Studio UI / MCP `cloud_control`) solves all three bottlenecks with: (1) benchmarked GPU profiles (`A100-80GB`/`G4` `8x32 conc=256 + IRODORI_FAST_BATCH_DECODE=1` for `+24%` speedup at `39.9 GB` VRAM; `A100-40GB` `4x32 + BDec=1`); (2) shard-filtered 48kHz 128kbps Opus voice sync (`5.6x` smaller) + `<spk>_<sha12>` dedup + gzipped payload (`10x` smaller) over `N=3` parallel `cloudflared --protocol http2` `4 MiB` SHA256 chunks or `--upload-mode browser-drop` (`/content/rpgv_drop/`); and (3) **Drive Compute-Egress Decoupling (`--drive-offload` / `--download-mode drive` / `export-drive` / `import-bundle`)**: bundle all finished parts onto Google Drive in ~15s -> disconnect Colab GPU immediately -> pull at full browser CDN speed -> import into `audio/` + SQLite with `import-bundle`.

### Local Environment
- Python 3.11+, Node.js 20+, `ffmpeg`, optional `uv` (local GPU TTS) or `colab` CLI (`google-colab-cli`).
- Editable install: `python -m pip install -e .`

### Launch Web Studio & MCP Server
```bash
# Build frontend once (if web/dist missing):
cd web && npm install && npm run build && cd ..
# Launch local Web Studio (http://127.0.0.1:8765):
rpgv ui
# Or run stdio MCP server:
python -m rpgv mcp
```

### Run Tests (Zero GPU)
```bash
pytest -v
```

### Zero-GPU End-to-End Dry Run
```bash
python -m rpgv init "<game_dir>" --slug test_game
python -m rpgv extract test_game
python -m rpgv prepare resolve test_game
python -m rpgv synth test_game --dry-run --limit 10
python -m rpgv inject test_game
python -m rpgv uninstall test_game   # verifies byte-identical backup restore
```

### Scale Tiers Verified
1. **Small RPG Maker MV** (~500 lines / ~30 speakers)
2. **Medium RPG Maker VX Ace** (~2,000 lines / ~40 speakers)
3. **Mega RPG Maker VX Ace** (nested `Data/Map/` + `Data/Map2/`, 10.7 MB `Scripts.rvdata2`, 53 MB MTool JSON, 250k+ dialogue lines, 1,444 enabled speakers, 9.4 GB OGG)

### Extension Guidelines
- **Adding XP / VX injectors**: Follow `vxace_inject.py`'s pattern (`BinarySafeReader`/`BinarySafeWriter`, `.rpgv.bak` once-only backup, round-trip verification before write), adjusting script archive name (`Scripts.rxdata` / `Scripts.rvdata`) and Ruby 1.8 syntax compatibility (XP/VX use RGSS1/RGSS2 Ruby 1.8.1 without `force_encoding` or `.bytes`).
- **Changing TTS server options**: Verify env vars against upstream `Aratako/Irodori-TTS-Server` (`.env.example`); keep `IRODORI_DEFAULT_NUM_STEPS` unset so RF defaults to 40 and MeanFlow defaults to 4.
- **Changing `normalize_for_hash` or `fnv1a_djb2_hash`**: Update ALL THREE implementations (`rpgv/extract/common.py`, `templates/RPGVoicePlayer.js`, `templates/RPGVoicePlayer.rb`) together and run `pytest tests/test_inject.py`.
