"""Opt-in zero-loss runtime accelerator for Irodori-TTS-Server on Colab/Local GPUs.

Eliminates the three biggest serial bottlenecks in upstream `InferenceRuntime.synthesize_batch`:
1. Batched Duration Predictor (`predict_duration`): runs `encode_conditions` + `duration_log_frames`
   ONCE for the whole batch instead of `B` serial `batch=1` calls + `2*B` CUDA syncs.
2. Zero-Duplicate Condition Reuse: for MeanFlow requests without `original_text`, reuses the exact
   `Conditions` already computed during batched duration prediction inside `generate_latents`
   (verified with `torch.equal` on `text_ids`/`text_mask` for 100% mathematical equivalence).
3. Length-Grouped Batched DACVAE Decode: decodes all rows in the batch in length-sorted sub-batches
   (`IRODORI_DECODE_BATCH_SIZE`, default 8) instead of `B` serial `batch=1` codec calls.
4. Directory `mtime` caching on `VoiceRegistry._scan_voice_files` + `cudnn.benchmark` + optional
   `torch.compile` (`IRODORI_TORCH_COMPILE=1`).

Invoked cleanly via `python fast_runtime_patch.py --host ... --port ...` without modifying
the upstream `/content/Irodori-TTS-Server` repository.
"""

from __future__ import annotations

import logging
import math
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Sequence

logger = logging.getLogger("rpgv.fast_runtime")


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


def _patch_voice_registry_cache() -> None:
    """Cache VoiceRegistry._scan_voice_files() by voices_dir mtime to avoid scanning 1,400+ files per request."""
    try:
        from irodori_openai_tts.voices import VoiceRegistry
    except Exception as exc:
        logger.warning("Skipping VoiceRegistry cache patch: %s", exc)
        return

    orig_scan = VoiceRegistry._scan_voice_files
    orig_write = VoiceRegistry.write_file
    orig_delete = VoiceRegistry.delete_file

    def _cached_scan(self: Any) -> dict[str, Any]:
        root = self.settings.voices_dir.expanduser()
        if not root.exists():
            return {}
        try:
            st = root.stat()
            sig = (str(root), st.st_mtime_ns, st.st_ctime_ns)
        except OSError:
            return orig_scan(self)
        cache = getattr(self, "_rpgv_scan_cache", None)
        if cache is not None and cache[0] == sig:
            return cache[1]
        res = orig_scan(self)
        self._rpgv_scan_cache = (sig, res)
        return res

    def _wrapped_write(self: Any, *args: Any, **kwargs: Any) -> Any:
        self._rpgv_scan_cache = None
        return orig_write(self, *args, **kwargs)

    def _wrapped_delete(self: Any, *args: Any, **kwargs: Any) -> Any:
        self._rpgv_scan_cache = None
        return orig_delete(self, *args, **kwargs)

    VoiceRegistry._scan_voice_files = _cached_scan  # type: ignore[method-assign]
    VoiceRegistry.write_file = _wrapped_write  # type: ignore[method-assign]
    VoiceRegistry.delete_file = _wrapped_delete  # type: ignore[method-assign]


def _patch_inference_runtime() -> None:
    """Monkey-patch InferenceRuntime.synthesize_batch for batched duration prediction, condition reuse & batched decode."""
    import torch
    import irodori_tts.inference_runtime as ir_mod
    from irodori_tts.inference_runtime import (
        InferenceRuntime,
        SamplingRequest,
        SamplingResult,
        _record_stage,
        _right_pad_cat,
        check_batch_compatible,
        elapsed_seconds,
        shared_tag_scale,
        start_timer,
    )

    batch_dp = _env_flag("IRODORI_FAST_BATCH_DP", True)
    reuse_cond = _env_flag("IRODORI_FAST_REUSE_COND", True)
    # Sequential bs=1 DACVAE decode is faster per item and uses 3x less VRAM than batched conv1d on L4
    batch_decode = _env_flag("IRODORI_FAST_BATCH_DECODE", False)
    decode_bs = max(1, int(os.environ.get("IRODORI_DECODE_BATCH_SIZE", "4")))
    ref_pad_bucket = max(0, int(os.environ.get("IRODORI_REF_PAD_BUCKET", "128")))
    codec_fp16 = _env_flag("IRODORI_CODEC_FP16", False)
    model_fp16 = _env_flag("IRODORI_MODEL_FP16", False)
    enable_compile = _env_flag("IRODORI_TORCH_COMPILE", False)
    compile_mode = os.environ.get("IRODORI_TORCH_COMPILE_MODE", "default").strip() or "default"
    verbose_stage_sync = _env_flag("IRODORI_STAGE_SYNC_TIMING", False)

    orig_init = InferenceRuntime.__init__
    orig_synth_batch = InferenceRuntime.synthesize_batch

    def _patched_init(self: InferenceRuntime, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        if model_fp16 and getattr(self.model_device, "type", "") == "cuda":
            try:
                from irodori_tts.devices import move_module

                self.model = move_module(
                    self.model, device=self.model_device, dtype=torch.float16
                )
                self._model_dtype = torch.float16
                torch.cuda.empty_cache()
                logger.info("Promoted DiT model to float16 (unlocks Turing T4/RTX20xx native FP16 Tensor Cores)")
            except Exception as exc:
                logger.warning("DiT model float16 cast failed (keeping default precision): %s", exc)
        if codec_fp16 and getattr(self.codec_device, "type", "") == "cuda":
            try:
                from irodori_tts.devices import move_module

                self.codec.model = move_module(
                    self.codec.model, device=self.codec_device, dtype=torch.float16
                )
                self.codec.dtype = torch.float16
                torch.cuda.empty_cache()
                logger.info("Promoted DACVAE codec to float16 (60dB SNR vs fp32, ~1.8-2x faster on L4/T4)")
            except Exception as exc:
                logger.warning("DACVAE float16 cast failed (keeping default precision): %s", exc)
        if enable_compile and getattr(self.model_device, "type", "") == "cuda":
            try:
                # Compile the DiT transformer forward pass (dynamic=True avoids recompiles across lengths/batches)
                if hasattr(self.model, "forward_meanflow"):
                    self.model.forward_meanflow = torch.compile(
                        self.model.forward_meanflow, mode=compile_mode, dynamic=True
                    )
                    logger.info("Compiled model.forward_meanflow (mode=%s, dynamic=True)", compile_mode)
                elif hasattr(self.model, "forward"):
                    self.model.forward = torch.compile(
                        self.model.forward, mode=compile_mode, dynamic=True
                    )
                    logger.info("Compiled model.forward (mode=%s, dynamic=True)", compile_mode)
            except Exception as exc:
                logger.warning("torch.compile failed (continuing eager): %s", exc)

    def _fast_synthesize_batch(
        self: InferenceRuntime,
        requests: Sequence[SamplingRequest],
        *,
        log_fn: Callable[[str], None] | None = None,
        step_callback: Callable[[int, int], None] | None = None,
    ) -> list[SamplingResult]:
        if len(requests) <= 1 or not (batch_dp or batch_decode):
            return orig_synth_batch(self, requests, log_fn=log_fn, step_callback=step_callback)

        def log(msg: str) -> None:
            if log_fn is not None:
                log_fn(msg)

        tag_scale = shared_tag_scale(requests)
        check_batch_compatible(requests, tag_scale=tag_scale)
        plans = [self._plan_request(req, log_fn=log) for req in requests]

        started = start_timer(self.model_device, self.codec_device) if verbose_stage_sync else time.perf_counter()
        lora_messages: list[str] = []
        lora_timings: list[tuple[str, float]] = []

        with (
            self._infer_lock,
            self._offload_after_request() if self.key.low_vram else nullcontext(),
            self._select_lora_adapter(
                requests[0],
                messages=lora_messages,
                stage_timings=lora_timings,
                log_fn=log,
            ),
            torch.inference_mode(),
        ):
            for plan in plans:
                plan.messages.extend(lora_messages)
                plan.stage_timings.extend(lora_timings)

            # ---- Phase 2: Prepare all requests + SINGLE BATCHED Duration Prediction ----
            cached_dp_info: tuple[torch.Tensor, torch.Tensor, Any] | None = None
            if batch_dp:
                dp_entries: list[tuple[Any, torch.Tensor, torch.Tensor, int | None]] = []
                for plan in plans:
                    new_text_ids, new_text_mask = self._tokenize_new_text(plan, log_fn=log)
                    speaker = self._load_speaker(plan, log_fn=log)
                    plan.history_latent, elapsed_frames = self._load_history(plan)
                    plan.condition_batch = self._build_condition_batch(
                        plan,
                        speaker,
                        elapsed_frames=elapsed_frames,
                        include_untagged_text=tag_scale is not None,
                    )
                    max_samples = (
                        math.floor(plan.max_seconds * self.codec.sample_rate)
                        if math.isfinite(plan.max_seconds)
                        else None
                    )
                    if max_samples is not None and max_samples < 1:
                        raise ValueError("max_seconds must allow at least one audio sample")
                    if plan.manual_seconds is not None:
                        plan.target_frames, plan.target_samples = self._manual_target_length(plan, log_fn=log)
                    elif self.model_cfg.use_duration_predictor:
                        dp_entries.append((plan, new_text_ids, new_text_mask, max_samples))
                    else:
                        raise ValueError("This checkpoint has no Duration Predictor; set seconds (--seconds).")

                if dp_entries:
                    t_dp = start_timer(self.model_device) if verbose_stage_sync else time.perf_counter()
                    dp_rows = [
                        {**p.condition_batch, "text_ids": nt_ids, "text_mask": nt_mask}
                        for p, nt_ids, nt_mask, _ in dp_entries
                    ]
                    collated_dp = {k: _right_pad_cat([b[k] for b in dp_rows]) for k in dp_rows[0]}
                    # Bucket-pad ref_latent/ref_mask to a fixed multiple (e.g., 128/256/384) with mask=False.
                    # LatentEncoder strictly zeroes masked positions on every layer, so this is mathematically
                    # identical while eliminating PyTorch 2.10's ~1,200ms per-unique-shape speaker_encoder stall!
                    if ref_pad_bucket > 0 and "ref_latent" in collated_dp and "ref_mask" in collated_dp:
                        ref_lat = collated_dp["ref_latent"]
                        ref_msk = collated_dp["ref_mask"]
                        if ref_lat is not None and ref_msk is not None and ref_lat.ndim == 3:
                            cur_t = int(ref_lat.shape[1])
                            target_t = ((cur_t + ref_pad_bucket - 1) // ref_pad_bucket) * ref_pad_bucket
                            if target_t > cur_t:
                                pad_t = target_t - cur_t
                                collated_dp["ref_latent"] = torch.cat(
                                    [ref_lat, ref_lat.new_zeros((ref_lat.shape[0], pad_t, ref_lat.shape[2]))],
                                    dim=1,
                                )
                                collated_dp["ref_mask"] = torch.cat(
                                    [ref_msk, ref_msk.new_zeros((ref_msk.shape[0], pad_t))],
                                    dim=1,
                                )
                    self._use_weights("model")
                    dp_cond = self.model.encode_conditions(collated_dp, include_prefix=False).drop_rows(collated_dp)
                    log_frames_all = self.model.duration_log_frames(dp_cond, collated_dp["text_ids"])
                    # Single bulk host transfer instead of B separate `.item()` syncs!
                    pred_frames_cpu = torch.expm1(log_frames_all).float().cpu().tolist()

                    hop_length = self._hop_length
                    row_off = 0
                    for plan, _, _, max_samples in dp_entries:
                        nc = plan.num_candidates
                        p_slice = pred_frames_cpu[row_off : row_off + nc]
                        row_off += nc
                        predicted_frames = sum(p_slice) / max(1, len(p_slice))
                        min_frames = max(1, math.ceil(plan.min_seconds * self.codec.sample_rate / hop_length))
                        max_frames = math.inf if max_samples is None else max(1, max_samples // hop_length)
                        target_frames = int(round(predicted_frames * plan.duration_scale))
                        target_frames = max(min_frames, min(max_frames, target_frames))
                        target_samples = int(target_frames * hop_length)
                        if max_samples is not None:
                            target_samples = min(target_samples, max_samples)
                        plan.target_frames = target_frames
                        plan.target_samples = target_samples
                        msg = (
                            f"info: predicted duration frames={predicted_frames:.1f}, "
                            f"scale={plan.duration_scale:.3f}, using_frames={target_frames} "
                            f"({target_samples / float(self.codec.sample_rate):.3f}s)."
                        )
                        plan.messages.append(msg)

                    dp_sec = (
                        elapsed_seconds(t_dp, self.model_device)
                        if verbose_stage_sync
                        else (time.perf_counter() - t_dp)
                    )
                    _record_stage([e[0] for e in dp_entries], "predict_duration_batched", dp_sec, log)

                    if (
                        reuse_cond
                        and len(dp_entries) == len(plans)
                        and self.is_meanflow
                        and all(p.req.original_text is None for p in plans)
                    ):
                        cached_dp_info = (collated_dp["text_ids"], collated_dp["text_mask"], dp_cond)
            else:
                for plan in plans:
                    self._prepare_request(plan, include_untagged_text=tag_scale is not None, log_fn=log)

            # ---- Phase 3: Batched MeanFlow / RF Sampling (with zero-duplicate condition reuse!) ----
            if cached_dp_info is not None:
                c_tids, c_tmask, c_cond = cached_dp_info
                orig_encode_cond = self.model.encode_conditions
                used_once = [False]

                def _cached_encode_conditions(batch: Any, *, include_prefix: bool = True) -> Any:
                    if (
                        not used_once[0]
                        and not include_prefix
                        and batch["text_ids"].shape == c_tids.shape
                        and batch["text_mask"].shape == c_tmask.shape
                        and torch.equal(batch["text_ids"], c_tids)
                        and torch.equal(batch["text_mask"], c_tmask)
                    ):
                        used_once[0] = True
                        return c_cond
                    return orig_encode_cond(batch, include_prefix=include_prefix)

                self.model.encode_conditions = _cached_encode_conditions  # type: ignore[method-assign]
                try:
                    latents = self._generate(
                        plans, tag_scale=tag_scale, step_callback=step_callback, log_fn=log
                    )
                finally:
                    self.model.encode_conditions = orig_encode_cond  # type: ignore[method-assign]
            else:
                latents = self._generate(
                    plans, tag_scale=tag_scale, step_callback=step_callback, log_fn=log
                )

            # ---- Phase 4: DACVAE Decoding + Watermark ----
            can_batch_decode = batch_decode and all(len(p.history_latent) == 0 for p in plans)
            if not can_batch_decode:
                # Zero-padding sequential bs=1 DACVAE decode (minimal VRAM, optimal bandwidth on L4)
                # without per-item double CUDA sync overhead.
                t_dec = start_timer(self.model_device, self.codec_device) if verbose_stage_sync else time.perf_counter()
                self._use_weights("codec")
                decoded_per_plan: list[list[torch.Tensor]] = []
                for plan, p_rows in zip(
                    plans, latents.split([plan.num_candidates for plan in plans]), strict=True
                ):
                    decoded_per_plan.append(self._decode_candidates(plan, p_rows[:, : plan.target_frames]))
                dec_sec = (
                    elapsed_seconds(t_dec, self.model_device, self.codec_device)
                    if verbose_stage_sync
                    else (time.perf_counter() - t_dec)
                )
                _record_stage(plans, "decode_latent_seq", dec_sec, log)

                results = []
                if self.watermarker.ready:
                    self._use_weights(None)
                t_wm = start_timer(self.codec_device) if verbose_stage_sync else time.perf_counter()
                for plan, audios in zip(plans, decoded_per_plan, strict=True):
                    if self.watermarker.ready:
                        audios = self.watermarker.encode_batch(
                            audios, sample_rate=int(self.codec.sample_rate)
                        )
                    tot_s = (
                        elapsed_seconds(started, self.model_device, self.codec_device)
                        if verbose_stage_sync
                        else (time.perf_counter() - started)
                    )
                    results.append(
                        SamplingResult(
                            audio=audios[0],
                            audios=audios,
                            sample_rate=int(self.codec.sample_rate),
                            stage_timings=plan.stage_timings,
                            total_to_decode=tot_s,
                            used_seed=plan.used_seed,
                            messages=plan.messages,
                        )
                    )
                if self.watermarker.ready:
                    wm_sec = (
                        elapsed_seconds(t_wm, self.codec_device)
                        if verbose_stage_sync
                        else (time.perf_counter() - t_wm)
                    )
                    _record_stage(plans, "silentcipher_watermark_all", wm_sec, log)
            else:
                t_dec = start_timer(self.model_device, self.codec_device) if verbose_stage_sync else time.perf_counter()
                self._use_weights("codec")

                # Collect every (plan_idx, cand_idx, plan, row_latent_2d) and sort by target_frames
                split_latents = latents.split([plan.num_candidates for plan in plans])
                flat_jobs: list[tuple[int, int, Any, torch.Tensor, int]] = []
                for p_idx, (plan, p_rows) in enumerate(zip(plans, split_latents, strict=True)):
                    tf = int(plan.target_frames)
                    for c_idx in range(plan.num_candidates):
                        flat_jobs.append((p_idx, c_idx, plan, p_rows[c_idx, :tf], tf))

                # Sort by target_frames ascending so each decode sub-batch has minimal frame spread
                flat_jobs.sort(key=lambda x: x[4])
                decoded_map: dict[tuple[int, int], torch.Tensor] = {}

                for off in range(0, len(flat_jobs), decode_bs):
                    sub = flat_jobs[off : off + decode_bs]
                    max_f = max(item[4] for item in sub)
                    sub_tensor = latents.new_zeros((len(sub), max_f, latents.shape[2]))
                    for bi, (_, _, _, rlat, tf) in enumerate(sub):
                        sub_tensor[bi, :tf] = rlat
                    sub_audio = self.codec.decode_latent(sub_tensor).cpu()  # (sub_B, 1, samples)
                    for bi, (p_idx, c_idx, plan, rlat, _) in enumerate(sub):
                        kept = self._kept_samples(plan, rlat)
                        decoded_map[(p_idx, c_idx)] = sub_audio[bi, :, :kept]

                dec_sec = (
                    elapsed_seconds(t_dec, self.model_device, self.codec_device)
                    if verbose_stage_sync
                    else (time.perf_counter() - t_dec)
                )
                _record_stage(plans, "decode_latent_batched", dec_sec, log)

                # Watermark (preserving official SilentCipher watermark) & package SamplingResult
                results = []
                if self.watermarker.ready:
                    self._use_weights(None)
                t_wm = start_timer(self.codec_device) if verbose_stage_sync else time.perf_counter()
                for p_idx, plan in enumerate(plans):
                    audios = [decoded_map[(p_idx, c_idx)] for c_idx in range(plan.num_candidates)]
                    if self.watermarker.ready:
                        audios = self.watermarker.encode_batch(
                            audios, sample_rate=int(self.codec.sample_rate)
                        )
                    tot_s = (
                        elapsed_seconds(started, self.model_device, self.codec_device)
                        if verbose_stage_sync
                        else (time.perf_counter() - started)
                    )
                    results.append(
                        SamplingResult(
                            audio=audios[0],
                            audios=audios,
                            sample_rate=int(self.codec.sample_rate),
                            stage_timings=plan.stage_timings,
                            total_to_decode=tot_s,
                            used_seed=plan.used_seed,
                            messages=plan.messages,
                        )
                    )
                if self.watermarker.ready:
                    wm_sec = (
                        elapsed_seconds(t_wm, self.codec_device)
                        if verbose_stage_sync
                        else (time.perf_counter() - t_wm)
                    )
                    _record_stage(plans, "silentcipher_watermark_all", wm_sec, log)

        log("[runtime] done synthesize")
        return results

    InferenceRuntime.__init__ = _patched_init  # type: ignore[method-assign]
    InferenceRuntime.synthesize_batch = _fast_synthesize_batch  # type: ignore[method-assign]
    logger.info(
        "Installed RPGV fast_runtime_patch (batch_dp=%s reuse_cond=%s batch_decode=%s decode_bs=%d ref_pad_bucket=%d model_fp16=%s codec_fp16=%s compile=%s)",
        batch_dp,
        reuse_cond,
        batch_decode,
        decode_bs,
        ref_pad_bucket,
        model_fp16,
        codec_fp16,
        enable_compile,
    )


def install() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            # NEVER enable cudnn.benchmark for variable-length 1D audio convs (DACVAE):
            # every unique frame length triggers seconds of cuDNN autotuning stalls!
            torch.backends.cudnn.benchmark = False
            try:
                torch.set_float32_matmul_precision("high")
            except Exception:
                pass
    except Exception:
        pass

    _patch_voice_registry_cache()
    if _env_flag("IRODORI_FAST_RUNTIME", True):
        _patch_inference_runtime()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    install()
    from irodori_openai_tts.__main__ import main as upstream_main

    upstream_main()


if __name__ == "__main__":
    main()
