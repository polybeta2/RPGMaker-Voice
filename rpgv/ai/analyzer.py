"""Concurrent LLM/VLM character personality, tier, and Irodori-TTS v5 voice_caption analyzer."""

from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any, Callable

import httpx

from rpgv.ai.dossier import (
    apply_character_analyses,
    export_character_dossier,
    pre_screen_minor_speakers,
)
from rpgv.ai.provider import LLMClient
from rpgv.db import ProjectDB
from rpgv.script.speaker import build_cast_file

_SYSTEM_PROMPT = """You are an expert Japanese anime/RPG voice casting director designing voices for Aratako/Irodori-TTS v5.
Given a character's name, line count, sample dialogue lines, and optional face/standing portrait images:
1. Classify `role_tier`:
   - "main": protagonist, main heroines, core party members, major villains
   - "supporting": recurring named allies, bosses, important NPCs
   - "minor": generic villagers, soldiers, shopkeepers, one-off mobs (recommend enabled=false)
   - "system": narrator, UI prompts, system messages (recommend enabled=false)
2. Decide `recommended_enabled` (boolean): true for main/supporting characters worth voicing, false for minor mobs/system.
3. Write `persona_summary` (concise Chinese or Japanese summary of age, gender, personality, speaking quirks).
4. Write `ai_reason` (brief reason for tier & voicing recommendation, mentioning visual traits if images are attached).
5. Write `voice_caption` in natural Japanese (<= 160 chars) describing timbre, pitch, age, gender, warmth, energy, and cadence suitable for Irodori-TTS v5 voice design (e.g. "少し高めで張りがあり、元気で芯の強い若い女性の声。明るくハキハキした話し方。").
6. Write `sample_text` in natural spoken Japanese (15-35 chars, no RPG Maker control codes) matching this character's tone for casting audition.

Respond strictly with a single JSON object containing keys:
role_tier, recommended_enabled, persona_summary, ai_reason, voice_caption, sample_text."""


_RE_NSFW_LINE = re.compile(
    r"(?:おちん|ちんぽ|ちんちん|まんこ|おまん|フェラ|パイズリ|精液|射精|(?<![ァ-ヴーA-Za-z])(?:イく|イク)|絶頂|中出し|"
    r"喘ぎ|おっぱい|陰茎|阴茎|肉棒|射了|高潮|舔|榨精|榨干|爱液|淫水|插进|抽插|交尾|交配|♡|♥)",
    re.IGNORECASE,
)


def _safe_error_label(exc: BaseException) -> str:
    """Return a URL/key/text-free error label (class + HTTP status code only)."""
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTPStatusError({exc.response.status_code})"
    return type(exc).__name__


def _is_transient_error(exc: Exception) -> bool:
    return isinstance(exc, (httpx.TimeoutException, httpx.TransportError, ValueError, json.JSONDecodeError))


def _build_user_prompt(entry: dict[str, Any], sample_lines: list[dict[str, Any]], has_images: bool) -> str:
    sample_block = [
        {
            "clean": s["clean_text"],
            "jp": s["jp_text"],
        }
        for s in sample_lines
    ]
    return (
        f"Character metadata:\n"
        f"- speaker_id: {entry['speaker_id']}\n"
        f"- display_name: {entry['display_name']}\n"
        f"- aliases: {entry['aliases']}\n"
        f"- line_count: {entry['line_count']} ({entry['line_ratio'] * 100:.1f}% of game dialogue)\n"
        f"- has_images: {has_images}\n\n"
        f"Sample dialogue lines:\n"
        f"{json.dumps(sample_block, ensure_ascii=False, indent=2)}"
    )


async def analyze_speakers_with_llm(
    db: ProjectDB,
    ws: Path,
    client: LLMClient,
    *,
    speaker_ids: list[str] | None = None,
    only_unanalyzed: bool = True,
    min_lines: int = 1,
    with_images: bool = True,
    pre_screen_minor: bool = False,
    concurrency: int = 3,
    extra_clients: list[tuple[LLMClient, int]] | None = None,
    apply_enabled_recommendation: bool = True,
    cancel_event: asyncio.Event | None = None,
    on_progress: Callable[[int, int, str, dict[str, Any] | None], None] | None = None,
) -> dict[str, Any]:
    """Run concurrent VLM/LLM analysis over target speakers (single or multi-endpoint pool) and persist results."""
    pre_count = 0
    if pre_screen_minor and not speaker_ids:
        pre = pre_screen_minor_speakers(db, min_lines=max(2, min_lines), only_unanalyzed=only_unanalyzed)
        pre_count = pre["pre_screened"]

    dossier = export_character_dossier(
        db,
        ws,
        only_unanalyzed=only_unanalyzed if not speaker_ids else False,
        min_lines=min_lines,
        speaker_ids=speaker_ids,
    )
    targets: list[dict[str, Any]] = dossier["speakers"]
    total = len(targets)
    if total == 0:
        return {
            "total": 0,
            "analyzed": 0,
            "failed": 0,
            "pre_screened": pre_count,
            "degraded_count": 0,
            "cancelled": False,
            "errors": [],
        }

    # Build worker slot queue so multiple endpoints run in parallel at their own concurrency caps.
    # Primary `client` is also used as failover target when an auxiliary endpoint fails or refuses R18.
    slot_queue: asyncio.Queue[tuple[LLMClient, bool]] = asyncio.Queue()
    for _ in range(max(1, concurrency)):
        slot_queue.put_nowait((client, True))
    for aux_client, aux_conc in (extra_clients or []):
        for _ in range(max(1, aux_conc)):
            slot_queue.put_nowait((aux_client, False))

    primary_sem = asyncio.Semaphore(max(1, concurrency))
    rate_limit_until = 0.0
    analyzed = 0
    failed = 0
    degraded_count = 0
    done = 0
    cancelled = False
    errors: list[str] = []

    async def _wait_if_rate_limited() -> None:
        now = time.monotonic()
        if rate_limit_until > now:
            await asyncio.sleep(rate_limit_until - now)

    async def _call_attempts(
        cl: LLMClient,
        entry: dict[str, Any],
        images: list[Path],
        full_samples: list[dict[str, Any]],
        sfw_samples: list[dict[str, Any]],
        *,
        is_primary: bool,
    ) -> dict[str, Any]:
        nonlocal rate_limit_until, degraded_count
        sid = entry["speaker_id"]

        # Auxiliary endpoints get brief retry on transient errors before failing over to primary
        if not is_primary:
            aux_last_exc: Exception | None = None
            for aux_try in range(2):
                if cancel_event and cancel_event.is_set():
                    raise asyncio.CancelledError()
                try:
                    raw = await cl.complete_json(
                        system_prompt=_SYSTEM_PROMPT,
                        user_prompt=_build_user_prompt(entry, full_samples, bool(images)),
                        image_paths=images,
                        temperature=0.25,
                    )
                    if not isinstance(raw, dict):
                        raise ValueError("Expected JSON object from LLM.")
                    return raw
                except httpx.HTTPStatusError as exc:
                    aux_last_exc = exc
                    if exc.response.status_code in (429, 502, 503, 529) and aux_try == 0:
                        await asyncio.sleep(0.5)
                        continue
                    raise
                except Exception as exc:
                    aux_last_exc = exc
                    if _is_transient_error(exc) and aux_try == 0:
                        await asyncio.sleep(0.5)
                        continue
                    raise
            raise aux_last_exc or ValueError("Expected JSON object from LLM.")

        attempts: list[tuple[str, list[Path], list[dict[str, Any]]]] = []
        if images:
            attempts.append(("full_with_images", images, full_samples))
            attempts.append(("full_no_images", [], full_samples))
            attempts.append(("sfw_no_images", [], sfw_samples))
        else:
            attempts.append(("full_no_images", [], full_samples))
            attempts.append(("sfw_no_images", [], sfw_samples))

        last_exc: Exception | None = None
        max_same_retries = 2
        for idx_try, (cond_label, try_images, try_samples) in enumerate(attempts):
            if idx_try > 0 and last_exc is not None:
                degraded_count += 1
                errors.append(
                    f"{sid}: degraded_to={cond_label} after {_safe_error_label(last_exc)}"
                )
            transient_try = 0
            for rl_try in range(6):
                if cancel_event and cancel_event.is_set():
                    raise asyncio.CancelledError()
                await _wait_if_rate_limited()
                try:
                    raw = await cl.complete_json(
                        system_prompt=_SYSTEM_PROMPT,
                        user_prompt=_build_user_prompt(entry, try_samples, bool(try_images)),
                        image_paths=try_images,
                        temperature=0.25,
                    )
                    if not isinstance(raw, dict):
                        raise ValueError("Expected JSON object from LLM.")
                    return raw
                except httpx.HTTPStatusError as exc:
                    last_exc = exc
                    code = exc.response.status_code
                    if code in (429, 502, 503, 529) and rl_try < 5:
                        retry_after = exc.response.headers.get("retry-after")
                        try:
                            wait_s = float(retry_after) if retry_after else min(35.0, 3.0 * (2 ** rl_try))
                        except ValueError:
                            wait_s = min(35.0, 3.0 * (2 ** rl_try))
                        wait_s = max(2.0, min(wait_s, 45.0))
                        rate_limit_until = max(rate_limit_until, time.monotonic() + wait_s)
                        await asyncio.sleep(wait_s)
                        continue
                    break
                except Exception as exc:
                    last_exc = exc
                    if _is_transient_error(exc) and transient_try < max_same_retries:
                        wait_s = min(5.0, 0.25 * (2 ** transient_try))
                        transient_try += 1
                        await asyncio.sleep(wait_s)
                        continue
                    break
            if idx_try < len(attempts) - 1:
                await asyncio.sleep(0.5)
        raise last_exc or ValueError("Expected JSON object from LLM.")

    async def _analyze_one(entry: dict[str, Any]) -> None:
        nonlocal analyzed, failed, done, cancelled
        if cancel_event and cancel_event.is_set():
            cancelled = True
            return

        sid = entry["speaker_id"]
        images: list[Path] = []
        if with_images:
            # Prefer cropped SFW face icon only (avoids R18 full-body standing CGs triggering API refusals).
            if entry["face_image_paths"]:
                images.append(Path(entry["face_image_paths"][0]))
            elif entry["portrait_image_paths"]:
                images.append(Path(entry["portrait_image_paths"][0]))

        full_samples = entry["sample_lines"]
        sfw_samples = [
            s for s in full_samples
            if not _RE_NSFW_LINE.search((s.get("jp_text") or "") + " " + (s.get("clean_text") or ""))
        ][:6]

        worker_client, is_primary = await slot_queue.get()
        try:
            if cancel_event and cancel_event.is_set():
                cancelled = True
                return
            try:
                if is_primary:
                    async with primary_sem:
                        raw = await _call_attempts(
                            worker_client, entry, images, full_samples, sfw_samples, is_primary=True
                        )
                else:
                    try:
                        raw = await _call_attempts(
                            worker_client, entry, images, full_samples, sfw_samples, is_primary=False
                        )
                    except Exception:
                        # Instant failover to primary R18-friendly client
                        async with primary_sem:
                            raw = await _call_attempts(
                                client, entry, images, full_samples, sfw_samples, is_primary=True
                            )

                raw["speaker_id"] = sid
                res = apply_character_analyses(
                    db,
                    ws,
                    [raw],
                    apply_enabled_recommendation=apply_enabled_recommendation,
                    rebuild_cast=False,
                )
                if res["applied"] == 1:
                    analyzed += 1
                    updated_sp = db.get_speaker(sid)
                    done += 1
                    if analyzed % 25 == 0:
                        build_cast_file(db, ws / "cast" / "cast.json")
                    if on_progress:
                        on_progress(done, total, sid, updated_sp)
                else:
                    raise ValueError("; ".join(res["error_details"]))
            except asyncio.CancelledError:
                cancelled = True
            except Exception as exc:
                failed += 1
                done += 1
                err_msg = _safe_error_label(exc)
                errors.append(f"{sid}: {err_msg}")
                if on_progress:
                    on_progress(done, total, f"{sid} (failed: {err_msg})", None)
        finally:
            slot_queue.put_nowait((worker_client, is_primary))

    try:
        await asyncio.gather(*(_analyze_one(e) for e in targets))
    finally:
        if analyzed > 0:
            build_cast_file(db, ws / "cast" / "cast.json")
    return {
        "total": total,
        "analyzed": analyzed,
        "failed": failed,
        "pre_screened": pre_count,
        "degraded_count": degraded_count,
        "cancelled": cancelled,
        "errors": errors[:20],
    }
