"""On-demand enabled-speaker line translation, Irodori-TTS v5 style annotation, and quality audit."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections import Counter
from difflib import SequenceMatcher
from typing import Any, Callable, Literal

import httpx

from rpgv.ai.provider import LLMClient
from rpgv.db import ProjectDB
from rpgv.script.chunks import ALLOWED_SCOPED_TAGS, compute_dedup_key, validate_irodori_tags

ScriptMode = Literal["translate_missing", "annotate_style"]
SceneFilter = Literal["all", "r18"]

_RE_XML_TAGS = re.compile(r"</?[a-zA-Z0-9_]+>")
_RE_BRACKET_CUES = re.compile(r"\[([^\[\]]*)\]")
_RE_WS_PUNCT = re.compile(r"[\s　「」『』（）()【】…・、。,.!！?？―—\-~〜♡♥♪]+")
_RE_HAS_JP = re.compile(r"[\u3041-\u3096\u30a1-\u30fa]")
_RE_BAD_STYLE_CHARS = re.compile(r"[{}`\\]|LINES_JSON|line_id|style_caption|tts_text", re.IGNORECASE)
_RE_ASCII_CUE = re.compile(r"^[a-zA-Z0-9\s,\-'\.]+$")

_TRANSLATE_SYSTEM = """You are a professional Japanese RPG localization & voice script adapter.
Translate each dialogue item's `clean_text` into natural spoken Japanese (`jp_text`) matching the speaker's persona.
Set `tts_text` equal to `jp_text` (no RPG Maker control codes like \\C[n] or \\N[n]), and provide a brief Japanese `style_caption` describing delivery emotion (e.g. "優しく微笑みながら", "焦って叫ぶ").
Respond strictly as JSON: {"items": [{"line_id": 123, "jp_text": "...", "style_caption": "...", "tts_text": "..."}]}."""

_ANNOTATE_SYSTEM = f"""You are a Japanese voice acting director annotating RPG dialogue lines for Aratako/Irodori-TTS v5.
Preserve each line's exact Japanese `jp_text` wording without censoring, translating, truncating, or omitting any line_id. Produce:
- `style_caption`: concise natural Japanese vocal delivery description (6-40 chars) capturing breathiness, pitch, tempo, and emotion (e.g. "恥ずかしそうに甘い声で", "息を乱しながら妖艶に囁く", "吐息混じりに震える声で", "明るく元気に")
- `tts_text`: `jp_text` enriched with expressive Irodori-TTS v5 inline delivery cues where appropriate, keeping the original Japanese spoken words verbatim.
  - ALLOWED scoped XML tags ONLY (must be properly balanced): {", ".join(sorted(ALLOWED_SCOPED_TAGS))}
  - Short English vocal cues in square brackets are allowed: [pause], [gasp], [sigh], [soft breathy giggle], [nervous laugh], [panting softly], [breathy moan], [whispering softly], [trembling breath]
  - NEVER output any other <tag>, non-English text inside [...], or RPG Maker control codes (\\C[n], \\N[n], etc.).
Return EVERY input line_id strictly as JSON: {{"items": [{{"line_id": 123, "jp_text": "...", "style_caption": "...", "tts_text": "..."}}]}}."""


def _safe_error_label(exc: Exception) -> str:
    """Return a dialogue-free error label (exception class + HTTP status only) so raw text never leaks to logs."""
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTPStatusError({exc.response.status_code})"
    return type(exc).__name__


def _strip_tags_for_compare(text: str) -> str:
    s = _RE_XML_TAGS.sub("", text or "")
    s = _RE_BRACKET_CUES.sub("", s)
    return _RE_WS_PUNCT.sub("", s)


def validate_annotated_line(jp_text: str, style_caption: str, tts_text: str) -> list[str]:
    """Strict quality guard catching non-thinking Flash model glitches (tag errors, drift, truncation, noise)."""
    issues: list[str] = []
    jp = (jp_text or "").strip()
    style = (style_caption or "").strip()
    tts = (tts_text or "").strip()

    if not tts:
        issues.append("empty_tts")
        return issues

    tag_errs = validate_irodori_tags(tts)
    if tag_errs:
        if any("RPG Maker" in e for e in tag_errs):
            issues.append("control_code_leak")
        else:
            issues.append("invalid_tags")

    # Bracket cue sanity (catch unbalanced brackets, empty cues, non-ASCII or essay-length cues)
    if tts.count("[") != tts.count("]"):
        issues.append("unbalanced_brackets")
    else:
        for m in _RE_BRACKET_CUES.finditer(tts):
            inner = m.group(1).strip()
            if not inner or len(inner) > 45 or not _RE_ASCII_CUE.match(inner):
                issues.append("bad_bracket_cue")
                break

    # Style caption sanity (must be concise natural Japanese without prompt/JSON leakage)
    if not style or len(style) > 80 or _RE_BAD_STYLE_CHARS.search(style) or not _RE_HAS_JP.search(style):
        issues.append("bad_style_caption")

    # Original Japanese preservation check (catches non-thinking truncation, hallucination, or line_id swap)
    jp_core = _strip_tags_for_compare(jp)
    tts_core = _strip_tags_for_compare(tts)
    if jp_core:
        if not tts_core:
            issues.append("jp_stripped")
        elif len(jp_core) >= 6:
            len_ratio = len(tts_core) / float(len(jp_core))
            if len_ratio < 0.65 or len_ratio > 1.45:
                issues.append("jp_length_drift")
            else:
                sim = SequenceMatcher(None, jp_core, tts_core).ratio()
                if sim < 0.75:
                    issues.append("jp_text_drift")
        elif jp_core != tts_core and SequenceMatcher(None, jp_core, tts_core).ratio() < 0.6:
            issues.append("jp_text_drift")

    return issues


def audit_annotated_lines(db: ProjectDB, *, reset_bad: bool = False) -> dict[str, Any]:
    """Audit all annotated lines in project.db with zero raw dialogue text output.

    If `reset_bad=True`, clears `style_caption` and resets `tts_text = jp_text` on invalid rows
    so re-running `rpgv prepare annotate` automatically repairs them.
    """
    rows = db.conn.execute(
        """
        SELECT line_id, speaker_id, jp_text, style_caption, tts_text, status
        FROM lines
        WHERE status != 'skipped' AND style_caption != ''
        """
    ).fetchall()

    issue_counts: Counter[str] = Counter()
    bad_rows: list[dict[str, Any]] = []
    tagged_count = 0

    for r in rows:
        tts = r["tts_text"] or ""
        jp = r["jp_text"] or ""
        if "[" in tts or "<" in tts:
            tagged_count += 1
        issues = validate_annotated_line(jp, r["style_caption"] or "", tts)
        if issues:
            for code in issues:
                issue_counts[code] += 1
            bad_rows.append(dict(r))

    reset_count = 0
    if reset_bad and bad_rows:
        updates = []
        for r in bad_rows:
            jp = (r["jp_text"] or "").strip()
            sid = r["speaker_id"] or "narrator"
            dk = compute_dedup_key(sid, jp, "") if jp else None
            st = "prepared" if jp else "pending"
            updates.append(("", jp, dk, st, r["line_id"]))
        with db.conn:
            db.conn.executemany(
                """
                UPDATE lines
                SET style_caption = ?, tts_text = ?, dedup_key = ?, status = ?, updated_at = datetime('now')
                WHERE line_id = ?
                """,
                updates,
            )
            db.bump_rev(commit=False)
        reset_count = len(updates)

    return {
        "checked": len(rows),
        "clean": len(rows) - len(bad_rows),
        "bad": len(bad_rows),
        "tagged": tagged_count,
        "reset_count": reset_count,
        "issues_by_type": dict(issue_counts),
        "sample_bad_line_ids": [int(r["line_id"]) for r in bad_rows[:25]],
    }


def _build_scene_batches(targets: list[dict[str, Any]], batch_size: int) -> list[list[dict[str, Any]]]:
    """Group consecutive lines within the same (source_file, event_id) into context-preserving batches."""
    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_scene: tuple[str, Any] | None = None
    for row in targets:
        scene_key = (str(row.get("source_file") or ""), row.get("event_id"))
        if cur and (len(cur) >= batch_size or scene_key != cur_scene):
            batches.append(cur)
            cur = []
        cur.append(row)
        cur_scene = scene_key
    if cur:
        batches.append(cur)
    return batches


async def script_lines_with_llm(
    db: ProjectDB,
    client: LLMClient,
    *,
    mode: ScriptMode = "translate_missing",
    scene_filter: SceneFilter = "all",
    tier_filter: str | None = None,
    speaker_filter: str | None = None,
    batch_size: int = 25,
    limit: int | None = None,
    concurrency: int = 3,
    extra_clients: list[tuple[LLMClient, int]] | None = None,
    fallback_client: LLMClient | None = None,
    fallback_concurrency: int = 6,
    cancel_event: asyncio.Event | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Translate missing-JP lines or enrich style_caption/tags strictly for enabled speakers.

    Supports:
    - `scene_filter='r18'` (events showing ev_/cg_ pictures or heart cues)
    - Multi-channel parallel worker pool (`extra_clients`) with cross-channel retry on tail timeout/429
    - Primary->fallback failover (`fallback_client`) for GLM->DeepSeek routing
    - Strict inline quality validation rejecting non-thinking hallucinations/truncations at write time
    - Dialogue-free progress/error logging
    """
    clauses = [
        "l.status != 'skipped'",
        "(s.enabled IS NULL OR s.enabled = 1)",
    ]
    params: list[Any] = []
    if speaker_filter:
        clauses.append("l.speaker_id = ?")
        params.append(speaker_filter)
    if tier_filter:
        clauses.append("s.role_tier = ?")
        params.append(tier_filter)
    if mode == "translate_missing":
        clauses.append("(l.jp_text IS NULL OR l.jp_text = '')")
    else:
        clauses.append("l.jp_text IS NOT NULL AND l.jp_text != ''")
        clauses.append("l.style_caption = ''")

    cte_sql = ""
    join_sql = ""
    if scene_filter == "r18":
        cte_sql = """
        WITH r18_events AS (
            SELECT DISTINCT source_file, event_id
            FROM lines
            WHERE event_id IS NOT NULL
              AND source_file NOT LIKE 'Scripts.%'
              AND (
                  picture_name LIKE 'ev_%'
                  OR picture_name LIKE 'cg_%'
                  OR picture_name LIKE '%_h%'
                  OR jp_text LIKE '%♡%'
                  OR jp_text LIKE '%♥%'
              )
        )
        """
        join_sql = "LEFT JOIN r18_events re ON re.source_file = l.source_file AND re.event_id = l.event_id"
        clauses.append(
            "(re.event_id IS NOT NULL OR (l.source_file LIKE 'Scripts.%' AND (l.jp_text LIKE '%♡%' OR l.jp_text LIKE '%♥%')))"
        )

    lim_sql = f"LIMIT {int(limit)}" if limit and limit > 0 else ""
    rows = db.conn.execute(
        f"""
        {cte_sql}
        SELECT l.line_id, l.source_file, l.event_id, l.cmd_index, l.speaker_id, l.clean_text, l.jp_text,
               COALESCE(s.display_name, l.speaker_id, '') AS speaker_name,
               COALESCE(s.persona_summary, '') AS persona
        FROM lines l
        LEFT JOIN speakers s ON s.speaker_id = l.speaker_id
        {join_sql}
        WHERE {' AND '.join(clauses)}
        ORDER BY l.source_file ASC, l.event_id ASC, l.cmd_index ASC, l.line_id ASC
        {lim_sql}
        """,
        params,
    ).fetchall()
    targets = [dict(r) for r in rows]
    total = len(targets)
    if total == 0:
        return {
            "total": 0,
            "updated": 0,
            "failed": 0,
            "rejected_quality": 0,
            "primary_batches": 0,
            "fallback_batches": 0,
            "cancelled": False,
            "errors": [],
        }

    batches = _build_scene_batches(targets, max(1, batch_size))
    sys_prompt = _TRANSLATE_SYSTEM if mode == "translate_missing" else _ANNOTATE_SYSTEM

    # Pool mode: when extra_clients is provided (and no dedicated fallback_client), all channels share the queue
    pool_clients: list[tuple[str, LLMClient, int]] = [("ch1", client, max(1, concurrency))]
    for idx_ex, (ex_cl, ex_c) in enumerate(extra_clients or [], start=2):
        pool_clients.append((f"ch{idx_ex}", ex_cl, max(1, ex_c)))

    slot_queue: asyncio.Queue[tuple[str, LLMClient]] = asyncio.Queue()
    for ch_label, cl_obj, cap in pool_clients:
        for _ in range(cap):
            slot_queue.put_nowait((ch_label, cl_obj))

    fallback_sem = asyncio.Semaphore(max(1, fallback_concurrency))
    rl_until: dict[int, float] = {}

    updated = 0
    failed = 0
    rejected_quality = 0
    processed = 0
    primary_batches = 0
    fallback_batches = 0
    by_channel: Counter[str] = Counter()
    cancelled = False
    errors: list[str] = []

    async def _wait_rl(cl_obj: LLMClient) -> None:
        now = time.monotonic()
        until = rl_until.get(id(cl_obj), 0.0)
        if until > now:
            await asyncio.sleep(until - now)

    def _extract_valid_patches(
        res: Any,
        batch: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], int]:
        items_out = res.get("items") if isinstance(res, dict) else res
        if not isinstance(items_out, list):
            raise ValueError("Missing items list")
        by_id = {int(it["line_id"]): it for it in batch}
        valid_patches: list[dict[str, Any]] = []
        seen_ids: set[int] = set()
        bad_count = 0
        for out in items_out:
            if not isinstance(out, dict) or out.get("line_id") is None:
                continue
            try:
                lid = int(out["line_id"])
            except (TypeError, ValueError):
                continue
            if lid not in by_id or lid in seen_ids:
                continue
            seen_ids.add(lid)
            orig_jp = str(by_id[lid]["jp_text"] or "").strip()
            jp = orig_jp if (mode == "annotate_style" and orig_jp) else str(out.get("jp_text") or orig_jp).strip()
            tts = str(out.get("tts_text") or jp).strip()
            style = str(out.get("style_caption") or "").strip()

            if mode == "annotate_style":
                # First try strict check; if only tag/cue broke, sanitize tts back to verbatim jp while keeping valid style
                issues = validate_annotated_line(jp, style, tts)
                if issues:
                    non_style_issues = [i for i in issues if i != "bad_style_caption"]
                    if non_style_issues and "bad_style_caption" not in issues:
                        # Salvage valid style_caption with verbatim jp_text if tags/drift failed
                        if not validate_annotated_line(jp, style, jp):
                            tts = jp
                            issues = []
                if issues:
                    bad_count += 1
                    continue
            else:
                if validate_irodori_tags(tts):
                    tts = jp
                if not tts or validate_irodori_tags(tts):
                    bad_count += 1
                    continue

            valid_patches.append({
                "line_id": lid,
                "jp_text": jp,
                "style_caption": style,
                "tts_text": tts,
            })
        return valid_patches, bad_count

    async def _call_with_rl(cl_obj: LLMClient, user_prompt: str, batch: list[dict[str, Any]], max_rl: int = 5) -> tuple[list[dict[str, Any]], int]:
        last_exc: Exception | None = None
        for rl_try in range(max_rl):
            if cancel_event and cancel_event.is_set():
                raise asyncio.CancelledError()
            await _wait_rl(cl_obj)
            try:
                res = await cl_obj.complete_json(
                    system_prompt=sys_prompt,
                    user_prompt=user_prompt,
                    temperature=0.25,
                )
                patches, bad = _extract_valid_patches(res, batch)
                if not patches:
                    raise ValueError("EmptyValidPatches")
                return patches, bad
            except httpx.HTTPStatusError as exc:
                last_exc = exc
                if exc.response.status_code in (429, 502, 503, 529) and rl_try < max_rl - 1:
                    retry_after = exc.response.headers.get("retry-after")
                    try:
                        wait_s = float(retry_after) if retry_after else min(35.0, 3.0 * (2 ** rl_try))
                    except ValueError:
                        wait_s = min(35.0, 3.0 * (2 ** rl_try))
                    wait_s = max(2.0, min(wait_s, 45.0))
                    rl_until[id(cl_obj)] = max(rl_until.get(id(cl_obj), 0.0), time.monotonic() + wait_s)
                    await asyncio.sleep(wait_s)
                    continue
                raise
            except Exception as exc:
                last_exc = exc
                raise
        raise last_exc or RuntimeError("Exhausted")

    async def _run_batch(b_idx: int, batch: list[dict[str, Any]]) -> None:
        nonlocal updated, failed, rejected_quality, processed, primary_batches, fallback_batches, cancelled
        if cancel_event and cancel_event.is_set():
            cancelled = True
            return

        payload_items = [
            {
                "line_id": it["line_id"],
                "speaker": it["speaker_name"],
                "persona": it["persona"],
                "clean_text": it["clean_text"],
                "jp_text": it["jp_text"] or "",
            }
            for it in batch
        ]
        user_prompt = "Process these dialogue lines in order.\nLINES_JSON:\n" + json.dumps(
            payload_items, ensure_ascii=False
        )

        ch_label, worker_client = await slot_queue.get()
        used_source = ch_label
        valid_patches: list[dict[str, Any]] = []
        bad_count = 0

        try:
            if cancel_event and cancel_event.is_set():
                cancelled = True
                return
            primary_ok = False
            primary_err: Exception | None = None
            try:
                max_rl = 1 if fallback_client is not None else 4
                valid_patches, bad_count = await _call_with_rl(worker_client, user_prompt, batch, max_rl=max_rl)
                min_accept = max(1, int(len(batch) * 0.6))
                if len(valid_patches) >= min_accept:
                    primary_ok = True
                    primary_batches += 1
                    by_channel[ch_label] += 1
                else:
                    primary_err = ValueError("PartialBatch")
            except Exception as exc:
                primary_err = exc

            if not primary_ok:
                # 1. Dedicated fallback client (e.g. GLM -> DeepSeek)
                if fallback_client is not None:
                    used_source = "fallback"
                    async with fallback_sem:
                        valid_patches, bad_count = await _call_with_rl(fallback_client, user_prompt, batch, max_rl=5)
                    fallback_batches += 1
                    by_channel["fallback"] += 1
                # 2. Cross-channel retry in multi-channel pool (e.g. ch1 timeout -> retry on ch2, or retry once)
                else:
                    alt_pairs = [(lbl, cl_o) for lbl, cl_o, _ in pool_clients if cl_o is not worker_client]
                    retry_label, retry_cl = alt_pairs[0] if alt_pairs else (ch_label, worker_client)
                    used_source = f"{retry_label}_retry"
                    valid_patches, bad_count = await _call_with_rl(retry_cl, user_prompt, batch, max_rl=4)
                    fallback_batches += 1
                    by_channel[retry_label] += 1

            if valid_patches:
                patch_res = db.patch_lines(valid_patches)
                updated += patch_res["updated"]
                rejected_quality += bad_count
                failed += patch_res["errors"] + bad_count
            else:
                failed += len(batch)
        except asyncio.CancelledError:
            cancelled = True
        except Exception as exc:
            failed += len(batch)
            errors.append(f"batch_{b_idx + 1}: {_safe_error_label(exc)}")
        finally:
            slot_queue.put_nowait((ch_label, worker_client))
            processed += len(batch)
            if on_progress:
                on_progress(
                    min(processed, total),
                    total,
                    f"batch {b_idx + 1}/{len(batches)} ({used_source}, ok={updated}, fail={failed})",
                )

    await asyncio.gather(*(_run_batch(i, b) for i, b in enumerate(batches)))
    return {
        "total": total,
        "updated": updated,
        "failed": failed,
        "rejected_quality": rejected_quality,
        "primary_batches": primary_batches,
        "fallback_batches": fallback_batches,
        "by_channel": dict(by_channel),
        "cancelled": cancelled,
        "errors": errors[:20],
    }
