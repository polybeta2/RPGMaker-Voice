"""On-demand enabled-speaker line translation, Irodori-TTS v5 style annotation, and quality audit."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from typing import Any, Callable, Literal

import httpx

from rpgv.ai.provider import LLMClient
from rpgv.ai.r18 import r18_events_cte_sql, r18_predicate_sql
from rpgv.db import ProjectDB
from rpgv.script.chunks import ALLOWED_SCOPED_TAGS, compute_dedup_key, validate_irodori_tags

ScriptMode = Literal["translate_missing", "annotate_style"]
SceneFilter = Literal["all", "r18"]

ALLOWED_EVENT_CUES: frozenset[str] = frozenset({
    "pause",
    "gasp",
    "sigh",
    "soft breathy giggle",
    "soft breathy chuckle",
    "nervous laugh",
    "panting softly",
    "breathy panting",
    "breathy moan",
    "breathy gasp",
    "breathy sigh",
    "sharp gasp",
    "soft inhalation",
    "soft sigh",
    "whispering softly",
    "trembling breath",
})

ALLOWED_DELIVERY_CUES: frozenset[str] = frozenset({
    "calm, conversational",
    "calm, polite",
    "authoritative, calm",
    "gentle, warm",
    "affectionate, warm",
    "playful, assertive",
    "gentle, steady",
    "playful, boastful",
    "warm, reassuring",
    "cheerful, animated",
    "playful, amused",
    "playful, teasing",
    "boastful, assertive",
    "serious, measured",
    "stern, commanding",
    "angry, fierce",
    "disgusted, cold",
    "fearful, trembling",
    "embarrassed, flustered",
    "alarmed, urgent",
    "astonished, flustered",
    "hesitant, shy",
    "sorrowful, soft",
    "tearful, trembling",
    "hushed, reflective",
    "exasperated, calm",
    "alluring, calm",
    "alluring, teasing",
    "affectionate, breathy",
    "authoritative, alluring",
    "breathless, breathy",
    "bashful, trembling",
    "anxious, breathless",
    "breathless, strained",
    "alarmed, flustered",
    "breathy, weak",
    "flustered, breathless",
    "breathy, trembling",
})

ALLOWED_BRACKET_CUES: frozenset[str] = ALLOWED_EVENT_CUES | ALLOWED_DELIVERY_CUES

_RE_XML_TAGS = re.compile(r"</?[a-zA-Z0-9_]+>")
_RE_BRACKET_CUES = re.compile(r"\[([^\[\]]*)\]")
_RE_WS_PUNCT = re.compile(r"[\s　「」『』（）()【】〈〉《》［］…・、。,.!！?？―—\-~〜♡♥♪]+")
_RE_HAS_JP = re.compile(r"[\u3041-\u3096\u30a1-\u30fa\u4e00-\u9fff]")
_RE_BAD_STYLE_CHARS = re.compile(r"[{}`\\]|LINES_JSON|line_id|style_caption|tts_text", re.IGNORECASE)

_TRANSLATE_SYSTEM = """You are a professional Japanese RPG localization & voice script adapter.
Translate each dialogue item's `clean_text` into natural spoken Japanese (`jp_text`) matching the speaker's persona.
Set `tts_text` equal to `jp_text` (no RPG Maker control codes like \\C[n] or \\N[n]), and provide a brief Japanese `style_caption` describing delivery emotion (e.g. "優しく微笑みながら", "焦って叫ぶ").
Respond strictly as JSON: {"items": [{"line_id": 123, "jp_text": "...", "style_caption": "...", "tts_text": "..."}]}."""

_ANNOTATE_SYSTEM = f"""You are a Japanese voice acting director annotating RPG dialogue lines for Aratako/Irodori-TTS v5.
Preserve each line's exact Japanese `jp_text` wording without censoring, translating, truncating, or omitting any line_id.

CRITICAL SCENE CONTINUITY RULES:
1. Read `SCENE_CONTEXT` (narrator stage directions, previous scene state, BGM/face/balloon cues, and preceding annotated lines) BEFORE annotating `LINES_JSON`.
2. Maintain emotional continuity across a scene. Do NOT abruptly flip a speaker into harsh/authoritative delivery merely because a line uses archaic pronouns (余/貴様/のじゃ) or exclamation marks! If a proud character is being affectionate/playful and their `face` stays unchanged (`face_changed` is absent/false), preserve the warm scene atmosphere with a composite `style_caption` (e.g. "甘えるような柔らかな空気を保ちつつ、少し強がる口調で").
3. Treat explicit `face_changed: true`, BGM/CG switches, dramatic cues (`shake`/`flash`/`balloon:anger`), or narrator stage directions as real emotional turning points.

Produce for EVERY input item in `LINES_JSON`:
- `style_caption`: concise natural Japanese vocal delivery description (6-48 chars) capturing scene mood + breathiness, pitch, tempo, and emotion (e.g. "甘えるような柔らかな空気を保ちつつ、少し強がる", "恥ずかしそうに甘い声で", "息を乱しながら妖艶に囁く", "明るく元気に")
- `tts_text`: `jp_text` enriched with expressive Irodori-TTS v5 inline delivery cues where appropriate, keeping the original Japanese spoken words verbatim.
  - ALLOWED scoped XML tags ONLY (must be properly balanced): {", ".join(sorted(ALLOWED_SCOPED_TAGS))}
  - Short English vocal cues in square brackets are allowed: [pause], [gasp], [sigh], [soft breathy giggle], [nervous laugh], [panting softly], [breathy moan], [whispering softly], [trembling breath]
  - NEVER output any other <tag>, non-English text inside [...], or RPG Maker control codes (\\C[n], \\N[n], etc.).
Return STRICT JSON: {{"scene_state": "1 concise Japanese sentence summarizing the current scene mood & speakers' emotional states for the next chunk", "items": [{{"line_id": 123, "jp_text": "...", "style_caption": "...", "tts_text": "..."}}]}}."""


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

    # Bracket cue sanity (catch unbalanced brackets, empty cues, or non-whitelisted cues)
    if tts.count("[") != tts.count("]"):
        issues.append("unbalanced_brackets")
    else:
        for m in _RE_BRACKET_CUES.finditer(tts):
            inner = m.group(1).strip().lower()
            if not inner or len(inner) > 45 or inner not in ALLOWED_BRACKET_CUES:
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
    elif tts_core:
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


def _group_targets_by_scene(
    targets: list[dict[str, Any]],
    batch_size: int,
) -> list[tuple[tuple[str, Any, int], list[list[dict[str, Any]]]]]:
    """Group targets into ordered scenes, each split into sequential batches (parallel across scenes, serial within a scene)."""
    by_scene: dict[tuple[str, Any, int], list[dict[str, Any]]] = defaultdict(list)
    scene_order: list[tuple[str, Any, int]] = []
    for row in targets:
        skey = (str(row.get("source_file") or ""), row.get("event_id"), int(row.get("page_index") or 0))
        if skey not in by_scene:
            scene_order.append(skey)
        by_scene[skey].append(row)

    out: list[tuple[tuple[str, Any, int], list[list[dict[str, Any]]]]] = []
    bs = max(1, batch_size)
    for skey in scene_order:
        rows = by_scene[skey]
        chunks = [rows[i : i + bs] for i in range(0, len(rows), bs)]
        out.append((skey, chunks))
    return out


def _format_scene_context_block(
    *,
    scene_key: tuple[str, Any, int],
    scene_all_rows: list[dict[str, Any]],
    batch: list[dict[str, Any]],
    rolling_scene_state: str,
    prev_annotated: list[dict[str, str]],
    beat_summary: str = "",
) -> str:
    """Build a compact read-only SCENE_CONTEXT transcript (narrators, stage cues, overlap, rolling state)."""
    if not batch:
        return ""
    lines_txt: list[str] = []
    src, ev_id, pg = scene_key
    lines_txt.append(f"Scene: {src} (event={ev_id}, page={pg})")
    if beat_summary:
        lines_txt.append(f"DirectorBeatHint: {beat_summary}")
    if rolling_scene_state:
        lines_txt.append(f"PreviousChunkState: {rolling_scene_state}")
    if prev_annotated:
        lines_txt.append("RecentAnnotatedLines (read-only continuity anchor):")
        for pa in prev_annotated:
            lines_txt.append(
                f"  - L{pa['line_id']} [{pa['speaker']}] (style={pa['style']}): {pa['text']}"
            )

    # Extract surrounding & interleaved non-target lines (narrator stage directions, other NPCs)
    if scene_all_rows:
        target_ids = {int(b["line_id"]) for b in batch}
        idx_map = {int(r["line_id"]): idx for idx, r in enumerate(scene_all_rows)}
        batch_pos = [idx_map[lid] for lid in target_ids if lid in idx_map]
        if batch_pos:
            lo = max(0, min(batch_pos) - 4)
            hi = min(len(scene_all_rows) - 1, max(batch_pos) + 2)
            ctx_notes: list[str] = []
            for j in range(lo, hi + 1):
                r = scene_all_rows[j]
                rlid = int(r["line_id"])
                if rlid in target_ids:
                    continue
                spk = str(r.get("speaker_name") or r.get("speaker_id") or "Narrator")
                txt = str(r.get("jp_text") or r.get("clean_text") or "").replace("\n", " ").strip()
                if not txt:
                    continue
                if len(txt) > 80:
                    txt = txt[:78] + "…"
                meta_parts: list[str] = []
                if r.get("bgm_name"):
                    meta_parts.append(f"bgm={r['bgm_name']}")
                if r.get("scene_cues"):
                    meta_parts.append(f"cues={r['scene_cues']}")
                if r.get("style_caption"):
                    meta_parts.append(f"style={r['style_caption']}")
                meta_str = f" ({', '.join(meta_parts)})" if meta_parts else ""
                ctx_notes.append(f"  - L{rlid} [{spk}]{meta_str}: {txt}")
            if ctx_notes:
                lines_txt.append("SurroundingNonTargetContext (narrator / stage cues / other lines, DO NOT output):")
                lines_txt.extend(ctx_notes[:24])

    return "\n".join(lines_txt)


async def script_lines_with_llm(
    db: ProjectDB,
    client: LLMClient,
    *,
    mode: ScriptMode = "translate_missing",
    scene_filter: SceneFilter = "all",
    tier_filter: str | None = None,
    speaker_filter: str | None = None,
    batch_size: int = 40,
    context_overlap: int = 5,
    limit: int | None = None,
    concurrency: int = 3,
    extra_clients: list[tuple[LLMClient, int]] | None = None,
    fallback_client: LLMClient | None = None,
    fallback_concurrency: int = 6,
    cancel_event: asyncio.Event | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Translate missing-JP lines or enrich style_caption/tags strictly for enabled speakers.

    Upgraded Scene-Aware Director pipeline (Part B):
    - Orders strictly by `(source_file, event_id, page_index, cmd_index, line_id)` (no cross-page mix)
    - Runs different scenes concurrently while executing chunks WITHIN the same scene sequentially
      with rolling `scene_state` summary + `context_overlap` previously annotated lines
    - Injects read-only narrator/stage-direction lines plus face/face_changed/pic/bgm/scene_cues metadata
    - Supports `scene_filter='r18'`, multi-channel pool (`extra_clients`), GLM->DeepSeek fallback,
      and strict inline quality validation
    """
    clauses = [
        "l.status != 'skipped'",
        "(s.enabled IS NULL OR s.enabled = 1)",
    ]
    params: list[Any] = []
    if speaker_filter:
        clauses.append("l.speaker_id = ?")
        params.append(speaker_filter)
    if tier_filter and tier_filter != "all":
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
        cte_sql = r18_events_cte_sql()
        join_sql = "LEFT JOIN r18_events re ON re.source_file = l.source_file AND re.event_id = l.event_id"
        clauses.append(f"(re.event_id IS NOT NULL OR {r18_predicate_sql('l')})")

    lim_sql = f"LIMIT {int(limit)}" if limit and limit > 0 else ""
    rows = db.conn.execute(
        f"""
        {cte_sql}
        SELECT l.line_id, l.source_file, l.event_id, l.page_index, l.cmd_index,
               l.face_name, l.face_index, l.picture_name,
               COALESCE(l.bgm_name, '') AS bgm_name,
               COALESCE(l.scene_cues, '') AS scene_cues,
               l.speaker_id, l.clean_text, l.jp_text,
               COALESCE(s.display_name, l.speaker_id, '') AS speaker_name,
               COALESCE(s.persona_summary, '') AS persona
        FROM lines l
        LEFT JOIN speakers s ON s.speaker_id = l.speaker_id
        {join_sql}
        WHERE {' AND '.join(clauses)}
        ORDER BY l.source_file ASC, l.event_id ASC, l.page_index ASC, l.cmd_index ASC, l.line_id ASC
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
            "scenes_processed": 0,
            "cancelled": False,
            "errors": [],
        }

    scene_groups = _group_targets_by_scene(targets, max(1, batch_size))
    total_batches = sum(len(chunks) for _, chunks in scene_groups)
    sys_prompt = _TRANSLATE_SYSTEM if mode == "translate_missing" else _ANNOTATE_SYSTEM

    # Pre-fetch full ordered scene rows (including narrators & neighbor lines) for all target scenes
    target_scene_keys = {sk for sk, _ in scene_groups}
    target_files = sorted({sf for sf, _, _ in target_scene_keys})
    scene_all_rows_map: dict[tuple[str, Any, int], list[dict[str, Any]]] = defaultdict(list)
    for f_start in range(0, len(target_files), 400):
        f_chunk = target_files[f_start : f_start + 400]
        ph = ",".join("?" for _ in f_chunk)
        ctx_rows = db.conn.execute(
            f"""
            SELECT l.line_id, l.source_file, l.event_id, l.page_index, l.cmd_index,
                   l.face_name, l.face_index, l.picture_name,
                   COALESCE(l.bgm_name, '') AS bgm_name,
                   COALESCE(l.scene_cues, '') AS scene_cues,
                   l.speaker_id, l.clean_text, l.jp_text, l.style_caption,
                   COALESCE(s.display_name, l.speaker_id, 'Narrator') AS speaker_name
            FROM lines l
            LEFT JOIN speakers s ON s.speaker_id = l.speaker_id
            WHERE l.status != 'skipped' AND l.source_file IN ({ph})
            ORDER BY l.source_file ASC, l.event_id ASC, l.page_index ASC, l.cmd_index ASC, l.line_id ASC
            """,
            f_chunk,
        ).fetchall()
        for cr in ctx_rows:
            sk = (str(cr["source_file"]), cr["event_id"], int(cr["page_index"] or 0))
            if sk in target_scene_keys:
                scene_all_rows_map[sk].append(dict(cr))

    # Optional cached Scene Beat Maps (Part C) enrich LLM scene context for free if present
    scene_beats_map = db.get_all_scene_beats()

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
    completed_batches = 0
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
    ) -> tuple[list[dict[str, Any]], int, str]:
        scene_state = ""
        if isinstance(res, dict):
            scene_state = str(res.get("scene_state") or "").strip()
            if len(scene_state) > 160:
                scene_state = scene_state[:158] + "…"
            items_out = res.get("items")
        else:
            items_out = res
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
        return valid_patches, bad_count, scene_state

    async def _call_with_rl(
        cl_obj: LLMClient,
        user_prompt: str,
        batch: list[dict[str, Any]],
        max_rl: int = 5,
    ) -> tuple[list[dict[str, Any]], int, str]:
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
                patches, bad, state_str = _extract_valid_patches(res, batch)
                if not patches:
                    raise ValueError("EmptyValidPatches")
                return patches, bad, state_str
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

    async def _run_single_batch(
        scene_key: tuple[str, Any, int],
        batch: list[dict[str, Any]],
        *,
        rolling_scene_state: str,
        prev_annotated: list[dict[str, str]],
        last_face_by_spk: dict[str, str],
        beat_summary: str,
    ) -> tuple[str, list[dict[str, str]]]:
        nonlocal updated, failed, rejected_quality, processed, completed_batches
        nonlocal primary_batches, fallback_batches, cancelled
        if cancel_event and cancel_event.is_set():
            cancelled = True
            return rolling_scene_state, prev_annotated

        payload_items: list[dict[str, Any]] = []
        last_pic = ""
        last_bgm = ""
        for it in batch:
            sid = str(it.get("speaker_id") or "")
            item_obj: dict[str, Any] = {
                "line_id": it["line_id"],
                "speaker": it["speaker_name"],
                "persona": it["persona"],
                "clean_text": it["clean_text"],
                "jp_text": it["jp_text"] or "",
            }
            fn = str(it.get("face_name") or "")
            if fn:
                fkey = f"{fn}:{int(it.get('face_index') or 0)}"
                item_obj["face"] = fkey
                prev_f = last_face_by_spk.get(sid)
                if prev_f is not None and prev_f != fkey:
                    item_obj["face_changed"] = True
                last_face_by_spk[sid] = fkey
            pic = str(it.get("picture_name") or "")
            if pic and pic != last_pic:
                item_obj["pic"] = pic
                last_pic = pic
            bgm = str(it.get("bgm_name") or "")
            if bgm and bgm != last_bgm:
                item_obj["bgm"] = bgm
                last_bgm = bgm
            cues = str(it.get("scene_cues") or "")
            if cues:
                item_obj["cues"] = cues
            payload_items.append(item_obj)

        ctx_block = _format_scene_context_block(
            scene_key=scene_key,
            scene_all_rows=scene_all_rows_map.get(scene_key, []),
            batch=batch,
            rolling_scene_state=rolling_scene_state,
            prev_annotated=prev_annotated,
            beat_summary=beat_summary,
        )
        prompt_parts = ["Process these dialogue lines in order, preserving scene emotional continuity."]
        if ctx_block:
            prompt_parts.append("SCENE_CONTEXT:\n" + ctx_block)
        prompt_parts.append("LINES_JSON:\n" + json.dumps(payload_items, ensure_ascii=False))
        user_prompt = "\n\n".join(prompt_parts)

        ch_label, worker_client = await slot_queue.get()
        used_source = ch_label
        valid_patches: list[dict[str, Any]] = []
        bad_count = 0
        next_state = rolling_scene_state
        next_overlap = prev_annotated

        try:
            if cancel_event and cancel_event.is_set():
                cancelled = True
                return next_state, next_overlap
            primary_ok = False
            try:
                max_rl = 1 if fallback_client is not None else 4
                valid_patches, bad_count, new_state = await _call_with_rl(
                    worker_client, user_prompt, batch, max_rl=max_rl
                )
                min_accept = max(1, int(len(batch) * 0.6))
                if len(valid_patches) >= min_accept:
                    primary_ok = True
                    primary_batches += 1
                    by_channel[ch_label] += 1
                    if new_state:
                        next_state = new_state
            except Exception:
                primary_ok = False

            if not primary_ok:
                if fallback_client is not None:
                    used_source = "fallback"
                    async with fallback_sem:
                        valid_patches, bad_count, new_state = await _call_with_rl(
                            fallback_client, user_prompt, batch, max_rl=5
                        )
                    fallback_batches += 1
                    by_channel["fallback"] += 1
                    if new_state:
                        next_state = new_state
                else:
                    alt_pairs = [(lbl, cl_o) for lbl, cl_o, _ in pool_clients if cl_o is not worker_client]
                    retry_label, retry_cl = alt_pairs[0] if alt_pairs else (ch_label, worker_client)
                    used_source = f"{retry_label}_retry"
                    valid_patches, bad_count, new_state = await _call_with_rl(
                        retry_cl, user_prompt, batch, max_rl=4
                    )
                    fallback_batches += 1
                    by_channel[retry_label] += 1
                    if new_state:
                        next_state = new_state

            if valid_patches:
                patch_res = db.patch_lines(valid_patches)
                updated += patch_res["updated"]
                rejected_quality += bad_count
                failed += patch_res["errors"] + bad_count

                # Update sliding-window continuity anchor for the next chunk in this scene
                if context_overlap > 0:
                    by_lid_meta = {int(it["line_id"]): it for it in batch}
                    tail = valid_patches[-context_overlap:]
                    next_overlap = [
                        {
                            "line_id": str(p["line_id"]),
                            "speaker": str(by_lid_meta.get(int(p["line_id"]), {}).get("speaker_name") or ""),
                            "style": str(p.get("style_caption") or ""),
                            "text": str(p.get("jp_text") or "").replace("\n", " ")[:64],
                        }
                        for p in tail
                    ]
            else:
                failed += len(batch)
        except asyncio.CancelledError:
            cancelled = True
        except Exception as exc:
            failed += len(batch)
            errors.append(f"scene_{scene_key[0]}_ev{scene_key[1]}_pg{scene_key[2]}: {_safe_error_label(exc)}")
        finally:
            slot_queue.put_nowait((ch_label, worker_client))
            processed += len(batch)
            completed_batches += 1
            if on_progress:
                on_progress(
                    min(processed, total),
                    total,
                    f"batch {completed_batches}/{total_batches} ({used_source}, ok={updated}, fail={failed})",
                )
        return next_state, next_overlap

    async def _run_scene(scene_key: tuple[str, Any, int], chunks: list[list[dict[str, Any]]]) -> None:
        skey_str = db.make_scene_key(scene_key[0], scene_key[1], scene_key[2])
        beat_rec = scene_beats_map.get(skey_str)
        beat_summary = str(beat_rec.get("scene_mood") or "").strip() if beat_rec else ""
        rolling_state = ""
        prev_ann: list[dict[str, str]] = []
        last_face_by_spk: dict[str, str] = {}
        for chunk in chunks:
            if cancel_event and cancel_event.is_set():
                break
            rolling_state, prev_ann = await _run_single_batch(
                scene_key,
                chunk,
                rolling_scene_state=rolling_state,
                prev_annotated=prev_ann,
                last_face_by_spk=last_face_by_spk,
                beat_summary=beat_summary,
            )

    await asyncio.gather(*(_run_scene(sk, chunks) for sk, chunks in scene_groups))
    return {
        "total": total,
        "updated": updated,
        "failed": failed,
        "rejected_quality": rejected_quality,
        "primary_batches": primary_batches,
        "fallback_batches": fallback_batches,
        "scenes_processed": len(scene_groups),
        "by_channel": dict(by_channel),
        "cancelled": cancelled,
        "errors": errors[:20],
    }
