"""Hybrid Scene Director (Part C): Ultra-low-token LLM Scene Beat Map + local prosody fusion.

Instead of asking an LLM to rewrite 250,000 lines of JSON one batch at a time (expensive and prone
to cross-batch amnesia), the Scene Director feeds each COMPLETE RPG Maker scene
`(source_file, event_id, page_index)` — including narrator stage directions, face changes, BGM,
and balloon cues — to the LLM ONCE and requests only a compact Scene Beat Map:

    {
      "scene_mood": "二人きりで甘え合う親密で柔らかな空気",
      "beats": [
        {
          "start_line_id": 1001,
          "end_line_id": 1018,
          "mood_tag": "affectionate",
          "mood_ja": "甘え・親密",
          "speaker_moods": {
            "alice": "甘えるように柔らかく、強がっても可愛らしさを残す",
            "luka": "照れつつも優しく受け止める"
          }
        }
      ]
    }

Output tokens shrink by 10-20x, every scene is understood holistically, and `annotate_lines_locally()`
automatically fuses the persisted `scene_beats` records with CPU ONNX emotion smoothing + verbatim
Japanese Irodori-TTS v5 tag generation.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Literal

import httpx

from rpgv.ai.local_style import AutoSceneFilter, annotate_lines_locally
from rpgv.ai.provider import LLMClient
from rpgv.db import ProjectDB

VALID_MOOD_TAGS = frozenset({
    "affectionate",
    "playful",
    "gentle",
    "comedic",
    "intimate",
    "sad",
    "tense",
    "angry",
    "serious",
    "neutral",
})

_RE_HAS_JP = re.compile(r"[\u3041-\u3096\u30a1-\u30fa]")
_RE_BAD_CHARS = re.compile(r"[{}`\\\[\]]")

_SCENE_DIRECTOR_SYSTEM = """You are a senior Japanese voice acting director planning emotional arcs for an RPG scene.
You will read an ENTIRE scene transcript in chronological order (including narrator stage directions, face expression IDs, BGM, pictures, and balloon/shake cues).
Do NOT rewrite dialogue lines. Instead, segment the scene into 1-8 coherent emotional beats (`beats`) covering every line_id from first to last.

RULES:
1. Choose `mood_tag` strictly from: affectionate, playful, gentle, comedic, intimate, sad, tense, angry, serious, neutral.
2. Recognize emotional continuity: if a proud/archaic character (using 余/貴様/のじゃ) is acting affectionate or playful, DO NOT misclassify them as angry/authoritative — write a composite Japanese delivery direction in `speaker_moods` such as "甘えるように柔らかく、強がっても可愛らしさを残す".
3. Split into a new beat ONLY when the scene's atmosphere genuinely shifts (e.g., BGM change, dramatic event, face expression shift, sudden attack, emotional confession).
4. In `speaker_moods`, map each active speaker's exact `speaker_id` (from `[spk=<id>|...]`) to a concise natural Japanese vocal delivery instruction (8-42 chars).
5. Keep `scene_mood` and `mood_ja` concise natural Japanese (<=36 chars).

Return STRICT JSON ONLY:
{
  "scene_mood": "整场戏的简短日语基调描述",
  "beats": [
    {
      "start_line_id": 1001,
      "end_line_id": 1018,
      "mood_tag": "affectionate",
      "mood_ja": "甘え・親密",
      "speaker_moods": {
        "alice": "甘えるように柔らかく、強がっても可愛らしさを残す"
      }
    }
  ]
}"""


def _safe_error_label(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTPStatusError({exc.response.status_code})"
    return type(exc).__name__


def _clean_jp_phrase(val: Any, *, max_len: int = 44) -> str:
    s = _RE_BAD_CHARS.sub("", str(val or "")).replace("\n", " ").strip().rstrip("。、, ")
    if len(s) > max_len:
        s = s[: max_len - 1].rstrip("。、, ")
    if not s or not _RE_HAS_JP.search(s):
        return ""
    return s


def _format_scene_transcript(
    scene_key: tuple[str, Any, int],
    rows: list[dict[str, Any]],
    *,
    prev_beat_summary: str = "",
) -> str:
    """Format a scene (or window of a very long scene) into a compact director script."""
    src, ev_id, pg = scene_key
    header = [f"SCENE: {src} (event={ev_id}, page={pg}, lines={len(rows)})"]
    if prev_beat_summary:
        header.append(f"PREVIOUS_WINDOW_MOOD: {prev_beat_summary}")

    # List active speakers & personas briefly at top so LLM knows character archetypes
    seen_spks: dict[str, str] = {}
    for r in rows:
        sid = str(r.get("speaker_id") or "narrator")
        if sid == "narrator" or sid in seen_spks:
            continue
        name = str(r.get("display_name") or sid)
        persona = str(r.get("persona_summary") or "").replace("\n", " ").strip()[:50]
        seen_spks[sid] = f"{sid} ({name}): {persona}" if persona else f"{sid} ({name})"
    if seen_spks:
        header.append("SPEAKERS: " + " | ".join(list(seen_spks.values())[:16]))

    lines_out: list[str] = []
    last_bgm = ""
    last_pic = ""
    last_face: dict[str, str] = {}
    for r in rows:
        lid = int(r["line_id"])
        sid = str(r.get("speaker_id") or "narrator")
        name = str(r.get("display_name") or sid)
        txt = str(r.get("jp_text") or r.get("clean_text") or "").replace("\n", " / ").strip()
        if not txt:
            continue
        if len(txt) > 100:
            txt = txt[:98] + "…"

        tags: list[str] = [f"spk={sid}" if sid != "narrator" else "Narrator"]
        if sid != "narrator" and name and name != sid:
            tags.append(name)
        fn = str(r.get("face_name") or "")
        if fn:
            fk = f"{fn}:{int(r.get('face_index') or 0)}"
            prev_f = last_face.get(sid)
            if prev_f != fk:
                tags.append(f"face={fk}" + ("*" if prev_f is not None else ""))
                last_face[sid] = fk
        pic = str(r.get("picture_name") or "")
        if pic and pic != last_pic:
            tags.append(f"pic={pic}")
            last_pic = pic
        bgm = str(r.get("bgm_name") or "")
        if bgm and bgm != last_bgm:
            tags.append(f"bgm={bgm}")
            last_bgm = bgm
        cues = str(r.get("scene_cues") or "")
        if cues:
            tags.append(f"cues={cues}")

        lines_out.append(f"L{lid} [{'|'.join(tags)}] {txt}")

    return "\n".join(header) + "\nTRANSCRIPT:\n" + "\n".join(lines_out)


def _sanitize_beat_response(
    res: Any,
    window_rows: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """Validate and normalize LLM Beat Map output into clean, bounded records."""
    if not isinstance(res, dict):
        raise ValueError("Beat map response must be a JSON object")

    lids = [int(r["line_id"]) for r in window_rows]
    min_lid, max_lid = min(lids), max(lids)
    scene_mood = _clean_jp_phrase(res.get("scene_mood"), max_len=40)

    raw_beats = res.get("beats")
    clean_beats: list[dict[str, Any]] = []
    if isinstance(raw_beats, list):
        for b in raw_beats:
            if not isinstance(b, dict):
                continue
            try:
                s_id = int(b.get("start_line_id") or min_lid)
                e_id = int(b.get("end_line_id") or max_lid)
            except (TypeError, ValueError):
                continue
            if e_id < s_id:
                s_id, e_id = e_id, s_id
            s_id = max(min_lid, min(max_lid, s_id))
            e_id = max(s_id, min(max_lid, e_id))

            mtag = str(b.get("mood_tag") or "neutral").strip().lower()
            if mtag not in VALID_MOOD_TAGS:
                mtag = "neutral"
            mood_ja = _clean_jp_phrase(b.get("mood_ja"), max_len=32) or scene_mood

            spk_moods_clean: dict[str, str] = {}
            raw_sm = b.get("speaker_moods")
            if isinstance(raw_sm, dict):
                for k, v in raw_sm.items():
                    key = str(k or "").strip()
                    val = _clean_jp_phrase(v, max_len=46)
                    if key and val:
                        spk_moods_clean[key] = val

            if not mood_ja and not spk_moods_clean:
                continue
            clean_beats.append({
                "start_line_id": s_id,
                "end_line_id": e_id,
                "mood_tag": mtag,
                "mood_ja": mood_ja,
                "speaker_moods": spk_moods_clean,
            })

    if not clean_beats:
        if not scene_mood:
            raise ValueError("Empty scene_mood and beats")
        clean_beats.append({
            "start_line_id": min_lid,
            "end_line_id": max_lid,
            "mood_tag": "neutral",
            "mood_ja": scene_mood,
            "speaker_moods": {},
        })

    if not scene_mood:
        scene_mood = str(clean_beats[0].get("mood_ja") or "落ち着いた自然な空気")

    clean_beats.sort(key=lambda x: (int(x["start_line_id"]), int(x["end_line_id"])))
    return scene_mood, clean_beats


async def direct_scenes_with_llm(
    db: ProjectDB,
    client: LLMClient,
    *,
    scene_filter: Literal["all", "r18", "non_r18"] = "all",
    tier_filter: str | None = None,
    min_scene_lines: int = 3,
    max_scene_lines: int = 160,
    overwrite: bool = False,
    limit_scenes: int | None = None,
    concurrency: int = 6,
    extra_clients: list[tuple[LLMClient, int]] | None = None,
    fallback_client: LLMClient | None = None,
    fallback_concurrency: int = 6,
    cancel_event: asyncio.Event | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Generate and persist Scene Beat Maps (`scene_beats` table) across complete RPG Maker scenes."""
    t0 = time.monotonic()

    # 1. Identify candidate scenes containing at least 1 enabled speaker line with jp_text
    clauses = [
        "l.status != 'skipped'",
        "(s.enabled IS NULL OR s.enabled = 1)",
        "l.jp_text IS NOT NULL AND l.jp_text != ''",
        "l.source_file NOT LIKE 'Scripts.%'",
    ]
    params: list[Any] = []
    if tier_filter and tier_filter != "all":
        clauses.append("s.role_tier = ?")
        params.append(tier_filter)

    cte_sql = """
    WITH r18_events AS (
        SELECT DISTINCT source_file, event_id
        FROM lines
        WHERE event_id IS NOT NULL
          AND source_file NOT LIKE 'Scripts.%'
          AND (
              LOWER(COALESCE(picture_name, '')) LIKE 'ev_%'
              OR LOWER(COALESCE(picture_name, '')) LIKE 'cg_%'
              OR LOWER(COALESCE(picture_name, '')) LIKE '%_h%'
              OR COALESCE(jp_text, '') LIKE '%♡%'
              OR COALESCE(jp_text, '') LIKE '%♥%'
          )
    )
    """
    is_r18_expr = "(re.event_id IS NOT NULL)"
    if scene_filter == "r18":
        clauses.append(is_r18_expr)
    elif scene_filter == "non_r18":
        clauses.append(f"NOT {is_r18_expr}")

    cand_rows = db.conn.execute(
        f"""
        {cte_sql}
        SELECT l.source_file, l.event_id, l.page_index, COUNT(*) AS enabled_cnt
        FROM lines l
        LEFT JOIN speakers s ON s.speaker_id = l.speaker_id
        LEFT JOIN r18_events re ON re.source_file = l.source_file AND re.event_id = l.event_id
        WHERE {' AND '.join(clauses)}
        GROUP BY l.source_file, l.event_id, l.page_index
        HAVING COUNT(*) >= ?
        ORDER BY l.source_file ASC, l.event_id ASC, l.page_index ASC
        """,
        [*params, max(1, int(min_scene_lines))],
    ).fetchall()

    existing_keys = set() if overwrite else set(db.get_all_scene_beats().keys())
    target_scenes: list[tuple[str, Any, int]] = []
    skipped_cached = 0
    for r in cand_rows:
        sk = (str(r["source_file"]), r["event_id"], int(r["page_index"] or 0))
        skey_str = db.make_scene_key(*sk)
        if skey_str in existing_keys:
            skipped_cached += 1
            continue
        target_scenes.append(sk)
        if limit_scenes and limit_scenes > 0 and len(target_scenes) >= limit_scenes:
            break

    total_scenes = len(target_scenes)
    if total_scenes == 0:
        return {
            "total_scenes": 0,
            "directed": 0,
            "skipped_cached": skipped_cached,
            "failed": 0,
            "beats_created": 0,
            "elapsed_sec": round(time.monotonic() - t0, 2),
            "cancelled": False,
            "errors": [],
        }

    # 2. Fetch full ordered scene rows (including narrators & disabled NPCs for full plot context)
    target_scene_set = set(target_scenes)
    target_files = sorted({sf for sf, _, _ in target_scenes})
    scene_rows_map: dict[tuple[str, Any, int], list[dict[str, Any]]] = defaultdict(list)
    for f_start in range(0, len(target_files), 400):
        f_chunk = target_files[f_start : f_start + 400]
        ph = ",".join("?" for _ in f_chunk)
        rows = db.conn.execute(
            f"""
            SELECT l.line_id, l.source_file, l.event_id, l.page_index, l.cmd_index,
                   l.face_name, l.face_index, l.picture_name,
                   COALESCE(l.bgm_name, '') AS bgm_name,
                   COALESCE(l.scene_cues, '') AS scene_cues,
                   l.speaker_id, l.jp_text, l.clean_text,
                   COALESCE(s.display_name, l.speaker_id, 'Narrator') AS display_name,
                   COALESCE(s.persona_summary, '') AS persona_summary
            FROM lines l
            LEFT JOIN speakers s ON s.speaker_id = l.speaker_id
            WHERE l.status != 'skipped' AND l.source_file IN ({ph})
            ORDER BY l.source_file ASC, l.event_id ASC, l.page_index ASC, l.cmd_index ASC, l.line_id ASC
            """,
            f_chunk,
        ).fetchall()
        for r in rows:
            sk = (str(r["source_file"]), r["event_id"], int(r["page_index"] or 0))
            if sk in target_scene_set:
                scene_rows_map[sk].append(dict(r))

    # 3. Worker pool across scenes
    pool_clients: list[tuple[str, LLMClient, int]] = [("ch1", client, max(1, concurrency))]
    for idx_ex, (ex_cl, ex_c) in enumerate(extra_clients or [], start=2):
        pool_clients.append((f"ch{idx_ex}", ex_cl, max(1, ex_c)))

    slot_queue: asyncio.Queue[tuple[str, LLMClient]] = asyncio.Queue()
    for ch_label, cl_obj, cap in pool_clients:
        for _ in range(cap):
            slot_queue.put_nowait((ch_label, cl_obj))

    fallback_sem = asyncio.Semaphore(max(1, fallback_concurrency))
    rl_until: dict[int, float] = {}

    directed = 0
    failed = 0
    beats_created = 0
    processed_scenes = 0
    by_channel: Counter[str] = Counter()
    cancelled = False
    errors: list[str] = []

    async def _wait_rl(cl_obj: LLMClient) -> None:
        now = time.monotonic()
        until = rl_until.get(id(cl_obj), 0.0)
        if until > now:
            await asyncio.sleep(until - now)

    async def _call_window(
        cl_obj: LLMClient,
        user_prompt: str,
        win_rows: list[dict[str, Any]],
        max_rl: int = 4,
    ) -> tuple[str, list[dict[str, Any]]]:
        last_exc: Exception | None = None
        for rl_try in range(max_rl):
            if cancel_event and cancel_event.is_set():
                raise asyncio.CancelledError()
            await _wait_rl(cl_obj)
            try:
                res = await cl_obj.complete_json(
                    system_prompt=_SCENE_DIRECTOR_SYSTEM,
                    user_prompt=user_prompt,
                    temperature=0.2,
                )
                return _sanitize_beat_response(res, win_rows)
            except httpx.HTTPStatusError as exc:
                last_exc = exc
                if exc.response.status_code in (429, 502, 503, 529) and rl_try < max_rl - 1:
                    wait_s = min(35.0, 3.0 * (2 ** rl_try))
                    rl_until[id(cl_obj)] = max(rl_until.get(id(cl_obj), 0.0), time.monotonic() + wait_s)
                    await asyncio.sleep(wait_s)
                    continue
                raise
            except Exception as exc:
                last_exc = exc
                raise
        raise last_exc or RuntimeError("Exhausted")

    async def _direct_one_scene(sk: tuple[str, Any, int]) -> None:
        nonlocal directed, failed, beats_created, processed_scenes, cancelled
        if cancel_event and cancel_event.is_set():
            cancelled = True
            return

        s_rows = scene_rows_map.get(sk) or []
        if not s_rows:
            processed_scenes += 1
            return

        win_sz = max(20, int(max_scene_lines))
        windows = [s_rows[i : i + win_sz] for i in range(0, len(s_rows), win_sz)]

        ch_label, worker_client = await slot_queue.get()
        used_source = ch_label
        all_beats: list[dict[str, Any]] = []
        first_scene_mood = ""
        rolling_mood = ""
        model_label = getattr(getattr(worker_client, "cfg", None), "model", "")

        try:
            for win_rows in windows:
                if cancel_event and cancel_event.is_set():
                    cancelled = True
                    return
                user_prompt = _format_scene_transcript(sk, win_rows, prev_beat_summary=rolling_mood)
                ok = False
                s_mood = ""
                w_beats: list[dict[str, Any]] = []
                try:
                    max_rl = 1 if fallback_client is not None else 4
                    s_mood, w_beats = await _call_window(worker_client, user_prompt, win_rows, max_rl=max_rl)
                    ok = True
                    by_channel[ch_label] += 1
                except Exception:
                    ok = False

                if not ok:
                    if fallback_client is not None:
                        used_source = "fallback"
                        model_label = getattr(getattr(fallback_client, "cfg", None), "model", model_label)
                        async with fallback_sem:
                            s_mood, w_beats = await _call_window(fallback_client, user_prompt, win_rows, max_rl=4)
                        by_channel["fallback"] += 1
                    else:
                        alt_pairs = [(lbl, cl_o) for lbl, cl_o, _ in pool_clients if cl_o is not worker_client]
                        retry_label, retry_cl = alt_pairs[0] if alt_pairs else (ch_label, worker_client)
                        used_source = f"{retry_label}_retry"
                        s_mood, w_beats = await _call_window(retry_cl, user_prompt, win_rows, max_rl=3)
                        by_channel[retry_label] += 1

                if not first_scene_mood and s_mood:
                    first_scene_mood = s_mood
                last_b = w_beats[-1] if w_beats else {}
                rolling_mood = f"{s_mood} ({last_b.get('mood_tag', '')}: {last_b.get('mood_ja', '')})".strip()
                all_beats.extend(w_beats)

            if all_beats:
                db.upsert_scene_beat(
                    source_file=sk[0],
                    event_id=sk[1],
                    page_index=sk[2],
                    scene_mood=first_scene_mood or all_beats[0].get("mood_ja", ""),
                    beats=all_beats,
                    model_used=model_label,
                )
                directed += 1
                beats_created += len(all_beats)
            else:
                failed += 1
        except asyncio.CancelledError:
            cancelled = True
        except Exception as exc:
            failed += 1
            errors.append(f"{sk[0]}:ev{sk[1]}:pg{sk[2]}: {_safe_error_label(exc)}")
        finally:
            slot_queue.put_nowait((ch_label, worker_client))
            processed_scenes += 1
            if on_progress:
                on_progress(
                    processed_scenes,
                    total_scenes,
                    f"scene {processed_scenes}/{total_scenes} ({used_source}, directed={directed}, beats={beats_created})",
                )

    await asyncio.gather(*(_direct_one_scene(sk) for sk in target_scenes))
    return {
        "total_scenes": total_scenes,
        "directed": directed,
        "skipped_cached": skipped_cached,
        "failed": failed,
        "beats_created": beats_created,
        "by_channel": dict(by_channel),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "cancelled": cancelled,
        "errors": errors[:20],
    }


async def run_hybrid_scene_annotation(
    db: ProjectDB,
    client: LLMClient,
    *,
    scene_filter: AutoSceneFilter = "all",
    tier_filter: str | None = None,
    speaker_filter: str | None = None,
    min_scene_lines: int = 3,
    max_scene_lines: int = 160,
    overwrite_beats: bool = False,
    overwrite_lines: bool = False,
    skip_done: bool = True,
    model_path: Path | None = None,
    onnx_model_dir: Path | None = None,
    limit_scenes: int | None = None,
    limit_lines: int | None = None,
    concurrency: int = 6,
    extra_clients: list[tuple[LLMClient, int]] | None = None,
    fallback_client: LLMClient | None = None,
    fallback_concurrency: int = 6,
    cancel_event: asyncio.Event | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Two-stage Hybrid Golden Mode:
    1. LLM Scene Director plans compact Scene Beat Maps for complete scenes (~10-20x lower output cost).
    2. Local Engine fuses Scene Beat Maps + CPU ONNX 10-class smoothing + face anchors + verbatim Irodori tags.
    """
    dir_res = await direct_scenes_with_llm(
        db,
        client,
        scene_filter=scene_filter,
        tier_filter=tier_filter,
        min_scene_lines=min_scene_lines,
        max_scene_lines=max_scene_lines,
        overwrite=overwrite_beats,
        limit_scenes=limit_scenes,
        concurrency=concurrency,
        extra_clients=extra_clients,
        fallback_client=fallback_client,
        fallback_concurrency=fallback_concurrency,
        cancel_event=cancel_event,
        on_progress=lambda d, t, msg: on_progress(d, t, f"[1/2 Scene Director] {msg}") if on_progress else None,
    )
    if cancel_event and cancel_event.is_set():
        return {"stage1_director": dir_res, "stage2_local": None, "cancelled": True}

    def _run_local_stage() -> dict[str, Any]:
        # Open a thread-local SQLite connection on the worker thread for 100% thread safety
        with ProjectDB(db.db_path) as local_db:
            local_db.init_schema()
            return annotate_lines_locally(
                local_db,
                scene_filter=scene_filter,
                tier_filter=tier_filter,
                speaker_filter=speaker_filter,
                overwrite=overwrite_lines,
                skip_done=skip_done,
                model_path=model_path,
                onnx_model_dir=onnx_model_dir,
                scene_smoothing=True,
                use_scene_beats=True,
                limit=limit_lines,
                on_progress=(
                    (lambda d, t: on_progress(d, t, f"[2/2 Local Beat Fusion] {d}/{t}"))
                    if on_progress
                    else None
                ),
            )

    loc_res = await asyncio.to_thread(_run_local_stage)
    return {
        "stage1_director": dir_res,
        "stage2_local": loc_res,
        "updated": loc_res.get("updated", 0),
        "scene_beats_applied": loc_res.get("scene_beats_applied", 0),
        "cancelled": False,
    }
