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
import gzip
import json
import re
import time
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Literal

import httpx

from rpgv.ai.local_style import AutoSceneFilter, annotate_lines_locally
from rpgv.ai.provider import LLMClient
from rpgv.ai.r18 import r18_events_cte_sql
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
You read an ENTIRE scene transcript in chronological order (including narrator stage directions, compact face IDs `f0`/`f1*`, BGM, pictures, and balloon/shake cues).
Do NOT rewrite dialogue lines. Segment the scene into 1-8 coherent emotional beats (`beats`) covering every line_id from first to last.

RULES:
1. Before choosing `mood_tag`, write a tiny `why` (<=22 Japanese chars) identifying what is happening AND each speaker's actual awareness/perspective, followed by `mood_ja` (<=32 Japanese chars describing the vocal nuance).
2. PER-SPEAKER PERSPECTIVE: Different speakers in the SAME beat can hold different emotions! E.g. if S2 notices a strange time-loop or danger while S1 is completely unaware and cheerfully wanting pizza/snacks, keep S1 playful/lighthearted — NEVER project S2's tension onto unaware S1!
3. Choose `mood_tag` strictly from: affectionate, playful, gentle, comedic, intimate, sad, tense, angry, serious, neutral — consistent with `why` and `mood_ja`.
4. ARCHAIC / PROUD / SEDUCTIVE CHARACTERS: Characters using 余/貴様/のじゃ/ぞ who are eating, joking, visiting a festival, flirting, teasing, or being tsundere are NOT genuinely stern or angry! Similarly, in sensual, teasing, affectionate, or intimate R18 scenes, NEVER default to `serious` merely because a speaker uses commanding/proud wording — use `intimate`/`playful`/`gentle`/`affectionate`, and write softened composite Japanese moods like "偉そうにしつつ食い気と可愛さが滲む" or "甘えるように柔らかく、強がっても可愛らしさを残す".
5. Split into a new beat ONLY when atmosphere or a speaker's emotional state genuinely shifts (e.g. face change `f*`, BGM change, shock, confession, sudden conflict).
6. In `speaker_moods`, use ONLY the exact short speaker aliases (`S1`, `S2`, ...) shown in `SPEAKERS:` (NEVER invent suffixed keys like `S1_2`; split into two beats instead). Each value must be natural Japanese vocal delivery guidance (8-40 chars).
7. Keep ALL Japanese fields (`scene_mood`, `why`, `mood_ja`, `speaker_moods`) in idiomatic Japanese ONLY (<=36 chars for `scene_mood`/`mood_ja`; NEVER use Chinese words like 女僕/魯卡 — use メイド/ルカ).

Return STRICT JSON ONLY:
{
  "scene_mood": "整场戏的简短日语基调描述",
  "beats": [
    {
      "start_line_id": 1001,
      "end_line_id": 1018,
      "why": "ピザを巡る軽口・S1は異変を知らず上機嫌",
      "mood_ja": "照れ隠しの欲張り",
      "mood_tag": "playful",
      "speaker_moods": {
        "S1": "偉そうにしつつ食い気と可愛さが滲む強がり口調",
        "S2": "戸惑いながらも優しくツッコむ柔らかな声"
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
) -> tuple[str, dict[str, str]]:
    """Format a scene (or window of a very long scene) into a compact alias-compressed director script.

    Compresses verbose 12-char `speaker_id` hashes and repetitive `face_name:idx` strings into
    compact local aliases (`S1`, `S2`, ... and `f0`, `f1*`), saving ~25-35% prompt & output tokens
    and eliminating hallucinated speaker_id typos. Returns `(prompt_text, alias_to_speaker_id)`.
    """
    src, ev_id, pg = scene_key
    header = [f"SCENE: {src} (ev={ev_id}, pg={pg}, n={len(rows)})"]
    if prev_beat_summary:
        header.append(f"PREV_MOOD: {prev_beat_summary}")

    spk_to_alias: dict[str, str] = {}
    alias_to_spk: dict[str, str] = {}
    spk_legend: list[str] = []
    for r in rows:
        sid = str(r.get("speaker_id") or "narrator")
        if sid == "narrator" or sid in spk_to_alias:
            continue
        alias = f"S{len(spk_to_alias) + 1}"
        spk_to_alias[sid] = alias
        alias_to_spk[alias] = sid
        name = str(r.get("display_name") or sid)
        persona = str(r.get("persona_summary") or "").replace("\n", " ").strip()[:36]
        spk_legend.append(f"{alias}={name}({persona})" if persona else f"{alias}={name}")
    if spk_legend:
        header.append("SPEAKERS: " + " | ".join(spk_legend))

    lines_out: list[str] = []
    last_bgm = ""
    last_pic = ""
    face_ids_by_spk: dict[str, dict[str, str]] = {}
    last_face: dict[str, str] = {}
    for r in rows:
        lid = int(r["line_id"])
        sid = str(r.get("speaker_id") or "narrator")
        txt = str(r.get("jp_text") or r.get("clean_text") or "").replace("\n", " / ").strip()
        if not txt:
            continue
        if len(txt) > 96:
            txt = txt[:94] + "…"

        tags: list[str] = [spk_to_alias[sid] if sid in spk_to_alias else "N"]
        fn = str(r.get("face_name") or "")
        if fn and sid != "narrator":
            fk = f"{fn}:{int(r.get('face_index') or 0)}"
            fmap = face_ids_by_spk.setdefault(sid, {})
            fid = fmap.setdefault(fk, f"f{len(fmap)}")
            prev_f = last_face.get(sid)
            if prev_f != fid:
                tags.append(f"{fid}*" if prev_f is not None else fid)
                last_face[sid] = fid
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

    return "\n".join(header) + "\nTRANSCRIPT:\n" + "\n".join(lines_out), alias_to_spk


def _sanitize_beat_response(
    res: Any,
    window_rows: list[dict[str, Any]],
    *,
    alias_to_spk: dict[str, str] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Validate, remap short aliases back to real `speaker_id`s, and normalize LLM Beat Map output."""
    if not isinstance(res, dict):
        raise ValueError("Beat map response must be a JSON object")

    lids = [int(r["line_id"]) for r in window_rows]
    min_lid, max_lid = min(lids), max(lids)
    scene_mood = _clean_jp_phrase(res.get("scene_mood"), max_len=40)

    # Build lookup supporting compact alias ("S1"), exact speaker_id, and display_name fallback
    key_lookup: dict[str, str] = {}
    if alias_to_spk:
        for al, sid in alias_to_spk.items():
            key_lookup[al] = sid
            key_lookup[al.lower()] = sid
            key_lookup[sid] = sid
            key_lookup[sid.lower()] = sid
    for r in window_rows:
        sid = str(r.get("speaker_id") or "")
        dn = str(r.get("display_name") or "")
        if sid and sid != "narrator":
            key_lookup.setdefault(sid, sid)
            key_lookup.setdefault(sid.lower(), sid)
            if dn:
                key_lookup.setdefault(dn, sid)
                key_lookup.setdefault(dn.lower(), sid)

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
                    raw_key = str(k or "").strip()
                    val = _clean_jp_phrase(v, max_len=46)
                    if not raw_key or not val:
                        continue
                    mapped_key = key_lookup.get(raw_key) or key_lookup.get(raw_key.lower()) or raw_key
                    # Strip accidental suffix like "S1_2" if base alias exists
                    if mapped_key == raw_key and "_" in raw_key:
                        prefix = raw_key.split("_", 1)[0]
                        if prefix in key_lookup:
                            mapped_key = key_lookup[prefix]
                    spk_moods_clean[mapped_key] = val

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


def _norm_line_sig(row: dict[str, Any]) -> str:
    txt = str(row.get("jp_text") or row.get("clean_text") or "").strip()
    return re.sub(r"\s+", " ", txt)


def _match_subsequence_rows(
    src_rows: list[dict[str, Any]],
    tgt_rows: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Greedy order-preserving match of dialogue lines from `tgt_rows` inside `src_rows`.

    Matches voiced Japanese lines by normalized text so multi-page events (e.g. pg=1 rematch
    sharing 16/17 lines with pg=0) or multi-form branches (e.g. small/adult Alice) reuse
    exact beats at 0 LLM token cost while remapping speaker_ids cleanly.
    """
    src_voiced = [r for r in src_rows if str(r.get("jp_text") or "").strip()]
    tgt_voiced = [r for r in tgt_rows if str(r.get("jp_text") or "").strip()]
    if not src_voiced or not tgt_voiced:
        return []

    src_index: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(src_voiced):
        sig = _norm_line_sig(r)
        if sig:
            src_index[sig].append(idx)

    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    cursor = -1
    for tr in tgt_voiced:
        sig = _norm_line_sig(tr)
        cand_pos = src_index.get(sig)
        if not cand_pos:
            continue
        # Pick earliest occurrence after cursor via binary search (O(log m))
        pos_idx = bisect_right(cand_pos, cursor)
        if pos_idx < len(cand_pos):
            chosen = cand_pos[pos_idx]
            pairs.append((src_voiced[chosen], tr))
            cursor = chosen
    return pairs


def _project_beats_to_target_scene(
    src_scene_mood: str,
    src_beats: list[dict[str, Any]],
    matched_pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    tgt_rows: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """Project `src_beats` onto `tgt_rows` using matched (src_row, tgt_row) pairs."""
    if not src_beats or not matched_pairs or not tgt_rows:
        return src_scene_mood, []

    # Map source speaker_id -> target speaker_id via majority vote across matched lines
    spk_votes: dict[str, Counter[str]] = defaultdict(Counter)
    for sr, tr in matched_pairs:
        s_sid = str(sr.get("speaker_id") or "")
        t_sid = str(tr.get("speaker_id") or "")
        if s_sid and t_sid:
            spk_votes[s_sid][t_sid] += 1
    spk_remap: dict[str, str] = {s: cnt.most_common(1)[0][0] for s, cnt in spk_votes.items()}

    # Map each target line_id to the index of its covering source beat
    beat_lids: dict[int, list[int]] = defaultdict(list)
    for sr, tr in matched_pairs:
        s_lid = int(sr["line_id"])
        t_lid = int(tr["line_id"])
        best_bi = -1
        for bi, b in enumerate(src_beats):
            if int(b["start_line_id"]) <= s_lid <= int(b["end_line_id"]):
                best_bi = bi
                break
        if best_bi < 0:
            best_bi = min(
                range(len(src_beats)),
                key=lambda bi: min(
                    abs(s_lid - int(src_beats[bi]["start_line_id"])),
                    abs(s_lid - int(src_beats[bi]["end_line_id"])),
                ),
            )
        beat_lids[best_bi].append(t_lid)

    tgt_all_lids = [int(r["line_id"]) for r in tgt_rows]
    min_t, max_t = min(tgt_all_lids), max(tgt_all_lids)

    projected: list[dict[str, Any]] = []
    for bi in sorted(beat_lids.keys()):
        b = src_beats[bi]
        tlids = beat_lids[bi]
        remapped_sm: dict[str, str] = {}
        for k, v in (b.get("speaker_moods") or {}).items():
            remapped_sm[spk_remap.get(k, k)] = v
        projected.append({
            "start_line_id": min(tlids),
            "end_line_id": max(tlids),
            "mood_tag": b.get("mood_tag", "neutral"),
            "mood_ja": b.get("mood_ja", src_scene_mood),
            "speaker_moods": remapped_sm,
        })

    if projected:
        projected.sort(key=lambda x: (int(x["start_line_id"]), int(x["end_line_id"])))
        first_bi = min(beat_lids.keys())
        first_matched_tid = int(projected[0]["start_line_id"])
        # If target has leading unmatched lines (e.g. rematch intro before shared lines) and
        # the source had an immediately preceding beat, carry that preceding beat cleanly!
        if min_t < first_matched_tid and first_bi > 0:
            prev_b = src_beats[first_bi - 1]
            remapped_prev = {spk_remap.get(k, k): v for k, v in (prev_b.get("speaker_moods") or {}).items()}
            projected.insert(0, {
                "start_line_id": min_t,
                "end_line_id": first_matched_tid - 1,
                "mood_tag": prev_b.get("mood_tag", "neutral"),
                "mood_ja": prev_b.get("mood_ja", src_scene_mood),
                "speaker_moods": remapped_prev,
            })
        else:
            projected[0]["start_line_id"] = min(min_t, first_matched_tid)
        projected[-1]["end_line_id"] = max(max_t, int(projected[-1]["end_line_id"]))
    return src_scene_mood, projected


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

    cte_sql = r18_events_cte_sql()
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

    # 2.5 Plan cross-scene / cross-page transcript fingerprint reuse (0-token beat projection!)
    # Sort longest-first so shorter/subset pages (e.g. rematch pg=1 or alternate hero form pg=1/2)
    # inherit beats from their canonical superset scene without extra LLM calls.
    ordered_by_len = sorted(
        target_scenes,
        key=lambda sk: (-sum(1 for r in scene_rows_map.get(sk, []) if str(r.get("jp_text") or "").strip()), sk),
    )
    canonical_scenes: list[tuple[str, Any, int]] = []
    reuse_dependents: dict[
        tuple[str, Any, int],
        list[tuple[tuple[str, Any, int], list[tuple[dict[str, Any], dict[str, Any]]]]],
    ] = defaultdict(list)
    sig_to_canonicals: dict[str, list[tuple[str, Any, int]]] = defaultdict(list)

    for sk in ordered_by_len:
        s_rows = scene_rows_map.get(sk) or []
        voiced_sigs = [_norm_line_sig(r) for r in s_rows if str(r.get("jp_text") or "").strip()]
        n_voiced = len(voiced_sigs)
        matched_parent: tuple[str, Any, int] | None = None
        matched_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []

        if n_voiced >= 3:
            # Fast inverted-index prefilter: only inspect canonicals sharing >= 60% unique lines
            cand_hits: Counter[tuple[str, Any, int]] = Counter()
            uniq_sigs = set(voiced_sigs)
            for sig in uniq_sigs:
                for c_sk in sig_to_canonicals.get(sig, ()):
                    cand_hits[c_sk] += 1
            min_hits = max(2, int(len(uniq_sigs) * 0.60))
            for c_sk, hcnt in cand_hits.most_common(6):
                if hcnt < min_hits:
                    break
                pairs = _match_subsequence_rows(scene_rows_map[c_sk], s_rows)
                if len(pairs) / float(n_voiced) >= 0.80:
                    matched_parent = c_sk
                    matched_pairs = pairs
                    break

        if matched_parent is not None:
            reuse_dependents[matched_parent].append((sk, matched_pairs))
        else:
            canonical_scenes.append(sk)
            for sig in set(voiced_sigs):
                sig_to_canonicals[sig].append(sk)

    # Snapshot initial token counters across all clients for exact delta reporting
    all_clients_tracked: list[LLMClient] = [client] + [c for c, _ in (extra_clients or [])]
    if fallback_client is not None:
        all_clients_tracked.append(fallback_client)

    def _sum_usage() -> dict[str, int]:
        out = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "total_tokens": 0}
        seen_ids: set[int] = set()
        for cl_o in all_clients_tracked:
            if id(cl_o) in seen_ids or not hasattr(cl_o, "get_usage_stats"):
                continue
            seen_ids.add(id(cl_o))
            st = cl_o.get_usage_stats()
            for k in out:
                out[k] += int(st.get(k, 0))
        return out

    usage_before = _sum_usage()

    # 3. Worker pool across canonical scenes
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
    reused_scenes = 0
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

    def _parse_retry_after(resp: httpx.Response, rl_try: int) -> float:
        raw_ra = resp.headers.get("retry-after")
        try:
            wait_s = float(raw_ra) if raw_ra else min(35.0, 3.0 * (2 ** rl_try))
        except (TypeError, ValueError):
            wait_s = min(35.0, 3.0 * (2 ** rl_try))
        return max(1.0, min(wait_s, 45.0))

    async def _call_window(
        cl_obj: LLMClient,
        user_prompt: str,
        win_rows: list[dict[str, Any]],
        alias_to_spk: dict[str, str],
        max_rl: int = 4,
    ) -> tuple[str, list[dict[str, Any]]]:
        last_exc: Exception | None = None
        parse_retries_left = 1
        rl_try = 0
        while rl_try < max(1, max_rl):
            if cancel_event and cancel_event.is_set():
                raise asyncio.CancelledError()
            await _wait_rl(cl_obj)
            try:
                res = await cl_obj.complete_json(
                    system_prompt=_SCENE_DIRECTOR_SYSTEM,
                    user_prompt=user_prompt,
                    temperature=0.2,
                )
                return _sanitize_beat_response(res, win_rows, alias_to_spk=alias_to_spk)
            except httpx.HTTPStatusError as exc:
                last_exc = exc
                if exc.response.status_code in (429, 502, 503, 529):
                    wait_s = _parse_retry_after(exc.response, rl_try)
                    # Record cooldown even when max_rl == 1 (fallback configured) so peer workers respect it
                    rl_until[id(cl_obj)] = max(rl_until.get(id(cl_obj), 0.0), time.monotonic() + wait_s)
                    if rl_try < max_rl - 1:
                        await asyncio.sleep(wait_s)
                        rl_try += 1
                        continue
                raise
            except (ValueError, json.JSONDecodeError) as exc:
                last_exc = exc
                if parse_retries_left > 0:
                    parse_retries_left -= 1
                    await asyncio.sleep(0.2)
                    continue
                raise
            except Exception as exc:
                last_exc = exc
                raise
        raise last_exc or RuntimeError("Exhausted")

    async def _direct_one_scene(sk: tuple[str, Any, int]) -> None:
        nonlocal directed, reused_scenes, failed, beats_created, processed_scenes, cancelled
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
        canonical_counted = False
        deps = reuse_dependents.get(sk, ())
        deps_accounted = 0
        primary_err_label = ""

        try:
            for win_rows in windows:
                if cancel_event and cancel_event.is_set():
                    cancelled = True
                    return
                user_prompt, alias_to_spk = _format_scene_transcript(sk, win_rows, prev_beat_summary=rolling_mood)
                ok = False
                s_mood = ""
                w_beats: list[dict[str, Any]] = []
                try:
                    max_rl = 1 if fallback_client is not None else 4
                    s_mood, w_beats = await _call_window(
                        worker_client, user_prompt, win_rows, alias_to_spk, max_rl=max_rl
                    )
                    ok = True
                    by_channel[ch_label] += 1
                except Exception as p_exc:
                    ok = False
                    primary_err_label = _safe_error_label(p_exc)

                if not ok:
                    if fallback_client is not None:
                        used_source = "fallback"
                        model_label = getattr(getattr(fallback_client, "cfg", None), "model", model_label)
                        async with fallback_sem:
                            s_mood, w_beats = await _call_window(
                                fallback_client, user_prompt, win_rows, alias_to_spk, max_rl=4
                            )
                        by_channel["fallback"] += 1
                    else:
                        alt_pairs = [(lbl, cl_o) for lbl, cl_o, _ in pool_clients if cl_o is not worker_client]
                        retry_label, retry_cl = alt_pairs[0] if alt_pairs else (ch_label, worker_client)
                        used_source = f"{retry_label}_retry"
                        s_mood, w_beats = await _call_window(
                            retry_cl, user_prompt, win_rows, alias_to_spk, max_rl=3
                        )
                        by_channel[retry_label] += 1

                if not first_scene_mood and s_mood:
                    first_scene_mood = s_mood
                last_b = w_beats[-1] if w_beats else {}
                rolling_mood = f"{s_mood} ({last_b.get('mood_tag', '')}: {last_b.get('mood_ja', '')})".strip()
                all_beats.extend(w_beats)

            if all_beats:
                final_mood = first_scene_mood or all_beats[0].get("mood_ja", "")
                db.upsert_scene_beat(
                    source_file=sk[0],
                    event_id=sk[1],
                    page_index=sk[2],
                    scene_mood=final_mood,
                    beats=all_beats,
                    model_used=model_label,
                )
                directed += 1
                beats_created += len(all_beats)
                canonical_counted = True

                # Project beats onto each dependent duplicate/subset scene independently (no double counting!)
                for dep_sk, dep_pairs in deps:
                    try:
                        dep_rows = scene_rows_map.get(dep_sk) or []
                        dep_mood, dep_beats = _project_beats_to_target_scene(
                            final_mood, all_beats, dep_pairs, dep_rows
                        )
                        if dep_beats:
                            db.upsert_scene_beat(
                                source_file=dep_sk[0],
                                event_id=dep_sk[1],
                                page_index=dep_sk[2],
                                scene_mood=dep_mood,
                                beats=dep_beats,
                                model_used=f"{model_label}:reused",
                            )
                            directed += 1
                            reused_scenes += 1
                            beats_created += len(dep_beats)
                        else:
                            failed += 1
                            errors.append(f"{dep_sk[0]}:ev{dep_sk[1]}:pg{dep_sk[2]}: EmptyProjectedBeats")
                    except Exception as dep_exc:
                        failed += 1
                        errors.append(
                            f"{dep_sk[0]}:ev{dep_sk[1]}:pg{dep_sk[2]}: {_safe_error_label(dep_exc)}"
                        )
                    finally:
                        deps_accounted += 1
                        processed_scenes += 1
            else:
                failed += 1
                canonical_counted = True
                remaining = len(deps) - deps_accounted
                if remaining > 0:
                    failed += remaining
                    deps_accounted += remaining
                    processed_scenes += remaining
                detail = f"EmptyBeats (primary={primary_err_label})" if primary_err_label else "EmptyBeats"
                errors.append(f"{sk[0]}:ev{sk[1]}:pg{sk[2]}: {detail}")
        except asyncio.CancelledError:
            cancelled = True
        except Exception as exc:
            if not canonical_counted:
                failed += 1
                canonical_counted = True
            remaining = len(deps) - deps_accounted
            if remaining > 0:
                failed += remaining
                deps_accounted += remaining
                processed_scenes += remaining
            err_lbl = _safe_error_label(exc)
            if primary_err_label and primary_err_label != err_lbl:
                errors.append(f"{sk[0]}:ev{sk[1]}:pg{sk[2]}: primary={primary_err_label}, fallback={err_lbl}")
            else:
                errors.append(f"{sk[0]}:ev{sk[1]}:pg{sk[2]}: {err_lbl}")
        finally:
            slot_queue.put_nowait((ch_label, worker_client))
            if canonical_counted or not cancelled:
                processed_scenes += 1
            if on_progress:
                on_progress(
                    processed_scenes,
                    total_scenes,
                    f"scene {processed_scenes}/{total_scenes} ({used_source}, directed={directed}, reused={reused_scenes}, beats={beats_created})",
                )

    await asyncio.gather(*(_direct_one_scene(sk) for sk in canonical_scenes))
    usage_after = _sum_usage()
    usage_delta = {k: max(0, usage_after[k] - usage_before[k]) for k in usage_after}
    return {
        "total_scenes": total_scenes,
        "directed": directed,
        "reused_scenes": reused_scenes,
        "skipped_cached": skipped_cached,
        "failed": failed,
        "beats_created": beats_created,
        "by_channel": dict(by_channel),
        "token_usage": usage_delta,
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


def _query_target_scenes_and_reuse(
    db: ProjectDB,
    *,
    scene_filter: Literal["all", "r18", "non_r18"] = "all",
    tier_filter: str | None = None,
    min_scene_lines: int = 3,
    overwrite: bool = False,
    limit_scenes: int | None = None,
) -> tuple[
    list[tuple[str, Any, int]],
    dict[tuple[str, Any, int], list[dict[str, Any]]],
    list[tuple[str, Any, int]],
    dict[tuple[str, Any, int], list[tuple[tuple[str, Any, int], list[tuple[dict[str, Any], dict[str, Any]]]]]],
    int,
]:
    """Shared scene selection + cross-scene fingerprint dedup planner (used by Cloud Director export)."""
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

    cte_sql = r18_events_cte_sql()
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
        if db.make_scene_key(*sk) in existing_keys:
            skipped_cached += 1
            continue
        target_scenes.append(sk)
        if limit_scenes and limit_scenes > 0 and len(target_scenes) >= limit_scenes:
            break

    if not target_scenes:
        return [], {}, [], {}, skipped_cached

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

    ordered_by_len = sorted(
        target_scenes,
        key=lambda sk: (-sum(1 for r in scene_rows_map.get(sk, []) if str(r.get("jp_text") or "").strip()), sk),
    )
    canonical_scenes: list[tuple[str, Any, int]] = []
    reuse_dependents: dict[
        tuple[str, Any, int],
        list[tuple[tuple[str, Any, int], list[tuple[dict[str, Any], dict[str, Any]]]]],
    ] = defaultdict(list)
    sig_to_canonicals: dict[str, list[tuple[str, Any, int]]] = defaultdict(list)

    for sk in ordered_by_len:
        s_rows = scene_rows_map.get(sk) or []
        voiced_sigs = [_norm_line_sig(r) for r in s_rows if str(r.get("jp_text") or "").strip()]
        n_voiced = len(voiced_sigs)
        matched_parent: tuple[str, Any, int] | None = None
        matched_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        if n_voiced >= 3:
            cand_hits: Counter[tuple[str, Any, int]] = Counter()
            uniq_sigs = set(voiced_sigs)
            for sig in uniq_sigs:
                for c_sk in sig_to_canonicals.get(sig, ()):
                    cand_hits[c_sk] += 1
            min_hits = max(2, int(len(uniq_sigs) * 0.60))
            for c_sk, hcnt in cand_hits.most_common(6):
                if hcnt < min_hits:
                    break
                pairs = _match_subsequence_rows(scene_rows_map[c_sk], s_rows)
                if len(pairs) / float(n_voiced) >= 0.80:
                    matched_parent = c_sk
                    matched_pairs = pairs
                    break
        if matched_parent is not None:
            reuse_dependents[matched_parent].append((sk, matched_pairs))
        else:
            canonical_scenes.append(sk)
            for sig in set(voiced_sigs):
                sig_to_canonicals[sig].append(sk)

    return target_scenes, scene_rows_map, canonical_scenes, reuse_dependents, skipped_cached


def export_director_bundle(
    db: ProjectDB,
    out_gz_path: Path,
    *,
    reuse_map_path: Path | None = None,
    scene_filter: Literal["all", "r18", "non_r18"] = "all",
    tier_filter: str | None = None,
    min_scene_lines: int = 3,
    max_scene_lines: int = 160,
    overwrite: bool = False,
    limit_scenes: int | None = None,
    include_emotion_lines: bool = True,
    overwrite_lines: bool = False,
    skip_done: bool = True,
) -> dict[str, Any]:
    """Export compact gzipped scene bundle (~3-10 MB even for 250k-line mega-RPGs) for Cloud SLM Director.

    Deduplicates subset/rematch scenes locally before export so the remote GPU processes only
    unique canonical scenes. Optionally embeds `emotion_lines` (`[[line_id, jp_text], ...]`) so the
    remote GPU can also run ModernBERT-ja-30m emotion classification in ~15 seconds.
    """
    t0 = time.monotonic()
    target_scenes, scene_rows_map, canonical_scenes, reuse_dependents, skipped_cached = (
        _query_target_scenes_and_reuse(
            db,
            scene_filter=scene_filter,
            tier_filter=tier_filter,
            min_scene_lines=min_scene_lines,
            overwrite=overwrite,
            limit_scenes=limit_scenes,
        )
    )

    def _build_window_prev_summary(prev_rows: list[dict[str, Any]], prev_win_idx: int) -> str:
        """Build a compact deterministic rolling context hint across exported multi-window scenes."""
        if not prev_rows:
            return ""
        last_bgm = ""
        last_pic = ""
        last_cues = ""
        last_spk = ""
        last_txt = ""
        for pr in prev_rows:
            if pr.get("bgm_name"):
                last_bgm = str(pr["bgm_name"])
            if pr.get("picture_name"):
                last_pic = str(pr["picture_name"])
            if pr.get("scene_cues"):
                last_cues = str(pr["scene_cues"])
            txt = str(pr.get("jp_text") or pr.get("clean_text") or "").replace("\n", " ").strip()
            if txt:
                last_spk = str(pr.get("display_name") or pr.get("speaker_id") or "N")
                last_txt = txt[:36]
        parts = [f"continued_from_window={prev_win_idx}"]
        if last_bgm:
            parts.append(f"bgm={last_bgm}")
        if last_pic:
            parts.append(f"pic={last_pic}")
        if last_cues:
            parts.append(f"cues={last_cues}")
        if last_txt:
            parts.append(f"last={last_spk}:{last_txt}")
        return ", ".join(parts)

    win_sz = max(20, int(max_scene_lines))
    exported_scenes: list[dict[str, Any]] = []
    total_windows = 0
    for sk in canonical_scenes:
        s_rows = scene_rows_map.get(sk) or []
        if not s_rows:
            continue
        skey = db.make_scene_key(*sk)
        win_list: list[dict[str, Any]] = []
        prev_win_rows: list[dict[str, Any]] = []
        for wi, start in enumerate(range(0, len(s_rows), win_sz)):
            win_rows = s_rows[start : start + win_sz]
            prev_summary = _build_window_prev_summary(prev_win_rows, wi - 1) if wi > 0 else ""
            user_prompt, alias_to_spk = _format_scene_transcript(sk, win_rows, prev_beat_summary=prev_summary)
            win_list.append({
                "window_idx": wi,
                "user_prompt": user_prompt,
                "alias_to_spk": alias_to_spk,
                "line_ids": [int(r["line_id"]) for r in win_rows],
            })
            prev_win_rows = win_rows
            total_windows += 1
        exported_scenes.append({
            "scene_key": skey,
            "source_file": sk[0],
            "event_id": sk[1],
            "page_index": sk[2],
            "n_lines": len(s_rows),
            "windows": win_list,
        })

    # Optional emotion lines for GPU-accelerated ModernBERT inference in the same cloud job
    emotion_lines: list[list[Any]] = []
    if include_emotion_lines:
        e_clauses = [
            "l.status != 'skipped'",
            "(s.enabled IS NULL OR s.enabled = 1)",
            "l.jp_text IS NOT NULL AND l.jp_text != ''",
            "l.source_file NOT LIKE 'Scripts.%'",
        ]
        e_params: list[Any] = []
        if skip_done:
            e_clauses.append("l.status != 'done'")
        if not overwrite_lines:
            e_clauses.append("(l.style_caption IS NULL OR l.style_caption = '')")
        if tier_filter and tier_filter != "all":
            e_clauses.append("s.role_tier = ?")
            e_params.append(tier_filter)

        e_cte_sql = ""
        e_join_sql = ""
        target_lids: list[int] = []
        if limit_scenes and limit_scenes > 0:
            # Strictly scope emotion_lines to the line IDs belonging to the selected target scenes
            seen_lids: set[int] = set()
            for sk in target_scenes:
                for r in scene_rows_map.get(sk) or []:
                    lid = int(r["line_id"])
                    if lid not in seen_lids:
                        seen_lids.add(lid)
                        target_lids.append(lid)
            target_lids.sort()
            if target_lids:
                for i in range(0, len(target_lids), 500):
                    chunk = target_lids[i : i + 500]
                    ph = ",".join("?" for _ in chunk)
                    erows = db.conn.execute(
                        f"""
                        SELECT l.line_id, l.jp_text
                        FROM lines l
                        LEFT JOIN speakers s ON s.speaker_id = l.speaker_id
                        WHERE {' AND '.join(e_clauses)} AND l.line_id IN ({ph})
                        ORDER BY l.line_id ASC
                        """,
                        [*e_params, *chunk],
                    ).fetchall()
                    emotion_lines.extend([int(r["line_id"]), str(r["jp_text"])] for r in erows)
        else:
            if scene_filter in ("r18", "non_r18"):
                e_cte_sql = r18_events_cte_sql()
                e_join_sql = "LEFT JOIN r18_events re ON re.source_file = l.source_file AND re.event_id = l.event_id"
                if scene_filter == "r18":
                    e_clauses.append("re.event_id IS NOT NULL")
                else:
                    e_clauses.append("re.event_id IS NULL")
            erows = db.conn.execute(
                f"""
                {e_cte_sql}
                SELECT l.line_id, l.jp_text
                FROM lines l
                LEFT JOIN speakers s ON s.speaker_id = l.speaker_id
                {e_join_sql}
                WHERE {' AND '.join(e_clauses)}
                ORDER BY l.line_id ASC
                """,
                e_params,
            ).fetchall()
            emotion_lines = [[int(r["line_id"]), str(r["jp_text"])] for r in erows]

    payload = {
        "schema_version": 1,
        "system_prompt": _SCENE_DIRECTOR_SYSTEM,
        "canonical_scenes": exported_scenes,
        "emotion_lines": emotion_lines,
    }
    out_gz_path = Path(out_gz_path)
    out_gz_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_gz_path, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))

    # Persist local reuse & window metadata map so import_director_results() projects cleanly
    reused_count = sum(len(v) for v in reuse_dependents.values())
    if reuse_map_path is not None:
        reuse_records: dict[str, list[dict[str, Any]]] = {}
        for parent_sk, deps in reuse_dependents.items():
            pkey = db.make_scene_key(*parent_sk)
            dep_list: list[dict[str, Any]] = []
            for dep_sk, pairs in deps:
                dep_rows = scene_rows_map.get(dep_sk) or []
                dep_list.append({
                    "source_file": dep_sk[0],
                    "event_id": dep_sk[1],
                    "page_index": dep_sk[2],
                    "matched_pairs": [
                        [
                            {"line_id": int(sr["line_id"]), "speaker_id": str(sr.get("speaker_id") or "")},
                            {"line_id": int(tr["line_id"]), "speaker_id": str(tr.get("speaker_id") or "")},
                        ]
                        for sr, tr in pairs
                    ],
                    "tgt_lids": [int(r["line_id"]) for r in dep_rows],
                })
            reuse_records[pkey] = dep_list

        # Also save compact per-window speaker lookup for accurate alias remapping on import
        win_meta: dict[str, list[dict[str, Any]]] = {}
        for sc in exported_scenes:
            win_meta[sc["scene_key"]] = [
                {
                    "window_idx": w["window_idx"],
                    "alias_to_spk": w["alias_to_spk"],
                    "line_ids": w["line_ids"],
                }
                for w in sc["windows"]
            ]

        rm_path = Path(reuse_map_path)
        rm_path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(rm_path, "wt", encoding="utf-8", compresslevel=6) as f:
            json.dump(
                {"reuse_dependents": reuse_records, "window_meta": win_meta},
                f,
                ensure_ascii=False,
                separators=(",", ":"),
            )

    size_mb = round(out_gz_path.stat().st_size / (1024 * 1024), 3)
    return {
        "total_target_scenes": len(target_scenes),
        "canonical_scenes": len(exported_scenes),
        "reused_scenes_planned": reused_count,
        "skipped_cached": skipped_cached,
        "total_windows": total_windows,
        "emotion_lines": len(emotion_lines),
        "bundle_path": str(out_gz_path),
        "bundle_mb": size_mb,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }


def import_director_results(
    db: ProjectDB,
    results_path: Path,
    *,
    reuse_map_path: Path | None = None,
    model_label: str = "cloud-director",
    run_local_fusion: bool = True,
    scene_filter: AutoSceneFilter = "all",
    tier_filter: str | None = None,
    overwrite_lines: bool = False,
    skip_done: bool = True,
    model_path: Path | None = None,
    onnx_model_dir: Path | None = None,
) -> dict[str, Any]:
    """Import Cloud SLM Director results (single `.json.gz` or directory of `director_part_*.json.gz`).

    Validates and remaps `S1..Sk` aliases back to real `speaker_id`s, upserts into `scene_beats`,
    projects beats onto all dependent duplicate/subset scenes at 0 GPU cost, and optionally runs
    `annotate_lines_locally()` fusing any GPU-scored `emotion_probs` into final `style_caption` + `tts_text`.
    """
    t0 = time.monotonic()
    rpath = Path(results_path)
    if rpath.is_dir():
        part_files = sorted(rpath.glob("director_part_*.json.gz"))
        single = rpath / "director_results.json.gz"
        if single.exists() and single not in part_files:
            part_files.append(single)
    else:
        part_files = [rpath]

    if not part_files:
        raise FileNotFoundError(f"No director results (.json.gz) found at {rpath}")

    reuse_dependents: dict[str, list[dict[str, Any]]] = {}
    win_meta_map: dict[str, list[dict[str, Any]]] = {}
    if reuse_map_path and Path(reuse_map_path).exists():
        with gzip.open(reuse_map_path, "rt", encoding="utf-8") as f:
            rm = json.load(f)
            reuse_dependents = rm.get("reuse_dependents") or {}
            win_meta_map = rm.get("window_meta") or {}

    imported_scenes = 0
    reused_scenes = 0
    failed_scenes = 0
    skipped_stale_scenes = 0
    skipped_stale_lines = 0
    beats_created = 0
    precomputed_probs: dict[int, dict[str, float]] = {}
    detected_model = model_label
    errors: list[str] = []

    def _existing_line_ids(candidate_ids: set[int]) -> set[int]:
        if not candidate_ids:
            return set()
        found: set[int] = set()
        sorted_ids = sorted(candidate_ids)
        for i in range(0, len(sorted_ids), 500):
            chunk = sorted_ids[i : i + 500]
            ph = ",".join("?" for _ in chunk)
            for row in db.conn.execute(
                f"SELECT line_id FROM lines WHERE line_id IN ({ph})",
                chunk,
            ).fetchall():
                found.add(int(row["line_id"]))
        return found

    def _scene_exists(src: str, ev_id: Any, pg: int) -> bool:
        if ev_id is None:
            row = db.conn.execute(
                "SELECT 1 FROM lines WHERE source_file = ? AND event_id IS NULL AND COALESCE(page_index, 0) = ? LIMIT 1",
                (src, pg),
            ).fetchone()
        else:
            row = db.conn.execute(
                "SELECT 1 FROM lines WHERE source_file = ? AND event_id = ? AND COALESCE(page_index, 0) = ? LIMIT 1",
                (src, ev_id, pg),
            ).fetchone()
        return row is not None

    for pf in part_files:
        with gzip.open(pf, "rt", encoding="utf-8") as f:
            part = json.load(f)
        if not isinstance(part, dict):
            raise ValueError(f"Director result file {pf.name} must contain a JSON object.")
        schema_ver = part.get("schema_version")
        if schema_ver != 1:
            raise ValueError(
                f"Unsupported director bundle schema_version in {pf.name}: {schema_ver!r} (expected 1)."
            )
        if part.get("model_used"):
            detected_model = str(part["model_used"])

        # Collect candidate line IDs from this part file to verify DB existence in batches
        part_line_ids: set[int] = set()
        emo_labels = part.get("emotion_labels") or []
        emo_map = part.get("emotion_probs") or {}
        if isinstance(emo_map, dict) and emo_labels:
            for lid_str in emo_map.keys():
                try:
                    part_line_ids.add(int(lid_str))
                except (TypeError, ValueError):
                    continue
        for sc in part.get("scenes") or []:
            if not isinstance(sc, dict):
                continue
            skey = str(sc.get("scene_key") or "")
            meta_wins = {int(m["window_idx"]): m for m in (win_meta_map.get(skey) or [])}
            for w in sc.get("windows") or []:
                if not isinstance(w, dict):
                    continue
                wi = int(w.get("window_idx") or 0)
                wm = meta_wins.get(wi) or {}
                for lid in (w.get("line_ids") or wm.get("line_ids") or []):
                    try:
                        part_line_ids.add(int(lid))
                    except (TypeError, ValueError):
                        continue
            for dep in reuse_dependents.get(skey, ()):
                for lid in (dep.get("tgt_lids") or []):
                    try:
                        part_line_ids.add(int(lid))
                    except (TypeError, ValueError):
                        continue
                for p in (dep.get("matched_pairs") or []):
                    for side in p:
                        try:
                            part_line_ids.add(int(side["line_id"]))
                        except (KeyError, TypeError, ValueError):
                            continue
        valid_lids = _existing_line_ids(part_line_ids)

        # Optional GPU-computed ModernBERT 10-class probabilities
        if isinstance(emo_map, dict) and emo_labels:
            for lid_str, vec in emo_map.items():
                try:
                    lid = int(lid_str)
                    if lid not in valid_lids:
                        skipped_stale_lines += 1
                        continue
                    if isinstance(vec, list) and len(vec) == len(emo_labels):
                        # Support both float probs and uint16 (0..10000) compact quantized probs
                        scale = 10000.0 if any(v > 1.01 for v in vec) else 1.0
                        precomputed_probs[lid] = {
                            str(lbl): float(v) / scale for lbl, v in zip(emo_labels, vec)
                        }
                except Exception:
                    continue

        for sc in part.get("scenes") or []:
            if not isinstance(sc, dict):
                failed_scenes += 1
                errors.append(f"{pf.name}: non-dict scene entry")
                continue
            skey = str(sc.get("scene_key") or "")
            src = str(sc.get("source_file") or "")
            ev_id = sc.get("event_id")
            pg = int(sc.get("page_index") or 0)
            wins = sc.get("windows") or []
            if not src or not wins:
                failed_scenes += 1
                errors.append(f"{skey or src}: missing source_file or windows")
                continue
            if not _scene_exists(src, ev_id, pg):
                skipped_stale_scenes += 1
                errors.append(f"{skey or f'{src}:ev{ev_id}:pg{pg}'}: stale scene not found in DB")
                continue

            meta_wins = {int(m["window_idx"]): m for m in (win_meta_map.get(skey) or [])}
            all_beats: list[dict[str, Any]] = []
            first_mood = ""
            for w in wins:
                if not isinstance(w, dict):
                    continue
                raw_json = w.get("raw_json")
                if not isinstance(raw_json, dict):
                    continue
                wi = int(w.get("window_idx") or 0)
                wm = meta_wins.get(wi) or {}
                alias_to_spk = w.get("alias_to_spk") or wm.get("alias_to_spk") or {}
                raw_lids = w.get("line_ids") or wm.get("line_ids") or []
                line_ids: list[int] = []
                for lid in raw_lids:
                    try:
                        lid_i = int(lid)
                    except (TypeError, ValueError):
                        skipped_stale_lines += 1
                        continue
                    if lid_i in valid_lids:
                        line_ids.append(lid_i)
                    else:
                        skipped_stale_lines += 1
                if not line_ids:
                    continue
                synth_rows = [{"line_id": lid_i} for lid_i in line_ids]
                try:
                    s_mood, w_beats = _sanitize_beat_response(
                        raw_json, synth_rows, alias_to_spk=alias_to_spk
                    )
                    if not first_mood and s_mood:
                        first_mood = s_mood
                    all_beats.extend(w_beats)
                except Exception as exc:
                    errors.append(f"{skey}:w{wi}: {_safe_error_label(exc)}")
                    continue

            if not all_beats:
                failed_scenes += 1
                continue

            final_mood = first_mood or str(all_beats[0].get("mood_ja") or "落ち着いた自然な空気")
            db.upsert_scene_beat(
                source_file=src,
                event_id=ev_id,
                page_index=pg,
                scene_mood=final_mood,
                beats=all_beats,
                model_used=detected_model,
            )
            imported_scenes += 1
            beats_created += len(all_beats)

            # Project onto all dependent duplicate/subset scenes at 0 GPU cost (verify DB existence)
            for dep in reuse_dependents.get(skey, ()):
                dep_src = str(dep.get("source_file") or "")
                dep_ev = dep.get("event_id")
                dep_pg = int(dep.get("page_index") or 0)
                if not dep_src or not _scene_exists(dep_src, dep_ev, dep_pg):
                    skipped_stale_scenes += 1
                    errors.append(f"{dep_src}:ev{dep_ev}:pg{dep_pg}: stale dependent scene not found in DB")
                    continue
                pairs = [
                    (p[0], p[1])
                    for p in (dep.get("matched_pairs") or [])
                    if int(p[0]["line_id"]) in valid_lids and int(p[1]["line_id"]) in valid_lids
                ]
                tgt_rows = [
                    {"line_id": int(lid)}
                    for lid in (dep.get("tgt_lids") or [])
                    if int(lid) in valid_lids
                ]
                if not pairs or not tgt_rows:
                    skipped_stale_scenes += 1
                    continue
                dep_mood, dep_beats = _project_beats_to_target_scene(final_mood, all_beats, pairs, tgt_rows)
                if dep_beats:
                    db.upsert_scene_beat(
                        source_file=dep_src,
                        event_id=dep_ev,
                        page_index=dep_pg,
                        scene_mood=dep_mood,
                        beats=dep_beats,
                        model_used=f"{detected_model}:reused",
                    )
                    imported_scenes += 1
                    reused_scenes += 1
                    beats_created += len(dep_beats)

    local_res = None
    if run_local_fusion:
        local_res = annotate_lines_locally(
            db,
            scene_filter=scene_filter,
            tier_filter=tier_filter,
            overwrite=overwrite_lines,
            skip_done=skip_done,
            model_path=model_path,
            onnx_model_dir=onnx_model_dir,
            precomputed_neural_probs=precomputed_probs or None,
            scene_smoothing=True,
            use_scene_beats=True,
        )

    return {
        "part_files": len(part_files),
        "imported_scenes": imported_scenes,
        "reused_scenes": reused_scenes,
        "failed_scenes": failed_scenes,
        "skipped_stale_scenes": skipped_stale_scenes,
        "skipped_stale_lines": skipped_stale_lines,
        "beats_created": beats_created,
        "precomputed_emotion_lines": len(precomputed_probs),
        "model_used": detected_model,
        "local_fusion": local_res,
        "errors": errors[:20],
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
