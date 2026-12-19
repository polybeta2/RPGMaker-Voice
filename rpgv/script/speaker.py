"""Speaker extraction, clustering, and cast.json management."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from rpgv.config import CastEntry, load_cast_entries, save_cast_entries
from rpgv.db import ProjectDB
from rpgv.extract.common import _RE_NON_CONTENT

_RE_BRACKET_NAME = re.compile(r"^\s*(?:【([^】]{1,28})】|\[([^\]]{1,28})\])\s*(.*)$", re.DOTALL)
_RE_QUOTE_START = re.compile(r'^[\s]*["\'「『（(]')
_RE_SPOKEN_QUOTE_START = re.compile(r'^[\s]*[「"]')
_RE_SENTENCE_END = re.compile(r"[。！？!?\.…,:;：；]$")
_RE_UNKNOWN_SPEAKER = re.compile(r"^[？?]{2,6}$")
_RE_PIC_EMOTION_SUFFIX = re.compile(
    r"[_-](?:normal|happy|angry|sad|smile|blush|shock|cry|shy|etc|serious|laugh|wink|hurt)\d*$",
    re.IGNORECASE,
)
_RE_JP_KANA = re.compile(r"[\u3041-\u3096\u30a1-\u30fa]")
_RE_TRAILING_PRIME = re.compile(r"['’′`＇]+$")


def _normalize_speaker_label(name: str) -> str:
    s = (name or "").strip()
    stripped = _RE_TRAILING_PRIME.sub("", s).strip()
    return stripped or s


def make_speaker_id(name: str) -> str:
    clean = re.sub(r"\s+", "_", name.strip()).lower()
    ascii_slug = re.sub(r"[^a-z0-9_]+", "", clean).strip("_")
    if ascii_slug and len(ascii_slug) >= 2:
        # Avoid collisions for non-ASCII names that happen to share small ASCII suffix
        if re.fullmatch(r"[a-zA-Z0-9_\-\s]+", name.strip()):
            return ascii_slug[:32]
    h = hashlib.sha1(name.strip().encode("utf-8")).hexdigest()[:8]
    prefix = re.sub(r"[^a-zA-Z0-9\u3040-\u30ff\u4e00-\u9fff]+", "", name.strip())[:12]
    if prefix and re.fullmatch(r"[a-zA-Z0-9]+", prefix):
        return f"{prefix.lower()}_{h}"
    return f"spk_{h}"


def detect_speaker_from_line(
    raw_speaker: str,
    clean_text: str,
    face_name: str,
    face_index: int,
    *,
    picture_name: str = "",
    map_id: int | None = None,
    event_id: int | None = None,
) -> tuple[str, str, str]:
    """Identify speaker and return (speaker_id, display_name, body_text)."""
    body = clean_text.strip()

    # 1. Explicit MZ speakerName or \n<Name>
    if raw_speaker.strip():
        name = _normalize_speaker_label(raw_speaker)
        return make_speaker_id(name), name, body

    # 2. 【Name】 or [Name] prefix on line 1
    m = _RE_BRACKET_NAME.match(body)
    if m:
        name = _normalize_speaker_label(m.group(1) or m.group(2) or "")
        rest = (m.group(3) or "").strip()
        if name and rest:
            return make_speaker_id(name), name, rest

    # 3. Two-line pattern: Line 1 is short name (or ？？？), Line 2 starts with quote (" / 「 / 『)
    parts = body.split("\n", 1)
    if len(parts) == 2:
        first, rest = parts[0].strip(), parts[1].strip()
        is_unknown = bool(_RE_UNKNOWN_SPEAKER.match(first))
        if (
            1 <= len(first) <= 24
            and not _RE_QUOTE_START.match(first)
            and (is_unknown or not _RE_SENTENCE_END.search(first))
            and _RE_QUOTE_START.match(rest)
        ):
            if is_unknown:
                return "unknown_speaker", "？？？", rest
            norm_first = _normalize_speaker_label(first)
            return make_speaker_id(norm_first), norm_first, rest

    # 4. Face fingerprint clustering
    if face_name.strip():
        safe_face = re.sub(r"[^a-zA-Z0-9_]+", "_", face_name.strip()).strip("_").lower()
        if not safe_face:
            safe_face = hashlib.sha1(face_name.encode("utf-8")).hexdigest()[:8]
        sid = f"face_{safe_face}_{face_index}"
        disp = f"{face_name.strip()}:{face_index}"
        return sid, disp, body

    # 5. Show-Picture portrait stem clustering (only when line looks like spoken dialogue)
    if picture_name.strip() and _RE_SPOKEN_QUOTE_START.match(body):
        stem = _RE_PIC_EMOTION_SUFFIX.sub("", picture_name.strip()).strip("_- ") or picture_name.strip()
        safe_pic = re.sub(r"[^a-zA-Z0-9_]+", "_", stem).strip("_").lower()
        if not safe_pic:
            safe_pic = hashlib.sha1(stem.encode("utf-8")).hexdigest()[:8]
        return f"pic_{safe_pic}", f"Pic:{stem}", body

    # 6. Unnamed quoted NPC dialogue (starts with 「 or "): cluster per (map_id, event_id)
    if _RE_SPOKEN_QUOTE_START.match(body):
        if map_id is not None and event_id is not None:
            return f"npc_m{map_id:03d}_e{event_id}", f"NPC(Map{map_id:03d}:Ev{event_id})", body
        if event_id is not None:
            return f"npc_ev{event_id}", f"NPC(Ev{event_id})", body
        return "npc_generic", "NPC", body

    # 7. Fallback narrator
    return "narrator", "Narrator", body


def assign_speakers_in_db(
    db: ProjectDB,
    *,
    narrator_enabled: bool = False,
    force_reassign: bool = False,
    clear_skipped: bool = False,
) -> dict[str, int]:
    """Scan all lines and populate speakers table without clobbering user curation."""
    from rpgv.script.chunks import compute_dedup_key

    rows = db.conn.execute(
        """
        SELECT line_id, map_id, event_id, raw_speaker, clean_text, face_name, face_index,
               picture_name, speaker_id, tts_text, style_caption, dedup_key, status, skip_reason
        FROM lines
        ORDER BY line_id ASC
        """
    ).fetchall()

    existing_speakers: dict[str, dict] = {
        str(r["speaker_id"]): dict(r)
        for r in db.conn.execute("SELECT speaker_id, enabled, voice_rev FROM speakers").fetchall()
    }

    speaker_meta: dict[str, dict] = {}
    updates: list[tuple[str, str | None, str, str | None, int, int, int, int, int]] = []

    for r in rows:
        det_sid, det_disp, body = detect_speaker_from_line(
            r["raw_speaker"] or "",
            r["clean_text"] or "",
            r["face_name"] or "",
            int(r["face_index"] or 0),
            picture_name=r["picture_name"] or "",
            map_id=r["map_id"],
            event_id=r["event_id"],
        )
        face_key = f"{r['face_name']}:{r['face_index']}" if r["face_name"] else None

        existing_sid = (r["speaker_id"] or "").strip()
        if existing_sid and not force_reassign and existing_sid in existing_speakers:
            sid = existing_sid
        else:
            sid = det_sid
            if sid not in speaker_meta:
                speaker_meta[sid] = {
                    "display_name": det_disp,
                    "face_key": face_key,
                    "count": 0,
                    "sample": "",
                }

        if sid not in speaker_meta:
            speaker_meta[sid] = {
                "display_name": det_disp,
                "face_key": face_key,
                "count": 0,
                "sample": "",
            }

        old_status = r["status"]
        old_skip_reason = r["skip_reason"]
        new_status = old_status
        new_skip_reason = old_skip_reason

        if clear_skipped and old_status == "skipped" and old_skip_reason == "speaker_disabled":
            if sid != "narrator" or narrator_enabled:
                new_status = "pending"
                new_skip_reason = None

        if new_status != "skipped" and (not body or _RE_NON_CONTENT.match(body)):
            new_status = "skipped"
            new_skip_reason = "punctuation_only"
        elif sid == "narrator" and not narrator_enabled and new_status == "pending":
            new_status = "skipped"
            new_skip_reason = "speaker_disabled"

        if new_status != "skipped":
            speaker_meta[sid]["count"] += 1
            if not speaker_meta[sid]["sample"] and 6 <= len(body) <= 60:
                speaker_meta[sid]["sample"] = body

        old_dk = r["dedup_key"]
        tts = (r["tts_text"] or "").strip()
        voice_rev = int((existing_speakers.get(sid) or {}).get("voice_rev") or 0)
        if sid != existing_sid and tts:
            new_dk: str | None = compute_dedup_key(sid, tts, r["style_caption"] or "", voice_rev=voice_rev)
        else:
            new_dk = old_dk

        dk_changed = new_dk != old_dk
        if dk_changed and new_status == "done":
            new_status = "prepared" if new_dk is not None else "pending"
        clear_audio = 1 if dk_changed else 0
        updates.append((
            sid,
            new_dk,
            new_status,
            new_skip_reason,
            clear_audio,
            clear_audio,
            clear_audio,
            clear_audio,
            int(r["line_id"]),
        ))

    with db.conn:
        for sid, meta in speaker_meta.items():
            enabled = narrator_enabled if sid == "narrator" else True
            db.upsert_speaker(
                sid,
                meta["display_name"],
                face_key=meta["face_key"],
                sample_text=meta["sample"],
                line_count=meta["count"],
                enabled=enabled,
                force_enabled=False,
                commit=False,
                bump_rev=False,
            )
        if updates:
            db.conn.executemany(
                """
                UPDATE lines
                SET speaker_id = ?,
                    dedup_key = ?,
                    status = ?,
                    skip_reason = ?,
                    audio_relpath = CASE WHEN ? THEN NULL ELSE audio_relpath END,
                    duration_ms = CASE WHEN ? THEN NULL ELSE duration_ms END,
                    model_used = CASE WHEN ? THEN NULL ELSE model_used END,
                    error_msg = CASE WHEN ? THEN NULL ELSE error_msg END,
                    updated_at = datetime('now')
                WHERE line_id = ?
                """,
                updates,
            )
        db.refresh_speaker_counts(commit=False)
        db.bump_rev(commit=False)

    return {
        "speakers": len(speaker_meta),
        "lines_assigned": len(updates),
    }


def build_cast_file(
    db: ProjectDB,
    cast_path: Path,
    *,
    refresh_counts: bool = False,
    lookup_samples: bool = True,
) -> int:
    """Export/merge speakers from DB into cast/cast.json, preserving user edits without costly N+1 scans."""
    existing: dict[str, CastEntry] = {}
    if cast_path.exists():
        for e in load_cast_entries(cast_path):
            existing[e.speaker_id] = e

    if refresh_counts:
        db.refresh_speaker_counts()
    speakers = db.get_speakers(enabled_only=False)

    # Batch-fetch sample lines for all speakers needing lookup in ONE query (avoid N+1).
    sample_map: dict[str, str] = {}
    if lookup_samples:
        need_ids: list[str] = []
        for sp in speakers:
            sid = sp["speaker_id"]
            prev = existing.get(sid)
            db_st = (sp["sample_text"] or "").strip()
            prev_st = (prev.sample_text or "").strip() if prev else ""
            if not (_RE_JP_KANA.search(db_st) or _RE_JP_KANA.search(prev_st)):
                need_ids.append(sid)
        for off in range(0, len(need_ids), 500):
            chunk = need_ids[off : off + 500]
            ph = ",".join("?" for _ in chunk)
            rows = db.conn.execute(
                f"""
                SELECT speaker_id, txt FROM (
                    SELECT speaker_id,
                           CASE
                               WHEN jp_text IS NOT NULL AND jp_text != '' AND LENGTH(jp_text) BETWEEN 12 AND 45 THEN jp_text
                               ELSE COALESCE(jp_text, clean_text)
                           END AS txt,
                           ROW_NUMBER() OVER (
                               PARTITION BY speaker_id
                               ORDER BY
                                   CASE
                                       WHEN jp_text IS NOT NULL AND jp_text != '' AND LENGTH(jp_text) BETWEEN 12 AND 45 THEN 0
                                       ELSE 1
                                   END ASC,
                                   line_id ASC
                           ) AS rn
                    FROM lines
                    WHERE status != 'skipped'
                      AND speaker_id IN ({ph})
                      AND (
                          (jp_text IS NOT NULL AND jp_text != '' AND LENGTH(jp_text) BETWEEN 12 AND 45)
                          OR LENGTH(COALESCE(jp_text, clean_text)) BETWEEN 6 AND 60
                      )
                )
                WHERE rn = 1
                """,
                chunk,
            ).fetchall()
            for r in rows:
                sample_map[str(r["speaker_id"])] = (r["txt"] or "").strip()

    entries: list[CastEntry] = []
    for sp in speakers:
        sid = sp["speaker_id"]
        prev = existing.get(sid)
        db_st = (sp["sample_text"] or "").strip()
        prev_st = (prev.sample_text or "").strip() if prev else ""
        row_st = sample_map.get(sid, "")
        candidates_st = [s for s in (db_st, prev_st, row_st) if s]
        jp_first = next((s for s in candidates_st if _RE_JP_KANA.search(s)), "")
        sample_text = jp_first or (candidates_st[0] if candidates_st else "")
        portraits_db = json.loads(sp.get("portraits_json") or "[]")
        aliases_db = json.loads(sp.get("aliases_json") or "[]")
        role_tier_db = sp.get("role_tier") or "unknown"
        analysis_status_db = sp.get("analysis_status") or "pending"
        # Pass DB values directly (no `or prev.*` resurrection of explicitly cleared fields).
        entries.append(
            CastEntry(
                speaker_id=sid,
                display_name=sp["display_name"] or (prev.display_name if prev else sid),
                aliases=aliases_db,
                face_key=sp["face_key"] or "",
                role_tier=role_tier_db,
                persona_summary=sp.get("persona_summary") or "",
                ai_reason=sp.get("ai_reason") or "",
                portrait_path=sp.get("portrait_path") or "",
                portraits=portraits_db,
                analysis_status=analysis_status_db,
                voice_caption=sp["voice_caption"] or "",
                sample_text=sample_text,
                ref_audio_path=sp["ref_audio_path"] or "",
                ref_text=sp["ref_text"] or "",
                line_count=int(sp["line_count"] or 0),
                enabled=bool(sp["enabled"]),
            )
        )

    save_cast_entries(entries, cast_path)
    return len(entries)


def sync_cast_file_to_db(db: ProjectDB, cast_path: Path) -> int:
    """Sync edited cast.json back into speakers table, distinguishing omitted vs explicit empty fields."""
    raw_items = json.loads(cast_path.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list):
        raise ValueError(f"cast.json must be a JSON array: {cast_path}")
    count = 0
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("speaker_id") or "").strip()
        if not sid:
            continue
        kwargs: dict = {}
        for key in (
            "display_name",
            "aliases",
            "role_tier",
            "persona_summary",
            "ai_reason",
            "portrait_path",
            "portraits",
            "analysis_status",
            "voice_caption",
            "sample_text",
            "ref_audio_path",
            "ref_text",
            "enabled",
        ):
            if key in item:
                val = item[key]
                if key == "enabled":
                    kwargs[key] = None if val is None else bool(val)
                elif key in ("aliases", "portraits"):
                    kwargs[key] = list(val) if isinstance(val, list) else []
                elif key in ("portrait_path", "ref_audio_path", "ref_text"):
                    kwargs[key] = "" if val is None else str(val)
                else:
                    if val is not None:
                        kwargs[key] = str(val)
        if kwargs:
            db.update_speaker_cast(sid, commit=False, **kwargs)
        count += 1
    db.conn.commit()
    return count
