"""AI scripting chunk export, Irodori v5 tag validation, and DB import."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from rpgv.db import ProjectDB
from rpgv.extract.common import fnv1a_djb2_hash

ALLOWED_SCOPED_TAGS = frozenset({
    "whisper",
    "emphasis",
    "soft",
    "fast",
    "slow",
    "stress",
    "forceful",
})

_RE_SCOPED_TAG = re.compile(r"<(/?)([a-zA-Z0-9_-]+)(:[^<>]*)?>")
_RE_LEFTOVER_RPG_CODE = re.compile(
    r"\\(?:[A-Za-z]+\[[^\]]*\]|[!|^.${}<>]|G(?![A-Za-z]))"
)


def compute_dedup_key(
    speaker_id: str,
    tts_text: str,
    style_caption: str = "",
    *,
    voice_rev: int = 0,
    voice_id: str = "",
) -> str:
    payload = f"{speaker_id}\0{tts_text.strip()}\0{style_caption.strip()}"
    if voice_id:
        payload = f"{payload}\0{voice_id}"
    elif voice_rev:
        payload = f"{payload}\0v{int(voice_rev)}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def validate_irodori_tags(text: str) -> list[str]:
    """Validate Irodori-TTS v5 inline tags and detect leftover RPG Maker control codes."""
    errors: list[str] = []
    if not text or not text.strip():
        return ["empty tts_text"]

    if _RE_LEFTOVER_RPG_CODE.search(text):
        errors.append("contains unstripped RPG Maker control code (e.g. \\C[n], \\N[n], \\!, \\|, \\FS[n])")

    stack: list[str] = []
    for m in _RE_SCOPED_TAG.finditer(text):
        is_close = bool(m.group(1))
        tag = m.group(2).lower()
        param = m.group(3)
        if tag not in ALLOWED_SCOPED_TAGS:
            errors.append(f"unsupported tag <{tag}>")
            continue
        if param is not None:
            if is_close:
                errors.append(f"closing tag </{tag}{param}> must not include parameters")
                continue
            if len(param) <= 1 or not param[1:].strip():
                errors.append(f"empty parameter in tag <{tag}{param}>")
                continue
        if not is_close:
            stack.append(tag)
        else:
            if not stack or stack[-1] != tag:
                errors.append(f"mismatched closing tag </{tag}>")
            else:
                stack.pop()
    for unclosed in stack:
        errors.append(f"unclosed tag <{unclosed}>")

    return errors


def export_ai_chunks(
    db: ProjectDB,
    out_dir: Path,
    *,
    chunk_size: int = 60,
    only_missing_jp: bool = False,
    speaker_filter: str | None = None,
    limit: int | None = None,
) -> list[Path]:
    """Export dialogue lines with 2-line surrounding context into JSONL chunks for AI scripting."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fetch all active lines in event order for context window lookup
    all_rows = db.conn.execute(
        """
        SELECT l.line_id, l.loc_key, l.source_file, l.map_id, l.event_id, l.page_index,
               l.speaker_id, l.face_name, l.face_index, l.clean_text, l.jp_text, l.jp_source,
               l.style_caption, l.tts_text, l.status,
               COALESCE(s.enabled, 1) AS spk_enabled
        FROM lines l
        LEFT JOIN speakers s ON s.speaker_id = l.speaker_id
        WHERE l.status != 'skipped'
        ORDER BY l.line_id ASC
        """
    ).fetchall()

    selected_indices: list[int] = []
    for idx, r in enumerate(all_rows):
        if not r["spk_enabled"]:
            continue
        if speaker_filter and r["speaker_id"] != speaker_filter:
            continue
        if only_missing_jp and r["jp_text"]:
            continue
        selected_indices.append(idx)
        if limit is not None and len(selected_indices) >= limit:
            break

    def _same_scene(a: Any, b: Any) -> bool:
        return (
            a["source_file"] == b["source_file"]
            and a["map_id"] == b["map_id"]
            and a["event_id"] == b["event_id"]
            and a["page_index"] == b["page_index"]
        )

    written: list[Path] = []
    for chunk_num, start in enumerate(range(0, len(selected_indices), chunk_size), start=1):
        batch_indices = selected_indices[start : start + chunk_size]
        chunk_path = out_dir / f"chunk_{chunk_num:04d}.jsonl"
        lines_out: list[str] = []
        for idx in batch_indices:
            r = all_rows[idx]
            prev_ctx = [
                f"{all_rows[j]['speaker_id']}: {all_rows[j]['jp_text'] or all_rows[j]['clean_text']}"
                for j in range(max(0, idx - 2), idx)
                if _same_scene(all_rows[j], r) and all_rows[j]["spk_enabled"]
            ]
            next_ctx = [
                f"{all_rows[j]['speaker_id']}: {all_rows[j]['jp_text'] or all_rows[j]['clean_text']}"
                for j in range(idx + 1, min(len(all_rows), idx + 3))
                if _same_scene(all_rows[j], r) and all_rows[j]["spk_enabled"]
            ]
            item = {
                "line_id": r["line_id"],
                "loc_key": r["loc_key"],
                "source_file": r["source_file"],
                "map_id": r["map_id"],
                "event_id": r["event_id"],
                "page_index": r["page_index"],
                "speaker_id": r["speaker_id"],
                "face_key": f"{r['face_name']}:{r['face_index']}" if r["face_name"] else "",
                "clean_text": r["clean_text"],
                "jp_text": r["jp_text"] or "",
                "style_caption": r["style_caption"] or "",
                "tts_text": r["tts_text"] or "",
                "prev_context": prev_ctx,
                "next_context": next_ctx,
            }
            lines_out.append(json.dumps(item, ensure_ascii=False))
        chunk_path.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
        written.append(chunk_path)

    return written


def import_ai_chunks(db: ProjectDB, in_dir: Path) -> dict[str, Any]:
    """Validate and import completed JSONL chunks back into project.db."""
    in_dir = Path(in_dir)
    files = sorted(in_dir.glob("*.jsonl"))
    imported = 0
    errors: list[str] = []
    seen_line_ids: set[int] = set()
    speaker_changed = False

    # Preload known speakers and their voice_rev to validate chunk speaker_ids cleanly
    speaker_voice_revs: dict[str, int] = {
        str(r["speaker_id"]): int(r["voice_rev"] or 0)
        for r in db.conn.execute("SELECT speaker_id, voice_rev FROM speakers").fetchall()
    }

    updates: list[tuple[str | None, str | None, str, str, str | None, str, str, str, int, int, int]] = []

    for fp in files:
        for lineno, raw in enumerate(fp.read_text(encoding="utf-8-sig").splitlines(), start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
                if not isinstance(obj, dict):
                    errors.append(f"{fp.name}:{lineno}: row must be a JSON object")
                    continue

                raw_lid = obj.get("line_id")
                if raw_lid is None or isinstance(raw_lid, bool):
                    errors.append(f"{fp.name}:{lineno}: missing or invalid line_id")
                    continue
                try:
                    line_id = int(raw_lid)
                except (TypeError, ValueError):
                    errors.append(f"{fp.name}:{lineno}: non-integer line_id={raw_lid!r}")
                    continue

                if line_id in seen_line_ids:
                    errors.append(f"{fp.name}:{lineno}: duplicate line_id={line_id}")
                    continue

                row = db.conn.execute(
                    "SELECT speaker_id, jp_text, jp_source, alt_text_hash, dedup_key, status "
                    "FROM lines WHERE line_id = ?",
                    (line_id,),
                ).fetchone()
                if row is None:
                    errors.append(f"{fp.name}:{lineno}: unknown line_id={line_id}")
                    continue

                raw_spk = obj.get("speaker_id")
                if raw_spk is not None and str(raw_spk).strip() != "":
                    cand_spk = str(raw_spk).strip()
                    if cand_spk not in speaker_voice_revs:
                        errors.append(f"{fp.name}:{lineno} (line_id={line_id}): unknown speaker_id={cand_spk!r}")
                        continue
                    speaker_id = cand_spk
                else:
                    speaker_id = row["speaker_id"] or "narrator"

                if speaker_id != row["speaker_id"]:
                    speaker_changed = True

                raw_jp = obj.get("jp_text")
                if raw_jp is not None and str(raw_jp).strip() != "":
                    jp_text: str | None = str(raw_jp).strip()
                else:
                    jp_text = row["jp_text"]

                raw_tts = obj.get("tts_text")
                tts_text = (
                    str(raw_tts).strip()
                    if raw_tts is not None and str(raw_tts).strip() != ""
                    else (jp_text or "").strip()
                )
                style_caption = str(obj.get("style_caption") or "").strip()

                tag_errs = validate_irodori_tags(tts_text)
                if tag_errs:
                    errors.append(f"{fp.name}:{lineno} (line_id={line_id}): {'; '.join(tag_errs)}")
                    continue

                seen_line_ids.add(line_id)
                jp_source = row["jp_source"] or "ai_translated"
                voice_rev = speaker_voice_revs.get(speaker_id, 0)
                dedup_key = compute_dedup_key(speaker_id, tts_text, style_caption, voice_rev=voice_rev)
                dk_changed = dedup_key != row["dedup_key"]
                alt_text_hash = (
                    fnv1a_djb2_hash(jp_text)
                    if jp_text
                    else None
                )
                old_status = row["status"]
                if old_status in ("pending", "failed"):
                    new_status = "prepared"
                elif old_status == "done" and dk_changed:
                    new_status = "prepared"
                else:
                    new_status = old_status

                clear_audio = 1 if (dk_changed and old_status == "done") else 0
                updates.append((
                    speaker_id,
                    jp_text,
                    jp_source,
                    style_caption,
                    alt_text_hash,
                    tts_text,
                    dedup_key,
                    new_status,
                    clear_audio,
                    clear_audio,
                    line_id,
                ))
                imported += 1
            except Exception as exc:
                errors.append(f"{fp.name}:{lineno}: unexpected error ({exc})")
                continue

    if updates:
        with db.conn:
            db.conn.executemany(
                """
                UPDATE lines
                SET speaker_id = ?,
                    jp_text = ?,
                    jp_source = ?,
                    style_caption = ?,
                    alt_text_hash = ?,
                    tts_text = ?,
                    dedup_key = ?,
                    status = ?,
                    audio_relpath = CASE WHEN ? THEN NULL ELSE audio_relpath END,
                    duration_ms = CASE WHEN ? THEN NULL ELSE duration_ms END,
                    model_used = CASE WHEN ? THEN NULL ELSE model_used END,
                    error_msg = CASE WHEN ? THEN NULL ELSE error_msg END,
                    updated_at = datetime('now')
                WHERE line_id = ?
                """,
                [
                    (u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7], u[8], u[8], u[8], 1 if u[7] == "prepared" else 0, u[10])
                    for u in updates
                ],
            )
            db.bump_rev(commit=False)
        if speaker_changed:
            db.refresh_speaker_counts()

    return {
        "files": len(files),
        "imported": imported,
        "errors": len(errors),
        "error_details": errors,
    }
