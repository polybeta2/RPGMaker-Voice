"""AI scripting chunk export, Irodori v5 tag validation, and DB import."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from rpgv.db import ProjectDB

ALLOWED_SCOPED_TAGS = frozenset({
    "whisper",
    "emphasis",
    "soft",
    "fast",
    "slow",
    "stress",
    "forceful",
})

_RE_SCOPED_TAG = re.compile(r"<(/?)([a-zA-Z0-9_-]+)>")
_RE_LEFTOVER_RPG_CODE = re.compile(r"\\(?:C|I|V|N|P|G)\[\d+\]", re.IGNORECASE)


def compute_dedup_key(speaker_id: str, tts_text: str, style_caption: str = "") -> str:
    payload = f"{speaker_id}\0{tts_text.strip()}\0{style_caption.strip()}".encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:16]


def validate_irodori_tags(text: str) -> list[str]:
    """Validate Irodori-TTS v5 inline tags and detect leftover RPG Maker control codes."""
    errors: list[str] = []
    if not text or not text.strip():
        return ["empty tts_text"]

    if _RE_LEFTOVER_RPG_CODE.search(text):
        errors.append("contains unstripped RPG Maker control code (e.g. \\C[n], \\N[n])")

    stack: list[str] = []
    for m in _RE_SCOPED_TAG.finditer(text):
        is_close = bool(m.group(1))
        tag = m.group(2).lower()
        if tag not in ALLOWED_SCOPED_TAGS:
            errors.append(f"unsupported tag <{tag}>")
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
        SELECT l.line_id, l.loc_key, l.source_file, l.event_id, l.speaker_id,
               l.face_name, l.face_index, l.clean_text, l.jp_text, l.jp_source,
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
                if all_rows[j]["source_file"] == r["source_file"]
            ]
            next_ctx = [
                f"{all_rows[j]['speaker_id']}: {all_rows[j]['jp_text'] or all_rows[j]['clean_text']}"
                for j in range(idx + 1, min(len(all_rows), idx + 3))
                if all_rows[j]["source_file"] == r["source_file"]
            ]
            item = {
                "line_id": r["line_id"],
                "loc_key": r["loc_key"],
                "source_file": r["source_file"],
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
    updates: list[tuple[str, str, str, str, str, str, int]] = []

    for fp in files:
        for lineno, raw in enumerate(fp.read_text(encoding="utf-8-sig").splitlines(), start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                errors.append(f"{fp.name}:{lineno}: invalid JSON ({exc})")
                continue

            line_id = obj.get("line_id")
            if line_id is None:
                errors.append(f"{fp.name}:{lineno}: missing line_id")
                continue

            jp_text = str(obj.get("jp_text") or "").strip()
            tts_text = str(obj.get("tts_text") or jp_text).strip()
            style_caption = str(obj.get("style_caption") or "").strip()

            tag_errs = validate_irodori_tags(tts_text)
            if tag_errs:
                errors.append(f"{fp.name}:{lineno} (line_id={line_id}): {'; '.join(tag_errs)}")
                continue

            row = db.conn.execute(
                "SELECT speaker_id, jp_source, status FROM lines WHERE line_id = ?",
                (int(line_id),),
            ).fetchone()
            if row is None:
                errors.append(f"{fp.name}:{lineno}: unknown line_id={line_id}")
                continue

            speaker_id = str(obj.get("speaker_id") or row["speaker_id"] or "narrator")
            jp_source = row["jp_source"] or "ai_translated"
            dedup_key = compute_dedup_key(speaker_id, tts_text, style_caption)
            new_status = "prepared" if row["status"] in ("pending", "failed") else row["status"]
            updates.append((
                jp_text or tts_text,
                jp_source,
                style_caption,
                tts_text,
                dedup_key,
                new_status,
                int(line_id),
            ))
            imported += 1

    if updates:
        with db.conn:
            db.conn.executemany(
                """
                UPDATE lines
                SET jp_text = ?,
                    jp_source = ?,
                    style_caption = ?,
                    tts_text = ?,
                    dedup_key = ?,
                    status = ?,
                    updated_at = datetime('now')
                WHERE line_id = ?
                """,
                updates,
            )

    return {
        "files": len(files),
        "imported": imported,
        "errors": len(errors),
        "error_details": errors[:20],
    }
