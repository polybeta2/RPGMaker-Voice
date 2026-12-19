"""Dual-track Japanese resolution: native JP detection, JP game mirror, and MTool reverse dict."""

from __future__ import annotations

import json
import re
from pathlib import Path

from rpgv.db import ProjectDB
from rpgv.extract.common import ExtractedLine, fnv1a_djb2_hash, normalize_for_hash, strip_control_codes
from rpgv.script.chunks import compute_dedup_key
from rpgv.script.speaker import detect_speaker_from_line

# Exclude U+30FB (・) and U+30FC (ー) which Chinese translations frequently borrow
_RE_KANA = re.compile(r"[\u3041-\u3096\u30a1-\u30fa]")
_RE_WORD_CHAR = re.compile(r"[\u3041-\u3096\u30a1-\u30fa\u4e00-\u9fffA-Za-z]")
_RE_BRACKET_PREFIX = re.compile(r"^(?:【[^】]{1,28}】|\[[^\]]{1,28}\])\s*\n?")
_RE_TRAILING_PUNCT = re.compile(r"([。！？!?…\.、～~♪♡♥―—─－\-]+)$")


def is_japanese_text(text: str) -> bool:
    """Return True if text appears to be Japanese (contains real Hiragana/Katakana, ignoring ・ and ー)."""
    if not text:
        return False
    body = _RE_BRACKET_PREFIX.sub("", text).strip()
    if not body:
        return False
    kana = len(_RE_KANA.findall(body))
    if kana == 0:
        return False
    total = len(_RE_WORD_CHAR.findall(body))
    if total == 0:
        return False
    return (kana / total) >= 0.12 or kana >= 3


def _strip_edge_punct(s: str) -> tuple[str, str]:
    """Return (core_without_trailing_punct, trailing_punct)."""
    m = _RE_TRAILING_PUNCT.search(s)
    if m:
        return s[: m.start()].strip(), m.group(1)
    return s.strip(), ""


def _build_mtool_reverse_dict(mtool_json: Path) -> dict[str, str]:
    """Build normalized translated_text -> original_jp_text map from MTool *_translated.json."""
    raw = json.loads(mtool_json.read_text(encoding="utf-8-sig"))
    rev: dict[str, str] = {}
    if not isinstance(raw, dict):
        return rev

    for jp_raw, tr_raw in raw.items():
        if not isinstance(jp_raw, str) or not isinstance(tr_raw, str):
            continue
        jp_clean, _ = strip_control_codes(jp_raw)
        tr_clean, _ = strip_control_codes(tr_raw)
        if not jp_clean or not tr_clean:
            continue
        jp_is_jp = is_japanese_text(jp_clean)
        key = normalize_for_hash(tr_clean)
        if key:
            if key not in rev or (jp_is_jp and not is_japanese_text(rev[key])):
                rev[key] = jp_clean
        # Also index punctuation-stripped core (MTool frequently strips trailing 。！？……)
        core, _ = _strip_edge_punct(key)
        if core and core != key:
            if core not in rev or (jp_is_jp and not is_japanese_text(rev[core])):
                rev[core] = jp_clean
    return rev


def _lookup_single_segment(seg: str, rev: dict[str, str]) -> str | None:
    nk = normalize_for_hash(seg)
    if not nk:
        return None
    if nk in rev:
        return rev[nk]

    core, trail = _strip_edge_punct(nk)
    if core and core in rev:
        jp = rev[core]
        if trail and not _RE_TRAILING_PUNCT.search(jp):
            return jp + trail
        return jp

    # Handle wrapped quotes/parentheses: 「...」 / （...）
    for left, right in (("「", "」"), ("『", "』"), ("（", "）"), ("(", ")")):
        if nk.startswith(left) and nk.endswith(right) and len(nk) > 2:
            inner = nk[1:-1].strip()
            inner_hit = _lookup_single_segment(inner, rev)
            if inner_hit:
                return f"{left}{inner_hit}{right}"
    return None


def _lookup_mtool(clean_text: str, rev: dict[str, str]) -> str | None:
    if not rev:
        return None

    # 1. Strip leading 【Name】 prefix first (MTool stores dialogue body without speaker tag)
    body = _RE_BRACKET_PREFIX.sub("", clean_text).strip() or clean_text

    hit = _lookup_single_segment(body, rev)
    if hit:
        return hit

    if body != clean_text:
        hit_full = _lookup_single_segment(clean_text, rev)
        if hit_full:
            return hit_full

    # 2. Line-by-line lookup for multi-line Show Text boxes
    sublines = [ln.strip() for ln in body.split("\n") if ln.strip()]
    if len(sublines) >= 2:
        matched: list[str] = []
        for sub in sublines:
            sub_hit = _lookup_single_segment(sub, rev)
            if sub_hit:
                matched.append(sub_hit)
            elif is_japanese_text(sub):
                matched.append(sub)
            else:
                return None
        if matched:
            return "\n".join(matched)

    return None


def _strip_spoken_speaker_prefix(text: str) -> str:
    """Remove leading 【Name】 or two-line Name\\n「... prefix so TTS never reads speaker names aloud."""
    s = _RE_BRACKET_PREFIX.sub("", text).strip() or text.strip()
    _, _, body = detect_speaker_from_line("", s, "", 0)
    return body.strip() or s


def resolve_japanese(
    db: ProjectDB,
    *,
    mtool_json: Path | None = None,
    jp_mirror_lines: dict[str, ExtractedLine] | None = None,
) -> dict[str, int]:
    """Resolve Japanese dialogue lines via native detection, JP mirror, or MTool reverse lookup."""
    rev_dict = _build_mtool_reverse_dict(mtool_json) if (mtool_json and mtool_json.exists()) else {}
    mirror = jp_mirror_lines or {}

    # Build per-scope ordinal mirror index for cases where fan translation shifted cmd_index
    mirror_by_scope: dict[str, list[ExtractedLine]] = {}
    for ln in mirror.values():
        if ln.skip_reason or not is_japanese_text(ln.clean_text):
            continue
        scope = ln.loc_key.rsplit(":idx:", 1)[0]
        mirror_by_scope.setdefault(scope, []).append(ln)
    for lst in mirror_by_scope.values():
        lst.sort(key=lambda x: x.cmd_index)

    rows = db.conn.execute(
        """
        SELECT l.line_id, l.loc_key, l.speaker_id, l.clean_text, l.raw_text, l.style_caption,
               l.jp_text, l.alt_text_hash, l.status, COALESCE(s.voice_rev, 0) AS voice_rev
        FROM lines l
        LEFT JOIN speakers s ON s.speaker_id = l.speaker_id
        WHERE l.status != 'skipped'
        ORDER BY l.line_id ASC
        """
    ).fetchall()

    # Build hardened per-scope mirror index: require equal (event_id, page_index) AND equal cmd_index sequence
    all_scope_rows = db.conn.execute(
        """
        SELECT line_id, loc_key, event_id, page_index, cmd_index
        FROM lines
        WHERE skip_reason IS NULL OR skip_reason = 'speaker_disabled'
        ORDER BY cmd_index ASC, line_id ASC
        """
    ).fetchall()
    db_by_scope: dict[str, list[tuple[int, int | None, int, int]]] = {}
    for r in all_scope_rows:
        scope = r["loc_key"].rsplit(":idx:", 1)[0]
        db_by_scope.setdefault(scope, []).append((
            int(r["line_id"]),
            r["event_id"],
            int(r["page_index"] or 0),
            int(r["cmd_index"]),
        ))
    ordinal_mirror: dict[int, ExtractedLine] = {}
    for scope, db_list in db_by_scope.items():
        m_list = mirror_by_scope.get(scope)
        if not m_list or len(m_list) != len(db_list):
            continue
        if all(
            eid == mln.event_id and pidx == int(mln.page_index or 0) and cidx == int(mln.cmd_index)
            for (_lid, eid, pidx, cidx), mln in zip(db_list, m_list)
        ):
            for (lid, _eid, _pidx, _cidx), mln in zip(db_list, m_list):
                ordinal_mirror[lid] = mln

    stats = {
        "native": 0,
        "jp_mirror": 0,
        "reverse_dict": 0,
        "already_resolved": 0,
        "unresolved": 0,
        "alt_hash_backfilled": 0,
    }
    updates: list[tuple[str, str, str, str, str, str, int]] = []
    backfill_updates: list[tuple[str, int]] = []

    for r in rows:
        if r["jp_text"]:
            stats["already_resolved"] += 1
            if not r["alt_text_hash"]:
                backfill_updates.append((fnv1a_djb2_hash(r["jp_text"]), int(r["line_id"])))
                stats["alt_hash_backfilled"] += 1
            continue

        clean = r["clean_text"] or ""
        loc_key = r["loc_key"]
        sid = r["speaker_id"] or "narrator"
        style = r["style_caption"] or ""
        voice_rev = int(r["voice_rev"] or 0)

        resolved_jp: str | None = None
        source: str | None = None

        # Priority 1: Native JP text
        if is_japanese_text(clean):
            resolved_jp = clean
            source = "native"
            stats["native"] += 1
        # Priority 2: Paired JP game mirror by exact loc_key or validated cmd_index-matched scope match
        elif loc_key in mirror and is_japanese_text(mirror[loc_key].clean_text):
            resolved_jp = mirror[loc_key].clean_text
            source = "jp_mirror"
            stats["jp_mirror"] += 1
        elif r["line_id"] in ordinal_mirror:
            resolved_jp = ordinal_mirror[r["line_id"]].clean_text
            source = "jp_mirror"
            stats["jp_mirror"] += 1
        # Priority 3: MTool *_translated.json reverse lookup
        elif rev_dict:
            hit = _lookup_mtool(clean, rev_dict)
            if hit and is_japanese_text(hit):
                resolved_jp = hit
                source = "reverse_dict"
                stats["reverse_dict"] += 1

        if resolved_jp and source:
            spoken = _strip_spoken_speaker_prefix(resolved_jp)
            alt_hash = fnv1a_djb2_hash(spoken)
            dedup_key = compute_dedup_key(sid, spoken, style, voice_rev=voice_rev)
            new_status = "prepared" if r["status"] == "pending" else r["status"]
            updates.append((spoken, source, alt_hash, spoken, dedup_key, new_status, r["line_id"]))
        else:
            stats["unresolved"] += 1

    if updates or backfill_updates:
        with db.conn:
            if updates:
                db.conn.executemany(
                    """
                    UPDATE lines
                    SET jp_text = ?,
                        jp_source = ?,
                        alt_text_hash = ?,
                        tts_text = ?,
                        dedup_key = ?,
                        status = ?,
                        updated_at = datetime('now')
                    WHERE line_id = ?
                    """,
                    updates,
                )
            if backfill_updates:
                db.conn.executemany(
                    """
                    UPDATE lines
                    SET alt_text_hash = ?,
                        updated_at = datetime('now')
                    WHERE line_id = ?
                    """,
                    backfill_updates,
                )
            db.bump_rev(commit=False)
    return stats
