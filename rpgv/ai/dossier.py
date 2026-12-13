"""Character dossier export/import, diverse dialogue sampling, and rule-based NPC pre-screening."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rpgv.db import VALID_ROLE_TIERS, ProjectDB
from rpgv.extract.common import strip_control_codes
from rpgv.script.speaker import build_cast_file

_RE_GENERIC_NPC = re.compile(
    r"^(?:"
    r"村民|村人|町人|住民|兵士|衛兵|卫兵|士兵|骑士|騎士|衛士|客|通行人|男|女|老人|老婆|子供|少年|少女|"
    r"大叔|中年|阿姨|年轻人|年轻男|年轻男子|年轻女|年轻女孩|女孩子|贵妇人|镇上姑娘|工作人员|售货员|主持人|"
    r"武器店|防具店|道具店|旅馆|老板|农妇|渔夫|船员|工匠|大臣|神官|盗贼|流氓|囚犯|舞者|狂信者|情报贩子|"
    r"店員|宿屋|商人|旅行商人|学者|神父|シスター|メイド|執事|医者|鍛冶屋|兵|魔物|スライム|ゴブリン|机械音|"
    r"システム|system|narrator|villager|soldier|guard|man|woman|boy|girl|old\s*man|merchant|shopkeeper|"
    r"\?+|？+|声|誰か|謎の声|アナウンス"
    r")[\s\dA-Za-zＡ-Ｚａ-ｚ０-９_#\-\(\)（）]*$",
    re.IGNORECASE,
)

_RE_EXPRESSIVE = re.compile(r"[!！?？…♪っッ]")


def _is_line_r18(row: dict[str, Any], r18_events: set[tuple[str, int]]) -> bool:
    pic = (row.get("picture_name") or "").lower()
    if pic.startswith("ev_") or pic.startswith("cg_") or "_h" in pic:
        return True
    txt = (row.get("clean_text") or "") + (row.get("jp_text") or "")
    if "♡" in txt or "♥" in txt:
        return True
    sf = row.get("source_file") or ""
    eid = row.get("event_id")
    if eid is not None and not sf.startswith("Scripts.") and (sf, int(eid)) in r18_events:
        return True
    return False


def _find_r18_events_for_rows(db: ProjectDB, rows: list[dict[str, Any]]) -> set[tuple[str, int]]:
    """Identify which (source_file, event_id) scenes among `rows` contain R18 CGs or heart cues."""
    ev_pairs = {
        (str(r["source_file"]), int(r["event_id"]))
        for r in rows
        if r.get("event_id") is not None and not str(r.get("source_file") or "").startswith("Scripts.")
    }
    if not ev_pairs:
        return set()

    # Query in small chunks to stay well under SQLite's parameter limit and leverage (source_file, event_id) index
    r18_events: set[tuple[str, int]] = set()
    by_file: dict[str, list[int]] = {}
    for sf, eid in ev_pairs:
        by_file.setdefault(sf, []).append(eid)

    for sf, eids in by_file.items():
        for i in range(0, len(eids), 200):
            chunk = eids[i : i + 200]
            ph = ",".join("?" for _ in chunk)
            found = db.conn.execute(
                f"""
                SELECT DISTINCT event_id
                FROM lines
                WHERE source_file = ? AND event_id IN ({ph})
                  AND (
                      LOWER(COALESCE(picture_name, '')) LIKE 'ev_%'
                      OR LOWER(COALESCE(picture_name, '')) LIKE 'cg_%'
                      OR LOWER(COALESCE(picture_name, '')) LIKE '%_h%'
                      OR COALESCE(clean_text, '') LIKE '%♡%'
                      OR COALESCE(clean_text, '') LIKE '%♥%'
                      OR COALESCE(jp_text, '') LIKE '%♡%'
                      OR COALESCE(jp_text, '') LIKE '%♥%'
                  )
                """,
                [sf, *chunk],
            ).fetchall()
            for r in found:
                if r["event_id"] is not None:
                    r18_events.add((sf, int(r["event_id"])))
    return r18_events


def _pick_diverse_from_pool(pool: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    if len(pool) <= limit:
        return list(pool)

    picked: list[dict[str, Any]] = []
    seen_ids: set[int] = set()

    def _add(it: dict[str, Any]) -> None:
        lid = int(it["line_id"])
        if lid not in seen_ids and len(picked) < limit:
            seen_ids.add(lid)
            picked.append(it)

    # 1. First appearance & last appearance
    _add(pool[0])
    _add(pool[-1])

    # 2. Longest monologue lines (richer character voice clues)
    by_len = sorted(pool, key=lambda r: len((r["jp_text"] or r["clean_text"] or "")), reverse=True)
    for it in by_len[:3]:
        _add(it)

    # 3. Expressive / emotional lines (! ? … ♪)
    expressive = [it for it in pool if _RE_EXPRESSIVE.search(it["jp_text"] or it["clean_text"] or "")]
    step_e = max(1, len(expressive) // 4)
    for it in expressive[::step_e][:4]:
        _add(it)

    # 4. Evenly spaced samples across the game
    remaining_slots = limit - len(picked)
    if remaining_slots > 0:
        step = max(1, len(pool) // (remaining_slots + 1))
        for it in pool[::step]:
            _add(it)
            if len(picked) >= limit:
                break
    if len(picked) < limit:
        for it in pool:
            _add(it)
            if len(picked) >= limit:
                break

    picked.sort(key=lambda r: int(r["line_id"]))
    return picked


def select_diverse_samples(
    db: ProjectDB,
    speaker_id: str,
    limit: int = 12,
    *,
    exclude_r18_if_sfw_gt: int = 15,
) -> list[dict[str, Any]]:
    """Select 8-15 diverse representative dialogue lines for character personality & tone analysis.

    Actively excludes R18 scenes/lines whenever the speaker has > `exclude_r18_if_sfw_gt` (default 15)
    non-R18 lines, and otherwise prioritizes non-R18 lines first.
    """
    rows = db.conn.execute(
        """
        SELECT line_id, source_file, event_id, clean_text, jp_text, face_name, face_index, picture_name
        FROM lines
        WHERE speaker_id = ? AND status != 'skipped'
        ORDER BY line_id ASC
        """,
        (speaker_id,),
    ).fetchall()
    if not rows:
        return []

    items = [dict(r) for r in rows]
    r18_events = _find_r18_events_for_rows(db, items)
    sfw_items = [it for it in items if not _is_line_r18(it, r18_events)]
    r18_items = [it for it in items if _is_line_r18(it, r18_events)]

    if len(sfw_items) > exclude_r18_if_sfw_gt:
        return _pick_diverse_from_pool(sfw_items, limit)

    # Otherwise prioritize SFW lines first, only backfilling with R18 lines if needed to reach `limit`
    if len(sfw_items) >= limit:
        return _pick_diverse_from_pool(sfw_items, limit)

    picked = list(sfw_items)
    need = limit - len(picked)
    if need > 0 and r18_items:
        picked.extend(_pick_diverse_from_pool(r18_items, need))
    picked.sort(key=lambda r: int(r["line_id"]))
    return picked


def pre_screen_minor_speakers(
    db: ProjectDB,
    *,
    min_lines: int = 5,
    only_unanalyzed: bool = True,
) -> dict[str, Any]:
    """Rule-based zero-Token pre-screener tagging obvious low-frequency generic NPCs as minor/disabled."""
    speakers = db.get_speakers(enabled_only=False)
    pre_screened: list[str] = []

    for sp in speakers:
        sid = sp["speaker_id"]
        if only_unanalyzed and sp.get("analysis_status") == "done":
            continue
        if sid == "narrator":
            db.update_speaker_cast(
                sid,
                role_tier="system",
                ai_reason="Narrator / system text (disabled by default)",
                analysis_status="done",
                enabled=False,
            )
            pre_screened.append(sid)
            continue

        line_count = int(sp.get("line_count") or 0)
        disp = (sp.get("display_name") or "").strip()
        portraits = json.loads(sp.get("portraits_json") or "[]")
        is_generic = bool(_RE_GENERIC_NPC.match(disp))

        if is_generic and line_count < max(min_lines * 3, 15):
            db.update_speaker_cast(
                sid,
                role_tier="minor",
                persona_summary="モブ・汎用NPC",
                ai_reason=f"规则预筛：通用路人名（{line_count}句）",
                analysis_status="done",
                enabled=False,
            )
            pre_screened.append(sid)
        elif line_count < min_lines and not portraits:
            db.update_speaker_cast(
                sid,
                role_tier="minor",
                persona_summary="台词较少的次要角色",
                ai_reason=f"规则预筛：台词少于 {min_lines} 句且无立绘头像（{line_count}句）",
                analysis_status="done",
                enabled=False,
            )
            pre_screened.append(sid)

    return {"pre_screened": len(pre_screened), "speaker_ids": pre_screened}


def build_speaker_dossier_entry(db: ProjectDB, ws: Path, sp: dict[str, Any], total_active_lines: int) -> dict[str, Any]:
    """Construct one speaker's structured dossier entry with absolute image paths and diverse samples."""
    sid = sp["speaker_id"]
    portraits_rel: list[str] = json.loads(sp.get("portraits_json") or "[]")
    primary_rel = sp.get("portrait_path") or (portraits_rel[0] if portraits_rel else "")

    face_paths: list[str] = []
    portrait_paths: list[str] = []
    for rel in portraits_rel:
        abs_p = ws / rel
        if not abs_p.exists():
            continue
        if rel.startswith("assets/faces/"):
            face_paths.append(str(abs_p))
        else:
            portrait_paths.append(str(abs_p))

    samples = select_diverse_samples(db, sid, limit=12)
    line_count = int(sp.get("line_count") or 0)
    return {
        "speaker_id": sid,
        "display_name": sp["display_name"],
        "aliases": json.loads(sp.get("aliases_json") or "[]"),
        "face_key": sp.get("face_key") or "",
        "line_count": line_count,
        "line_ratio": round(line_count / float(max(1, total_active_lines)), 4),
        "enabled": bool(sp.get("enabled")),
        "role_tier": sp.get("role_tier") or "unknown",
        "analysis_status": sp.get("analysis_status") or "pending",
        "persona_summary": sp.get("persona_summary") or "",
        "ai_reason": sp.get("ai_reason") or "",
        "voice_caption": sp.get("voice_caption") or "",
        "sample_text": sp.get("sample_text") or "",
        "primary_image_rel": primary_rel,
        "face_image_paths": face_paths,
        "portrait_image_paths": portrait_paths,
        "sample_lines": [
            {
                "line_id": s["line_id"],
                "source_file": s["source_file"],
                "clean_text": s["clean_text"],
                "jp_text": s["jp_text"] or "",
            }
            for s in samples
        ],
    }


def export_character_dossier(
    db: ProjectDB,
    ws: Path,
    *,
    only_unanalyzed: bool = False,
    min_lines: int = 1,
    speaker_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Export structured character dossier to workspaces/<slug>/profiles/dossier.json."""
    summary = db.get_status_summary()
    total_active = max(1, sum(v for k, v in summary["by_status"].items() if k != "skipped"))

    speakers = db.get_speakers(enabled_only=False)
    selected: list[dict[str, Any]] = []
    wanted = set(speaker_ids) if speaker_ids else None

    for sp in speakers:
        sid = sp["speaker_id"]
        if wanted is not None and sid not in wanted:
            continue
        if only_unanalyzed and sp.get("analysis_status") == "done":
            continue
        if int(sp.get("line_count") or 0) < min_lines and wanted is None:
            continue
        selected.append(build_speaker_dossier_entry(db, ws, sp, total_active))

    out_dir = ws / "profiles"
    out_dir.mkdir(parents=True, exist_ok=True)
    dossier_path = out_dir / "dossier.json"
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_active_lines": total_active,
        "speaker_count": len(selected),
        "speakers": selected,
    }
    dossier_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "dossier_path": str(dossier_path),
        "count": len(selected),
        "speakers": selected,
    }


def sanitize_analysis_item(item: dict[str, Any]) -> dict[str, Any]:
    """Normalize and validate one character analysis result before DB write."""
    raw_tier = str(item.get("role_tier") or "unknown").strip().lower()
    tier = raw_tier if raw_tier in VALID_ROLE_TIERS else "unknown"

    raw_vc = str(item.get("voice_caption") or "").strip()
    vc, _ = strip_control_codes(raw_vc)
    vc = vc.replace("\n", " ").strip()[:200]

    raw_st = str(item.get("sample_text") or "").strip()
    st, _ = strip_control_codes(raw_st)
    st = st.replace("\n", " ").strip()[:120]

    persona = str(item.get("persona_summary") or "").strip()[:300]
    reason = str(item.get("ai_reason") or "").strip()[:300]

    rec_enabled = item.get("recommended_enabled")
    if rec_enabled is None:
        rec_enabled = tier in ("main", "supporting")

    return {
        "speaker_id": str(item.get("speaker_id") or "").strip(),
        "role_tier": tier,
        "enabled": bool(rec_enabled),
        "persona_summary": persona,
        "ai_reason": reason,
        "voice_caption": vc,
        "sample_text": st,
    }


def apply_character_analyses(
    db: ProjectDB,
    ws: Path,
    items: list[dict[str, Any]],
    *,
    apply_enabled_recommendation: bool = True,
    rebuild_cast: bool = True,
) -> dict[str, Any]:
    """Validate and apply character analysis items to project.db + cast.json."""
    applied = 0
    errors: list[str] = []

    for idx, raw in enumerate(items):
        clean = sanitize_analysis_item(raw)
        sid = clean["speaker_id"]
        if not sid:
            errors.append(f"item[{idx}]: missing speaker_id")
            continue
        sp = db.get_speaker(sid)
        if sp is None:
            errors.append(f"item[{idx}]: unknown speaker_id '{sid}'")
            continue

        # Preserve already-locked voice_caption if incoming is empty
        vc = clean["voice_caption"] or sp.get("voice_caption") or ""
        st = clean["sample_text"] or sp.get("sample_text") or ""

        db.update_speaker_cast(
            sid,
            role_tier=clean["role_tier"],
            persona_summary=clean["persona_summary"],
            ai_reason=clean["ai_reason"],
            voice_caption=vc,
            sample_text=st,
            analysis_status="done",
            enabled=clean["enabled"] if apply_enabled_recommendation else None,
        )
        applied += 1

    if applied > 0:
        db.set_meta("last_analyzed_at", datetime.now(timezone.utc).isoformat())
        if rebuild_cast:
            build_cast_file(db, ws / "cast" / "cast.json")

    return {"applied": applied, "errors": len(errors), "error_details": errors[:20]}
