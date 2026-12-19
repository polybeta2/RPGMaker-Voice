"""High-level shared pipeline helpers consumed by CLI, Web Studio server, and MCP server."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from rpgv.config import (
    WORKSPACES_DIR,
    WorkspaceConfig,
    load_cast_entries,
    load_workspace_config,
    safe_workspace_dir,
    save_cast_entries,
)
from rpgv.db import ProjectDB
from rpgv.script.chunks import compute_dedup_key, validate_irodori_tags
from rpgv.script.speaker import build_cast_file, sync_cast_file_to_db

_RE_CAND = re.compile(r"^cand_(\d+)\.wav$", re.IGNORECASE)
_SUMMARY_CACHE: dict[str, tuple[int, dict[str, Any]]] = {}


def _get_cached_status_summary(db: ProjectDB) -> dict[str, Any]:
    key = str(db.db_path.resolve())
    rev = db.get_data_rev()
    cached = _SUMMARY_CACHE.get(key)
    if cached is not None and cached[0] == rev:
        return dict(cached[1])
    summary = db.get_status_summary()
    actual_rev = int(summary.get("data_rev", rev))
    _SUMMARY_CACHE[key] = (actual_rev, summary)
    return dict(summary)


def list_workspaces(workspaces_root: Path | None = None) -> list[dict[str, Any]]:
    """Enumerate all valid workspaces under workspaces_root with summary stats."""
    root = Path(workspaces_root) if workspaces_root is not None else WORKSPACES_DIR
    if not root.exists():
        return []
    out: list[dict[str, Any]] = []
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        cfg_path = sub / "workspace.json"
        if not cfg_path.exists():
            continue
        try:
            cfg = load_workspace_config(cfg_path)
        except Exception:
            continue
        summary: dict[str, Any] = {}
        db_path = sub / "project.db"
        if db_path.exists():
            try:
                with ProjectDB(db_path) as db:
                    db.init_schema()
                    summary = _get_cached_status_summary(db)
            except Exception:
                summary = {}
        out.append({
            "slug": cfg.slug,
            "engine": cfg.engine,
            "game_dir": cfg.game_dir,
            "mtool_json": cfg.mtool_json,
            "summary": summary,
        })
    return out


def open_workspace(slug: str, workspaces_root: Path | None = None) -> tuple[Path, WorkspaceConfig, ProjectDB]:
    """Load workspace directory, config, and initialized ProjectDB."""
    ws = safe_workspace_dir(slug, workspaces_root)
    cfg_path = ws / "workspace.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Workspace '{slug}' not found at {cfg_path}")
    cfg = load_workspace_config(cfg_path)
    db = ProjectDB(ws / "project.db")
    db.init_schema()
    return ws, cfg, db


def get_workspace_overview(slug: str, workspaces_root: Path | None = None) -> dict[str, Any]:
    """Return full workspace metadata, status summary, stage readiness, and L4 cost estimate."""
    ws, cfg, db = open_workspace(slug, workspaces_root)
    try:
        s = _get_cached_status_summary(db)
        pending_u = int(s["unique_pending_synth"])
        # Empirically calibrated conservative throughput estimates:
        # - Colab L4 (3x12 + fast_runtime_patch + fp16 DACVAE): ~5-6.6 lines/s (~300 l/min)
        # - Kaggle T4x2 (4x12 FP16/FP16): ~4.7-5.9 lines/s (~280 l/min)
        # - AutoDL / Local RTX 4090 (4x12): ~25-33 lines/s (~1500 l/min, ~2 CNY/hr)
        est_minutes = round(pending_u / 300.0, 1) if pending_u > 0 else 0.0
        est_cu = round((est_minutes / 60.0) * 1.85, 2) if pending_u > 0 else 0.0
        est_minutes_4090 = round(pending_u / 1500.0, 1) if pending_u > 0 else 0.0
        est_cny_4090 = round((est_minutes_4090 / 60.0) * 2.0, 2) if pending_u > 0 else 0.0
        est_minutes_t4x2 = round(pending_u / 280.0, 1) if pending_u > 0 else 0.0

        faces_dir = ws / "assets" / "faces"
        portraits_dir = ws / "assets" / "portraits"
        faces_count = len(list(faces_dir.glob("*.png"))) if faces_dir.exists() else 0
        portraits_count = len(list(portraits_dir.glob("*.png"))) if portraits_dir.exists() else 0

        # Check whether game currently has injected voice manifest
        injected = False
        if cfg.engine in ("mv", "mz"):
            gdir = Path(cfg.game_dir)
            injected = (gdir / "www" / "data" / "voice_manifest.json").exists() or (
                gdir / "data" / "voice_manifest.json"
            ).exists()
        elif cfg.engine == "vxace":
            injected = (Path(cfg.game_dir) / "Data" / "voice_manifest.json").exists()

        stages = {
            "unpack": s["total_lines"] > 0,
            "analyze": s["analyzed_speakers"] > 0,
            "curate": s["enabled_speakers"] > 0,
            "audition": s["locked_speakers"] > 0,
            "synth": s["unique_done"] > 0,
            "inject": injected,
        }
        return {
            "config": cfg.model_dump(),
            "summary": s,
            "assets": {
                "faces_count": faces_count,
                "portraits_count": portraits_count,
            },
            "estimate": {
                "unique_pending_synth": pending_u,
                "est_minutes_l4": est_minutes,
                "est_cu_l4": est_cu,
                "est_minutes_4090": est_minutes_4090,
                "est_cny_4090": est_cny_4090,
                "est_minutes_t4x2": est_minutes_t4x2,
            },
            "stages": stages,
            "injected": injected,
            "data_rev": s["data_rev"],
        }
    finally:
        db.close()


def prepare_ready_from_jp(
    db: ProjectDB,
    *,
    speaker_filter: str | None = None,
) -> dict[str, int]:
    """Mark enabled speakers' pending lines that already have valid jp_text as prepared (0 LLM cost)."""
    clauses = [
        "l.status = 'pending'",
        "l.jp_text IS NOT NULL",
        "l.jp_text != ''",
        "(s.enabled IS NULL OR s.enabled = 1)",
    ]
    params: list[Any] = []
    if speaker_filter:
        clauses.append("l.speaker_id = ?")
        params.append(speaker_filter)

    rows = db.conn.execute(
        f"""
        SELECT l.line_id, l.speaker_id, l.jp_text, l.style_caption, COALESCE(s.voice_rev, 0) AS voice_rev
        FROM lines l
        LEFT JOIN speakers s ON s.speaker_id = l.speaker_id
        WHERE {' AND '.join(clauses)}
        ORDER BY l.line_id ASC
        """,
        params,
    ).fetchall()

    updates: list[tuple[str, str, int]] = []
    skipped_invalid = 0
    for r in rows:
        tts = str(r["jp_text"]).strip()
        if not tts or validate_irodori_tags(tts):
            skipped_invalid += 1
            continue
        sid = r["speaker_id"] or "narrator"
        dk = compute_dedup_key(sid, tts, r["style_caption"] or "", voice_rev=int(r["voice_rev"] or 0))
        updates.append((tts, dk, int(r["line_id"])))

    if updates:
        with db.conn:
            db.conn.executemany(
                """
                UPDATE lines
                SET tts_text = ?,
                    dedup_key = ?,
                    status = 'prepared',
                    updated_at = datetime('now')
                WHERE line_id = ?
                """,
                updates,
            )
            db.bump_rev(commit=False)

    return {"prepared": len(updates), "skipped_invalid": skipped_invalid}


def get_speaker_candidates(ws: Path, speaker_id: str) -> list[dict[str, Any]]:
    """List generated candidate WAV files for a speaker."""
    cand_dir = ws / "cast" / "candidates" / speaker_id
    if not cand_dir.exists():
        return []
    items: list[tuple[int, dict[str, Any]]] = []
    for p in cand_dir.glob("cand_*.wav"):
        m = _RE_CAND.match(p.name)
        if not m:
            continue
        idx = int(m.group(1))
        items.append((
            idx,
            {
                "index": idx,
                "filename": p.name,
                "relpath": f"cast/candidates/{speaker_id}/{p.name}",
                "size_bytes": p.stat().st_size,
            },
        ))
    items.sort(key=lambda t: t[0])
    return [it for _, it in items]


def lock_speaker_candidate(ws: Path, db: ProjectDB, speaker_id: str, candidate: int) -> dict[str, Any]:
    """Lock cand_<candidate>.wav as cast/<speaker_id>.wav and sync DB + cast.json."""
    cand_file = ws / "cast" / "candidates" / speaker_id / f"cand_{candidate}.wav"
    if not cand_file.exists():
        raise FileNotFoundError(f"Candidate not found: {cand_file}")
    sp = db.get_speaker(speaker_id)
    if sp is None:
        raise ValueError(f"Speaker '{speaker_id}' not found.")
    return lock_custom_ref_audio(ws, db, speaker_id, cand_file, ref_text=sp.get("sample_text") or "")


def _file_sha1(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def lock_custom_ref_audio(
    ws: Path,
    db: ProjectDB,
    speaker_id: str,
    src_wav: Path,
    *,
    ref_text: str | None = None,
) -> dict[str, Any]:
    """Atomically copy a WAV file to cast/<speaker_id>.wav, bump voice_rev on change, and invalidate stale audio."""
    src_wav = Path(src_wav)
    if not src_wav.exists():
        raise FileNotFoundError(f"Reference WAV not found: {src_wav}")
    sp = db.get_speaker(speaker_id)
    if sp is None:
        raise ValueError(f"Speaker '{speaker_id}' not found.")

    cast_dir = ws / "cast"
    cast_dir.mkdir(parents=True, exist_ok=True)
    locked = cast_dir / f"{speaker_id}.wav"
    old_sha1 = _file_sha1(locked) if locked.exists() else ""
    new_sha1 = _file_sha1(src_wav)

    if src_wav.resolve() != locked.resolve():
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".wav", dir=str(cast_dir))
        os.close(fd)
        tmp_wav = Path(tmp_name)
        try:
            shutil.copy2(src_wav, tmp_wav)
            os.replace(tmp_wav, locked)
        finally:
            if tmp_wav.exists():
                tmp_wav.unlink(missing_ok=True)

    rel = f"cast/{speaker_id}.wav"
    final_ref_text = ref_text if ref_text is not None else (sp.get("sample_text") or "")
    old_voice_rev = int(sp.get("voice_rev") or 0)
    voice_changed = (sp.get("ref_audio_path") != rel) or (old_sha1 != new_sha1)
    new_voice_rev = (old_voice_rev + 1) if voice_changed else old_voice_rev
    invalidated_lines = 0

    with db.conn:
        db.update_speaker_cast(
            speaker_id,
            ref_audio_path=rel,
            ref_text=final_ref_text,
            voice_rev=new_voice_rev,
            commit=False,
        )
        if voice_changed:
            rows = db.conn.execute(
                """
                SELECT line_id, tts_text, style_caption, dedup_key, status
                FROM lines
                WHERE speaker_id = ? AND status IN ('done', 'prepared', 'failed')
                """,
                (speaker_id,),
            ).fetchall()
            old_keys: list[str] = []
            updates: list[tuple[str | None, str, int]] = []
            for r in rows:
                if r["dedup_key"]:
                    old_keys.append(str(r["dedup_key"]))
                tts = (r["tts_text"] or "").strip()
                new_dk = (
                    compute_dedup_key(speaker_id, tts, r["style_caption"] or "", voice_rev=new_voice_rev)
                    if tts
                    else None
                )
                new_status = "pending" if not tts else "prepared"
                updates.append((new_dk, new_status, int(r["line_id"])))
            if updates:
                db.conn.executemany(
                    """
                    UPDATE lines
                    SET dedup_key = ?,
                        status = ?,
                        audio_relpath = NULL,
                        duration_ms = NULL,
                        model_used = NULL,
                        error_msg = NULL,
                        updated_at = datetime('now')
                    WHERE line_id = ?
                    """,
                    updates,
                )
                invalidated_lines = len(updates)
            if old_keys:
                unique_old = list(dict.fromkeys(old_keys))
                for off in range(0, len(unique_old), 500):
                    chunk = unique_old[off : off + 500]
                    ph = ",".join("?" for _ in chunk)
                    db.conn.execute(f"DELETE FROM synth_leases WHERE dedup_key IN ({ph})", chunk)
            db.bump_rev(commit=False)

    cast_path = cast_dir / "cast.json"
    if cast_path.exists():
        entries = load_cast_entries(cast_path)
        found = False
        for e in entries:
            if e.speaker_id == speaker_id:
                e.ref_audio_path = rel
                e.ref_text = final_ref_text
                found = True
        if found:
            save_cast_entries(entries, cast_path)
        else:
            build_cast_file(db, cast_path)
    else:
        build_cast_file(db, cast_path)

    return {
        "speaker_id": speaker_id,
        "ref_audio_path": rel,
        "ref_text": final_ref_text,
        "abs_path": str(locked),
        "voice_rev": new_voice_rev,
        "invalidated_lines": invalidated_lines,
    }


def parse_speaker_row(row: dict[str, Any], ws: Path) -> dict[str, Any]:
    """Normalize a raw SQLite speakers row into a structured JSON-friendly dict with candidate list."""
    sid = row["speaker_id"]
    portraits = json.loads(row.get("portraits_json") or "[]")
    aliases = json.loads(row.get("aliases_json") or "[]")
    ref_rel = row.get("ref_audio_path") or ""
    has_locked = bool(ref_rel and (ws / ref_rel).exists())
    return {
        "speaker_id": sid,
        "display_name": row["display_name"],
        "aliases": aliases,
        "face_key": row.get("face_key") or "",
        "role_tier": row.get("role_tier") or "unknown",
        "persona_summary": row.get("persona_summary") or "",
        "ai_reason": row.get("ai_reason") or "",
        "portrait_path": row.get("portrait_path") or "",
        "portraits": portraits,
        "analysis_status": row.get("analysis_status") or "pending",
        "voice_caption": row.get("voice_caption") or "",
        "sample_text": row.get("sample_text") or "",
        "ref_audio_path": ref_rel,
        "ref_text": row.get("ref_text") or "",
        "has_locked_voice": has_locked,
        "candidates": get_speaker_candidates(ws, sid),
        "line_count": int(row.get("line_count") or 0),
        "enabled": bool(row.get("enabled")),
    }
