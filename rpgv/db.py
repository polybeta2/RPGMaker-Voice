"""SQLite state machine for RPGMaker-Voice (project.db)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

VALID_ROLE_TIERS = frozenset({"main", "supporting", "minor", "system", "unknown"})

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key            TEXT PRIMARY KEY,
    value          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS speakers (
    speaker_id      TEXT PRIMARY KEY,
    display_name    TEXT NOT NULL,
    aliases_json    TEXT NOT NULL DEFAULT '[]',
    face_key        TEXT,
    role_tier       TEXT NOT NULL DEFAULT 'unknown',
    persona_summary TEXT NOT NULL DEFAULT '',
    ai_reason       TEXT NOT NULL DEFAULT '',
    portrait_path   TEXT,
    portraits_json  TEXT NOT NULL DEFAULT '[]',
    analysis_status TEXT NOT NULL DEFAULT 'pending',
    voice_caption   TEXT NOT NULL DEFAULT '',
    sample_text     TEXT NOT NULL DEFAULT '',
    ref_audio_path  TEXT,
    ref_text        TEXT,
    line_count      INTEGER NOT NULL DEFAULT 0,
    enabled         INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS lines (
    line_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    loc_key        TEXT NOT NULL UNIQUE,
    source_file    TEXT NOT NULL,
    map_id         INTEGER,
    event_id       INTEGER,
    page_index     INTEGER NOT NULL DEFAULT 0,
    cmd_index      INTEGER NOT NULL,
    face_name      TEXT NOT NULL DEFAULT '',
    face_index     INTEGER NOT NULL DEFAULT 0,
    picture_name   TEXT NOT NULL DEFAULT '',
    bgm_name       TEXT NOT NULL DEFAULT '',
    scene_cues     TEXT NOT NULL DEFAULT '',
    raw_speaker    TEXT NOT NULL DEFAULT '',
    raw_text       TEXT NOT NULL,
    clean_text     TEXT NOT NULL,
    text_hash      TEXT NOT NULL,
    alt_text_hash  TEXT,
    speaker_id     TEXT REFERENCES speakers(speaker_id),
    jp_text        TEXT,
    jp_source      TEXT,
    style_caption  TEXT NOT NULL DEFAULT '',
    tts_text       TEXT,
    dedup_key      TEXT,
    status         TEXT NOT NULL DEFAULT 'pending',
    skip_reason    TEXT,
    audio_relpath  TEXT,
    duration_ms    INTEGER,
    model_used     TEXT,
    attempts       INTEGER NOT NULL DEFAULT 0,
    error_msg      TEXT,
    updated_at     TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_lines_status ON lines(status);
CREATE INDEX IF NOT EXISTS idx_lines_speaker ON lines(speaker_id, status);
CREATE INDEX IF NOT EXISTS idx_lines_dedup ON lines(dedup_key);
CREATE INDEX IF NOT EXISTS idx_lines_text_hash ON lines(text_hash);
CREATE INDEX IF NOT EXISTS idx_lines_source_event ON lines(source_file, event_id);
CREATE INDEX IF NOT EXISTS idx_lines_scene_order ON lines(source_file, event_id, page_index, cmd_index);

CREATE TABLE IF NOT EXISTS scene_beats (
    scene_key       TEXT PRIMARY KEY,
    source_file     TEXT NOT NULL,
    event_id        INTEGER,
    page_index      INTEGER NOT NULL DEFAULT 0,
    scene_mood      TEXT NOT NULL DEFAULT '',
    beats_json      TEXT NOT NULL DEFAULT '[]',
    model_used      TEXT NOT NULL DEFAULT '',
    updated_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS runs (
    run_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    phase          TEXT NOT NULL,
    model_name     TEXT NOT NULL,
    gpu_type       TEXT NOT NULL,
    started_at     TEXT NOT NULL,
    finished_at    TEXT,
    succeeded      INTEGER NOT NULL DEFAULT 0,
    failed         INTEGER NOT NULL DEFAULT 0,
    total_audio_ms INTEGER NOT NULL DEFAULT 0,
    notes          TEXT
);

CREATE TABLE IF NOT EXISTS synth_leases (
    dedup_key      TEXT PRIMARY KEY,
    worker_id      TEXT NOT NULL,
    claimed_at     TEXT NOT NULL DEFAULT (datetime('now')),
    expires_at     TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_synth_leases_worker ON synth_leases(worker_id);
CREATE INDEX IF NOT EXISTS idx_synth_leases_expires ON synth_leases(expires_at);
"""

_SPEAKER_MIGRATIONS: list[tuple[str, str]] = [
    ("role_tier", "TEXT NOT NULL DEFAULT 'unknown'"),
    ("persona_summary", "TEXT NOT NULL DEFAULT ''"),
    ("ai_reason", "TEXT NOT NULL DEFAULT ''"),
    ("portrait_path", "TEXT"),
    ("portraits_json", "TEXT NOT NULL DEFAULT '[]'"),
    ("analysis_status", "TEXT NOT NULL DEFAULT 'pending'"),
]

_LINE_MIGRATIONS: list[tuple[str, str]] = [
    ("picture_name", "TEXT NOT NULL DEFAULT ''"),
    ("bgm_name", "TEXT NOT NULL DEFAULT ''"),
    ("scene_cues", "TEXT NOT NULL DEFAULT ''"),
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ProjectDB:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA foreign_keys=ON;")
        self.conn.execute("PRAGMA busy_timeout=30000;")

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "ProjectDB":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _ensure_columns(self, table: str, specs: list[tuple[str, str]]) -> None:
        existing = {
            row["name"]
            for row in self.conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        for col, col_def in specs:
            if col not in existing:
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_def}")

    def init_schema(self) -> None:
        self.conn.executescript(SCHEMA_SQL)
        self._ensure_columns("speakers", _SPEAKER_MIGRATIONS)
        self._ensure_columns("lines", _LINE_MIGRATIONS)
        self.conn.execute(
            "INSERT OR IGNORE INTO meta (key, value) VALUES ('data_rev', '0')"
        )
        self.conn.commit()

    def get_meta(self, key: str, default: str = "") -> str:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else default

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, str(value)),
        )
        self.conn.commit()

    def get_data_rev(self) -> int:
        raw = self.get_meta("data_rev", "0")
        try:
            return int(raw)
        except ValueError:
            return 0

    def bump_rev(self, *, commit: bool = True) -> int:
        rev = self.get_data_rev() + 1
        self.conn.execute(
            "INSERT INTO meta (key, value) VALUES ('data_rev', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (str(rev),),
        )
        if commit:
            self.conn.commit()
        return rev

    def upsert_speaker(
        self,
        speaker_id: str,
        display_name: str,
        *,
        aliases: list[str] | None = None,
        face_key: str | None = None,
        role_tier: str = "unknown",
        persona_summary: str = "",
        ai_reason: str = "",
        portrait_path: str | None = None,
        portraits: list[str] | None = None,
        analysis_status: str = "pending",
        voice_caption: str = "",
        sample_text: str = "",
        ref_audio_path: str | None = None,
        ref_text: str | None = None,
        line_count: int = 0,
        enabled: bool = True,
    ) -> None:
        aliases_json = json.dumps(aliases or [], ensure_ascii=False)
        portraits_json = json.dumps(portraits or [], ensure_ascii=False)
        tier = role_tier if role_tier in VALID_ROLE_TIERS else "unknown"
        self.conn.execute(
            """
            INSERT INTO speakers (
                speaker_id, display_name, aliases_json, face_key,
                role_tier, persona_summary, ai_reason, portrait_path, portraits_json, analysis_status,
                voice_caption, sample_text, ref_audio_path, ref_text,
                line_count, enabled
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(speaker_id) DO UPDATE SET
                display_name = COALESCE(NULLIF(excluded.display_name, ''), speakers.display_name),
                aliases_json = CASE WHEN excluded.aliases_json != '[]' THEN excluded.aliases_json ELSE speakers.aliases_json END,
                face_key = COALESCE(excluded.face_key, speakers.face_key),
                role_tier = CASE WHEN excluded.role_tier != 'unknown' THEN excluded.role_tier ELSE speakers.role_tier END,
                persona_summary = CASE WHEN excluded.persona_summary != '' THEN excluded.persona_summary ELSE speakers.persona_summary END,
                ai_reason = CASE WHEN excluded.ai_reason != '' THEN excluded.ai_reason ELSE speakers.ai_reason END,
                portrait_path = COALESCE(excluded.portrait_path, speakers.portrait_path),
                portraits_json = CASE WHEN excluded.portraits_json != '[]' THEN excluded.portraits_json ELSE speakers.portraits_json END,
                analysis_status = CASE WHEN excluded.analysis_status != 'pending' THEN excluded.analysis_status ELSE speakers.analysis_status END,
                voice_caption = CASE WHEN excluded.voice_caption != '' THEN excluded.voice_caption ELSE speakers.voice_caption END,
                sample_text = CASE WHEN excluded.sample_text != '' THEN excluded.sample_text ELSE speakers.sample_text END,
                ref_audio_path = COALESCE(excluded.ref_audio_path, speakers.ref_audio_path),
                ref_text = COALESCE(excluded.ref_text, speakers.ref_text),
                line_count = CASE WHEN excluded.line_count > 0 THEN excluded.line_count ELSE speakers.line_count END,
                enabled = excluded.enabled
            """,
            (
                speaker_id,
                display_name,
                aliases_json,
                face_key,
                tier,
                persona_summary,
                ai_reason,
                portrait_path,
                portraits_json,
                analysis_status,
                voice_caption,
                sample_text,
                ref_audio_path,
                ref_text,
                line_count,
                1 if enabled else 0,
            ),
        )
        self.bump_rev(commit=False)
        self.conn.commit()

    def get_speaker(self, speaker_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM speakers WHERE speaker_id = ?",
            (speaker_id,),
        ).fetchone()
        return dict(row) if row else None

    def get_speakers(self, enabled_only: bool = False) -> list[dict[str, Any]]:
        sql = "SELECT * FROM speakers"
        if enabled_only:
            sql += " WHERE enabled = 1"
        sql += " ORDER BY line_count DESC, speaker_id ASC"
        return [dict(r) for r in self.conn.execute(sql).fetchall()]

    def update_speaker_cast(
        self,
        speaker_id: str,
        *,
        display_name: str | None = None,
        aliases: list[str] | None = None,
        role_tier: str | None = None,
        persona_summary: str | None = None,
        ai_reason: str | None = None,
        portrait_path: str | None = None,
        portraits: list[str] | None = None,
        analysis_status: str | None = None,
        voice_caption: str | None = None,
        sample_text: str | None = None,
        ref_audio_path: str | None = None,
        ref_text: str | None = None,
        enabled: bool | None = None,
    ) -> None:
        sets: list[str] = []
        vals: list[Any] = []
        if display_name is not None:
            sets.append("display_name = ?")
            vals.append(display_name)
        if aliases is not None:
            sets.append("aliases_json = ?")
            vals.append(json.dumps(aliases, ensure_ascii=False))
        if role_tier is not None:
            tier = role_tier if role_tier in VALID_ROLE_TIERS else "unknown"
            sets.append("role_tier = ?")
            vals.append(tier)
        if persona_summary is not None:
            sets.append("persona_summary = ?")
            vals.append(persona_summary)
        if ai_reason is not None:
            sets.append("ai_reason = ?")
            vals.append(ai_reason)
        if portrait_path is not None:
            sets.append("portrait_path = ?")
            vals.append(portrait_path)
        if portraits is not None:
            sets.append("portraits_json = ?")
            vals.append(json.dumps(portraits, ensure_ascii=False))
        if analysis_status is not None:
            sets.append("analysis_status = ?")
            vals.append(analysis_status)
        if voice_caption is not None:
            sets.append("voice_caption = ?")
            vals.append(voice_caption)
        if sample_text is not None:
            sets.append("sample_text = ?")
            vals.append(sample_text)
        if ref_audio_path is not None:
            sets.append("ref_audio_path = ?")
            vals.append(ref_audio_path)
        if ref_text is not None:
            sets.append("ref_text = ?")
            vals.append(ref_text)
        if enabled is not None:
            sets.append("enabled = ?")
            vals.append(1 if enabled else 0)
        if not sets:
            return
        vals.append(speaker_id)
        self.conn.execute(f"UPDATE speakers SET {', '.join(sets)} WHERE speaker_id = ?", vals)
        self.bump_rev(commit=False)
        self.conn.commit()

    def bulk_update_speakers(
        self,
        action: str,
        *,
        min_lines: int = 5,
        tiers: list[str] | None = None,
        speaker_ids: list[str] | None = None,
    ) -> int:
        """Apply bulk enable/disable rules to speakers table and return affected rows."""
        cur = None
        if action == "enable_all":
            cur = self.conn.execute("UPDATE speakers SET enabled = 1 WHERE speaker_id != 'narrator'")
        elif action == "disable_all":
            cur = self.conn.execute("UPDATE speakers SET enabled = 0")
        elif action == "disable_below_lines":
            cur = self.conn.execute("UPDATE speakers SET enabled = 0 WHERE line_count < ?", (int(min_lines),))
        elif action == "enable_at_least_lines":
            cur = self.conn.execute(
                "UPDATE speakers SET enabled = CASE WHEN line_count >= ? AND speaker_id != 'narrator' THEN 1 ELSE 0 END",
                (int(min_lines),),
            )
        elif action == "disable_by_tier":
            target_tiers = [t for t in (tiers or ["minor", "system"]) if t in VALID_ROLE_TIERS]
            if not target_tiers:
                return 0
            ph = ",".join("?" for _ in target_tiers)
            cur = self.conn.execute(f"UPDATE speakers SET enabled = 0 WHERE role_tier IN ({ph})", target_tiers)
        elif action == "enable_tiers_only":
            target_tiers = [t for t in (tiers or ["main", "supporting"]) if t in VALID_ROLE_TIERS]
            if not target_tiers:
                return 0
            ph = ",".join("?" for _ in target_tiers)
            cur = self.conn.execute(
                f"UPDATE speakers SET enabled = CASE WHEN role_tier IN ({ph}) THEN 1 ELSE 0 END",
                target_tiers,
            )
        elif action == "set_enabled" and speaker_ids:
            ph = ",".join("?" for _ in speaker_ids)
            cur = self.conn.execute(f"UPDATE speakers SET enabled = 1 WHERE speaker_id IN ({ph})", speaker_ids)
        elif action == "set_disabled" and speaker_ids:
            ph = ",".join("?" for _ in speaker_ids)
            cur = self.conn.execute(f"UPDATE speakers SET enabled = 0 WHERE speaker_id IN ({ph})", speaker_ids)
        else:
            raise ValueError(f"Unsupported bulk speaker action: {action}")

        affected = int(cur.rowcount or 0)
        self.bump_rev(commit=False)
        self.conn.commit()
        return affected

    def merge_speakers(self, source_ids: list[str], target_id: str) -> dict[str, Any]:
        """Reassign all lines from source_ids into target_id, merge aliases/portraits, and delete source speakers."""
        from rpgv.script.chunks import compute_dedup_key

        target = self.get_speaker(target_id)
        if target is None:
            raise ValueError(f"Target speaker '{target_id}' not found.")

        sources = [sid for sid in source_ids if sid and sid != target_id]
        if not sources:
            return {"target_id": target_id, "merged_sources": [], "lines_moved": 0}

        aliases: list[str] = list(json.loads(target.get("aliases_json") or "[]"))
        portraits: list[str] = list(json.loads(target.get("portraits_json") or "[]"))
        portrait_path = target.get("portrait_path")
        face_key = target.get("face_key")

        merged_sources: list[str] = []
        lines_moved = 0

        with self.conn:
            for sid in sources:
                sp = self.get_speaker(sid)
                if sp is None:
                    continue
                merged_sources.append(sid)
                disp = (sp.get("display_name") or "").strip()
                if disp and disp != target["display_name"] and disp not in aliases:
                    aliases.append(disp)
                for al in json.loads(sp.get("aliases_json") or "[]"):
                    if al and al != target["display_name"] and al not in aliases:
                        aliases.append(al)
                for p in json.loads(sp.get("portraits_json") or "[]"):
                    if p and p not in portraits:
                        portraits.append(p)
                if not portrait_path and sp.get("portrait_path"):
                    portrait_path = sp["portrait_path"]
                if not face_key and sp.get("face_key"):
                    face_key = sp["face_key"]

                # Reassign lines & recompute dedup_key if tts_text is present
                rows = self.conn.execute(
                    "SELECT line_id, tts_text, style_caption FROM lines WHERE speaker_id = ?",
                    (sid,),
                ).fetchall()
                updates: list[tuple[str, str | None, int]] = []
                for r in rows:
                    tts = (r["tts_text"] or "").strip()
                    dk = compute_dedup_key(target_id, tts, r["style_caption"] or "") if tts else None
                    updates.append((target_id, dk, int(r["line_id"])))
                if updates:
                    self.conn.executemany(
                        """
                        UPDATE lines
                        SET speaker_id = ?,
                            dedup_key = COALESCE(?, dedup_key),
                            updated_at = datetime('now')
                        WHERE line_id = ?
                        """,
                        updates,
                    )
                    lines_moved += len(updates)

                self.conn.execute("DELETE FROM speakers WHERE speaker_id = ?", (sid,))

            self.conn.execute(
                """
                UPDATE speakers
                SET aliases_json = ?, portraits_json = ?, portrait_path = ?, face_key = ?,
                    line_count = (
                        SELECT COUNT(*) FROM lines
                        WHERE lines.speaker_id = ? AND lines.status != 'skipped'
                    )
                WHERE speaker_id = ?
                """,
                (
                    json.dumps(aliases, ensure_ascii=False),
                    json.dumps(portraits, ensure_ascii=False),
                    portrait_path,
                    face_key,
                    target_id,
                    target_id,
                ),
            )
            self.bump_rev(commit=False)

        return {
            "target_id": target_id,
            "merged_sources": merged_sources,
            "lines_moved": lines_moved,
        }

    def split_speaker_by_faces(
        self,
        source_id: str,
        splits: list[dict[str, Any]],
        *,
        reset_analysis: bool = True,
        reset_lock: bool = False,
    ) -> dict[str, Any]:
        """Split a multi-form or same-name speaker into distinct sub-speakers grouped by `face_name`.

        Each entry in `splits` contains:
          - `display_name`: str
          - `face_names`: list[str]
          - optional `speaker_id`: str
          - optional `keep_as_source`: bool (keep source_id for this form + any unmatched lines)
        Recomputes `dedup_key` for every reassigned line so different forms never share audio clips.
        """
        import hashlib
        from rpgv.script.chunks import compute_dedup_key

        src = self.get_speaker(source_id)
        if src is None:
            raise ValueError(f"Unknown source speaker_id: {source_id}")

        created_ids: list[str] = []
        moved_lines = 0
        kept_spec: dict[str, Any] | None = None

        with self.conn:
            for spec in splits:
                dname = str(spec["display_name"]).strip()
                fnames = [str(f) for f in (spec.get("face_names") or []) if str(f)]
                if spec.get("keep_as_source"):
                    kept_spec = spec
                    continue
                if not fnames:
                    continue

                sid = str(spec.get("speaker_id") or "").strip()
                if not sid:
                    h = hashlib.sha1(f"{source_id}|{dname}|{','.join(sorted(fnames))}".encode("utf-8")).hexdigest()[:8]
                    sid = f"{source_id}_f_{h}"

                primary_fk = f"{fnames[0]}:0"
                self.conn.execute(
                    """
                    INSERT INTO speakers (
                        speaker_id, display_name, aliases_json, face_key,
                        role_tier, persona_summary, ai_reason, portrait_path, portraits_json,
                        analysis_status, voice_caption, sample_text, ref_audio_path, ref_text,
                        line_count, enabled
                    ) VALUES (?, ?, ?, ?, ?, '', '', NULL, '[]', 'pending', '', '', NULL, NULL, 0, ?)
                    ON CONFLICT(speaker_id) DO UPDATE SET
                        display_name = excluded.display_name,
                        face_key = excluded.face_key,
                        analysis_status = 'pending',
                        portrait_path = NULL,
                        portraits_json = '[]'
                    """,
                    (
                        sid,
                        dname,
                        src.get("aliases_json") or "[]",
                        primary_fk,
                        src.get("role_tier") or "unknown",
                        int(src.get("enabled") or 0),
                    ),
                )
                created_ids.append(sid)

                placeholders = ",".join("?" for _ in fnames)
                rows = self.conn.execute(
                    f"""
                    SELECT line_id, tts_text, style_caption, dedup_key, status
                    FROM lines
                    WHERE speaker_id = ? AND face_name IN ({placeholders})
                    """,
                    [source_id, *fnames],
                ).fetchall()

                updates = []
                for r in rows:
                    tts = r["tts_text"] or ""
                    style = r["style_caption"] or ""
                    new_dk = compute_dedup_key(sid, tts, style) if tts else r["dedup_key"]
                    new_status = "prepared" if (r["status"] == "done" and new_dk != r["dedup_key"]) else r["status"]
                    updates.append((sid, new_dk, new_status, r["line_id"]))

                if updates:
                    self.conn.executemany(
                        "UPDATE lines SET speaker_id = ?, dedup_key = ?, status = ?, updated_at = datetime('now') WHERE line_id = ?",
                        updates,
                    )
                    moved_lines += len(updates)

            # Update source speaker metadata (display_name, face_key, clear stale portraits / optional reset)
            new_src_name = str(kept_spec["display_name"]).strip() if kept_spec else src["display_name"]
            new_src_fk = (
                f"{kept_spec['face_names'][0]}:0"
                if (kept_spec and kept_spec.get("face_names"))
                else src.get("face_key")
            )
            set_parts = [
                "display_name = ?",
                "face_key = ?",
                "portrait_path = NULL",
                "portraits_json = '[]'",
            ]
            set_vals: list[Any] = [new_src_name, new_src_fk]
            if reset_analysis:
                set_parts.append("analysis_status = 'pending'")
            if reset_lock:
                set_parts.extend(["ref_audio_path = NULL", "ref_text = NULL"])
            set_vals.append(source_id)
            self.conn.execute(
                f"UPDATE speakers SET {', '.join(set_parts)} WHERE speaker_id = ?",
                set_vals,
            )
            self.bump_rev(commit=False)

        self.refresh_speaker_counts()
        return {
            "source_id": source_id,
            "source_display_name": new_src_name,
            "created_ids": created_ids,
            "moved_lines": moved_lines,
        }

    def refresh_speaker_counts(self) -> None:
        self.conn.execute(
            """
            UPDATE speakers SET line_count = (
                SELECT COUNT(*) FROM lines
                WHERE lines.speaker_id = speakers.speaker_id AND lines.status != 'skipped'
            )
            """
        )
        self.conn.commit()

    def insert_lines(self, rows: Iterable[dict[str, Any]]) -> int:
        cols = [
            "loc_key", "source_file", "map_id", "event_id", "page_index", "cmd_index",
            "face_name", "face_index", "picture_name", "bgm_name", "scene_cues",
            "raw_speaker", "raw_text", "clean_text",
            "text_hash", "alt_text_hash", "speaker_id", "jp_text", "jp_source",
            "style_caption", "tts_text", "dedup_key", "status", "skip_reason",
            "audio_relpath", "duration_ms", "model_used",
        ]
        placeholders = ",".join("?" for _ in cols)
        sql = f"""
        INSERT INTO lines ({",".join(cols)})
        VALUES ({placeholders})
        ON CONFLICT(loc_key) DO UPDATE SET
            raw_text = excluded.raw_text,
            clean_text = excluded.clean_text,
            text_hash = excluded.text_hash,
            face_name = excluded.face_name,
            face_index = excluded.face_index,
            picture_name = CASE WHEN excluded.picture_name != '' THEN excluded.picture_name ELSE lines.picture_name END,
            bgm_name = CASE WHEN excluded.bgm_name != '' THEN excluded.bgm_name ELSE lines.bgm_name END,
            scene_cues = CASE WHEN excluded.scene_cues != '' THEN excluded.scene_cues ELSE lines.scene_cues END,
            raw_speaker = excluded.raw_speaker,
            updated_at = datetime('now')
        """
        data = []
        for r in rows:
            data.append((
                r["loc_key"],
                r["source_file"],
                r.get("map_id"),
                r.get("event_id"),
                r.get("page_index", 0),
                r["cmd_index"],
                r.get("face_name", ""),
                r.get("face_index", 0),
                r.get("picture_name", ""),
                r.get("bgm_name", ""),
                r.get("scene_cues", ""),
                r.get("raw_speaker", ""),
                r["raw_text"],
                r["clean_text"],
                r["text_hash"],
                r.get("alt_text_hash"),
                r.get("speaker_id"),
                r.get("jp_text"),
                r.get("jp_source"),
                r.get("style_caption", ""),
                r.get("tts_text"),
                r.get("dedup_key"),
                r.get("status", "pending"),
                r.get("skip_reason"),
                r.get("audio_relpath"),
                r.get("duration_ms"),
                r.get("model_used"),
            ))
        with self.conn:
            self.conn.executemany(sql, data)
            self.bump_rev(commit=False)
        return len(data)

    def get_lines(
        self,
        *,
        status: str | None = None,
        speaker_id: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if speaker_id is not None:
            clauses.append("speaker_id = ?")
            params.append(speaker_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        lim = f"LIMIT {int(limit)}" if limit is not None else ""
        sql = f"SELECT * FROM lines {where} ORDER BY line_id ASC {lim}"
        return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def query_lines(
        self,
        *,
        speaker_id: str | None = None,
        status: str | None = None,
        missing_jp: bool = False,
        enabled_only: bool = False,
        source_file: str | None = None,
        search: str | None = None,
        offset: int = 0,
        limit: int = 50,
        with_context: bool = False,
    ) -> dict[str, Any]:
        clauses: list[str] = []
        params: list[Any] = []
        if speaker_id:
            clauses.append("l.speaker_id = ?")
            params.append(speaker_id)
        if status:
            clauses.append("l.status = ?")
            params.append(status)
        else:
            clauses.append("l.status != 'skipped'")
        if missing_jp:
            clauses.append("(l.jp_text IS NULL OR l.jp_text = '')")
        if enabled_only:
            clauses.append("COALESCE(s.enabled, 1) = 1")
        if source_file:
            clauses.append("l.source_file LIKE ?")
            params.append(f"%{source_file}%")
        if search:
            clauses.append(
                "(l.clean_text LIKE ? OR COALESCE(l.jp_text, '') LIKE ? OR COALESCE(l.tts_text, '') LIKE ? OR l.loc_key LIKE ?)"
            )
            like = f"%{search}%"
            params.extend([like, like, like, like])

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        total = int(
            self.conn.execute(
                f"SELECT COUNT(*) FROM lines l LEFT JOIN speakers s ON s.speaker_id = l.speaker_id {where}",
                params,
            ).fetchone()[0]
        )
        safe_limit = max(1, min(int(limit), 500))
        safe_offset = max(0, int(offset))
        rows = self.conn.execute(
            f"""
            SELECT l.*, COALESCE(s.display_name, l.speaker_id, '') AS speaker_display_name,
                   COALESCE(s.enabled, 1) AS speaker_enabled
            FROM lines l
            LEFT JOIN speakers s ON s.speaker_id = l.speaker_id
            {where}
            ORDER BY l.line_id ASC
            LIMIT ? OFFSET ?
            """,
            [*params, safe_limit, safe_offset],
        ).fetchall()
        items = [dict(r) for r in rows]

        if with_context and items:
            for it in items:
                lid = int(it["line_id"])
                sf = it["source_file"]
                prev_rows = self.conn.execute(
                    """
                    SELECT speaker_id, COALESCE(jp_text, clean_text) AS txt
                    FROM lines
                    WHERE source_file = ? AND line_id < ? AND status != 'skipped'
                    ORDER BY line_id DESC LIMIT 2
                    """,
                    (sf, lid),
                ).fetchall()
                next_rows = self.conn.execute(
                    """
                    SELECT speaker_id, COALESCE(jp_text, clean_text) AS txt
                    FROM lines
                    WHERE source_file = ? AND line_id > ? AND status != 'skipped'
                    ORDER BY line_id ASC LIMIT 2
                    """,
                    (sf, lid),
                ).fetchall()
                it["prev_context"] = [f"{r['speaker_id']}: {r['txt']}" for r in reversed(prev_rows)]
                it["next_context"] = [f"{r['speaker_id']}: {r['txt']}" for r in next_rows]

        return {"total": total, "offset": safe_offset, "limit": safe_limit, "items": items}

    def patch_lines(self, updates: list[dict[str, Any]]) -> dict[str, Any]:
        """Validate and batch-update lines (enforcing validate_irodori_tags on tts_text)."""
        from rpgv.script.chunks import compute_dedup_key, validate_irodori_tags

        updated = 0
        errors: list[str] = []
        changed_speakers = False

        with self.conn:
            for idx, item in enumerate(updates):
                line_id = item.get("line_id")
                if line_id is None:
                    errors.append(f"item[{idx}]: missing line_id")
                    continue
                row = self.conn.execute("SELECT * FROM lines WHERE line_id = ?", (int(line_id),)).fetchone()
                if row is None:
                    errors.append(f"item[{idx}]: unknown line_id={line_id}")
                    continue

                speaker_id = str(item["speaker_id"]) if item.get("speaker_id") else (row["speaker_id"] or "narrator")
                if speaker_id != row["speaker_id"]:
                    changed_speakers = True

                jp_text = row["jp_text"]
                jp_source = row["jp_source"]
                if "jp_text" in item and item["jp_text"] is not None:
                    jp_text = str(item["jp_text"]).strip()
                    if jp_text and not jp_source:
                        jp_source = "ai_translated"

                style_caption = (
                    str(item["style_caption"]).strip()
                    if "style_caption" in item and item["style_caption"] is not None
                    else (row["style_caption"] or "")
                )

                tts_text = row["tts_text"]
                if "tts_text" in item and item["tts_text"] is not None:
                    tts_text = str(item["tts_text"]).strip()
                elif "jp_text" in item and jp_text and not tts_text:
                    tts_text = jp_text

                if tts_text:
                    tag_errs = validate_irodori_tags(tts_text)
                    if tag_errs:
                        errors.append(f"line_id={line_id}: {'; '.join(tag_errs)}")
                        continue

                dedup_key = (
                    compute_dedup_key(speaker_id, tts_text, style_caption)
                    if tts_text
                    else row["dedup_key"]
                )

                new_status = row["status"]
                if item.get("status"):
                    new_status = str(item["status"])
                elif tts_text and new_status in ("pending", "failed"):
                    new_status = "prepared"
                elif dedup_key != row["dedup_key"] and new_status == "done":
                    # Text/style changed after previous synthesis -> mark ready for re-synth
                    new_status = "prepared"

                self.conn.execute(
                    """
                    UPDATE lines
                    SET speaker_id = ?,
                        jp_text = ?,
                        jp_source = ?,
                        style_caption = ?,
                        tts_text = ?,
                        dedup_key = ?,
                        status = ?,
                        error_msg = CASE WHEN ? = 'prepared' THEN NULL ELSE error_msg END,
                        updated_at = datetime('now')
                    WHERE line_id = ?
                    """,
                    (
                        speaker_id,
                        jp_text,
                        jp_source,
                        style_caption,
                        tts_text,
                        dedup_key,
                        new_status,
                        new_status,
                        int(line_id),
                    ),
                )
                updated += 1

            if updated > 0:
                self.bump_rev(commit=False)

        if changed_speakers:
            self.refresh_speaker_counts()

        return {"updated": updated, "errors": len(errors), "error_details": errors[:30]}

    def get_pending_synth_groups(
        self,
        *,
        limit: int | None = None,
        speaker_filter: str | None = None,
        file_filter: str | None = None,
        tier_filter: str | None = None,
        scene_filter: str = "all",
        require_locked_voice: bool = False,
        exclude_leased_for: str | None = None,
        skip_other_leases: bool = True,
    ) -> list[dict[str, Any]]:
        clauses = [
            "l.status IN ('prepared', 'failed')",
            "l.dedup_key IS NOT NULL",
            "l.tts_text IS NOT NULL",
            "l.tts_text != ''",
            "(s.enabled IS NULL OR s.enabled = 1)",
        ]
        params: list[Any] = []
        if skip_other_leases:
            if exclude_leased_for:
                clauses.append(
                    "NOT EXISTS (SELECT 1 FROM synth_leases sl "
                    "WHERE sl.dedup_key = l.dedup_key AND sl.worker_id != ? AND sl.expires_at > datetime('now'))"
                )
                params.append(exclude_leased_for)
            else:
                clauses.append(
                    "NOT EXISTS (SELECT 1 FROM synth_leases sl "
                    "WHERE sl.dedup_key = l.dedup_key AND sl.expires_at > datetime('now'))"
                )
        if speaker_filter:
            clauses.append("l.speaker_id = ?")
            params.append(speaker_filter)
        if file_filter:
            clauses.append("l.source_file LIKE ?")
            params.append(f"%{file_filter}%")
        if tier_filter and tier_filter != "all":
            clauses.append("s.role_tier = ?")
            params.append(tier_filter)
        if require_locked_voice:
            clauses.append("s.ref_audio_path IS NOT NULL AND s.ref_audio_path != ''")

        cte_sql = ""
        join_r18 = ""
        if scene_filter in ("r18", "non_r18"):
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
                      OR COALESCE(clean_text, '') LIKE '%♡%'
                      OR COALESCE(clean_text, '') LIKE '%♥%'
                      OR COALESCE(jp_text, '') LIKE '%♡%'
                      OR COALESCE(jp_text, '') LIKE '%♥%'
                  )
            )
            """
            join_r18 = "LEFT JOIN r18_events re ON re.source_file = l.source_file AND re.event_id = l.event_id"
            is_r18_expr = (
                "(re.event_id IS NOT NULL "
                "OR COALESCE(l.clean_text, '') LIKE '%♡%' "
                "OR COALESCE(l.clean_text, '') LIKE '%♥%' "
                "OR COALESCE(l.jp_text, '') LIKE '%♡%' "
                "OR COALESCE(l.jp_text, '') LIKE '%♥%')"
            )
            if scene_filter == "r18":
                clauses.append(is_r18_expr)
            else:
                clauses.append(f"NOT {is_r18_expr}")

        where = " AND ".join(clauses)
        lim = f"LIMIT {int(limit)}" if limit is not None else ""
        sql = f"""
            {cte_sql}
            SELECT
                l.dedup_key,
                MIN(l.line_id) AS first_line_id,
                l.speaker_id,
                l.tts_text,
                l.style_caption,
                COUNT(*) AS dup_count
            FROM lines l
            LEFT JOIN speakers s ON s.speaker_id = l.speaker_id
            {join_r18}
            WHERE {where}
            GROUP BY l.dedup_key
            ORDER BY (LENGTH(l.tts_text) / 16) ASC, l.speaker_id ASC, first_line_id ASC
            {lim}
        """
        return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def prune_expired_leases(self) -> int:
        cur = self.conn.execute("DELETE FROM synth_leases WHERE expires_at <= datetime('now')")
        self.conn.commit()
        return cur.rowcount

    def claim_synth_leases(
        self,
        dedup_keys: Iterable[str],
        worker_id: str,
        *,
        ttl_minutes: int = 720,
    ) -> list[str]:
        """Atomically lease unleased dedup_keys for a multi-worker synthesis shard (e.g. Kaggle + Colab).

        Returns the subset of `dedup_keys` successfully leased to `worker_id` (excluding keys actively
        leased by another worker). Safe under concurrent WAL writers.
        """
        keys = [str(k) for k in dedup_keys if k]
        if not keys:
            return []
        ttl = max(5, int(ttl_minutes))
        claimed: list[str] = []
        with self.conn:
            self.conn.execute("DELETE FROM synth_leases WHERE expires_at <= datetime('now')")
            for dk in keys:
                row = self.conn.execute(
                    "SELECT worker_id FROM synth_leases WHERE dedup_key = ?",
                    (dk,),
                ).fetchone()
                if row is not None and row["worker_id"] != worker_id:
                    continue
                self.conn.execute(
                    """
                    INSERT INTO synth_leases (dedup_key, worker_id, claimed_at, expires_at)
                    VALUES (?, ?, datetime('now'), datetime('now', ?))
                    ON CONFLICT(dedup_key) DO UPDATE SET
                        worker_id = excluded.worker_id,
                        claimed_at = excluded.claimed_at,
                        expires_at = excluded.expires_at
                    """,
                    (dk, worker_id, f"+{ttl} minutes"),
                )
                claimed.append(dk)
        return claimed

    def release_synth_leases(
        self,
        worker_id: str | None = None,
        dedup_keys: Iterable[str] | None = None,
    ) -> int:
        """Release active leases for a specific worker, specific keys, or all workers."""
        with self.conn:
            if dedup_keys is not None:
                keys = [str(k) for k in dedup_keys if k]
                if not keys:
                    return 0
                removed = 0
                for off in range(0, len(keys), 500):
                    chunk = keys[off : off + 500]
                    ph = ",".join("?" for _ in chunk)
                    if worker_id:
                        cur = self.conn.execute(
                            f"DELETE FROM synth_leases WHERE worker_id = ? AND dedup_key IN ({ph})",
                            [worker_id, *chunk],
                        )
                    else:
                        cur = self.conn.execute(
                            f"DELETE FROM synth_leases WHERE dedup_key IN ({ph})",
                            chunk,
                        )
                    removed += cur.rowcount
                return removed
            if worker_id:
                cur = self.conn.execute("DELETE FROM synth_leases WHERE worker_id = ?", (worker_id,))
                return cur.rowcount
            cur = self.conn.execute("DELETE FROM synth_leases")
            return cur.rowcount

    def get_active_synth_leases(self) -> list[dict[str, Any]]:
        """Summarize active (non-expired) synthesis shard leases by worker_id."""
        rows = self.conn.execute(
            """
            SELECT worker_id, COUNT(*) AS leased_count,
                   MIN(claimed_at) AS claimed_at, MAX(expires_at) AS expires_at
            FROM synth_leases
            WHERE expires_at > datetime('now')
            GROUP BY worker_id
            ORDER BY claimed_at ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def mark_dedup_done(
        self,
        dedup_key: str,
        audio_relpath: str,
        duration_ms: int,
        model_used: str,
    ) -> int:
        cur = self.conn.execute(
            """
            UPDATE lines
            SET status = 'done',
                audio_relpath = ?,
                duration_ms = ?,
                model_used = ?,
                error_msg = NULL,
                updated_at = datetime('now')
            WHERE dedup_key = ?
            """,
            (audio_relpath, duration_ms, model_used, dedup_key),
        )
        self.conn.execute("DELETE FROM synth_leases WHERE dedup_key = ?", (dedup_key,))
        self.conn.commit()
        return cur.rowcount

    def mark_dedup_failed(self, dedup_key: str, error_msg: str) -> int:
        cur = self.conn.execute(
            """
            UPDATE lines
            SET status = 'failed',
                attempts = attempts + 1,
                error_msg = ?,
                updated_at = datetime('now')
            WHERE dedup_key = ?
            """,
            (error_msg[:500], dedup_key),
        )
        self.conn.commit()
        return cur.rowcount

    def get_done_lines_for_manifest(self) -> list[dict[str, Any]]:
        sql = """
            SELECT loc_key, text_hash, alt_text_hash, audio_relpath
            FROM lines
            WHERE status = 'done' AND audio_relpath IS NOT NULL
            ORDER BY line_id ASC
        """
        return [dict(r) for r in self.conn.execute(sql).fetchall()]

    def get_status_summary(self) -> dict[str, Any]:
        by_status = {
            row["status"]: row["cnt"]
            for row in self.conn.execute("SELECT status, COUNT(*) AS cnt FROM lines GROUP BY status")
        }
        by_jp_source = {
            (row["jp_source"] or "none"): row["cnt"]
            for row in self.conn.execute(
                "SELECT jp_source, COUNT(*) AS cnt FROM lines WHERE status != 'skipped' GROUP BY jp_source"
            )
        }
        total_lines = sum(by_status.values())
        unique_prepared = self.conn.execute(
            """
            SELECT COUNT(DISTINCT l.dedup_key) FROM lines l
            LEFT JOIN speakers s ON s.speaker_id = l.speaker_id
            WHERE l.status IN ('prepared', 'failed') AND l.dedup_key IS NOT NULL
              AND (s.enabled IS NULL OR s.enabled = 1)
            """
        ).fetchone()[0]
        unique_done = self.conn.execute(
            "SELECT COUNT(DISTINCT dedup_key) FROM lines WHERE status = 'done' AND dedup_key IS NOT NULL"
        ).fetchone()[0]
        speaker_count = self.conn.execute("SELECT COUNT(*) FROM speakers").fetchone()[0]
        enabled_speakers = self.conn.execute("SELECT COUNT(*) FROM speakers WHERE enabled = 1").fetchone()[0]
        analyzed_speakers = self.conn.execute(
            "SELECT COUNT(*) FROM speakers WHERE analysis_status = 'done'"
        ).fetchone()[0]
        locked_speakers = self.conn.execute(
            "SELECT COUNT(*) FROM speakers WHERE enabled = 1 AND ref_audio_path IS NOT NULL AND ref_audio_path != ''"
        ).fetchone()[0]
        enabled_missing_jp = self.conn.execute(
            """
            SELECT COUNT(*) FROM lines l
            LEFT JOIN speakers s ON s.speaker_id = l.speaker_id
            WHERE l.status != 'skipped' AND (s.enabled IS NULL OR s.enabled = 1)
              AND (l.jp_text IS NULL OR l.jp_text = '')
            """
        ).fetchone()[0]
        enabled_pending_jp = self.conn.execute(
            """
            SELECT COUNT(*) FROM lines l
            LEFT JOIN speakers s ON s.speaker_id = l.speaker_id
            WHERE l.status = 'pending' AND (s.enabled IS NULL OR s.enabled = 1)
              AND l.jp_text IS NOT NULL AND l.jp_text != ''
            """
        ).fetchone()[0]
        enabled_styled = self.conn.execute(
            """
            SELECT COUNT(*) FROM lines l
            LEFT JOIN speakers s ON s.speaker_id = l.speaker_id
            WHERE l.status != 'skipped' AND (s.enabled IS NULL OR s.enabled = 1)
              AND l.style_caption != ''
            """
        ).fetchone()[0]
        enabled_total_lines = self.conn.execute(
            """
            SELECT COUNT(*) FROM lines l
            LEFT JOIN speakers s ON s.speaker_id = l.speaker_id
            WHERE l.status != 'skipped' AND (s.enabled IS NULL OR s.enabled = 1)
            """
        ).fetchone()[0]
        return {
            "total_lines": total_lines,
            "by_status": by_status,
            "by_jp_source": by_jp_source,
            "unique_pending_synth": unique_prepared,
            "unique_done": unique_done,
            "speaker_count": speaker_count,
            "enabled_speakers": enabled_speakers,
            "analyzed_speakers": analyzed_speakers,
            "locked_speakers": locked_speakers,
            "enabled_total_lines": enabled_total_lines,
            "enabled_missing_jp": enabled_missing_jp,
            "enabled_pending_jp": enabled_pending_jp,
            "enabled_styled": enabled_styled,
            "data_rev": self.get_data_rev(),
        }

    def start_run(self, phase: str, model_name: str, gpu_type: str) -> int:
        cur = self.conn.execute(
            "INSERT INTO runs (phase, model_name, gpu_type, started_at) VALUES (?, ?, ?, ?)",
            (phase, model_name, gpu_type, _utc_now()),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def finish_run(
        self,
        run_id: int,
        *,
        succeeded: int,
        failed: int,
        total_audio_ms: int,
        notes: str = "",
    ) -> None:
        self.conn.execute(
            """
            UPDATE runs
            SET finished_at = ?, succeeded = ?, failed = ?, total_audio_ms = ?, notes = ?
            WHERE run_id = ?
            """,
            (_utc_now(), succeeded, failed, total_audio_ms, notes, run_id),
        )
        self.bump_rev(commit=False)
        self.conn.commit()

    # --- Scene Beat Maps (Hybrid LLM Scene Director) ---

    @staticmethod
    def make_scene_key(source_file: str, event_id: int | None, page_index: int = 0) -> str:
        ev_str = "none" if event_id is None else str(int(event_id))
        return f"{source_file}::ev={ev_str}::pg={int(page_index)}"

    def upsert_scene_beat(
        self,
        *,
        source_file: str,
        event_id: int | None,
        page_index: int,
        scene_mood: str,
        beats: list[dict[str, Any]],
        model_used: str = "",
    ) -> str:
        skey = self.make_scene_key(source_file, event_id, page_index)
        beats_json = json.dumps(beats, ensure_ascii=False)
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO scene_beats (
                    scene_key, source_file, event_id, page_index, scene_mood, beats_json, model_used, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'))
                ON CONFLICT(scene_key) DO UPDATE SET
                    scene_mood = excluded.scene_mood,
                    beats_json = excluded.beats_json,
                    model_used = excluded.model_used,
                    updated_at = datetime('now')
                """,
                (skey, source_file, event_id, int(page_index), scene_mood, beats_json, model_used),
            )
            self.bump_rev(commit=False)
        return skey

    def get_scene_beat(self, source_file: str, event_id: int | None, page_index: int = 0) -> dict[str, Any] | None:
        skey = self.make_scene_key(source_file, event_id, page_index)
        row = self.conn.execute("SELECT * FROM scene_beats WHERE scene_key = ?", (skey,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        try:
            d["beats"] = json.loads(d.get("beats_json") or "[]")
        except json.JSONDecodeError:
            d["beats"] = []
        return d

    def get_all_scene_beats(self) -> dict[str, dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM scene_beats").fetchall()
        out: dict[str, dict[str, Any]] = {}
        for r in rows:
            d = dict(r)
            try:
                d["beats"] = json.loads(d.get("beats_json") or "[]")
            except json.JSONDecodeError:
                d["beats"] = []
            out[str(d["scene_key"])] = d
        return out

    def count_scene_beats(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) FROM scene_beats").fetchone()
        return int(row[0]) if row else 0

    def clear_scene_beats(self) -> int:
        with self.conn:
            cur = self.conn.execute("DELETE FROM scene_beats")
            self.bump_rev(commit=False)
        return int(cur.rowcount or 0)
