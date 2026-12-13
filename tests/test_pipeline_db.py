"""Tests for DB migrations, data_rev, speaker merge, line patching, and pipeline helpers."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from rpgv.config import CastEntry, load_cast_entries
from rpgv.db import ProjectDB
from rpgv.pipeline import (
    get_speaker_candidates,
    lock_custom_ref_audio,
    lock_speaker_candidate,
    prepare_ready_from_jp,
)
from rpgv.script.speaker import build_cast_file, sync_cast_file_to_db


def test_idempotent_migration_on_legacy_db(tmp_path: Path):
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE speakers (
            speaker_id TEXT PRIMARY KEY,
            display_name TEXT NOT NULL,
            aliases_json TEXT NOT NULL DEFAULT '[]',
            face_key TEXT,
            voice_caption TEXT NOT NULL DEFAULT '',
            sample_text TEXT NOT NULL DEFAULT '',
            ref_audio_path TEXT,
            ref_text TEXT,
            line_count INTEGER NOT NULL DEFAULT 0,
            enabled INTEGER NOT NULL DEFAULT 1
        );
        CREATE TABLE lines (
            line_id INTEGER PRIMARY KEY AUTOINCREMENT,
            loc_key TEXT NOT NULL UNIQUE,
            source_file TEXT NOT NULL,
            map_id INTEGER,
            event_id INTEGER,
            page_index INTEGER NOT NULL DEFAULT 0,
            cmd_index INTEGER NOT NULL,
            face_name TEXT NOT NULL DEFAULT '',
            face_index INTEGER NOT NULL DEFAULT 0,
            raw_speaker TEXT NOT NULL DEFAULT '',
            raw_text TEXT NOT NULL,
            clean_text TEXT NOT NULL,
            text_hash TEXT NOT NULL,
            alt_text_hash TEXT,
            speaker_id TEXT,
            jp_text TEXT,
            jp_source TEXT,
            style_caption TEXT NOT NULL DEFAULT '',
            tts_text TEXT,
            dedup_key TEXT,
            status TEXT NOT NULL DEFAULT 'pending',
            skip_reason TEXT,
            audio_relpath TEXT,
            duration_ms INTEGER,
            model_used TEXT,
            attempts INTEGER NOT NULL DEFAULT 0,
            error_msg TEXT,
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        );
        INSERT INTO speakers (speaker_id, display_name, line_count, enabled) VALUES ('alice', 'Alice', 2, 1);
        """
    )
    conn.commit()
    conn.close()

    with ProjectDB(db_path) as db:
        db.init_schema()
        db.init_schema()  # idempotent
        sp = db.get_speaker("alice")
        assert sp is not None
        assert sp["role_tier"] == "unknown"
        assert sp["analysis_status"] == "pending"
        assert sp["portraits_json"] == "[]"
        rev0 = db.get_data_rev()
        rev1 = db.bump_rev()
        assert rev1 == rev0 + 1


def test_merge_speakers_bulk_and_prepare_ready_from_jp(tmp_path: Path):
    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        db.upsert_speaker("face_alice_0", "Actor1:0", enabled=True)
        db.upsert_speaker("villager", "Villager A", enabled=True)
        db.insert_lines([
            {
                "loc_key": "map:001:ev:1:pg:0:idx:0",
                "source_file": "Map001.json",
                "cmd_index": 0,
                "raw_text": "こんにちは",
                "clean_text": "こんにちは",
                "text_hash": "0000000100000001",
                "speaker_id": "alice",
                "jp_text": "こんにちは",
                "jp_source": "native_jp",
                "status": "pending",
            },
            {
                "loc_key": "map:001:ev:1:pg:0:idx:2",
                "source_file": "Map001.json",
                "cmd_index": 2,
                "raw_text": "よろしくね",
                "clean_text": "よろしくね",
                "text_hash": "0000000200000002",
                "speaker_id": "face_alice_0",
                "jp_text": "よろしくね",
                "jp_source": "native_jp",
                "status": "pending",
            },
            {
                "loc_key": "map:001:ev:1:pg:0:idx:4",
                "source_file": "Map001.json",
                "cmd_index": 4,
                "raw_text": "いらっしゃい",
                "clean_text": "いらっしゃい",
                "text_hash": "0000000300000003",
                "speaker_id": "villager",
                "jp_text": "いらっしゃい",
                "jp_source": "native_jp",
                "status": "pending",
            },
        ])
        db.refresh_speaker_counts()

        res = db.merge_speakers(["face_alice_0"], "alice")
        assert res["lines_moved"] == 1
        assert db.get_speaker("face_alice_0") is None
        alice = db.get_speaker("alice")
        assert alice["line_count"] == 2
        assert "Actor1:0" in json.loads(alice["aliases_json"])

        affected = db.bulk_update_speakers("disable_below_lines", min_lines=2)
        assert affected == 1
        assert db.get_speaker("villager")["enabled"] == 0

        ready = prepare_ready_from_jp(db)
        assert ready["prepared"] == 2  # villager disabled, must stay pending
        lines = db.get_lines(speaker_id="alice")
        assert all(ln["status"] == "prepared" and ln["dedup_key"] for ln in lines)

        cast_path = tmp_path / "cast" / "cast.json"
        build_cast_file(db, cast_path)
        db.update_speaker_cast(
            "alice",
            role_tier="main",
            persona_summary="Heroine",
            ai_reason="Main lead",
            portrait_path="assets/faces/actor1_0.png",
            portraits=["assets/faces/actor1_0.png"],
            analysis_status="done",
        )
        build_cast_file(db, cast_path)
        entries = load_cast_entries(cast_path)
        a_entry = next(e for e in entries if e.speaker_id == "alice")
        assert isinstance(a_entry, CastEntry)
        assert a_entry.role_tier == "main"
        assert a_entry.persona_summary == "Heroine"
        assert a_entry.portraits == ["assets/faces/actor1_0.png"]
        sync_cast_file_to_db(db, cast_path)
        assert db.get_speaker("alice")["role_tier"] == "main"


def test_patch_lines_and_candidate_lock(tmp_path: Path):
    ws = tmp_path / "ws"
    with ProjectDB(ws / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", sample_text="やあ！", enabled=True)
        db.insert_lines([
            {
                "loc_key": "map:001:ev:1:pg:0:idx:0",
                "source_file": "Map001.json",
                "cmd_index": 0,
                "raw_text": "Hello",
                "clean_text": "Hello",
                "text_hash": "0000000100000001",
                "speaker_id": "alice",
                "status": "pending",
            }
        ])
        lid = db.get_lines()[0]["line_id"]
        bad = db.patch_lines([{"line_id": lid, "tts_text": "<unknown>やあ</unknown>"}])
        assert bad["updated"] == 0 and bad["errors"] == 1
        good = db.patch_lines([
            {"line_id": lid, "jp_text": "やあ", "tts_text": "<soft>やあ</soft>", "style_caption": "優しく"}
        ])
        assert good["updated"] == 1 and good["errors"] == 0
        ln = db.get_lines()[0]
        assert ln["status"] == "prepared"
        assert ln["dedup_key"]

        q = db.query_lines(speaker_id="alice", search="やあ")
        assert q["total"] == 1 and len(q["items"]) == 1

        # Candidate lock & custom wav lock
        cand_dir = ws / "cast" / "candidates" / "alice"
        cand_dir.mkdir(parents=True, exist_ok=True)
        (cand_dir / "cand_1.wav").write_bytes(b"RIFFdemo1")
        (cand_dir / "cand_2.wav").write_bytes(b"RIFFdemo2")
        cands = get_speaker_candidates(ws, "alice")
        assert len(cands) == 2

        lock_res = lock_speaker_candidate(ws, db, "alice", 2)
        assert lock_res["ref_audio_path"] == "cast/alice.wav"
        assert (ws / "cast" / "alice.wav").read_bytes() == b"RIFFdemo2"

        custom = tmp_path / "custom.wav"
        custom.write_bytes(b"RIFFcustom")
        lock_custom_ref_audio(ws, db, "alice", custom, ref_text="カスタム")
        assert (ws / "cast" / "alice.wav").read_bytes() == b"RIFFcustom"
        assert db.get_speaker("alice")["ref_text"] == "カスタム"
