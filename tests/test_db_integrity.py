"""Comprehensive regression tests for DB integrity, security helpers, script import/export, and atomic audio."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from rpgv.cloud.audio_post import generate_mock_ogg, process_wav_to_ogg
from rpgv.config import (
    CloudState,
    safe_workspace_dir,
    save_cloud_state,
    validate_slug,
    write_secret_file,
)
from rpgv.db import ProjectDB
from rpgv.extract.common import ExtractedLine, fnv1a_djb2_hash
from rpgv.pipeline import lock_custom_ref_audio, open_workspace
from rpgv.script.chunks import (
    compute_dedup_key,
    export_ai_chunks,
    import_ai_chunks,
    validate_irodori_tags,
)
from rpgv.script.jp_resolver import resolve_japanese
from rpgv.script.speaker import (
    assign_speakers_in_db,
    build_cast_file,
    sync_cast_file_to_db,
)


def _line(
    loc_key: str,
    *,
    source_file: str = "Map001.json",
    map_id: int = 1,
    event_id: int = 1,
    page_index: int = 0,
    cmd_index: int = 0,
    clean_text: str = "こんにちは",
    raw_text: str | None = None,
    speaker_id: str | None = "alice",
    jp_text: str | None = None,
    tts_text: str | None = None,
    style_caption: str = "",
    dedup_key: str | None = None,
    status: str = "pending",
    skip_reason: str | None = None,
    audio_relpath: str | None = None,
    duration_ms: int | None = None,
    model_used: str | None = None,
    alt_text_hash: str | None = None,
) -> dict:
    raw = raw_text if raw_text is not None else clean_text
    return {
        "loc_key": loc_key,
        "source_file": source_file,
        "map_id": map_id,
        "event_id": event_id,
        "page_index": page_index,
        "cmd_index": cmd_index,
        "raw_speaker": "",
        "raw_text": raw,
        "clean_text": clean_text,
        "text_hash": fnv1a_djb2_hash(clean_text),
        "alt_text_hash": alt_text_hash,
        "speaker_id": speaker_id,
        "jp_text": jp_text,
        "jp_source": "native" if jp_text else None,
        "style_caption": style_caption,
        "tts_text": tts_text,
        "dedup_key": dedup_key,
        "status": status,
        "skip_reason": skip_reason,
        "audio_relpath": audio_relpath,
        "duration_ms": duration_ms,
        "model_used": model_used,
    }


# --- SCM-01 ---

@pytest.mark.parametrize("bad", ["", ".", "..", "../etc", "a/b", "a\\b", "foo..bar", " demo", "demo ", "/abs", "a\x00b", "a" * 65, "-bad", "_bad", ".hidden"])
def test_validate_slug_rejects_invalid(bad: str, tmp_path: Path):
    with pytest.raises(ValueError):
        validate_slug(bad)
    with pytest.raises(ValueError):
        safe_workspace_dir(bad, tmp_path)
    with pytest.raises(ValueError):
        open_workspace(bad, tmp_path)


def test_validate_slug_accepts_valid(tmp_path: Path):
    for good in ("demo", "Game_01-v2.0", "A", "mq_rpg_306"):
        assert validate_slug(good) == good
        p = safe_workspace_dir(good, tmp_path)
        assert p == (tmp_path / good).resolve()
        assert p.is_relative_to(tmp_path.resolve())


# --- SCM-02 & CLOUD-11 ---

def test_cloud_state_public_dict_and_secret_write(tmp_path: Path):
    st = CloudState(
        session="s1",
        gpu="L4",
        mode="synth",
        url="http://127.0.0.1:8088",
        api_key="super-secret-token",
    )
    pub = st.public_dict()
    assert "api_key" not in pub
    assert pub["has_api_key"] is True
    assert pub["session"] == "s1"

    st_empty = st.model_copy(update={"api_key": ""})
    assert st_empty.public_dict()["has_api_key"] is False

    secret_file = tmp_path / ".cloud_state.json"
    save_cloud_state(st, secret_file)
    assert "super-secret-token" in secret_file.read_text(encoding="utf-8")

    out = tmp_path / "sec.txt"
    write_secret_file(out, "topsecret")
    assert out.read_text(encoding="utf-8") == "topsecret"


# --- DBS-01 ---

def test_insert_lines_resets_changed_text_and_prunes_missing(tmp_path: Path):
    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        db.insert_lines([
            _line(
                "map:001:ev:1:pg:0:idx:0",
                clean_text="Old text",
                jp_text="古い台詞",
                tts_text="古い台詞",
                style_caption="calm",
                dedup_key="dk_old",
                status="done",
                audio_relpath="alice/dk_old.ogg",
                duration_ms=1000,
                model_used="v5",
                alt_text_hash="aaaa",
            ),
            _line(
                "map:001:ev:1:pg:0:idx:2",
                clean_text="Unchanged text",
                jp_text="同じ台詞",
                tts_text="同じ台詞",
                dedup_key="dk_keep",
                status="done",
                audio_relpath="alice/dk_keep.ogg",
                duration_ms=900,
                model_used="v5",
            ),
            _line(
                "map:001:ev:1:pg:0:idx:4",
                clean_text="Removed line",
                jp_text="消えた台詞",
                tts_text="消えた台詞",
                dedup_key="dk_rm",
                status="done",
                audio_relpath="alice/dk_rm.ogg",
            ),
        ])

        # Re-extract with changed idx:0, unchanged idx:2, missing idx:4
        db.insert_lines(
            [
                _line("map:001:ev:1:pg:0:idx:0", clean_text="New text"),
                _line("map:001:ev:1:pg:0:idx:2", clean_text="Unchanged text"),
            ],
            known_loc_keys=["map:001:ev:1:pg:0:idx:0", "map:001:ev:1:pg:0:idx:2"],
        )

        by_loc = {r["loc_key"]: r for r in db.get_lines()}
        changed = by_loc["map:001:ev:1:pg:0:idx:0"]
        assert changed["status"] == "pending"
        assert changed["audio_relpath"] is None
        assert changed["duration_ms"] is None
        assert changed["model_used"] is None
        assert changed["jp_text"] is None
        assert changed["tts_text"] is None
        assert changed["style_caption"] == ""
        assert changed["dedup_key"] is None
        assert changed["alt_text_hash"] is None

        kept = by_loc["map:001:ev:1:pg:0:idx:2"]
        assert kept["status"] == "done"
        assert kept["audio_relpath"] == "alice/dk_keep.ogg"
        assert kept["dedup_key"] == "dk_keep"

        removed = by_loc["map:001:ev:1:pg:0:idx:4"]
        assert removed["status"] == "skipped"
        assert removed["skip_reason"] == "removed_on_reextract"
        assert removed["audio_relpath"] is None
        assert removed["dedup_key"] is None


# --- DBS-02 & DBS-08 & DBS-12 ---

def test_import_ai_chunks_invalidation_validation_and_rev(tmp_path: Path):
    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        db.upsert_speaker("bob", "Bob", enabled=True)
        db.insert_lines([
            _line(
                "map:001:ev:1:pg:0:idx:0",
                clean_text="Hello",
                jp_text="こんにちは",
                tts_text="こんにちは",
                dedup_key=compute_dedup_key("alice", "こんにちは", ""),
                status="done",
                audio_relpath="alice/old.ogg",
                duration_ms=800,
                model_used="v5",
            ),
            _line(
                "map:001:ev:1:pg:0:idx:2",
                cmd_index=2,
                clean_text="Second",
                status="pending",
            ),
        ])
        lines = db.get_lines()
        lid1, lid2 = lines[0]["line_id"], lines[1]["line_id"]
        rev_before = db.get_data_rev()

        in_dir = tmp_path / "chunks"
        in_dir.mkdir()
        chunk_rows = [
            "not a json object",
            json.dumps([1, 2, 3]),
            json.dumps({"line_id": True, "jp_text": "bad"}),
            json.dumps({"line_id": "abc", "jp_text": "bad"}),
            json.dumps({"line_id": lid1, "speaker_id": "ghost_spk", "jp_text": "やあ"}),
            # Valid update for lid1: changes speaker & adds tag while keeping jp_text clean
            json.dumps({
                "line_id": lid1,
                "speaker_id": "bob",
                "jp_text": "やあ！",
                "tts_text": "<whisper>やあ！</whisper>",
                "style_caption": "soft",
            }),
            # Duplicate line_id must be rejected without clobbering
            json.dumps({"line_id": lid1, "jp_text": "dup"}),
            # Valid update for lid2
            json.dumps({"line_id": lid2, "jp_text": "ありがとう", "tts_text": "ありがとう"}),
        ]
        (in_dir / "chunk_0001.jsonl").write_text("\n".join(chunk_rows) + "\n", encoding="utf-8")

        res = import_ai_chunks(db, in_dir)
        assert res["imported"] == 2
        assert res["errors"] == 6
        assert db.get_data_rev() == rev_before + 1

        by_id = {r["line_id"]: r for r in db.get_lines()}
        l1 = by_id[lid1]
        assert l1["speaker_id"] == "bob"
        assert l1["jp_text"] == "やあ！"
        assert l1["tts_text"] == "<whisper>やあ！</whisper>"
        assert l1["alt_text_hash"] == fnv1a_djb2_hash("やあ！")
        assert l1["status"] == "prepared"
        assert l1["audio_relpath"] is None
        assert l1["duration_ms"] is None
        assert l1["model_used"] is None
        assert l1["dedup_key"] == compute_dedup_key("bob", "<whisper>やあ！</whisper>", "soft")

        l2 = by_id[lid2]
        assert l2["status"] == "prepared"
        assert l2["jp_text"] == "ありがとう"


# --- DBS-03 & V15 ---

def test_merge_speakers_invalidates_done_and_clears_empty_tts_dedup(tmp_path: Path):
    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        db.upsert_speaker("clone", "Clone", enabled=True)
        db.insert_lines([
            _line(
                "map:001:ev:1:pg:0:idx:0",
                speaker_id="clone",
                tts_text="行くわよ！",
                dedup_key=compute_dedup_key("clone", "行くわよ！", ""),
                status="done",
                audio_relpath="clone/old.ogg",
                duration_ms=700,
                model_used="v5",
            ),
            _line(
                "map:001:ev:1:pg:0:idx:2",
                cmd_index=2,
                speaker_id="clone",
                tts_text="",
                dedup_key="stale_key",
                status="done",
                audio_relpath="clone/stale.ogg",
            ),
        ])
        db.merge_speakers(["clone"], "alice")
        by_loc = {r["loc_key"]: r for r in db.get_lines()}

        l0 = by_loc["map:001:ev:1:pg:0:idx:0"]
        assert l0["speaker_id"] == "alice"
        assert l0["status"] == "prepared"
        assert l0["audio_relpath"] is None
        assert l0["duration_ms"] is None
        assert l0["model_used"] is None
        assert l0["dedup_key"] == compute_dedup_key("alice", "行くわよ！", "")

        l2 = by_loc["map:001:ev:1:pg:0:idx:2"]
        assert l2["speaker_id"] == "alice"
        assert l2["dedup_key"] is None
        assert l2["status"] == "pending"
        assert l2["audio_relpath"] is None

        # V15: split_speaker_by_faces validates slug
        with pytest.raises(ValueError):
            db.split_speaker_by_faces("alice", [{"display_name": "Evil", "face_names": ["f1"], "speaker_id": "../evil"}])


# --- DBS-04 ---

def test_assign_speakers_preserves_disabled_curated_and_skipped(tmp_path: Path):
    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=False, force_enabled=True)
        db.upsert_speaker("custom_hero", "CustomHero", enabled=True)
        # Existing disabled speaker must stay disabled on default upsert_speaker
        db.upsert_speaker("alice", "Alice", enabled=True)
        assert db.get_speaker("alice")["enabled"] == 0

        db.insert_lines([
            _line("map:001:ev:1:pg:0:idx:0", clean_text="【Alice】\n「おはよう」", speaker_id="custom_hero", status="done", tts_text="おはよう", dedup_key=compute_dedup_key("custom_hero", "おはよう", "")),
            _line("map:001:ev:1:pg:0:idx:2", cmd_index=2, clean_text="地の文です", speaker_id=None, status="skipped", skip_reason="speaker_disabled"),
        ])
        rev0 = db.get_data_rev()
        assign_speakers_in_db(db, narrator_enabled=True)
        assert db.get_data_rev() == rev0 + 1  # single rev bump!
        assert db.get_speaker("alice")["enabled"] == 0

        by_loc = {r["loc_key"]: r for r in db.get_lines()}
        # Curated speaker_id preserved
        assert by_loc["map:001:ev:1:pg:0:idx:0"]["speaker_id"] == "custom_hero"
        assert by_loc["map:001:ev:1:pg:0:idx:0"]["status"] == "done"
        # Skipped line not cleared unless explicitly requested
        assert by_loc["map:001:ev:1:pg:0:idx:2"]["status"] == "skipped"

        # Explicit clear_skipped=True restores speaker_disabled line
        assign_speakers_in_db(db, narrator_enabled=True, clear_skipped=True)
        by_loc = {r["loc_key"]: r for r in db.get_lines()}
        assert by_loc["map:001:ev:1:pg:0:idx:2"]["status"] == "pending"
        assert by_loc["map:001:ev:1:pg:0:idx:2"]["skip_reason"] is None


# --- DBS-05 ---

def test_synth_lease_fencing_and_done_skip(tmp_path: Path):
    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        db.insert_lines([
            _line("map:001:ev:1:pg:0:idx:0", tts_text="a", dedup_key="dk_1", status="prepared"),
            _line("map:001:ev:1:pg:0:idx:2", cmd_index=2, tts_text="b", dedup_key="dk_2", status="prepared"),
            _line("map:001:ev:1:pg:0:idx:4", cmd_index=4, tts_text="c", dedup_key="dk_done", status="done"),
        ])

        claimed = db.claim_synth_leases(["dk_1", "dk_2", "dk_done"], "worker_a", ttl_minutes=60)
        assert claimed == ["dk_1", "dk_2"]  # dk_done skipped!

        rev0 = db.get_data_rev()
        # Wrong worker cannot commit done or failed or delete worker_a's lease
        assert db.mark_dedup_done("dk_1", "alice/bad.ogg", 500, "v5", worker_id="worker_b") == 0
        assert db.mark_dedup_failed("dk_1", "boom", worker_id="worker_b") == 0
        assert db.get_data_rev() == rev0
        assert len(db.get_active_synth_leases()) == 1
        assert db.get_active_synth_leases()[0]["worker_id"] == "worker_a"
        assert db.get_active_synth_leases()[0]["leased_count"] == 2

        # Correct worker marks dk_1 done -> lease released & rev bumped
        assert db.mark_dedup_done("dk_1", "alice/dk_1.ogg", 600, "v5", worker_id="worker_a") == 1
        assert db.get_data_rev() == rev0 + 1

        # Correct worker marks dk_2 failed -> lease ALSO released & rev bumped
        assert db.mark_dedup_failed("dk_2", "timeout", worker_id="worker_a") == 1
        assert db.get_data_rev() == rev0 + 2
        assert db.get_active_synth_leases() == []

        # Partial release_synth_leases subset
        db.claim_synth_leases(["dk_2"], "worker_c", ttl_minutes=60)
        assert db.release_synth_leases(worker_id="worker_c", dedup_keys=["dk_2"]) == 1


# --- DBS-06 ---

def test_lock_custom_ref_audio_invalidates_done_lines_and_bumps_voice_rev(tmp_path: Path):
    ws = tmp_path / "ws"
    with ProjectDB(ws / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", sample_text="やあ", enabled=True)
        old_dk = compute_dedup_key("alice", "やあ", "")
        db.insert_lines([
            _line(
                "map:001:ev:1:pg:0:idx:0",
                tts_text="やあ",
                dedup_key=old_dk,
                status="done",
                audio_relpath="alice/old.ogg",
                duration_ms=500,
                model_used="v5",
            ),
        ])
        db.claim_synth_leases([old_dk], "worker_x", ttl_minutes=60)

        wav1 = tmp_path / "v1.wav"
        wav1.write_bytes(b"RIFF_VOICE_ONE")
        res1 = lock_custom_ref_audio(ws, db, "alice", wav1, ref_text="やあ")
        assert res1["voice_rev"] == 1
        assert res1["invalidated_lines"] == 1

        ln = db.get_lines()[0]
        assert ln["status"] == "prepared"
        assert ln["audio_relpath"] is None
        assert ln["dedup_key"] != old_dk
        assert ln["dedup_key"] == compute_dedup_key("alice", "やあ", "", voice_rev=1)

        # Re-locking identical content is idempotent
        res1b = lock_custom_ref_audio(ws, db, "alice", wav1, ref_text="やあ")
        assert res1b["voice_rev"] == 1
        assert res1b["invalidated_lines"] == 0

        # Locking different audio bumps voice_rev again
        wav2 = tmp_path / "v2.wav"
        wav2.write_bytes(b"RIFF_VOICE_TWO")
        res2 = lock_custom_ref_audio(ws, db, "alice", wav2, ref_text="やあ")
        assert res2["voice_rev"] == 2
        assert res2["invalidated_lines"] == 1
        assert db.get_lines()[0]["dedup_key"] == compute_dedup_key("alice", "やあ", "", voice_rev=2)

        # Backward compatibility of compute_dedup_key with 3 positional args
        assert compute_dedup_key("alice", "やあ", "") == compute_dedup_key("alice", "やあ", "", voice_rev=0)


# --- DBS-07 & DBS-10 & V14 ---

def test_jp_resolver_hardened_ordinal_and_alt_hash_backfill(tmp_path: Path):
    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        db.insert_lines([
            # Shifted cmd_index (idx 0, 5) vs mirror (idx 0, 2) -> MUST NOT blindly align
            _line("map:001:ev:1:pg:0:idx:0", event_id=1, page_index=0, cmd_index=0, clean_text="Hi"),
            _line("map:001:ev:1:pg:0:idx:5", event_id=1, page_index=0, cmd_index=5, clean_text="Bye"),
            # Already resolved with missing alt_text_hash -> must backfill
            _line("map:001:ev:2:pg:0:idx:0", event_id=2, page_index=0, cmd_index=0, clean_text="Hello", jp_text="こんにちは", tts_text="こんにちは", alt_text_hash=None, status="prepared"),
        ])
        mirror = {
            "map:001:ev:1:pg:0:idx:0_other": ExtractedLine(
                loc_key="map:001:ev:1:pg:0:idx:0", source_file="Map001.json", map_id=1, event_id=1, page_index=0, cmd_index=0,
                face_name="", face_index=0, raw_speaker="", raw_text="おはよう", clean_text="おはよう", text_hash="h1",
            ),
            "map:001:ev:1:pg:0:idx:2": ExtractedLine(
                loc_key="map:001:ev:1:pg:0:idx:2", source_file="Map001.json", map_id=1, event_id=1, page_index=0, cmd_index=2,
                face_name="", face_index=0, raw_speaker="", raw_text="またね", clean_text="またね", text_hash="h2",
            ),
        }
        rev0 = db.get_data_rev()
        stats = resolve_japanese(db, jp_mirror_lines=mirror)
        assert stats["jp_mirror"] == 0
        assert stats["unresolved"] == 2
        assert stats["alt_hash_backfilled"] == 1
        assert db.get_data_rev() == rev0 + 1

        by_loc = {r["loc_key"]: r for r in db.get_lines()}
        assert by_loc["map:001:ev:2:pg:0:idx:0"]["alt_text_hash"] == fnv1a_djb2_hash("こんにちは")

        # patch_lines updates alt_text_hash when jp_text changes and forbids forcing status='done'
        lid = by_loc["map:001:ev:2:pg:0:idx:0"]["line_id"]
        bad = db.patch_lines([{"line_id": lid, "status": "done"}])
        assert bad["updated"] == 0 and bad["errors"] == 1

        ok = db.patch_lines([{"line_id": lid, "jp_text": "今日は！"}])
        assert ok["updated"] == 1
        updated_ln = db.get_lines()[2]
        assert updated_ln["alt_text_hash"] == fnv1a_djb2_hash("今日は！")


# --- DBS-11 ---

def test_export_ai_chunks_respects_scene_boundaries_and_disabled(tmp_path: Path):
    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        db.upsert_speaker("hidden", "Hidden", enabled=False)
        db.insert_lines([
            _line("map:001:ev:1:pg:0:idx:0", event_id=1, page_index=0, cmd_index=0, speaker_id="alice", clean_text="ev1_p0"),
            _line("map:001:ev:1:pg:0:idx:2", event_id=1, page_index=0, cmd_index=2, speaker_id="hidden", clean_text="secret"),
            _line("map:001:ev:1:pg:1:idx:0", event_id=1, page_index=1, cmd_index=0, speaker_id="alice", clean_text="ev1_p1"),
            _line("map:001:ev:2:pg:0:idx:0", event_id=2, page_index=0, cmd_index=0, speaker_id="alice", clean_text="ev2_p0"),
        ])
        out = tmp_path / "out"
        files = export_ai_chunks(db, out, chunk_size=10)
        rows = [json.loads(ln) for ln in files[0].read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 3
        for r in rows:
            assert all("secret" not in c for c in r["prev_context"] + r["next_context"])
        # page 1 line must NOT see page 0 line in prev_context, and must NOT see ev2 in next_context
        p1 = next(r for r in rows if r["clean_text"] == "ev1_p1")
        assert p1["prev_context"] == []
        assert p1["next_context"] == []


# --- DBS-13 ---

def test_query_lines_escapes_like_and_batches_context(tmp_path: Path):
    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        db.insert_lines([
            _line("map:001:ev:1:pg:0:idx:0", cmd_index=0, clean_text="100% done"),
            _line("map:001:ev:1:pg:0:idx:2", cmd_index=2, clean_text="1000 done"),
            _line("map:001:ev:1:pg:0:idx:4", cmd_index=4, clean_text="foo_bar"),
            _line("map:001:ev:1:pg:0:idx:6", cmd_index=6, clean_text="fooxbar"),
        ])
        q_pct = db.query_lines(search="100%")
        assert q_pct["total"] == 1
        assert q_pct["items"][0]["clean_text"] == "100% done"

        q_us = db.query_lines(search="foo_bar", with_context=True)
        assert q_us["total"] == 1
        it = q_us["items"][0]
        assert it["prev_context"] == ["alice: 100% done", "alice: 1000 done"]
        assert it["next_context"] == ["alice: fooxbar"]

        s = db.get_status_summary()
        assert s["total_lines"] == 4
        assert s["enabled_total_lines"] == 4


# --- DBS-14 ---

def test_cast_sync_clear_fields_and_preserve_disabled(tmp_path: Path):
    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=False, force_enabled=True)
        db.update_speaker_cast(
            "alice",
            portrait_path="assets/faces/a.png",
            portraits=["assets/faces/a.png"],
            aliases=["A"],
            ref_audio_path="cast/alice.wav",
            ref_text="hi",
        )
        cast_path = tmp_path / "cast.json"
        # Omit "enabled", explicitly clear portrait/portraits/aliases/ref_audio_path/ref_text
        cast_path.write_text(
            json.dumps([
                {
                    "speaker_id": "alice",
                    "display_name": "Alice",
                    "portrait_path": "",
                    "portraits": [],
                    "aliases": [],
                    "ref_audio_path": "",
                    "ref_text": "",
                }
            ]),
            encoding="utf-8",
        )
        sync_cast_file_to_db(db, cast_path)
        sp = db.get_speaker("alice")
        assert sp["enabled"] == 0  # missing enabled must NOT re-enable!
        assert sp["portrait_path"] is None
        assert sp["portraits_json"] == "[]"
        assert sp["aliases_json"] == "[]"
        assert sp["ref_audio_path"] is None
        assert sp["ref_text"] is None

        # Rebuilding cast.json must NOT resurrect cleared fields from old file
        cast_path.write_text(
            json.dumps([
                {
                    "speaker_id": "alice",
                    "display_name": "Alice",
                    "portrait_path": "stale.png",
                    "portraits": ["stale.png"],
                    "aliases": ["OldAlias"],
                    "ref_audio_path": "cast/stale.wav",
                    "ref_text": "stale",
                }
            ]),
            encoding="utf-8",
        )
        build_cast_file(db, cast_path)
        rebuilt = json.loads(cast_path.read_text(encoding="utf-8"))[0]
        assert rebuilt["portrait_path"] == ""
        assert rebuilt["portraits"] == []
        assert rebuilt["aliases"] == []
        assert rebuilt["ref_audio_path"] == ""
        assert rebuilt["ref_text"] == ""
        assert rebuilt["enabled"] is False


# --- AI-07+DBS-16 ---

def test_validate_irodori_tags_extended_codes_and_params():
    assert validate_irodori_tags("<whisper:0.5>秘密だよ</whisper>") == []
    assert validate_irodori_tags("<emphasis:1.2>いくぞ！</emphasis>") == []
    assert validate_irodori_tags("<whisper>ok</whisper:0.5>") != []
    assert validate_irodori_tags("<whisper:>empty</whisper>") != []
    for bad in (r"\!待って", r"\|少し", r"\^自動", r"\.間", r"\T[1]テスト", r"\FS[12]大", r"\C[2]色", r"\N[1]名前"):
        assert validate_irodori_tags(bad) != [], f"should reject {bad!r}"


# --- DBS-15 ---

def test_audio_post_atomic_swap_preserves_existing_on_m4a_failure(tmp_path: Path, monkeypatch):
    out_ogg = tmp_path / "clip.ogg"
    out_m4a = tmp_path / "clip.m4a"
    out_ogg.write_bytes(b"OLD_OGG")
    out_m4a.write_bytes(b"OLD_M4A")

    in_wav = tmp_path / "in.wav"
    in_wav.write_bytes(b"WAV")

    monkeypatch.setattr("rpgv.cloud.audio_post._require_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr("rpgv.cloud.audio_post.probe_audio_stats", lambda p: (500, -10.0))

    def fake_run(cmd, **kwargs):
        target = Path(cmd[-1])
        if target.suffix == ".ogg":
            target.write_bytes(b"NEW_OGG")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if target.suffix == ".m4a":
            raise subprocess.CalledProcessError(1, cmd)
        raise AssertionError(f"unexpected cmd: {cmd}")

    monkeypatch.setattr("rpgv.cloud.audio_post.subprocess.run", fake_run)

    with pytest.raises(subprocess.CalledProcessError):
        process_wav_to_ogg(in_wav, out_ogg, also_m4a=True)
    assert out_ogg.read_bytes() == b"OLD_OGG"
    assert out_m4a.read_bytes() == b"OLD_M4A"
    assert list(tmp_path.glob(".tmp_*")) == []

    with pytest.raises(subprocess.CalledProcessError):
        generate_mock_ogg(out_ogg, also_m4a=True)
    assert out_ogg.read_bytes() == b"OLD_OGG"
    assert out_m4a.read_bytes() == b"OLD_M4A"
    assert list(tmp_path.glob(".tmp_*")) == []


# --- AI-01 residual in db.py ---

def test_pending_synth_groups_r18_literal_underscore(tmp_path: Path):
    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        sfw_row = _line("map:001:ev:1:pg:0:idx:0", event_id=1, cmd_index=0, tts_text="普通の会話", dedup_key="dk_sfw", status="prepared")
        sfw_row["picture_name"] = "80_shion_st01"
        r18_row = _line("map:001:ev:2:pg:0:idx:0", event_id=2, cmd_index=0, tts_text="特別な会話", dedup_key="dk_r18", status="prepared")
        r18_row["picture_name"] = "80_shion_h01"
        db.insert_lines([sfw_row, r18_row])

        r18 = db.get_pending_synth_groups(scene_filter="r18")
        non_r18 = db.get_pending_synth_groups(scene_filter="non_r18")
        assert [g["dedup_key"] for g in r18] == ["dk_r18"]
        assert [g["dedup_key"] for g in non_r18] == ["dk_sfw"]
