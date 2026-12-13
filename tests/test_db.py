from pathlib import Path
from rpgv.config import WorkspaceConfig, save_workspace_config, load_workspace_config
from rpgv.db import ProjectDB


def test_workspace_config_roundtrip(tmp_path: Path):
    cfg = WorkspaceConfig(
        slug="demo",
        game_dir=str(tmp_path / "game"),
        engine="mv",
        data_dir=str(tmp_path / "game" / "www" / "data"),
        actor_name_overrides={"1": "ルカ"},
    )
    p = tmp_path / "workspace.json"
    save_workspace_config(cfg, p)
    loaded = load_workspace_config(p)
    assert loaded.slug == "demo"
    assert loaded.engine == "mv"
    assert loaded.actor_name_overrides["1"] == "ルカ"


def test_db_schema_dedup_and_status(tmp_path: Path):
    db = ProjectDB(tmp_path / "project.db")
    db.init_schema()
    db.upsert_speaker("alice", "アリス", face_key="Actor1:0", enabled=True)
    db.upsert_speaker("narrator", "Narrator", enabled=False)

    db.insert_lines([
        {
            "loc_key": "map:001:ev:1:pg:0:idx:0",
            "source_file": "Map001.json",
            "map_id": 1,
            "event_id": 1,
            "page_index": 0,
            "cmd_index": 0,
            "face_name": "Actor1",
            "face_index": 0,
            "raw_speaker": "アリス",
            "raw_text": "こんにちは！",
            "clean_text": "こんにちは！",
            "text_hash": "1111222233334444",
            "speaker_id": "alice",
            "jp_text": "こんにちは！",
            "jp_source": "native",
            "style_caption": "明るく",
            "tts_text": "こんにちは！",
            "dedup_key": "dedup_aaa",
            "status": "prepared",
        },
        {
            "loc_key": "map:001:ev:2:pg:0:idx:0",
            "source_file": "Map001.json",
            "map_id": 1,
            "event_id": 2,
            "page_index": 0,
            "cmd_index": 0,
            "face_name": "Actor1",
            "face_index": 0,
            "raw_speaker": "アリス",
            "raw_text": "こんにちは！",
            "clean_text": "こんにちは！",
            "text_hash": "1111222233334444",
            "speaker_id": "alice",
            "jp_text": "こんにちは！",
            "jp_source": "native",
            "style_caption": "明るく",
            "tts_text": "こんにちは！",
            "dedup_key": "dedup_aaa",
            "status": "prepared",
        },
    ])

    groups = db.get_pending_synth_groups()
    assert len(groups) == 1
    assert groups[0]["dedup_key"] == "dedup_aaa"
    assert groups[0]["speaker_id"] == "alice"

    updated = db.mark_dedup_done("dedup_aaa", "alice/dedup_aaa.ogg", 1420, "v5-Small-MF")
    assert updated == 2

    run_id = db.start_run("synth", "v5-Small-MF", "L4")
    db.finish_run(run_id, succeeded=1, failed=0, total_audio_ms=1420, notes="ok")

    summary = db.get_status_summary()
    assert summary["by_status"]["done"] == 2
    assert summary["unique_done"] == 1
    assert summary["total_lines"] == 2
    db.close()


def test_pending_synth_groups_length_bucketed(tmp_path: Path):
    db = ProjectDB(tmp_path / "project.db")
    db.init_schema()
    db.upsert_speaker("alice", "アリス", enabled=True)
    db.insert_lines([
        {
            "loc_key": "map:001:ev:1:pg:0:idx:0", "source_file": "Map001.json",
            "map_id": 1, "event_id": 1, "page_index": 0, "cmd_index": 0,
            "raw_text": "long", "clean_text": "long", "text_hash": "1",
            "speaker_id": "alice", "jp_text": "これはとても長い台詞のテスト文章です。",
            "tts_text": "これはとても長い台詞のテスト文章です。",
            "dedup_key": "k_long", "status": "prepared",
        },
        {
            "loc_key": "map:001:ev:2:pg:0:idx:0", "source_file": "Map001.json",
            "map_id": 1, "event_id": 2, "page_index": 0, "cmd_index": 0,
            "raw_text": "short", "clean_text": "short", "text_hash": "2",
            "speaker_id": "alice", "jp_text": "あっ！", "tts_text": "あっ！",
            "dedup_key": "k_short", "status": "prepared",
        },
        {
            "loc_key": "map:001:ev:3:pg:0:idx:0", "source_file": "Map001.json",
            "map_id": 1, "event_id": 3, "page_index": 0, "cmd_index": 0,
            "raw_text": "mid", "clean_text": "mid", "text_hash": "3",
            "speaker_id": "alice", "jp_text": "こんにちは！", "tts_text": "こんにちは！",
            "dedup_key": "k_mid", "status": "prepared",
        },
    ])
    groups = db.get_pending_synth_groups()
    assert [g["dedup_key"] for g in groups] == ["k_short", "k_mid", "k_long"]
    db.close()
