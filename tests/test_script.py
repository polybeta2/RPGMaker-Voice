import json
from pathlib import Path
from rpgv.db import ProjectDB
from rpgv.script.speaker import detect_speaker_from_line, build_cast_file
from rpgv.script.jp_resolver import is_japanese_text, resolve_japanese
from rpgv.script.chunks import validate_irodori_tags, export_ai_chunks, import_ai_chunks, compute_dedup_key


def test_speaker_detection_patterns():
    sid, name, body = detect_speaker_from_line("", 'Slime\n"No! Stop!"', "", 0)
    assert sid == "slime"
    assert name == "Slime"
    assert body == '"No! Stop!"'

    sid2, name2, body2 = detect_speaker_from_line("", "【アリス】\n「行くわよ！」", "Actor1", 0)
    assert name2 == "アリス"
    assert body2 == "「行くわよ！」"

    sid3, _, body3 = detect_speaker_from_line("", "何でもない会話", "Monster_02", 3)
    assert sid3.startswith("face_")
    assert body3 == "何でもない会話"

    # Unknown speaker ？？？ with quote
    sid4, name4, body4 = detect_speaker_from_line("", "？？？\n「打到啦ーーー!!", "", 0)
    assert sid4 == "unknown_speaker"
    assert name4 == "？？？"
    assert body4 == "「打到啦ーーー!!"

    # Picture portrait fallback on quoted line
    sid5, name5, _ = detect_speaker_from_line("", "「よろしくね！」", "", 0, picture_name="01_siri_happy")
    assert sid5 == "pic_01_siri"
    assert name5 == "Pic:01_siri"

    # Unnamed quoted NPC clustered per (map_id, event_id)
    sid6, name6, _ = detect_speaker_from_line("", "「欢迎来旅店。", "", 0, map_id=14, event_id=1)
    assert sid6 == "npc_m014_e1"
    assert "Map014" in name6


def test_irodori_tag_validation():
    assert validate_irodori_tags("[soft breathy giggle]ねえ、<whisper>秘密だよ</whisper>。") == []
    assert validate_irodori_tags("<whisper>unclosed") != []
    assert validate_irodori_tags("<invalid>bad</invalid>") != []
    assert validate_irodori_tags(r"\C[2]残った制御文字") != []


def test_mtool_reverse_lookup_and_chunk_roundtrip(tmp_path: Path):
    db = ProjectDB(tmp_path / "project.db")
    db.init_schema()
    db.upsert_speaker("alice", "アリス", enabled=True)
    db.insert_lines([
        {
            "loc_key": "map:001:ev:1:pg:0:idx:0",
            "source_file": "Map001.rvdata2",
            "map_id": 1, "event_id": 1, "page_index": 0, "cmd_index": 0,
            "face_name": "Alice", "face_index": 0, "raw_speaker": "アリス",
            "raw_text": "这是自由拥抱。", "clean_text": "这是自由拥抱。",
            "text_hash": "aaaabbbbccccdddd", "speaker_id": "alice", "status": "pending",
        },
        {
            "loc_key": "map:001:ev:1:pg:0:idx:2",
            "source_file": "Map001.rvdata2",
            "map_id": 1, "event_id": 1, "page_index": 0, "cmd_index": 2,
            "face_name": "Alice", "face_index": 0, "raw_speaker": "アリス",
            "raw_text": "No! Stop!", "clean_text": "No! Stop!",
            "text_hash": "1111222233334444", "speaker_id": "alice", "status": "pending",
        },
    ])

    mtool = tmp_path / "test_translated.json"
    mtool.write_text(
        json.dumps(
            {
                "これはフリーハグです。": "这是自由拥抱。",
                "だから、お前にこの剣をやる": "所以，我要给你这把剑",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    stats = resolve_japanese(db, mtool_json=mtool)
    assert stats["reverse_dict"] == 1
    assert stats["unresolved"] == 1
    from rpgv.script.jp_resolver import _build_mtool_reverse_dict, _lookup_mtool
    rev = _build_mtool_reverse_dict(mtool)
    assert _lookup_mtool("【爱丽丝】\n所以，我要给你这把剑――", rev) == "だから、お前にこの剣をやる――"
    assert is_japanese_text("これはフリーハグです。") is True
    assert is_japanese_text("这是自由拥抱。") is False
    # Chinese text with borrowed katakana ー or ・ must NOT be misclassified as Japanese
    assert is_japanese_text("【士兵】\n救救我啊ー！") is False
    assert is_japanese_text("【圣・伊莉娅王】\n你好。") is False

    cast_path = tmp_path / "cast" / "cast.json"
    n_cast = build_cast_file(db, cast_path)
    assert n_cast >= 1
    assert cast_path.exists()

    chunks_in = tmp_path / "chunks_in"
    chunks_out = tmp_path / "chunks_out"
    chunks_out.mkdir()
    files = export_ai_chunks(db, chunks_in, chunk_size=10, only_missing_jp=True)
    assert len(files) == 1

    rows = [json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    rows[0]["jp_text"] = "やめてっ！"
    rows[0]["style_caption"] = "焦って必死に叫ぶ"
    rows[0]["tts_text"] = "<forceful>やめてっ！</forceful>"
    (chunks_out / "chunk_0001.jsonl").write_text(json.dumps(rows[0], ensure_ascii=False) + "\n", encoding="utf-8")

    imp = import_ai_chunks(db, chunks_out)
    assert imp["imported"] == 1
    assert imp["errors"] == 0
    dk = compute_dedup_key("alice", "<forceful>やめてっ！</forceful>", "焦って必死に叫ぶ")
    assert len(dk) == 16
    db.close()
