"""Tests for Show Picture 231 tracking, MV/MZ XOR decryption, 4x2 face cropping, and portrait ranking."""

from __future__ import annotations

import io
import json
from pathlib import Path

from PIL import Image

from rpgv.assets.portraits import (
    crop_face_image,
    decrypt_mv_mz_image_bytes,
    extract_workspace_assets,
    is_excluded_picture_name,
)
from rpgv.config import WorkspaceConfig
from rpgv.db import ProjectDB
from rpgv.extract.common import extract_command_list


def _make_png_bytes(
    size: tuple[int, int] = (64, 64),
    color: tuple[int, int, int, int] = (200, 50, 80, 255),
    transparent_border: bool = False,
) -> bytes:
    img = Image.new("RGBA", size, (0, 0, 0, 0) if transparent_border else color)
    if transparent_border:
        for x in range(16, size[0] - 16):
            for y in range(10, size[1] - 10):
                img.putpixel((x, y), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_show_picture_231_associated_with_dialogue():
    cmds = [
        (231, [1, "alice_happy", 0, 0, 0, 0, 100, 100, 255, 0]),
        (101, ["Actor1", 0, 0, 2, "Alice"]),
        (401, ["おはよう！"]),
        (235, [1]),
        (101, ["", 0, 0, 2, "Narrator"]),
        (401, ["静かな朝だった。"]),
    ]
    lines = extract_command_list(
        cmds,
        scope_prefix="map:001:ev:1:pg:0",
        source_file="Map001.json",
        map_id=1,
        event_id=1,
        page_index=0,
        actor_names={},
    )
    assert len(lines) == 2
    assert lines[0].picture_name == "alice_happy"
    assert lines[1].picture_name == ""


def test_mv_mz_xor_decrypt_and_face_crop():
    png = _make_png_bytes((576, 288))
    hex_key = "00112233445566778899aabbccddeeff"
    key = bytes.fromhex(hex_key)
    header = b"RPGMV\x00\x00\x00\x00\x03\x01\x00\x00\x00\x00\x00"
    encrypted_body = bytes(b ^ key[i] for i, b in enumerate(png[:16])) + png[16:]
    decrypted = decrypt_mv_mz_image_bytes(header + encrypted_body, hex_key)
    assert decrypted == png

    # Create 4x2 sheet with distinct color in cell index 5 (col=1, row=1)
    sheet = Image.new("RGBA", (576, 288), (10, 10, 10, 255))
    cell = Image.new("RGBA", (144, 144), (255, 0, 128, 255))
    sheet.paste(cell, (144, 144))
    cropped = crop_face_image(sheet, 5)
    assert cropped.size == (144, 144)
    assert cropped.getpixel((72, 72)) == (255, 0, 128, 255)


def test_portrait_heuristic_filtering_and_encrypted_mv_extraction(tmp_path: Path):
    assert is_excluded_picture_name("BG_Castle")
    assert is_excluded_picture_name("window_frame")
    assert not is_excluded_picture_name("alice_stand_01")

    game_dir = tmp_path / "game"
    (game_dir / "data").mkdir(parents=True)
    (game_dir / "img" / "faces").mkdir(parents=True)
    (game_dir / "img" / "pictures").mkdir(parents=True)
    hex_key = "0123456789abcdef0123456789abcdef"
    (game_dir / "data" / "System.json").write_text(
        json.dumps({"gameTitle": "Test", "encryptionKey": hex_key}), encoding="utf-8"
    )

    # Encrypt face sheet as .rpgmvp to verify zero-tool transparent decryption
    face_png = _make_png_bytes((576, 288))
    key = bytes.fromhex(hex_key)
    header = b"RPGMV\x00\x00\x00\x00\x03\x01\x00\x00\x00\x00\x00"
    enc_face = header + bytes(b ^ key[i] for i, b in enumerate(face_png[:16])) + face_png[16:]
    (game_dir / "img" / "faces" / "Actor1.rpgmvp").write_bytes(enc_face)

    (game_dir / "img" / "pictures" / "alice_stand.png").write_bytes(
        _make_png_bytes((400, 600), transparent_border=True)
    )
    (game_dir / "img" / "pictures" / "bg_room.png").write_bytes(
        _make_png_bytes((816, 624), transparent_border=False)
    )

    ws = tmp_path / "ws"
    cfg = WorkspaceConfig(
        slug="test",
        game_dir=str(game_dir),
        engine="mv",
        data_dir=str(game_dir / "data"),
    )
    with ProjectDB(ws / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", face_key="Actor1:0", enabled=True)
        db.insert_lines([
            {
                "loc_key": "map:001:ev:1:pg:0:idx:0",
                "source_file": "Map001.json",
                "cmd_index": 0,
                "face_name": "Actor1",
                "face_index": 0,
                "picture_name": "alice_stand",
                "raw_text": "やあ",
                "clean_text": "やあ",
                "text_hash": "1111111111111111",
                "speaker_id": "alice",
                "status": "pending",
            },
            {
                "loc_key": "map:001:ev:1:pg:0:idx:2",
                "source_file": "Map001.json",
                "cmd_index": 2,
                "face_name": "Actor1",
                "face_index": 0,
                "picture_name": "bg_room",
                "raw_text": "ここは部屋だよ",
                "clean_text": "ここは部屋だよ",
                "text_hash": "2222222222222222",
                "speaker_id": "alice",
                "status": "pending",
            },
        ])
        stats = extract_workspace_assets(cfg, db, ws)
        assert stats["faces_extracted"] == 1
        assert stats["portraits_extracted"] == 1
        sp = db.get_speaker("alice")
        assert sp["portrait_path"].startswith("assets/")
        portraits = json.loads(sp["portraits_json"])
        assert len(portraits) == 2  # cropped face + alice_stand (bg_room excluded)
        assert all((ws / rel).exists() for rel in portraits)
