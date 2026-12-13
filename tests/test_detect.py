import json
from pathlib import Path
from rpgv.detect import detect_game


def test_detect_mv(tmp_path: Path):
    (tmp_path / "www" / "data").mkdir(parents=True)
    (tmp_path / "www" / "js").mkdir(parents=True)
    (tmp_path / "www" / "audio").mkdir(parents=True)
    (tmp_path / "www" / "data" / "System.json").write_text(json.dumps({"gameTitle": "Test"}), encoding="utf-8")
    (tmp_path / "www" / "js" / "rpg_core.js").write_text("// mv", encoding="utf-8")
    det = detect_game(tmp_path)
    assert det.engine == "mv"
    assert det.encrypted is False
    assert det.data_dir == tmp_path / "www" / "data"
    assert det.audio_dir == tmp_path / "www" / "audio"


def test_detect_mz(tmp_path: Path):
    (tmp_path / "data").mkdir(parents=True)
    (tmp_path / "js").mkdir(parents=True)
    (tmp_path / "audio").mkdir(parents=True)
    (tmp_path / "data" / "System.json").write_text(json.dumps({"advanced": {}}), encoding="utf-8")
    (tmp_path / "js" / "rmmz_core.js").write_text("// mz", encoding="utf-8")
    det = detect_game(tmp_path)
    assert det.engine == "mz"
    assert det.data_dir == tmp_path / "data"


def test_detect_vxace_unpacked_with_mtool(tmp_path: Path):
    (tmp_path / "Data" / "Map").mkdir(parents=True)
    (tmp_path / "Audio").mkdir(parents=True)
    (tmp_path / "Data" / "Map" / "Map001.rvdata2").write_bytes(b"\x04\x08")
    (tmp_path / "demo_translated.json").write_text("{}", encoding="utf-8")
    (tmp_path / "补丁" / "其他语言" / "jp" / "Data").mkdir(parents=True)
    det = detect_game(tmp_path)
    assert det.engine == "vxace"
    assert det.encrypted is False
    assert det.mtool_json == tmp_path / "demo_translated.json"
    assert det.jp_source_dir == tmp_path / "补丁" / "其他语言" / "jp"


def test_detect_vxace_encrypted_archive(tmp_path: Path):
    (tmp_path / "Game.rgss3a").write_bytes(b"RGSSAD\x00\x03")
    det = detect_game(tmp_path)
    assert det.engine == "vxace"
    assert det.encrypted is True
    assert det.archive_path == tmp_path / "Game.rgss3a"
