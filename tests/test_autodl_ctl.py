"""Unit tests for AutoDL / SSH GPU controller, CLI, REST API, and secret hygiene."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import pytest
from click.testing import CliRunner
from starlette.testclient import TestClient

from rpgv.cli import main as cli_main
from rpgv.cloud.autodl_ctl import (
    _import_part_tar,
    _save_autodl_state,
    detect_ssh_backend,
    get_autodl_job_status,
    parse_ssh_command,
    recommend_autodl_profile,
)
from rpgv.db import ProjectDB
from rpgv.server.app import create_app


def test_parse_ssh_command_variants():
    assert parse_ssh_command("ssh -p 12345 root@connect.example.seetacloud.com") == (
        "connect.example.seetacloud.com",
        12345,
        "root",
    )
    assert parse_ssh_command("ubuntu@10.0.0.5 -p 2222") == ("10.0.0.5", 2222, "ubuntu")
    assert parse_ssh_command("192.168.1.9:2200") == ("192.168.1.9", 2200, "root")
    assert parse_ssh_command(host="gpu.local", port=2202, user="dev") == ("gpu.local", 2202, "dev")

    with pytest.raises(ValueError):
        parse_ssh_command("")
    with pytest.raises(ValueError):
        parse_ssh_command(host="gpu.local", port=99999)


def test_recommend_autodl_profile():
    p4090 = recommend_autodl_profile(24564, "NVIDIA GeForce RTX 4090")
    assert p4090["instances_per_gpu"] == 4
    assert p4090["max_batch"] == 12
    assert p4090["est_rtf"] >= 115.0

    p5090 = recommend_autodl_profile(32607, "NVIDIA GeForce RTX 5090")
    assert p5090["est_rtf"] > p4090["est_rtf"]

    p12 = recommend_autodl_profile(12288, "NVIDIA GeForce RTX 3080 Ti")
    assert p12["instances_per_gpu"] == 2
    assert p12["max_batch"] == 10

    p80 = recommend_autodl_profile(81920, "NVIDIA A100-SXM4-80GB")
    assert p80["instances_per_gpu"] == 4
    assert p80["max_batch"] == 16


def test_state_strips_secrets_and_imports_part_tar(tmp_path: Path):
    ws = tmp_path / "ws_demo"
    ws.mkdir()
    _save_autodl_state(
        ws,
        {
            "worker_id": "autodl:demo:12345",
            "host": "connect.demo.seetacloud.com",
            "port": 12345,
            "password": "SUPER_SECRET_PASSWORD",
            "hf_token": "hf_secret_123",
            "phase": "running",
            "shard_size": 2,
        },
    )
    raw = (ws / "autodl_state.json").read_text(encoding="utf-8")
    assert "SUPER_SECRET_PASSWORD" not in raw
    assert "hf_secret_123" not in raw

    db = ProjectDB(ws / "project.db")
    db.init_schema()
    try:
        db.upsert_speaker("alice", "Alice", enabled=True)
        db.insert_lines([
            {
                "loc_key": "Map001::ev=1::pg=0::cmd=0",
                "source_file": "Map001.json",
                "map_id": 1,
                "event_id": 1,
                "page_index": 0,
                "cmd_index": 0,
                "raw_text": "こんにちは",
                "clean_text": "こんにちは",
                "text_hash": "0123456789abcdef",
                "status": "prepared",
            }
        ])
        db.conn.execute(
            "UPDATE lines SET speaker_id='alice', jp_text='こんにちは', tts_text='こんにちは', dedup_key='dk_001'"
        )
        db.conn.commit()
        db.claim_synth_leases(["dk_001"], "autodl:demo:12345")

        st = get_autodl_job_status(ws, db=db)
        assert st["active"] is True
        assert len(st["active_leases"]) == 1

        # Build a mock autodl_part_0000.tar
        ogg_src = tmp_path / "dk_001.ogg"
        ogg_src.write_bytes(b"OggS_mock_audio_payload")
        res_json = tmp_path / "results.json"
        res_json.write_text(
            json.dumps([{"dedup_key": "dk_001", "ok": True, "relpath": "alice/dk_001.ogg", "duration_ms": 2345}]),
            encoding="utf-8",
        )
        part_tar = tmp_path / "autodl_part_0000.tar"
        with tarfile.open(part_tar, "w") as tf:
            tf.add(res_json, arcname="results.json")
            tf.add(ogg_src, arcname="alice/dk_001.ogg")

        ok_n, fail_n, ms_n = _import_part_tar(db, ws / "audio", part_tar)
        assert (ok_n, fail_n, ms_n) == (1, 0, 2345)
        assert (ws / "audio" / "alice" / "dk_001.ogg").read_bytes() == b"OggS_mock_audio_payload"
        row = db.conn.execute("SELECT status, audio_relpath, duration_ms FROM lines WHERE dedup_key='dk_001'").fetchone()
        assert row["status"] == "done"
        assert row["audio_relpath"] == "alice/dk_001.ogg"
        assert row["duration_ms"] == 2345
        assert db.get_active_synth_leases() == []
    finally:
        db.close()


def test_autodl_cli_and_api_routes(tmp_path: Path):
    runner = CliRunner()
    res = runner.invoke(cli_main, ["autodl", "--help"])
    assert res.exit_code == 0
    for sub in ("probe", "status", "synth", "stop"):
        assert sub in res.output

    app = create_app(workspaces_root=tmp_path, env_path=tmp_path / ".env")
    with TestClient(app) as client:
        r = client.get("/api/autodl/status", headers={"X-RPGV-Token": app.state.auth_token})
        assert r.status_code == 200
        body = r.json()
        assert "ssh" in body
        assert body["ssh"]["available"] == detect_ssh_backend()["available"]


def test_autodl_import_rejects_traversal_and_dedups_replays(tmp_path: Path):
    ws = tmp_path / "ws_sec"
    ws.mkdir()
    db = ProjectDB(ws / "project.db")
    db.init_schema()
    try:
        db.upsert_speaker("alice", "Alice", enabled=True)
        db.insert_lines([
            {
                "loc_key": "Map001::ev=1::pg=0::cmd=0",
                "source_file": "Map001.json",
                "map_id": 1,
                "event_id": 1,
                "page_index": 0,
                "cmd_index": 0,
                "raw_text": "こんにちは",
                "clean_text": "こんにちは",
                "text_hash": "0123456789abcdef",
                "status": "prepared",
            }
        ])
        db.conn.execute(
            "UPDATE lines SET speaker_id='alice', jp_text='こんにちは', tts_text='こんにちは', dedup_key='dk_001'"
        )
        db.conn.commit()
        db.claim_synth_leases(["dk_001"], "autodl:job1")

        # Traversal tar must fail before creating files outside audio_root
        import io as _io
        bad_tar = tmp_path / "bad.tar"
        with tarfile.open(bad_tar, "w") as tf:
            rj = json.dumps([{"dedup_key": "dk_001", "ok": True, "relpath": "../evil.ogg", "duration_ms": 100}]).encode("utf-8")
            ti = tarfile.TarInfo("results.json")
            ti.size = len(rj)
            tf.addfile(ti, _io.BytesIO(rj))
            ogg = b"OggS"
            oi = tarfile.TarInfo("../evil.ogg")
            oi.size = len(ogg)
            tf.addfile(oi, _io.BytesIO(ogg))
        with pytest.raises(ValueError):
            _import_part_tar(db, ws / "audio", bad_tar, worker_id="autodl:job1")
        assert not (ws / "evil.ogg").exists()

        # Valid tar imported twice must count ok=1 first, then ok=0 on replay (A7)
        good_tar = tmp_path / "good.tar"
        with tarfile.open(good_tar, "w") as tf:
            rj = json.dumps([{"dedup_key": "dk_001", "ok": True, "relpath": "alice/dk_001.ogg", "duration_ms": 500}]).encode("utf-8")
            ti = tarfile.TarInfo("results.json")
            ti.size = len(rj)
            tf.addfile(ti, _io.BytesIO(rj))
            ogg = b"OggS_ok"
            oi = tarfile.TarInfo("alice/dk_001.ogg")
            oi.size = len(ogg)
            tf.addfile(oi, _io.BytesIO(ogg))
        assert _import_part_tar(db, ws / "audio", good_tar, worker_id="autodl:job1") == (1, 0, 500)
        assert _import_part_tar(db, ws / "audio", good_tar, worker_id="autodl:job1") == (0, 0, 0)
    finally:
        db.close()


def test_autodl_stop_refuses_missing_credentials(tmp_path: Path):
    from rpgv.cloud.autodl_ctl import stop_autodl_worker

    ws = tmp_path / "ws_stop"
    ws.mkdir()
    res = stop_autodl_worker(ws, host="", port=22, user="", password="")
    assert res["ok"] is False
    assert res["remote_killed"] is False
    assert res["leases_released"] == 0
