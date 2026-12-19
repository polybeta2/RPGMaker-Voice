"""Unit tests for Kaggle T4x2 controller, SQLite multi-worker shard leasing, CLI, MCP, and API routes."""

from __future__ import annotations

import io
import json
import subprocess
import tarfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from click.testing import CliRunner

from rpgv.cli import main as cli_main
from rpgv.cloud import kaggle_ctl
from rpgv.cloud.remote_batch import _filter_still_pending
from rpgv.config import WorkspaceConfig, save_workspace_config
from rpgv.db import ProjectDB


def _seed_workspace(tmp_path: Path, slug: str = "demo_game") -> tuple[Path, ProjectDB]:
    ws = tmp_path / slug
    ws.mkdir(parents=True, exist_ok=True)
    game_dir = tmp_path / "game"
    (game_dir / "data").mkdir(parents=True, exist_ok=True)
    save_workspace_config(
        WorkspaceConfig(
            slug=slug,
            game_dir=str(game_dir),
            engine="mv",
            data_dir=str(game_dir / "data"),
        ),
        ws / "workspace.json",
    )
    voices_dir = ws / "cast"
    voices_dir.mkdir(parents=True, exist_ok=True)
    ref_wav = voices_dir / "alice.wav"
    ref_wav.write_bytes(b"RIFF" + b"\x00" * 64)

    db = ProjectDB(ws / "project.db")
    db.init_schema()
    db.upsert_speaker(
        "alice",
        "Alice",
        role_tier="main",
        enabled=True,
        ref_audio_path="cast/alice.wav",
        voice_caption="bright young girl",
    )
    rows = []
    for i in range(6):
        rows.append(
            {
                "loc_key": f"map:001:ev:1:pg:0:idx:{i}",
                "source_file": "Map001.json",
                "cmd_index": i,
                "raw_text": f"テスト台詞 {i}",
                "clean_text": f"テスト台詞 {i}",
                "text_hash": f"h{i}",
                "speaker_id": "alice",
                "jp_text": f"テスト台詞 {i}",
                "jp_source": "native_jp",
                "tts_text": f"[happy]テスト台詞 {i}",
                "dedup_key": f"dk_{i:02d}",
                "status": "prepared",
            }
        )
    db.insert_lines(rows)
    for i in range(6):
        db.conn.execute(
            "UPDATE lines SET speaker_id='alice', jp_text=?, tts_text=?, dedup_key=?, status='prepared' WHERE loc_key=?",
            (f"テスト台詞 {i}", f"[happy]テスト台詞 {i}", f"dk_{i:02d}", f"map:001:ev:1:pg:0:idx:{i}"),
        )
    db.conn.commit()
    return ws, db


def test_sqlite_synth_leases_prevent_multi_worker_overlap(tmp_path: Path):
    ws, db = _seed_workspace(tmp_path)
    try:
        all_pending = db.get_pending_synth_groups(require_locked_voice=True)
        assert len(all_pending) == 6

        # Kaggle leases last 3 lines
        kaggle_keys = [g["dedup_key"] for g in all_pending[-3:]]
        claimed = db.claim_synth_leases(kaggle_keys, "kaggle:demo:1", ttl_minutes=60)
        assert set(claimed) == set(kaggle_keys)

        # Colab worker queries pending groups -> automatically skips Kaggle's 3 leased lines!
        colab_visible = db.get_pending_synth_groups(require_locked_voice=True, exclude_leased_for="colab:l4")
        assert len(colab_visible) == 3
        assert {g["dedup_key"] for g in colab_visible}.isdisjoint(set(kaggle_keys))

        # Live remote_batch filter ALSO skips leased keys
        live_filtered = _filter_still_pending(db, all_pending)
        assert len(live_filtered) == 3
        assert {g["dedup_key"] for g in live_filtered}.isdisjoint(set(kaggle_keys))

        # Second worker cannot steal active leases
        stolen = db.claim_synth_leases(kaggle_keys, "colab:a100", ttl_minutes=60)
        assert stolen == []

        # Active lease summary reports worker & count
        active = db.get_active_synth_leases()
        assert len(active) == 1
        assert active[0]["worker_id"] == "kaggle:demo:1"
        assert active[0]["leased_count"] == 3

        # Marking one key done automatically clears its lease
        db.mark_dedup_done(kaggle_keys[0], "alice/dk_03.ogg", 1200, "v5-Small-MF")
        active_after = db.get_active_synth_leases()
        assert active_after[0]["leased_count"] == 2

        # Releasing remaining leases returns the other 2 keys to pending pool
        rel = db.release_synth_leases(worker_id="kaggle:demo:1")
        assert rel == 2
        assert len(db.get_pending_synth_groups(require_locked_voice=True)) == 5
    finally:
        db.close()


def test_detect_kaggle_cli_parses_config(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/kaggle" if name == "kaggle" else None)

    def _fake_run(cmd, **kwargs):
        if "--version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="Kaggle CLI 2.2.5\n", stderr="")
        if cmd[1:3] == ["config", "view"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout="Configuration values from ~/.kaggle\n- username: testuser\n- auth_method: OAUTH\n",
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("subprocess.run", _fake_run)
    info = kaggle_ctl.detect_kaggle_cli()
    assert info["available"] is True
    assert info["ready"] is True
    assert info["username"] == "testuser"
    assert info["auth_method"] == "OAUTH"


def test_kaggle_submit_and_pull_roundtrip(tmp_path: Path, monkeypatch):
    ws, db = _seed_workspace(tmp_path)
    calls: list[list[str]] = []

    monkeypatch.setattr(
        kaggle_ctl,
        "detect_kaggle_cli",
        lambda: {
            "available": True,
            "ready": True,
            "username": "testuser",
            "auth_method": "OAUTH",
            "version": "Kaggle CLI 2.2.5",
            "kaggle_bin": "/usr/bin/kaggle",
            "error": "",
        },
    )

    def _fake_run_kaggle(args: list[str], *, timeout: int = 180, check: bool = True):
        calls.append(list(args))
        if args[:2] == ["datasets", "version"]:
            return subprocess.CompletedProcess(args, 1, stdout="", stderr="404 Not Found")
        if args[:2] == ["datasets", "create"]:
            # Verify dataset-metadata.json & shard_payload.json exist in staged folder
            p_idx = args.index("-p") + 1
            ds_dir = Path(args[p_idx])
            assert (ds_dir / "shard_payload.json").exists()
            assert (ds_dir / "voices.tar").exists()
            assert (ds_dir / "fast_runtime_patch.py").exists()
            assert (ds_dir / "remote_synth_chunk.py").exists()
            return subprocess.CompletedProcess(args, 0, stdout="Your private Dataset is being created.", stderr="")
        if args[:2] == ["datasets", "status"]:
            return subprocess.CompletedProcess(args, 0, stdout="ready\n", stderr="")
        if args[:2] == ["kernels", "push"]:
            p_idx = args.index("-p") + 1
            kn_dir = Path(args[p_idx])
            meta = json.loads((kn_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
            assert meta["is_private"] is True
            assert meta["enable_gpu"] is True
            assert "--accelerator" in args and "NvidiaTeslaT4" in args
            return subprocess.CompletedProcess(args, 0, stdout="Kernel version 1 successfully pushed.", stderr="")
        if args[:2] == ["kernels", "status"]:
            return subprocess.CompletedProcess(args, 0, stdout='has status "KernelWorkerStatus.COMPLETE"', stderr="")
        if args[:2] == ["kernels", "output"]:
            p_idx = args.index("-p") + 1
            out_dir = Path(args[p_idx])
            st = kaggle_ctl.load_kaggle_state(ws)
            assert st is not None
            dks = st["dedup_keys"]
            # Write synthetic kaggle_part_000.tar + kaggle_manifest.json
            results = [
                {"dedup_key": dk, "ok": True, "relpath": f"alice/{dk}.ogg", "duration_ms": 2345}
                for dk in dks
            ]
            rj = json.dumps(results).encode("utf-8")
            with tarfile.open(out_dir / "kaggle_part_000.tar", "w") as tf:
                ti = tarfile.TarInfo("results.json")
                ti.size = len(rj)
                tf.addfile(ti, io.BytesIO(rj))
                for dk in dks:
                    ogg = b"OggS" + dk.encode("utf-8")
                    oi = tarfile.TarInfo(f"alice/{dk}.ogg")
                    oi.size = len(ogg)
                    tf.addfile(oi, io.BytesIO(ogg))
            (out_dir / "kaggle_manifest.json").write_text(json.dumps({"ok": len(dks), "fail": 0}), encoding="utf-8")
            return subprocess.CompletedProcess(args, 0, stdout="Downloaded", stderr="")
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    monkeypatch.setattr(kaggle_ctl, "_run_kaggle", _fake_run_kaggle)

    try:
        sub = kaggle_ctl.submit_kaggle_shard(db, ws, slug="demo_game", shard_size=3, order="desc", log_fn=lambda _: None)
        assert sub["submitted"] is True
        assert sub["shard_size"] == 3
        assert sub["kernel_ref"] == "testuser/rpgv-synth-demo-game"
        assert len(db.get_active_synth_leases()) == 1
        assert len(db.get_pending_synth_groups(require_locked_voice=True)) == 3  # remaining 3 for Colab!

        st = kaggle_ctl.get_kaggle_job_status(ws, db=db)
        assert st["remote_status"] == "complete"

        pulled = kaggle_ctl.pull_kaggle_results(db, ws, log_fn=lambda _: None)
        assert pulled["succeeded"] == 3
        assert pulled["extracted_files"] == 3
        assert db.get_active_synth_leases() == []
        for dk in sub["dedup_keys"]:
            assert (ws / "audio" / "alice" / f"{dk}.ogg").exists()
        done_rows = db.conn.execute("SELECT COUNT(*) FROM lines WHERE status = 'done'").fetchone()[0]
        assert done_rows == 3
    finally:
        db.close()


def test_kaggle_submit_releases_leases_on_push_error(tmp_path: Path, monkeypatch):
    ws, db = _seed_workspace(tmp_path)
    monkeypatch.setattr(
        kaggle_ctl,
        "detect_kaggle_cli",
        lambda: {"available": True, "ready": True, "username": "testuser", "auth_method": "OAUTH", "version": "", "kaggle_bin": "kaggle", "error": ""},
    )

    def _fail_push(args: list[str], *, timeout: int = 180, check: bool = True):
        if args[:2] == ["datasets", "status"]:
            return subprocess.CompletedProcess(args, 0, stdout="ready", stderr="")
        if args[:2] == ["kernels", "push"]:
            raise RuntimeError("Kaggle push 500")
        return subprocess.CompletedProcess(args, 0, stdout="ok", stderr="")

    monkeypatch.setattr(kaggle_ctl, "_run_kaggle", _fail_push)

    try:
        with pytest.raises(RuntimeError, match="Kaggle push 500"):
            kaggle_ctl.submit_kaggle_shard(db, ws, slug="demo_game", shard_size=4, log_fn=lambda _: None)
        # Leases MUST be cleanly rolled back on push failure!
        assert db.get_active_synth_leases() == []
        assert len(db.get_pending_synth_groups(require_locked_voice=True)) == 6
    finally:
        db.close()


def test_cli_kaggle_status_and_release(tmp_path: Path, monkeypatch):
    ws, db = _seed_workspace(tmp_path)
    db.claim_synth_leases(["dk_00", "dk_01"], "kaggle:demo:test", ttl_minutes=60)
    db.close()

    monkeypatch.setattr("rpgv.config.WORKSPACES_DIR", tmp_path)
    monkeypatch.setattr("rpgv.cli.detect_kaggle_cli", lambda: {"available": True, "ready": True, "username": "u", "auth_method": "OAUTH", "version": "2.2.5", "kaggle_bin": "kaggle", "error": ""})

    runner = CliRunner()
    res = runner.invoke(cli_main, ["kaggle", "status", "demo_game"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["cli"]["ready"] is True
    assert data["job"]["active_leases"][0]["leased_count"] == 2

    rel = runner.invoke(cli_main, ["kaggle", "release", "demo_game"])
    assert rel.exit_code == 0, rel.output
    assert "Released 2" in rel.output


def test_mcp_and_server_api_kaggle_status(tmp_path: Path, monkeypatch):
    from starlette.testclient import TestClient

    from rpgv import mcp_server
    from rpgv.server.app import create_app

    ws, db = _seed_workspace(tmp_path)
    db.claim_synth_leases(["dk_00"], "kaggle:demo:api", ttl_minutes=60)
    db.close()

    fake_cli = {
        "available": True,
        "ready": True,
        "username": "u_api",
        "auth_method": "OAUTH",
        "version": "2.2.5",
        "kaggle_bin": "kaggle",
        "error": "",
    }
    monkeypatch.setattr("rpgv.mcp_server.detect_kaggle_cli", lambda: fake_cli)
    monkeypatch.setattr("rpgv.server.routes.detect_kaggle_cli", lambda: fake_cli)

    import asyncio

    mcp_res = json.loads(asyncio.run(mcp_server.cloud_control(action="kaggle_detect")))
    assert mcp_res["ok"] is True
    assert mcp_res["kaggle"]["username"] == "u_api"

    app = create_app(workspaces_root=tmp_path)
    with TestClient(app) as client:
        resp = client.get("/api/kaggle/status?slug=demo_game", headers={"X-RPGV-Token": app.state.auth_token})
        assert resp.status_code == 200
        body = resp.json()
        assert body["cli"]["ready"] is True
        assert body["job"]["active_leases"][0]["leased_count"] == 1


def test_cloud_director_bundle_export_import_with_reuse_and_gpu_emotions(tmp_path: Path):
    import gzip

    from rpgv.ai.scene_director import export_director_bundle, import_director_results

    ws, db = _seed_workspace(tmp_path)
    try:
        # Add a second duplicate page (pg=1) sharing the exact same lines to test 0-GPU beat projection!
        dup_rows = []
        for i in range(6):
            dup_rows.append(
                {
                    "loc_key": f"map:001:ev:1:pg:1:idx:{i}",
                    "source_file": "Map001.json",
                    "event_id": 1,
                    "page_index": 1,
                    "cmd_index": i,
                    "raw_text": f"テスト台詞 {i}",
                    "clean_text": f"テスト台詞 {i}",
                    "text_hash": f"hd{i}",
                    "speaker_id": "alice",
                    "jp_text": f"テスト台詞 {i}",
                    "jp_source": "native_jp",
                    "status": "pending",
                }
            )
        db.insert_lines(dup_rows)
        db.conn.execute("UPDATE lines SET event_id=1, page_index=0, style_caption='' WHERE loc_key LIKE 'map:001:ev:1:pg:0:%'")
        db.conn.execute("UPDATE lines SET speaker_id='alice', jp_text=clean_text, status='pending' WHERE loc_key LIKE 'map:001:ev:1:pg:1:%'")
        db.conn.commit()

        bundle_gz = ws / "director_payload.json.gz"
        reuse_gz = ws / ".director_reuse_map.json.gz"
        exp = export_director_bundle(db, bundle_gz, reuse_map_path=reuse_gz, include_emotion_lines=True)
        assert exp["canonical_scenes"] == 1
        assert exp["reused_scenes_planned"] == 1
        assert exp["emotion_lines"] == 12

        with gzip.open(bundle_gz, "rt", encoding="utf-8") as f:
            payload = json.load(f)
        sc = payload["canonical_scenes"][0]
        w0 = sc["windows"][0]
        lids = w0["line_ids"]

        # Simulate remote GPU director output part + quantized uint16 ModernBERT emotion probs
        out_dir = tmp_path / "remote_out"
        out_dir.mkdir()
        part_gz = out_dir / "director_part_g0_000.json.gz"
        with gzip.open(part_gz, "wt", encoding="utf-8") as f:
            json.dump(
                {
                    "schema_version": 1,
                    "model_used": "kaggle-slm:test",
                    "scenes": [
                        {
                            "scene_key": sc["scene_key"],
                            "source_file": sc["source_file"],
                            "event_id": sc["event_id"],
                            "page_index": sc["page_index"],
                            "windows": [
                                {
                                    "window_idx": 0,
                                    "alias_to_spk": w0["alias_to_spk"],
                                    "line_ids": lids,
                                    "raw_json": {
                                        "scene_mood": "明るく親密なやり取り",
                                        "beats": [
                                            {
                                                "start_line_id": min(lids),
                                                "end_line_id": max(lids),
                                                "why": "楽しい日常の会話",
                                                "mood_tag": "playful",
                                                "mood_ja": "楽しく軽やか",
                                                "speaker_moods": {
                                                    "S1": "明るく楽しそうに弾む声で"
                                                },
                                            }
                                        ],
                                    },
                                }
                            ],
                        }
                    ],
                    "emotion_labels": ["Angry", "Happy", "Neutral"],
                    "emotion_probs": {str(lid): [500, 9000, 500] for lid in lids},
                },
                f,
                ensure_ascii=False,
            )

        imp = import_director_results(
            db,
            out_dir,
            reuse_map_path=reuse_gz,
            run_local_fusion=True,
            overwrite_lines=True,
            skip_done=False,
        )
        assert imp["imported_scenes"] == 2
        assert imp["reused_scenes"] == 1
        assert imp["beats_created"] == 2
        assert imp["precomputed_emotion_lines"] == len(lids)
        assert imp["local_fusion"]["updated"] == 12
        beats = db.get_all_scene_beats()
        assert len(beats) == 2
    finally:
        db.close()


def test_kaggle_director_api_and_mcp_status(tmp_path: Path, monkeypatch):
    from starlette.testclient import TestClient

    from rpgv import mcp_server
    from rpgv.server.app import create_app

    ws, db = _seed_workspace(tmp_path)
    db.close()

    fake_cli = {
        "available": True,
        "ready": True,
        "username": "u_dir",
        "auth_method": "OAUTH",
        "version": "2.2.5",
        "kaggle_bin": "kaggle",
        "error": "",
    }
    monkeypatch.setattr("rpgv.mcp_server.detect_kaggle_cli", lambda: fake_cli)
    monkeypatch.setattr("rpgv.server.routes.detect_kaggle_cli", lambda: fake_cli)
    monkeypatch.setattr("rpgv.mcp_server.WORKSPACES_DIR", tmp_path)

    import asyncio

    mcp_res = json.loads(asyncio.run(mcp_server.cloud_control(action="kaggle_direct_status", slug="demo_game")))
    assert mcp_res["ok"] is True
    assert mcp_res["director"]["remote_status"] == "idle"

    app = create_app(workspaces_root=tmp_path)
    with TestClient(app) as client:
        resp = client.get("/api/kaggle/director/status?slug=demo_game", headers={"X-RPGV-Token": app.state.auth_token})
        assert resp.status_code == 200
        body = resp.json()
        assert body["cli"]["username"] == "u_dir"
        assert body["director"]["remote_status"] == "idle"
        assert "base_model" in body["default_model"]


def test_download_director_lora_and_release_url_fallback(tmp_path: Path, monkeypatch):
    import hashlib
    import httpx

    # Build a tiny fake LoRA tar.gz in memory
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for fname, payload in [
            ("adapter_config.json", b'{"base_model_name_or_path":"Qwen/Qwen3.5-4B"}'),
            ("adapter_model.safetensors", b"fake-weights"),
            ("director_meta.json", b'{"base_model":"Qwen/Qwen3.5-4B"}'),
        ]:
            ti = tarfile.TarInfo(fname)
            ti.size = len(payload)
            tf.addfile(ti, io.BytesIO(payload))
    raw_tgz = buf.getvalue()
    sha = hashlib.sha256(raw_tgz).hexdigest()

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def raise_for_status(self):
            return None

        def iter_bytes(self, chunk_size=1024):
            yield raw_tgz

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def stream(self, method, url):
            return _FakeResp()

    monkeypatch.setattr(httpx, "Client", _FakeClient)
    monkeypatch.setattr(kaggle_ctl, "MODELS_DIR", tmp_path)

    # Before local install, default resolves to GitHub Release URL
    base0, ref0 = kaggle_ctl.resolve_default_director_model()
    assert base0 == "Qwen/Qwen3.5-4B"
    assert ref0 == kaggle_ctl.DIRECTOR_RELEASE_ASSET_URL

    # Bad SHA256 must be rejected
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        kaggle_ctl.download_director_lora(tmp_path / "scene_director_lora", expected_sha256="0" * 64, log_fn=lambda _: None)

    # Good SHA256 installs cleanly & resolves locally thereafter
    res = kaggle_ctl.download_director_lora(tmp_path / "scene_director_lora", expected_sha256=sha, log_fn=lambda _: None)
    assert res["downloaded"] is True
    assert (tmp_path / "scene_director_lora" / "adapter_model.safetensors").exists()
    base1, ref1 = kaggle_ctl.resolve_default_director_model()
    assert base1 == "Qwen/Qwen3.5-4B"
    assert Path(ref1) == tmp_path / "scene_director_lora"


def test_kaggle_transient_error_and_lease_prefix_filter(tmp_path: Path, monkeypatch):
    ws, db = _seed_workspace(tmp_path)
    try:
        db.claim_synth_leases(["dk_00"], "kaggle:demo:1", ttl_minutes=60)
        db.claim_synth_leases(["dk_01"], "autodl:demo:1", ttl_minutes=60)
        kaggle_ctl.save_kaggle_state(
            ws,
            {"kernel_ref": "testuser/rpgv-synth-demo-game", "remote_status": "running", "dedup_keys": ["dk_00"]},
        )

        def _timeout_kaggle(args, **_kw):
            raise subprocess.TimeoutExpired(args, 30)

        monkeypatch.setattr(kaggle_ctl, "_run_kaggle", _timeout_kaggle)
        st = kaggle_ctl.get_kaggle_job_status(ws, db=db)
        assert st["remote_status"] == "transient_error"
        assert st["is_transient"] is True
        # Stored state must NOT be clobbered to terminal "error"
        assert kaggle_ctl.load_kaggle_state(ws)["remote_status"] == "running"
        # K7: lease list filtered to kaggle: prefix only
        assert [row["worker_id"] for row in st["active_leases"]] == ["kaggle:demo:1"]
    finally:
        db.close()



