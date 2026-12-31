"""End-to-end tests for High-Speed Colab Web Bridge (Multi-Tunnel HTTP/2, Chunked Upload, Range Resume, Browser-Drop)."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import socket
import struct
import tarfile
import threading
import time
import wave

from click.testing import CliRunner
import httpx
import pytest
from starlette.testclient import TestClient

_BRIDGE_PATH = Path(__file__).resolve().parents[1] / "colab" / "colab_web_bridge.py"
_BRIDGE_SPEC = importlib.util.spec_from_file_location("colab_web_bridge", _BRIDGE_PATH)
assert _BRIDGE_SPEC is not None and _BRIDGE_SPEC.loader is not None
_BRIDGE_MOD = importlib.util.module_from_spec(_BRIDGE_SPEC)
_BRIDGE_SPEC.loader.exec_module(_BRIDGE_MOD)
BridgeState = _BRIDGE_MOD.BridgeState
create_bridge_server = _BRIDGE_MOD.create_bridge_server
from rpgv.cli import main as cli_main
from rpgv.cloud.colab_web_ctl import (
    MultiTunnelPool,
    _import_part_tar,
    download_part_resumable,
    export_colab_web_drive,
    generate_colab_web_cell,
    get_colab_web_job_status,
    import_colab_web_bundle,
    parse_tunnel_urls,
    probe_colab_web,
    run_colab_web_synthesis,
    stop_colab_web_worker,
    upload_file_chunked,
)
from rpgv.config import WorkspaceConfig, save_workspace_config
from rpgv.db import ProjectDB
from rpgv.server.app import create_app


def _write_dummy_wav(path: Path, seconds: float = 0.25, rate: int = 48000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nframes = int(seconds * rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(struct.pack("<h", 1200) * nframes)


def _pick_dead_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_mock_launcher(fail_first: bool = False):
    """Returns a worker_launcher for BridgeState that produces a valid part_00000.tar immediately in a thread."""

    def _launch(state: BridgeState, params: dict) -> dict:
        job_id = str(params["job_id"])
        items = list(params["payload"]["items"])

        def _run() -> None:
            results = []
            files: list[tuple[str, bytes]] = []
            for idx, it in enumerate(items):
                dk = str(it["dedup_key"])
                sid = str(it["speaker_id"])
                rel = f"{sid}/{dk}.ogg"
                if fail_first and idx == 0:
                    results.append({"dedup_key": dk, "ok": False, "error": "simulated_fail"})
                else:
                    results.append(
                        {"dedup_key": dk, "ok": True, "relpath": rel, "duration_ms": 1400, "model": "v5-Small-MF"}
                    )
                    files.append((rel, b"OggS" + bytes(f"fake_audio_{dk}", "utf-8") * 40))

            part_path = state.parts_dir / "part_00000.tar"
            tmp_path = state.parts_dir / "part_00000.tar.tmp"
            with tarfile.open(tmp_path, "w") as tf:
                rb = json.dumps(results).encode("utf-8")
                ti = tarfile.TarInfo("results.json")
                ti.size = len(rb)
                tf.addfile(ti, io.BytesIO(rb))
                for rel, data in files:
                    fi = tarfile.TarInfo(rel)
                    fi.size = len(data)
                    tf.addfile(fi, io.BytesIO(data))
            sha = hashlib.sha256(tmp_path.read_bytes()).hexdigest()
            Path(str(part_path) + ".sha256").write_text(sha, encoding="utf-8")
            tmp_path.replace(part_path)

            prog = {
                "state": "done",
                "job_id": job_id,
                "done": len(items),
                "ok": sum(1 for r in results if r["ok"]),
                "fail": sum(1 for r in results if not r["ok"]),
                "total": len(items),
                "rate_lps": 35.0,
                "rtf": 140.0,
                "error": None,
            }
            (state.jobs_dir / "progress.json").write_text(json.dumps(prog), encoding="utf-8")

        t = threading.Thread(target=_run, daemon=True)
        state._worker_thread = t
        t.start()
        return {"ok": True, "job_id": job_id, "total": len(items)}

    return _launch


def _make_workspace(tmp_path: Path, slug: str = "demo_cw") -> tuple[Path, ProjectDB]:
    ws = tmp_path / "workspaces" / slug
    ws.mkdir(parents=True, exist_ok=True)
    save_workspace_config(
        WorkspaceConfig(
            slug=slug,
            game_dir=str(tmp_path / "game"),
            engine="vxace",
            data_dir=str(tmp_path / "game" / "Data"),
            audio_dir=str(tmp_path / "game" / "Audio"),
        ),
        ws / "workspace.json",
    )
    ref_a = ws / "cast" / "spk_a.wav"
    ref_b = ws / "cast" / "spk_b.wav"
    _write_dummy_wav(ref_a)
    _write_dummy_wav(ref_b)

    db = ProjectDB(ws / "project.db")
    db.init_schema()
    db.upsert_speaker("spk_a", "Alice", enabled=True, ref_audio_path="cast/spk_a.wav")
    db.upsert_speaker("spk_b", "Bob", enabled=True, ref_audio_path="cast/spk_b.wav")
    db.insert_lines(
        [
            {
                "loc_key": f"map:001:ev:1:pg:0:idx:{i}",
                "source_file": "Map001.rvdata2",
                "map_id": 1,
                "event_id": 1,
                "page_index": 0,
                "cmd_index": i,
                "face_name": "Actor1",
                "face_index": 0,
                "raw_speaker": "Alice" if i < 2 else "Bob",
                "raw_text": f"台词{i}",
                "clean_text": f"台词{i}",
                "text_hash": f"h{i:015d}",
                "alt_text_hash": "",
                "speaker_id": "spk_a" if i < 2 else "spk_b",
                "jp_text": f"テスト台詞{i}",
                "jp_source": "native",
                "style_caption": "calm",
                "tts_text": f"テスト台詞{i}",
                "dedup_key": f"dk_{i:04d}",
                "status": "prepared",
            }
            for i in range(3)
        ]
    )
    return ws, db


def test_parse_tunnel_urls_and_cell_generation():
    urls = parse_tunnel_urls("https://a.trycloudflare.com/, https://b.trycloudflare.com \n http://127.0.0.1:8780/")
    assert urls == [
        "https://a.trycloudflare.com",
        "https://b.trycloudflare.com",
        "http://127.0.0.1:8780",
    ]
    with pytest.raises(ValueError):
        parse_tunnel_urls("http://insecure.example.com")
    with pytest.raises(ValueError):
        parse_tunnel_urls("")

    cell = generate_colab_web_cell(tunnels=3, protocol="http2")
    assert "--tunnels', '3'" in cell
    assert "--protocol', 'http2'" in cell
    assert "colab_web_bridge.py" in cell
    assert "hf_" not in cell


def test_bridge_auth_chunked_upload_and_multitunnel_failover(tmp_path: Path):
    token = "test_secret_token_1234567890"
    work_dir = tmp_path / "bridge"
    # Spin up 2 live bridge servers sharing the same work_dir (simulating 2 parallel tunnels) + 1 dead tunnel
    httpd1, state1 = create_bridge_server(work_dir, token, gpu_info={"gpu": "NVIDIA A100-SXM4-40GB", "vram_mib": 40960, "instances": 2, "max_batch": 20, "concurrency": 64})
    httpd2, _ = create_bridge_server(work_dir, token, gpu_info=state1.gpu_info)
    t1 = threading.Thread(target=httpd1.serve_forever, daemon=True)
    t2 = threading.Thread(target=httpd2.serve_forever, daemon=True)
    t1.start()
    t2.start()
    try:
        u1 = f"http://127.0.0.1:{httpd1.server_address[1]}"
        u2 = f"http://127.0.0.1:{httpd2.server_address[1]}"
        dead = f"http://127.0.0.1:{_pick_dead_port()}"

        # 1. Auth enforced
        with httpx.Client(trust_env=False) as c:
            assert c.get(f"{u1}/health").status_code == 401
            assert c.get(f"{u1}/health", headers={"Authorization": "Bearer wrong"}).status_code == 401
            assert c.get(f"{u1}/health", headers={"Authorization": f"Bearer {token}"}).status_code == 200

            # 2. Corrupt chunk SHA256 rejected with 400
            bad_put = c.put(
                f"{u1}/upload/up_badchk/0",
                content=b"hello",
                headers={"Authorization": f"Bearer {token}", "X-Chunk-SHA256": "0" * 64},
            )
            assert bad_put.status_code == 400

        # 3. Probe across [dead, u1, u2] reports 2/3 healthy
        pr = probe_colab_web(urls=[dead, u1, u2], token=token)
        assert pr["ok"] is True
        assert pr["healthy_tunnels"] == 2
        assert pr["total_tunnels"] == 3
        assert pr["gpu"] == "NVIDIA A100-SXM4-40GB"

        # 4. Multi-chunk upload (4 KiB chunks) fails over past dead tunnel & commits cleanly
        wav_src = tmp_path / "spk_demo_abcdef123456.wav"
        _write_dummy_wav(wav_src, seconds=0.4)  # ~38 KiB -> 10 chunks at 4 KiB
        voices_tar = tmp_path / "voices_opus.tar"
        with tarfile.open(voices_tar, "w") as tf:
            tf.add(wav_src, arcname=wav_src.name)

        pool = MultiTunnelPool([dead, u1, u2], token)
        res = upload_file_chunked(pool, voices_tar, purpose="voices_opus", chunk_bytes=4096)
        assert res["ok"] is True
        assert res["decoded"] == 1
        assert "spk_demo_abcdef123456" in state1.list_cached_voice_keys()
    finally:
        httpd1.shutdown()
        httpd2.shutdown()


def test_range_resumable_download_and_safe_tar_import(tmp_path: Path):
    token = "range_token_0011223344"
    work_dir = tmp_path / "bridge_range"
    httpd, state = create_bridge_server(work_dir, token)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{httpd.server_address[1]}"
        part_path = state.parts_dir / "part_00000.tar"
        with tarfile.open(part_path, "w") as tf:
            rb = json.dumps([{"dedup_key": "dk_0000", "ok": True, "relpath": "spk_a/dk_0000.ogg", "duration_ms": 900}]).encode("utf-8")
            ti = tarfile.TarInfo("results.json")
            ti.size = len(rb)
            tf.addfile(ti, io.BytesIO(rb))
            ogg_data = b"OggS" + (b"0123456789abcdef" * 2048)
            fi = tarfile.TarInfo("spk_a/dk_0000.ogg")
            fi.size = len(ogg_data)
            tf.addfile(fi, io.BytesIO(ogg_data))
        full_bytes = part_path.read_bytes()
        expected_sha = hashlib.sha256(full_bytes).hexdigest()
        Path(str(part_path) + ".sha256").write_text(expected_sha, encoding="utf-8")

        # Pre-seed half-downloaded partial temp file to prove HTTP 206 Range resume works
        dest = tmp_path / "dl" / "part_00000.tar"
        dest.parent.mkdir(parents=True, exist_ok=True)
        half = len(full_bytes) // 2
        dest.with_suffix(".tar.part.tmp").write_bytes(full_bytes[:half])

        pool = MultiTunnelPool([url], token)
        out = download_part_resumable(pool, "part_00000.tar", dest, expected_sha256=expected_sha)
        assert out.read_bytes() == full_bytes

        # Hostile traversal tar must be rejected before writing outside audio/
        ws, db = _make_workspace(tmp_path)
        try:
            evil_tar = tmp_path / "evil.tar"
            with tarfile.open(evil_tar, "w") as tf:
                rb = b"[]"
                ti = tarfile.TarInfo("results.json")
                ti.size = len(rb)
                tf.addfile(ti, io.BytesIO(rb))
                ei = tarfile.TarInfo("../../pwned.ogg")
                ei.size = 4
                tf.addfile(ei, io.BytesIO(b"evil"))
            with pytest.raises(ValueError, match="Unsafe tar member path"):
                _import_part_tar(db, ws, evil_tar, worker_id="colab_web:test")
            assert not (tmp_path / "pwned.ogg").exists()
        finally:
            db.close()
    finally:
        httpd.shutdown()


def test_end_to_end_synth_tunnel_and_voice_cache_dedup(tmp_path: Path):
    token = "e2e_token_abcdef1234"
    ws, db = _make_workspace(tmp_path)
    httpd, state = create_bridge_server(tmp_path / "bridge_e2e", token, worker_launcher=_make_mock_launcher())
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{httpd.server_address[1]}"
        res = run_colab_web_synthesis(
            db,
            ws,
            urls=[url],
            token=token,
            upload_mode="tunnel",
            chunk_bytes=8192,
            poll_interval_sec=0.1,
        )
        assert res["ok"] is True
        assert res["imported_ok"] == 3
        assert res["imported_fail"] == 0
        assert (ws / "audio" / "spk_a" / "dk_0000.ogg").exists()
        assert (ws / "audio" / "spk_b" / "dk_0002.ogg").exists()

        # Verify token is NEVER persisted in state file and 0 leases remain
        st_raw = (ws / ".colab_web_state.json").read_text(encoding="utf-8")
        assert token not in st_raw
        st = get_colab_web_job_status(ws, db=db)
        assert st["active_leases"] == 0
        assert st["state"] == "completed"

        # Second run with a new line for spk_a should reuse cached remote voice (0 voices re-encoded)
        db.insert_lines(
            [
                {
                    "loc_key": "map:001:ev:1:pg:0:idx:99",
                    "source_file": "Map001.rvdata2",
                    "map_id": 1,
                    "event_id": 1,
                    "page_index": 0,
                    "cmd_index": 99,
                    "face_name": "Actor1",
                    "face_index": 0,
                    "raw_speaker": "Alice",
                    "raw_text": "台词99",
                    "clean_text": "台词99",
                    "text_hash": "h000000000000099",
                    "alt_text_hash": "",
                    "speaker_id": "spk_a",
                    "jp_text": "テスト台詞99",
                    "jp_source": "native",
                    "style_caption": "calm",
                    "tts_text": "テスト台詞99",
                    "dedup_key": "dk_0099",
                    "status": "prepared",
                }
            ]
        )
        logs: list[str] = []
        res2 = run_colab_web_synthesis(
            db,
            ws,
            urls=[url],
            token=token,
            upload_mode="tunnel",
            poll_interval_sec=0.1,
            log_fn=logs.append,
        )
        assert res2["ok"] is True
        assert res2["imported_ok"] == 1
        assert any("already cached on Colab" in m for m in logs)
    finally:
        httpd.shutdown()
        db.close()


def test_end_to_end_browser_drop_mode(tmp_path: Path):
    token = "drop_token_9876543210"
    ws, db = _make_workspace(tmp_path, slug="demo_drop")
    drop_dir = tmp_path / "colab_rpgv_drop"
    httpd, _ = create_bridge_server(
        tmp_path / "bridge_drop",
        token,
        browser_drop_dir=drop_dir,
        worker_launcher=_make_mock_launcher(),
    )
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()

    # Background thread simulates the user dragging the packed .tar into Colab's /content/rpgv_drop/
    stop_watch = threading.Event()

    def _simulate_user_drag() -> None:
        while not stop_watch.is_set():
            st = get_colab_web_job_status(ws)
            bp = st.get("drop_bundle_path") or ""
            if bp and Path(bp).exists():
                dst = drop_dir / Path(bp).name
                if not dst.exists():
                    shutil.copyfile(bp, dst)
                return
            time.sleep(0.05)

    drag_thread = threading.Thread(target=_simulate_user_drag, daemon=True)
    drag_thread.start()
    try:
        url = f"http://127.0.0.1:{httpd.server_address[1]}"
        res = run_colab_web_synthesis(
            db,
            ws,
            urls=[url],
            token=token,
            upload_mode="browser-drop",
            poll_interval_sec=0.1,
            browser_drop_timeout_sec=15.0,
        )
        assert res["ok"] is True
        assert res["imported_ok"] == 3
        assert (ws / "audio" / "spk_a" / "dk_0000.ogg").exists()
    finally:
        stop_watch.set()
        drag_thread.join(timeout=2.0)
        httpd.shutdown()
        db.close()


def test_stop_verified_kill_first_and_lease_release_on_failure(tmp_path: Path):
    ws, db = _make_workspace(tmp_path, slug="demo_stop")
    try:
        # Claim leases manually
        db.claim_synth_leases(["dk_0000", "dk_0001"], "colab_web:w1", ttl_minutes=60)

        # Missing credentials must NOT release leases and must return ok=False
        res_fail = stop_colab_web_worker(ws, db=db, urls="", token="", worker_id="colab_web:w1", release_leases=True)
        assert res_fail["ok"] is False
        assert res_fail["remote_killed"] is False
        assert res_fail["leases_released"] == 0
        assert get_colab_web_job_status(ws, db=db)["active_leases"] == 2

        # Verified stop against live bridge releases leases cleanly
        token = "stop_tok_112233"
        httpd, _ = create_bridge_server(tmp_path / "bridge_stop", token)
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{httpd.server_address[1]}"
            res_ok = stop_colab_web_worker(ws, db=db, urls=url, token=token, worker_id="colab_web:w1", release_leases=True)
            assert res_ok["ok"] is True
            assert res_ok["remote_killed"] is True
            assert res_ok["leases_released"] == 2
            assert get_colab_web_job_status(ws, db=db)["active_leases"] == 0
        finally:
            httpd.shutdown()
    finally:
        db.close()


def test_cli_rest_api_and_mcp_colab_web_integration(tmp_path: Path):
    ws, db = _make_workspace(tmp_path, slug="demo_api")
    db.close()

    # 1. CLI cell command
    runner = CliRunner()
    res_cell = runner.invoke(cli_main, ["colab-web", "cell", "--tunnels", "2", "--protocol", "http2"])
    assert res_cell.exit_code == 0
    assert "--tunnels', '2'" in res_cell.output

    # 2. REST API with SCM-03 X-RPGV-Token
    app = create_app(workspaces_root=tmp_path / "workspaces")
    client = TestClient(app)
    hdrs = {"X-RPGV-Token": app.state.auth_token}

    r_cell = client.get("/api/colab-web/cell?tunnels=3&protocol=http2", headers=hdrs)
    assert r_cell.status_code == 200
    assert r_cell.json()["tunnels"] == 3

    r_st = client.get("/api/colab-web/status?slug=demo_api", headers=hdrs)
    assert r_st.status_code == 200
    assert r_st.json()["job"]["state"] == "idle"

    # Unauthenticated stop without token/urls returns 400 (not silent 200!)
    r_stop = client.post("/api/workspaces/demo_api/colab-web/stop", json={}, headers=hdrs)
    assert r_stop.status_code == 400
    assert r_stop.json()["ok"] is False

    # 3. MCP cloud_control("colab_web_cell") + drive_offload + pack
    import rpgv.mcp_server as mcp_srv

    out_cell = json.loads(asyncio.run(mcp_srv.cloud_control(action="colab_web_cell", drive_offload=True)))
    assert out_cell["ok"] is True
    assert out_cell["drive_offload"] is True
    assert "drive.mount('/content/drive')" in out_cell["cell"]
    assert "colab_web_bridge.py" in out_cell["cell"]

    # 4. REST pack + cell?drive_offload=1
    r_cell_drv = client.get("/api/colab-web/cell?tunnels=3&protocol=http2&drive_offload=1", headers=hdrs)
    assert r_cell_drv.status_code == 200
    assert r_cell_drv.json()["drive_offload"] is True
    assert "drive.mount" in r_cell_drv.json()["cell"]

    r_pack = client.post("/api/workspaces/demo_api/colab-web/pack", json={"shard_size": 2, "order": "asc"}, headers=hdrs)
    assert r_pack.status_code == 200
    pack_json = r_pack.json()
    assert pack_json["ok"] is True
    assert pack_json["lines"] == 2
    assert Path(pack_json["bundle_path"]).exists()


def test_end_to_end_drive_offload_export_and_bundle_import(tmp_path: Path):
    token = "drive_offload_tok_998877"
    ws, db = _make_workspace(tmp_path, slug="demo_drive")
    drive_dir = tmp_path / "mock_drive" / "MyDrive" / "rpgv_exports"
    drive_dir.mkdir(parents=True, exist_ok=True)
    gpu_a100_80 = {
        "gpu": "NVIDIA A100-SXM4-80GB",
        "vram_mib": 81920,
        "cc": 80,
        "instances": 8,
        "max_batch": 32,
        "concurrency": 256,
        "fast_batch_decode": True,
        "model_fp16": False,
    }
    httpd, state = create_bridge_server(
        tmp_path / "bridge_drive",
        token,
        drive_out_dir=drive_dir,
        gpu_info=gpu_a100_80,
        worker_launcher=_make_mock_launcher(),
    )
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{httpd.server_address[1]}"

        # 1. Probe reports A100-80GB BDec=1 and drive_mounted=True
        pr = probe_colab_web(urls=[url], token=token)
        assert pr["ok"] is True
        assert pr["fast_batch_decode"] is True
        assert pr["drive_mounted"] is True
        assert pr["instances"] == 8 and pr["max_batch"] == 32

        # 2. Run synthesis in Drive offload mode -> does NOT pull parts over tunnel; exports bundle to Drive!
        res = run_colab_web_synthesis(
            db,
            ws,
            urls=[url],
            token=token,
            upload_mode="tunnel",
            download_mode="drive",
            drive_out_dir=str(drive_dir),
            poll_interval_sec=0.1,
        )
        assert res["ok"] is True
        assert res["state"] == "awaiting_bundle_import"
        assert res["download_mode"] == "drive"
        exported_path = Path(res["drive_export_path"])
        assert exported_path.exists()
        assert res["drive_export_sha256"]
        # Leases stay held until bundle is imported so no other worker duplicates lines
        assert get_colab_web_job_status(ws, db=db)["active_leases"] == 3

        # 3. Also test on-demand export_colab_web_drive helper
        ex_res = export_colab_web_drive(ws, urls=[url], token=token, drive_out_dir=str(drive_dir))
        assert ex_res["ok"] is True
        assert ex_res["parts_exported"] == 1

        # 4. Simulate user downloading the Drive bundle locally and importing via import_colab_web_bundle
        local_dl = tmp_path / "downloads" / exported_path.name
        local_dl.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(exported_path, local_dl)

        imp = import_colab_web_bundle(db, ws, local_dl, expected_sha256=res["drive_export_sha256"])
        assert imp["ok"] is True
        assert imp["parts_imported"] == 1
        assert imp["imported_ok"] == 3
        assert imp["imported_fail"] == 0
        assert (ws / "audio" / "spk_a" / "dk_0000.ogg").exists()
        assert (ws / "audio" / "spk_b" / "dk_0002.ogg").exists()
        assert get_colab_web_job_status(ws, db=db)["active_leases"] == 0
        assert get_colab_web_job_status(ws, db=db)["state"] == "completed"

        # 5. CLI --drive-offload flag
        runner = CliRunner()
        r_cli = runner.invoke(cli_main, ["colab-web", "cell", "--drive-offload"])
        assert r_cli.exit_code == 0
        assert "drive.mount('/content/drive')" in r_cli.output

        # 6. REST import-bundle endpoint returns a running/completed background job
        app = create_app(workspaces_root=tmp_path / "workspaces")
        client = TestClient(app)
        hdrs = {"X-RPGV-Token": app.state.auth_token}
        r_imp = client.post(
            "/api/workspaces/demo_drive/colab-web/import-bundle",
            json={"bundle_path": str(local_dl)},
            headers=hdrs,
        )
        assert r_imp.status_code in (200, 202)
        assert r_imp.json()["job"]["kind"] == "colab_web_import"
    finally:
        httpd.shutdown()
        db.close()
