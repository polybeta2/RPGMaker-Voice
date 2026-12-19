"""Comprehensive security, concurrency, API hygiene, CLI, and MCP regression tests."""

from __future__ import annotations

import asyncio
import inspect
import json
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from click.testing import CliRunner
from starlette.testclient import TestClient

from rpgv.cli import main as cli_main
from rpgv.config import CloudState, WorkspaceConfig, save_workspace_config
from rpgv.db import ProjectDB
from rpgv.server.app import create_app, run_studio_server
from rpgv.server.events import EventHub, _sqlite_ro_uri
from rpgv.server.jobs import DuplicateJobError, JobManager, scrub_sensitive


def _make_workspace(root: Path, slug: str = "demo", engine: str = "mz") -> Path:
    ws = root / slug
    ws.mkdir(parents=True, exist_ok=True)
    game_dir = root / f"{slug}_game"
    data_dir = game_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "System.json").write_text("{}", encoding="utf-8")
    cfg = WorkspaceConfig(
        slug=slug,
        game_dir=str(game_dir),
        engine=engine,  # type: ignore[arg-type]
        data_dir=str(data_dir),
        audio_dir=str(game_dir / "audio"),
    )
    save_workspace_config(cfg, ws / "workspace.json")
    with ProjectDB(ws / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
    (ws / "audio" / "alice").mkdir(parents=True, exist_ok=True)
    (ws / "audio" / "alice" / "clip.ogg").write_bytes(b"OggS_fake_clip")
    return ws


def _headers(app) -> dict[str, str]:
    return {"X-RPGV-Token": app.state.auth_token}


def _fake_cloud_state(api_key: str = "SECRET_CLOUD_KEY_XYZ") -> CloudState:
    return CloudState(
        session="rpgvoice-gpu",
        gpu="L4",
        mode="synth",
        url="https://demo.trycloudflare.com",
        api_key=api_key,
        checkpoint="v5-Small-MF",
        backend="colab",
    )


# --- SCM-03: Auth, Host/Origin, CSRF, Content-Type, index.html token injection ---


def test_scm03_token_host_origin_csrf_and_html_injection(tmp_path: Path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text(
        "<!doctype html><html><head><title>Studio</title></head><body>ok</body></html>",
        encoding="utf-8",
    )
    _make_workspace(tmp_path, "demo")
    app = create_app(workspaces_root=tmp_path, web_dist=dist, env_path=tmp_path / ".env")
    token = app.state.auth_token
    assert len(token) >= 24

    with TestClient(app) as client:
        # 1) GET / injects <meta name="rpgv-token"> and SameSite=Strict cookie
        home = client.get("/")
        assert home.status_code == 200
        assert f'<meta name="rpgv-token" content="{token}">' in home.text
        assert "no-store" in home.headers.get("cache-control", "").lower()
        assert home.cookies.get("rpgv_token") == token
        set_cookie = home.headers.get("set-cookie", "").lower()
        assert "samesite=strict" in set_cookie

        # 2) Missing token on GET returns 401 (use fresh client with no cookies)
        client.cookies.clear()
        assert client.get("/api/health").status_code == 401
        assert client.get("/api/workspaces").status_code == 401

        # 3) Invalid Host header rejected (DNS rebinding)
        r_host = client.get("/api/health", headers={"Host": "evil.example.com", "X-RPGV-Token": token})
        assert r_host.status_code == 403

        # 4) Disallowed Origin header rejected (cross-site)
        r_orig = client.get("/api/health", headers={"Origin": "https://evil.example.com", "X-RPGV-Token": token})
        assert r_orig.status_code == 403
        r_null = client.get("/api/health", headers={"Origin": "null", "X-RPGV-Token": token})
        assert r_null.status_code == 403

        # 5) Query token allowed ONLY on SSE/media GET routes
        assert client.get(f"/api/health?token={token}").status_code == 401
        r_media = client.get(f"/api/media/demo/audio/alice/clip.ogg?token={token}")
        assert r_media.status_code == 200
        assert "private" in r_media.headers.get("cache-control", "").lower()

        # 6) Valid header succeeds
        assert client.get("/api/health", headers=_headers(app)).status_code == 200

        # Re-seed cookie via GET / for CSRF test
        client.get("/")

        # 7) Cookie alone is NOT sufficient for state-changing POST/PATCH/PUT/DELETE (CSRF defense)
        r_csrf = client.post("/api/workspaces/demo/prepare/ready", json={})
        assert r_csrf.status_code == 401

        # 8) Valid header succeeds for state-changing request
        r_ok = client.post("/api/workspaces/demo/prepare/ready", headers=_headers(app), json={})
        assert r_ok.status_code == 200

        # 9) Wrong Content-Type on POST with body returns 415
        r_ct = client.post(
            "/api/workspaces/demo/prepare/ready",
            headers={**_headers(app), "Content-Type": "text/plain"},
            content="hello=world",
        )
        assert r_ct.status_code == 415


def test_scm03_non_loopback_warning(capsys):
    with patch("rpgv.server.app.uvicorn.run") as mock_run:
        run_studio_server(host="0.0.0.0", port=8765, open_browser=False)
        mock_run.assert_called_once()
    err = capsys.readouterr().err
    assert "SECURITY WARNING" in err
    assert "0.0.0.0" in err


# --- SCM-01: Path traversal / slug validation ---


@pytest.mark.parametrize("bad_slug", ["../evil", "..", ".", "a/b", "a\\b", "C:/Windows"])
def test_scm01_slug_traversal_blocked_http(tmp_path: Path, bad_slug: str):
    app = create_app(workspaces_root=tmp_path, env_path=tmp_path / ".env")
    hdrs = _headers(app)
    with TestClient(app) as client:
        r_create = client.post(
            "/api/workspaces",
            headers=hdrs,
            json={"game_dir": str(tmp_path), "slug": bad_slug},
        )
        assert r_create.status_code == 400

        r_q1 = client.get("/api/kaggle/status", headers=hdrs, params={"slug": bad_slug})
        assert r_q1.status_code == 400
        r_q2 = client.get("/api/autodl/status", headers=hdrs, params={"slug": bad_slug})
        assert r_q2.status_code == 400
        r_q3 = client.get("/api/jobs", headers=hdrs, params={"slug": bad_slug})
        assert r_q3.status_code == 400


def test_scm01_media_traversal_blocked(tmp_path: Path):
    _make_workspace(tmp_path, "demo")
    app = create_app(workspaces_root=tmp_path, env_path=tmp_path / ".env")
    with TestClient(app) as client:
        hdrs = _headers(app)
        assert client.get("/api/media/demo/workspace.json", headers=hdrs).status_code == 403
        assert client.get("/api/media/demo/project.db", headers=hdrs).status_code == 403
        assert client.get("/api/media/demo/%2e%2e/secret.txt", headers=hdrs).status_code in (400, 403, 404)


def test_scm01_cli_and_mcp_reject_bad_slug():
    runner = CliRunner()
    res = runner.invoke(cli_main, ["extract", "../evil"])
    assert res.exit_code != 0
    assert "Invalid workspace slug" in res.output

    from rpgv.mcp_server import workspace_manage

    with pytest.raises(ValueError):
        asyncio.run(workspace_manage(action="status", slug="../evil"))


# --- SCM-02: Secret redaction (api_key never serialized) ---


def test_scm02_api_key_never_exposed_http_cli_mcp(tmp_path: Path):
    secret = "SUPER_SECRET_CLOUD_API_KEY_98765"
    st = _fake_cloud_state(secret)
    app = create_app(workspaces_root=tmp_path, env_path=tmp_path / ".env")
    hdrs = _headers(app)

    with (
        patch("rpgv.server.routes.load_cloud_state", return_value=st),
        patch("rpgv.server.routes.start_gpu_server", return_value=st),
        patch("rpgv.server.routes.detect_local_gpu", return_value={"has_gpu": False}),
        patch("rpgv.server.routes.start_local_tts_server", return_value=st),
        patch("rpgv.server.routes.connect_external_tts", return_value=st),
    ):
        with TestClient(app) as client:
            for path in ("/api/health", "/api/cloud/status", "/api/tts/local/detect"):
                r = client.get(path, headers=hdrs)
                assert r.status_code == 200
                assert secret not in r.text
                body = r.json()
                cloud_obj = body.get("cloud") or body.get("state")
                assert cloud_obj["has_api_key"] is True
                assert "api_key" not in cloud_obj

            r_conn = client.post(
                "/api/tts/local/connect",
                headers=hdrs,
                json={"url": "http://127.0.0.1:8088", "api_key": secret},
            )
            assert r_conn.status_code == 200
            assert secret not in r_conn.text
            assert r_conn.json()["state"]["has_api_key"] is True

            r_start = client.post("/api/cloud/start", headers=hdrs, json={"mode": "synth"})
            assert r_start.status_code == 202
            jid = r_start.json()["job"]["job_id"]
            for _ in range(40):
                jr = client.get(f"/api/jobs/{jid}", headers=hdrs).json()["job"]
                if jr["status"] != "running":
                    break
                time.sleep(0.05)
            assert secret not in json.dumps(jr)
            assert jr["result"]["has_api_key"] is True

    # CLI check
    runner = CliRunner()
    with (
        patch("rpgv.cli.load_cloud_state", return_value=st),
        patch("rpgv.cli.detect_local_gpu", return_value={"has_gpu": False}),
    ):
        r1 = runner.invoke(cli_main, ["cloud", "status"])
        assert r1.exit_code == 0
        assert secret not in r1.output
        assert "has_api_key" in r1.output

        r2 = runner.invoke(cli_main, ["local", "status"])
        assert r2.exit_code == 0
        assert secret not in r2.output
        assert "has_api_key" in r2.output

    # MCP check
    from rpgv.mcp_server import cloud_control

    with (
        patch("rpgv.mcp_server.load_cloud_state", return_value=st),
        patch("rpgv.mcp_server.start_gpu_server", return_value=st),
    ):
        s1 = asyncio.run(cloud_control(action="status"))
        assert secret not in s1
        assert json.loads(s1)["state"]["has_api_key"] is True

        s2 = asyncio.run(cloud_control(action="start", mode="synth"))
        assert secret not in s2
        assert json.loads(s2)["state"]["has_api_key"] is True


# --- SCM-04: MCP stdio stdout purity ---


def test_scm04_mcp_stdout_not_polluted_by_prints():
    script = (
        "import asyncio, json\n"
        "from unittest.mock import patch\n"
        "from rpgv.mcp_server import cloud_control\n"
        "def noisy():\n"
        "    print('NOISY_STDOUT_LEAK')\n"
        "    return {'available': True}\n"
        "with patch('rpgv.mcp_server.detect_kaggle_cli', side_effect=noisy):\n"
        "    res = asyncio.run(cloud_control(action='kaggle_detect'))\n"
        "print(json.dumps({'jsonrpc': '2.0', 'result': json.loads(res)}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "NOISY_STDOUT_LEAK" not in proc.stdout
    assert "NOISY_STDOUT_LEAK" in proc.stderr
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1
    msg = json.loads(lines[0])
    assert msg["jsonrpc"] == "2.0"
    assert msg["result"]["ok"] is True


# --- SCM-05 & SCM-16: EventHub thread-safety, queue overflow priority, cache pruning, URI escape ---


def test_scm05_and_scm16_eventhub_threadsafe_and_robust(tmp_path: Path):
    # URI escaping for ? and # in path
    p = tmp_path / "dir#1?q" / "project.db"
    uri = _sqlite_ro_uri(p)
    assert "%23" in uri
    assert "%3F" in uri
    assert uri.endswith("?mode=ro")

    async def _run() -> None:
        hub = EventHub(tmp_path, max_queue_size=4)
        agen = hub.subscribe()
        first = await agen.__anext__()
        assert "event: connected" in first

        def _worker() -> None:
            for i in range(5):
                hub.publish_threadsafe("job_log", {"i": i})
            hub.publish_threadsafe("job_update", {"status": "completed"})

        t = threading.Thread(target=_worker)
        t.start()
        t.join(timeout=5)
        await asyncio.sleep(0.05)

        received = []
        for _ in range(4):
            received.append(await asyncio.wait_for(agen.__anext__(), timeout=2.0))
        await agen.aclose()
        assert any("event: job_update" in ev for ev in received)

    asyncio.run(_run())

    # Cache pruning for deleted workspaces
    ws = _make_workspace(tmp_path, "temp_ws")
    hub2 = EventHub(tmp_path)
    hub2._scan_revs()
    assert "temp_ws" in hub2._rev_cache
    for child in sorted(ws.rglob("*"), reverse=True):
        if child.is_file():
            child.unlink()
        else:
            child.rmdir()
    ws.rmdir()
    hub2._scan_revs()
    assert "temp_ws" not in hub2._rev_cache


# --- SCM-06, SCM-07, SCM-14: JobManager dedup, cancellation, shutdown, LRU eviction ---


def test_scm06_scm07_scm14_job_manager_lifecycle(tmp_path: Path):
    async def _run() -> None:
        hub = EventHub(tmp_path)
        jm = JobManager(hub, max_terminal_jobs=3)

        started = asyncio.Event()
        release = asyncio.Event()

        async def _slow_ack(ctx):
            started.set()
            while not ctx.cancel_event.is_set():
                await asyncio.sleep(0.01)
            return {"cancelled": True}

        j1 = jm.start(kind="synth", slug="demo", runner=_slow_ack)
        await asyncio.wait_for(started.wait(), timeout=2.0)

        # Duplicate in same family rejected (SCM-06)
        with pytest.raises(DuplicateJobError) as exc_info:
            jm.start(kind="autodl_synth", slug="demo", runner=_slow_ack)
        assert exc_info.value.existing_job["job_id"] == j1["job_id"]

        # Running job lookup works
        running = jm.get_running_job("demo", family="synth")
        assert running is not None and running["job_id"] == j1["job_id"]

        # Global exclusive cloud job rejected across slugs
        c1 = jm.start(kind="cloud_start", slug="", runner=_slow_ack)
        with pytest.raises(DuplicateJobError):
            jm.start(kind="local_tts_start", slug="other", runner=_slow_ack)

        # Cancel transitions to "cancelling", then "cancelled" when acknowledged (SCM-07)
        cancelling = jm.cancel_job(j1["job_id"])
        assert cancelling is not None and cancelling["status"] == "cancelling"
        await asyncio.sleep(0.05)
        done_j1 = jm.get_job(j1["job_id"])
        assert done_j1 is not None and done_j1["status"] == "cancelled"

        # Shutdown awaits cancellation cleanly
        await jm.shutdown(timeout=2.0)
        done_c1 = jm.get_job(c1["job_id"])
        assert done_c1 is not None and done_c1["status"] == "cancelled"

        # LRU eviction bounds _jobs (SCM-14) + secret scrubbing
        for idx in range(6):
            jm.start(
                kind=f"quick_{idx}",
                slug="demo",
                runner=lambda ctx, i=idx: _ret_secret(i),
            )
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.05)
        assert len(jm._jobs) <= 3
        for rec in jm._jobs.values():
            res_dict = rec.result or {}
            assert "api_key" not in res_dict
            assert "secret_" not in json.dumps(res_dict)
            assert res_dict.get("has_api_key") is True
        release.set()

    async def _ret_secret(i: int):
        return {"idx": i, "api_key": f"secret_{i}"}

    asyncio.run(_run())


def test_scm06_http_duplicate_returns_409(tmp_path: Path):
    _make_workspace(tmp_path, "demo")
    app = create_app(workspaces_root=tmp_path, env_path=tmp_path / ".env")
    hdrs = _headers(app)

    def _slow_autodl(*args, **kwargs):
        ev = kwargs.get("cancel_event")
        while ev is not None and not ev.is_set():
            time.sleep(0.02)
        return {"cancelled": True}

    with patch("rpgv.server.routes.run_autodl_synthesis", side_effect=_slow_autodl):
        with TestClient(app) as client:
            r1 = client.post("/api/workspaces/demo/autodl/synth", headers=hdrs, json={"host": "127.0.0.1"})
            assert r1.status_code == 202
            jid = r1.json()["job"]["job_id"]

            r2 = client.post("/api/workspaces/demo/autodl/synth", headers=hdrs, json={"host": "127.0.0.1"})
            assert r2.status_code == 409
            assert r2.json()["existing_job_id"] == jid

            client.post(f"/api/jobs/{jid}/cancel", headers=hdrs)
            for _ in range(40):
                if client.get(f"/api/jobs/{jid}", headers=hdrs).json()["job"]["status"] == "cancelled":
                    break
                time.sleep(0.03)


# --- SCM-09: Upload size & magic validation ---


def test_scm09_upload_ref_limits_and_validation(tmp_path: Path):
    _make_workspace(tmp_path, "demo")
    app = create_app(workspaces_root=tmp_path, env_path=tmp_path / ".env")
    hdrs = _headers(app)
    with TestClient(app) as client:
        # Bad extension
        r_ext = client.post(
            "/api/workspaces/demo/cast/alice/upload-ref",
            headers=hdrs,
            files={"file": ("malware.exe", b"MZ\x90\x00", "application/octet-stream")},
        )
        assert r_ext.status_code == 400

        # Bad magic bytes for .wav
        r_mag = client.post(
            "/api/workspaces/demo/cast/alice/upload-ref",
            headers=hdrs,
            files={"file": ("fake.wav", b"not actually a wav file", "audio/wav")},
        )
        assert r_mag.status_code == 400

        # Oversized Content-Length pre-check
        r_big = client.post(
            "/api/workspaces/demo/cast/alice/upload-ref",
            headers={**hdrs, "Content-Length": str(60 * 1024 * 1024), "Content-Type": "multipart/form-data; boundary=x"},
            content=b"",
        )
        assert r_big.status_code == 413


# --- SCM-10: Strict JSON & numeric validation, analyze mode validation ---


def test_scm10_strict_json_numeric_and_analyze_mode(tmp_path: Path):
    _make_workspace(tmp_path, "demo")
    app = create_app(workspaces_root=tmp_path, env_path=tmp_path / ".env")
    hdrs = _headers(app)
    with TestClient(app) as client:
        # Malformed JSON returns 400
        r_bad_json = client.post(
            "/api/workspaces/demo/prepare/ready",
            headers={**hdrs, "Content-Type": "application/json"},
            content="{not valid json",
        )
        assert r_bad_json.status_code == 400

        # Bad int query param returns 400 (not 500)
        assert client.get("/api/workspaces/demo/lines?limit=abc", headers=hdrs).status_code == 400
        assert client.get("/api/workspaces/demo/speakers?min_lines=xyz", headers=hdrs).status_code == 400

        # Bool rejected as int
        assert client.post("/api/workspaces/demo/autodl/synth", headers=hdrs, json={"port": True}).status_code == 400

        # Invalid analyze mode returns 400 instead of silently running LLM branch
        r_mode = client.post("/api/workspaces/demo/analyze", headers=hdrs, json={"mode": "bogus"})
        assert r_mode.status_code == 400


# --- SCM-11: AutoDL REST options forwarding & stop cancels active job ---


def test_scm11_autodl_options_and_stop_sequence(tmp_path: Path):
    _make_workspace(tmp_path, "demo")
    app = create_app(workspaces_root=tmp_path, env_path=tmp_path / ".env")
    hdrs = _headers(app)
    captured: dict = {}
    order_events: list[str] = []

    def _fake_synth(db, ws, **kwargs):
        captured.update(kwargs)
        ev = kwargs["cancel_event"]
        for _ in range(100):
            if ev.is_set():
                order_events.append("job_saw_cancel")
                return {"cancelled": True}
            time.sleep(0.01)
        return {"ok": True}

    def _fake_stop(ws, **kwargs):
        order_events.append("stop_called")
        return {
            "ok": True,
            "remote_killed": True,
            "leases_released": 3,
            "worker_id": "autodl:abc",
            "error": None,
        }

    with (
        patch("rpgv.server.routes.run_autodl_synthesis", side_effect=_fake_synth),
        patch("rpgv.server.routes.stop_autodl_worker", side_effect=_fake_stop),
    ):
        with TestClient(app) as client:
            r_start = client.post(
                "/api/workspaces/demo/autodl/synth",
                headers=hdrs,
                json={
                    "host": "gpu.example.com",
                    "port": 2222,
                    "tier_filter": "main",
                    "scene_filter": "r18",
                    "speaker_filter": "alice",
                    "order": "desc",
                    "shard_size": 500,
                    "checkpoint_lines": 1000,
                    "audio_quality": "high",
                    "resume": True,
                    "require_locked_voice": False,
                    "worker_id": "autodl:custom",
                },
            )
            assert r_start.status_code == 202
            time.sleep(0.08)

            r_stop = client.post(
                "/api/workspaces/demo/autodl/stop",
                headers=hdrs,
                json={"host": "gpu.example.com", "port": 2222, "user": "root"},
            )
            assert r_stop.status_code == 200
            stop_body = r_stop.json()
            assert stop_body["ok"] is True
            assert stop_body["remote_killed"] is True
            assert stop_body["leases_released"] == 3
            time.sleep(0.05)

    assert captured["tier_filter"] == "main"
    assert captured["scene_filter"] == "r18"
    assert captured["speaker_filter"] == "alice"
    assert captured["order"] == "desc"
    assert captured["shard_size"] == 500
    assert captured["checkpoint_lines"] == 1000
    assert captured["audio_quality"] == "high"
    assert captured["resume"] is True
    assert captured["require_locked_voice"] is False
    assert captured["worker_id"] == "autodl:custom"
    assert "job_saw_cancel" in order_events
    assert "stop_called" in order_events

    # Remote kill failure returns 502 with ok=False
    with patch(
        "rpgv.server.routes.stop_autodl_worker",
        return_value={
            "ok": False,
            "remote_killed": False,
            "leases_released": 0,
            "worker_id": "autodl:abc",
            "error": "SSH connection refused",
        },
    ):
        with TestClient(app) as client:
            r_fail = client.post(
                "/api/workspaces/demo/autodl/stop",
                headers=hdrs,
                json={"host": "gpu.example.com", "port": 2222, "user": "root"},
            )
            assert r_fail.status_code == 502
            assert r_fail.json()["ok"] is False


# --- SCM-12: CLI autodl synth KeyboardInterrupt cleanup ---


def test_scm12_cli_autodl_synth_interrupt_cleanup(tmp_path: Path):
    _make_workspace(tmp_path, "demo")
    stop_called = {}

    def _raise_kb(*args, **kwargs):
        assert kwargs.get("cancel_event") is not None
        raise KeyboardInterrupt()

    def _record_stop(*args, **kwargs):
        stop_called["release_leases"] = kwargs.get("release_leases")
        return {"ok": True, "remote_killed": True, "leases_released": 2}

    runner = CliRunner()
    with (
        patch("rpgv.cli.safe_workspace_dir", return_value=tmp_path / "demo"),
        patch("rpgv.cli.run_autodl_synthesis", side_effect=_raise_kb),
        patch("rpgv.cli.stop_autodl_worker", side_effect=_record_stop),
    ):
        res = runner.invoke(cli_main, ["autodl", "synth", "demo", "--host", "gpu.local"])
    assert res.exit_code == 130
    assert stop_called.get("release_leases") is True


# --- SCM-13 & SCM-19: MCP async tools & strict ValueError ---


def test_scm13_and_scm19_mcp_async_and_errors():
    from rpgv import mcp_server

    for name in (
        "workspace_manage",
        "cloud_control",
        "game_inject",
        "synth_run",
        "ai_analyze_speakers",
        "cast_manage",
    ):
        fn = getattr(mcp_server, name)
        assert inspect.iscoroutinefunction(fn), f"{name} must be async def"

    with pytest.raises(ValueError):
        asyncio.run(mcp_server.workspace_manage(action="nonexistent"))
    with pytest.raises(ValueError):
        asyncio.run(mcp_server.cloud_control(action="nonexistent"))
    with pytest.raises(ValueError):
        asyncio.run(mcp_server.game_inject(slug="demo", action="nonexistent"))


# --- SCM-15: Workspace create conflict ---


def test_scm15_create_workspace_conflict_409(tmp_path: Path):
    _make_workspace(tmp_path, "demo")
    game_dir = tmp_path / "demo_game"
    app = create_app(workspaces_root=tmp_path, env_path=tmp_path / ".env")
    with TestClient(app) as client:
        r = client.post(
            "/api/workspaces",
            headers=_headers(app),
            json={"game_dir": str(game_dir), "slug": "demo"},
        )
        assert r.status_code == 409


# --- SCM-17 & SCM-18: CLI secret warning & include_troops default False ---


def test_scm17_and_scm18_cli_defaults_and_warnings():
    runner = CliRunner()
    # include_troops defaults to False
    extract_cmd = cli_main.commands["extract"]
    troops_param = next(p for p in extract_cmd.params if p.name == "include_troops")
    assert troops_param.default is False

    # Passing --password on argv prints warning
    with patch("rpgv.cli.probe_autodl_host", return_value={"ok": True}):
        res = runner.invoke(
            cli_main,
            ["autodl", "probe", "--host", "127.0.0.1", "--password", "pw123"],
        )
        assert res.exit_code == 0
        assert "AUTODL_SSH_PASSWORD" in res.output
