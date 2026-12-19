"""Unit tests for local GPU & self-hosted external Irodori-TTS-Server support."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest
from starlette.testclient import TestClient

from rpgv.cloud.colab_ctl import load_cloud_state, stop_gpu_server
from rpgv.cloud.local_tts import (
    connect_external_tts,
    detect_local_gpu,
    recommend_local_profile,
    start_local_tts_server,
    stop_local_tts_server,
)
from rpgv.server.app import create_app


def test_recommend_local_profile_vram_tiers():
    assert recommend_local_profile(80000)["max_batch"] == 32
    assert recommend_local_profile(24576)["max_batch"] == 12
    assert recommend_local_profile(16384)["max_batch"] == 6
    assert recommend_local_profile(12288)["max_batch"] == 3
    assert recommend_local_profile(6144)["max_batch"] == 1


def test_detect_local_gpu_parses_nvidia_smi(monkeypatch, tmp_path: Path):
    fake_server = tmp_path / "Irodori-TTS-Server"
    fake_server.mkdir()
    (fake_server / "pyproject.toml").write_text("[project]\nname='irodori'\n", encoding="utf-8")

    monkeypatch.setattr("rpgv.cloud.local_tts.shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        "rpgv.cloud.local_tts.subprocess.run",
        lambda *a, **kw: subprocess.CompletedProcess(
            a[0], 0, stdout="NVIDIA GeForce RTX 4090, 24564\n", stderr=""
        ),
    )

    info = detect_local_gpu(fake_server)
    assert info["available"] is True
    assert info["primary_name"] == "NVIDIA GeForce RTX 4090"
    assert info["vram_mb"] == 24564
    assert info["sufficient_vram"] is True
    assert info["server_installed"] is True
    assert info["recommended"]["max_batch"] == 12
    assert info["recommended"]["synth_concurrency"] == 24


def test_connect_external_tts_and_safe_disconnect(monkeypatch, tmp_path: Path):
    state_path = tmp_path / ".cloud_state.json"

    def _fake_get(url, **kw):
        assert url == "http://127.0.0.1:8088/health"
        return httpx.Response(200, json={"status": "ok", "checkpoint": "v5-Small-MF"})

    monkeypatch.setattr("rpgv.cloud.local_tts.httpx.get", _fake_get)
    st = connect_external_tts(
        "127.0.0.1:8088",
        api_key="local-secret",
        mode="synth",
        gpu_label="RTX 4090",
        state_path=state_path,
    )
    assert st.backend == "external"
    assert st.url == "http://127.0.0.1:8088"
    assert st.gpu == "RTX 4090"
    assert st.checkpoint == "v5-Small-MF"
    assert load_cloud_state(state_path) is not None

    # Stopping via stop_gpu_server must NEVER call `colab stop` for external backend
    colab_called = False

    def _fail_colab(*a, **kw):
        nonlocal colab_called
        colab_called = True
        raise AssertionError("colab CLI should not be invoked for external TTS backend")

    monkeypatch.setattr("rpgv.cloud.colab_ctl._run_colab", _fail_colab)
    stop_gpu_server(state_path=state_path)
    assert not colab_called
    assert load_cloud_state(state_path) is None


def test_start_and_stop_local_tts_server_lifecycle(monkeypatch, tmp_path: Path):
    sdir = tmp_path / "Irodori-TTS-Server"
    sdir.mkdir()
    (sdir / "pyproject.toml").write_text("[project]\nname='irodori'\n", encoding="utf-8")
    state_path = tmp_path / ".cloud_state.json"
    pid_path = tmp_path / ".local_tts.pid"
    log_path = tmp_path / ".local_tts.log"

    monkeypatch.setattr("rpgv.cloud.local_tts.LOCAL_TTS_PID_PATH", pid_path)
    monkeypatch.setattr("rpgv.cloud.local_tts.LOCAL_TTS_LOG_PATH", log_path)
    monkeypatch.setattr("rpgv.cloud.local_tts.shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        "rpgv.cloud.local_tts.detect_local_gpu",
        lambda _d=None: {
            "available": True,
            "primary_name": "NVIDIA GeForce RTX 4080",
            "vram_mb": 16384,
            "vram_gb": 16.0,
            "sufficient_vram": True,
            "recommended": recommend_local_profile(16384),
            "server_installed": True,
        },
    )

    fake_proc = MagicMock()
    fake_proc.pid = 42424
    fake_proc.poll.return_value = None
    launched_env = {}

    def _fake_popen(cmd, **kw):
        launched_env.update(kw.get("env") or {})
        return fake_proc

    monkeypatch.setattr("rpgv.cloud.local_tts.subprocess.Popen", _fake_popen)
    monkeypatch.setattr("rpgv.cloud.local_tts.check_tts_health", lambda *a, **kw: {"status": "ok"})

    terminated = []
    monkeypatch.setattr("rpgv.cloud.local_tts._terminate_pid", lambda pid, **_kw: terminated.append(pid) or True)

    st = start_local_tts_server(
        mode="synth",
        port=8099,
        server_dir=sdir,
        state_path=state_path,
    )
    assert st.backend == "local"
    assert st.pid == 42424
    assert st.url == "http://127.0.0.1:8099"
    assert launched_env["IRODORI_MAX_BATCH_SIZE"] == "6"
    assert launched_env["IRODORI_HF_CHECKPOINT"] == "Aratako/Irodori-TTS-v5-Small-MF"
    assert pid_path.read_text(encoding="utf-8").strip() == "42424"

    res = stop_local_tts_server(state_path=state_path)
    assert res["stopped"] is True
    assert 42424 in terminated
    assert not state_path.exists()
    assert not pid_path.exists()


def test_server_api_local_tts_detect_and_connect(monkeypatch, tmp_path: Path):
    app = create_app(workspaces_root=tmp_path / "ws", web_dist=tmp_path / "no_dist", env_path=tmp_path / ".env")
    monkeypatch.setattr(
        "rpgv.server.routes.detect_local_gpu",
        lambda: {
            "available": True,
            "primary_name": "RTX 4090",
            "vram_mb": 24564,
            "vram_gb": 24.0,
            "sufficient_vram": True,
            "server_installed": True,
            "server_dir": str(tmp_path),
            "uv_available": True,
            "git_available": True,
            "recommended": recommend_local_profile(24564),
            "error": "",
        },
    )
    with TestClient(app) as client:
        hdrs = {"X-RPGV-Token": app.state.auth_token}
        r = client.get("/api/tts/local/detect", headers=hdrs)
        assert r.status_code == 200
        body = r.json()
        assert body["hardware"]["primary_name"] == "RTX 4090"
        assert body["hardware"]["recommended"]["max_batch"] == 12

        rs = client.get("/api/style/local/status", headers=hdrs)
        assert rs.status_code == 200
        assert "engine_label" in rs.json()
