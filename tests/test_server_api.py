"""Integration tests for Starlette REST + SSE Studio backend and async JobManager."""

from __future__ import annotations

import time
from pathlib import Path

from starlette.testclient import TestClient

from rpgv.config import WorkspaceConfig, save_workspace_config
from rpgv.db import ProjectDB
from rpgv.server.app import create_app


def _make_workspace(root: Path, slug: str = "demo") -> Path:
    ws = root / slug
    ws.mkdir(parents=True, exist_ok=True)
    (root / "game" / "data").mkdir(parents=True, exist_ok=True)
    save_workspace_config(
        WorkspaceConfig(
            slug=slug,
            game_dir=str(root / "game"),
            engine="mv",
            data_dir=str(root / "game" / "data"),
        ),
        ws / "workspace.json",
    )
    with ProjectDB(ws / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", line_count=3, enabled=True)
        db.upsert_speaker("mob", "村民A", line_count=1, enabled=True)
        db.insert_lines([
            {
                "loc_key": "map:001:ev:1:pg:0:idx:0",
                "source_file": "Map001.json",
                "cmd_index": 0,
                "raw_text": "こんにちは",
                "clean_text": "こんにちは",
                "text_hash": "1111111111111111",
                "speaker_id": "alice",
                "jp_text": "こんにちは",
                "jp_source": "native_jp",
                "status": "pending",
            },
            {
                "loc_key": "map:001:ev:1:pg:0:idx:2",
                "source_file": "Map001.json",
                "cmd_index": 2,
                "raw_text": "よろしくね",
                "clean_text": "よろしくね",
                "text_hash": "2222222222222222",
                "speaker_id": "alice",
                "jp_text": "よろしくね",
                "jp_source": "native_jp",
                "status": "pending",
            },
            {
                "loc_key": "map:002:ev:1:pg:0:idx:0",
                "source_file": "Map002.json",
                "cmd_index": 0,
                "raw_text": "いらっしゃい",
                "clean_text": "いらっしゃい",
                "text_hash": "3333333333333333",
                "speaker_id": "mob",
                "jp_text": "いらっしゃい",
                "jp_source": "native_jp",
                "status": "pending",
            },
        ])
        db.refresh_speaker_counts()
    return ws


def test_workspace_speakers_lines_settings_and_dry_run_synth_api(tmp_path: Path):
    ws = _make_workspace(tmp_path)
    env_file = tmp_path / ".env"
    app = create_app(workspaces_root=tmp_path, env_path=env_file)

    with TestClient(app) as client:
        client.headers["X-RPGV-Token"] = app.state.auth_token
        assert client.get("/api/health").status_code == 200
        w_list = client.get("/api/workspaces").json()["workspaces"]
        assert len(w_list) == 1 and w_list[0]["slug"] == "demo"

        overview = client.get("/api/workspaces/demo").json()
        assert overview["config"]["engine"] == "mv"
        assert overview["summary"]["speaker_count"] == 2

        # LLM settings mask check
        put_res = client.put(
            "/api/settings/llm",
            json={
                "provider": "openai_compat",
                "base_url": "https://api.example.com/v1",
                "api_key": "sk-secret1234567890",
                "model": "gpt-4o-mini",
                "vision": True,
            },
        )
        assert put_res.status_code == 200
        assert put_res.json()["has_api_key"] is True
        assert "secret1234" not in put_res.json()["api_key_preview"]

        # Patch speaker & bulk action
        r = client.patch(
            "/api/workspaces/demo/speakers/alice",
            json={"role_tier": "main", "voice_caption": "元気な声", "enabled": True},
        )
        assert r.status_code == 200
        assert r.json()["speaker"]["role_tier"] == "main"

        bulk = client.post(
            "/api/workspaces/demo/speakers/bulk",
            json={"action": "disable_below_lines", "min_lines": 2},
        )
        assert bulk.status_code == 200
        assert bulk.json()["affected"] == 1

        # Invalid Irodori tag must return 422
        lid = client.get("/api/workspaces/demo/lines").json()["items"][0]["line_id"]
        bad = client.patch(f"/api/workspaces/demo/lines/{lid}", json={"tts_text": "<badtag>hi</badtag>"})
        assert bad.status_code == 422

        # Zero-token ready + dry-run synth job (alice has 2 lines, mob is disabled)
        assert client.post("/api/workspaces/demo/prepare/ready").json()["prepared"] == 2
        job_id = client.post("/api/workspaces/demo/synth", json={"dry_run": True}).json()["job"]["job_id"]
        final_job = None
        for _ in range(80):
            final_job = client.get(f"/api/jobs/{job_id}").json()["job"]
            if final_job["status"] in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.05)
        assert final_job is not None
        assert final_job["status"] == "completed"
        assert final_job["result"]["succeeded"] == 2

        # Audio file served via /api/media with workspace jail protection
        done_line = client.get("/api/workspaces/demo/lines").json()["items"][0]
        audio_resp = client.get(f"/api/media/demo/audio/{done_line['audio_relpath']}")
        assert audio_resp.status_code == 200
        assert len(audio_resp.content) > 100

        # Path traversal & non-media files inside workspace must be rejected
        assert client.get("/api/media/demo/../../.env").status_code in (400, 403, 404)
        assert client.get("/api/media/demo/%2e%2e/%2e%2e/.env").status_code in (400, 403, 404)
        assert client.get("/api/media/demo/workspace.json").status_code == 403

        # Local folder browser
        browse = client.get("/api/fs/browse", params={"path": str(tmp_path)})
        assert browse.status_code == 200
        assert any(d["name"] == "game" for d in browse.json()["entries"])
