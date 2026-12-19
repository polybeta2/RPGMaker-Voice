"""End-to-end tests for the lightweight 11-tool FastMCP stdio server."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from rpgv import mcp_server
from rpgv.config import WorkspaceConfig, save_workspace_config
from rpgv.db import ProjectDB


def test_mcp_server_registers_11_tools():
    tool_names = set(mcp_server.mcp._tool_manager._tools.keys())
    expected = {
        "workspace_manage",
        "speaker_inspect",
        "speaker_update",
        "dossier_export",
        "ai_analyze_speakers",
        "lines_query",
        "lines_update",
        "cloud_control",
        "cast_manage",
        "synth_run",
        "game_inject",
    }
    assert expected.issubset(tool_names)
    assert len(tool_names) == 11


def test_mcp_tools_end_to_end(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("rpgv.config.WORKSPACES_DIR", tmp_path)
    monkeypatch.setattr("rpgv.pipeline.WORKSPACES_DIR", tmp_path)
    monkeypatch.setattr("rpgv.mcp_server.WORKSPACES_DIR", tmp_path)

    ws = tmp_path / "mcp_demo"
    ws.mkdir(parents=True)
    game_dir = tmp_path / "game"
    (game_dir / "data").mkdir(parents=True)
    save_workspace_config(
        WorkspaceConfig(
            slug="mcp_demo",
            game_dir=str(game_dir),
            engine="mv",
            data_dir=str(game_dir / "data"),
        ),
        ws / "workspace.json",
    )
    with ProjectDB(ws / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        db.upsert_speaker("alice_dup", "Actor1:0", enabled=True)
        db.upsert_speaker("npc", "Villager", enabled=True)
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
                "speaker_id": "alice_dup",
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
                "speaker_id": "npc",
                "jp_text": "いらっしゃい",
                "jp_source": "native_jp",
                "status": "pending",
            },
        ])
        db.refresh_speaker_counts()

    listed = json.loads(asyncio.run(mcp_server.workspace_manage(action="list")))
    assert any(w["slug"] == "mcp_demo" for w in listed["workspaces"])

    # Merge duplicate speaker + update profile + disable low-line NPC
    upd = json.loads(
        mcp_server.speaker_update(
            slug="mcp_demo",
            merge_from=["alice_dup"],
            merge_into="alice",
            updates=[{
                "speaker_id": "alice",
                "role_tier": "main",
                "persona_summary": "明るい主人公",
                "voice_caption": "明るく元気な若い女性の声。",
                "sample_text": "今日も頑張ろうね！",
            }],
            bulk_action={"action": "disable_below_lines", "min_lines": 2},
        )
    )
    assert upd["merged"]["lines_moved"] == 1
    assert upd["updated"] == 1
    assert upd["bulk_affected"] == 1

    inspected = json.loads(mcp_server.speaker_inspect(slug="mcp_demo", speaker_id="alice"))
    assert inspected["speaker"]["role_tier"] == "main"
    assert len(inspected["sample_lines"]) == 2

    dossier = json.loads(mcp_server.dossier_export(slug="mcp_demo"))
    assert Path(dossier["dossier_path"]).exists()

    # Query lines & validate bad Irodori tag rejected
    queried = json.loads(mcp_server.lines_query(slug="mcp_demo", speaker_id="alice", with_context=True))
    assert queried["total"] == 2
    lid = queried["items"][0]["line_id"]
    bad = json.loads(
        mcp_server.lines_update(
            slug="mcp_demo",
            action="patch",
            updates=[{"line_id": lid, "tts_text": "<bogus>テスト</bogus>"}],
        )
    )
    assert bad["errors"] == 1

    ready = json.loads(mcp_server.lines_update(slug="mcp_demo", action="mark_ready_from_jp"))
    assert ready["prepared"] == 2

    synth = json.loads(asyncio.run(mcp_server.synth_run(slug="mcp_demo", dry_run=True)))
    assert synth["succeeded"] == 2
