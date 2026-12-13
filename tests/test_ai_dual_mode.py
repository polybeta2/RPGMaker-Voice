"""Tests for dual-mode LLM/VLM provider, character dossier, rule pre-screen, analyzer, and line scripter."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx

from rpgv.ai.analyzer import analyze_speakers_with_llm
from rpgv.ai.dossier import (
    apply_character_analyses,
    export_character_dossier,
    pre_screen_minor_speakers,
)
from rpgv.ai.provider import LLMClient, LLMConfig, masked_llm_config, save_llm_config
from rpgv.ai.scripter import script_lines_with_llm
from rpgv.db import ProjectDB


def _seed_db(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    with ProjectDB(ws / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", line_count=12, enabled=True)
        db.upsert_speaker("villager_a", "村民A", line_count=2, enabled=True)
        rows = []
        for i in range(12):
            rows.append({
                "loc_key": f"map:001:ev:1:pg:0:idx:{i}",
                "source_file": "Map001.json",
                "cmd_index": i,
                "raw_text": f"Line {i}!" if i % 3 == 0 else f"Normal line {i}",
                "clean_text": f"Line {i}!" if i % 3 == 0 else f"Normal line {i}",
                "text_hash": f"{i:016x}",
                "speaker_id": "alice",
                "jp_text": f"セリフ{i}！" if i < 10 else None,
                "jp_source": "native_jp" if i < 10 else None,
                "status": "pending",
            })
        for i in range(2):
            rows.append({
                "loc_key": f"map:002:ev:1:pg:0:idx:{i}",
                "source_file": "Map002.json",
                "cmd_index": i,
                "raw_text": "いらっしゃいませ",
                "clean_text": "いらっしゃいませ",
                "text_hash": f"ff{i:014x}",
                "speaker_id": "villager_a",
                "jp_text": "いらっしゃいませ",
                "jp_source": "native_jp",
                "status": "pending",
            })
        db.insert_lines(rows)
        db.refresh_speaker_counts()
    return ws


def test_env_config_masking_preserves_other_keys(tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text("HF_TOKEN=hf_secret123456\n", encoding="utf-8")
    save_llm_config(
        LLMConfig(
            provider="openai_compat",
            base_url="https://api.example.com/v1",
            api_key="sk-supersecretkey9876",
            model="gpt-4o-mini",
            vision=True,
        ),
        env_path=env_file,
    )
    raw = env_file.read_text(encoding="utf-8")
    assert "HF_TOKEN=hf_secret123456" in raw
    masked = masked_llm_config(env_path=env_file)
    assert masked["has_api_key"] is True
    assert "supersecret" not in masked["api_key_preview"]
    assert masked["model"] == "gpt-4o-mini"


def test_dossier_export_prescreen_and_agent_apply(tmp_path: Path):
    ws = _seed_db(tmp_path)
    with ProjectDB(ws / "project.db") as db:
        pre = pre_screen_minor_speakers(db, min_lines=5)
        assert pre["pre_screened"] == 1
        v = db.get_speaker("villager_a")
        assert v["role_tier"] == "minor"
        assert v["enabled"] == 0
        assert db.get_speaker("alice")["enabled"] == 1

        res = export_character_dossier(db, ws)
        assert res["count"] >= 1
        dossier_file = Path(res["dossier_path"])
        assert dossier_file.exists()
        data = json.loads(dossier_file.read_text(encoding="utf-8"))
        alice_doc = next(d for d in data["speakers"] if d["speaker_id"] == "alice")
        assert 8 <= len(alice_doc["sample_lines"]) <= 12

        applied = apply_character_analyses(
            db,
            ws,
            [
                {
                    "speaker_id": "alice",
                    "role_tier": "main",
                    "recommended_enabled": True,
                    "persona_summary": "元気な少女",
                    "ai_reason": "主线女主",
                    "voice_caption": "\\C[1]明るく元気な若い女性の声。" + "あ" * 250,
                    "sample_text": "\\C[2]一緒に行こうね！",
                }
            ],
        )
        assert applied["applied"] == 1
        alice = db.get_speaker("alice")
        assert alice["role_tier"] == "main"
        assert "\\C[1]" not in alice["voice_caption"]
        assert len(alice["voice_caption"]) <= 200
        assert "\\C[2]" not in alice["sample_text"]
        assert alice["analysis_status"] == "done"


def test_mocked_openai_analyzer_and_scripter(tmp_path: Path):
    ws = _seed_db(tmp_path)

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sys_txt = str(body["messages"][0]["content"])
        user_txt = str(body["messages"][-1]["content"])
        if "voice_caption" in sys_txt:
            content = json.dumps(
                {
                    "role_tier": "main",
                    "recommended_enabled": True,
                    "persona_summary": "元気なヒロイン",
                    "ai_reason": "主要角色",
                    "voice_caption": "明るく元気な若い女性の声。",
                    "sample_text": "一緒に冒険しようね！",
                },
                ensure_ascii=False,
            )
        else:
            start = user_txt.find("LINES_JSON:") + len("LINES_JSON:")
            items = json.loads(user_txt[start:].strip())
            out = [
                {
                    "line_id": it["line_id"],
                    "jp_text": it.get("jp_text") or "行こう！",
                    "style_caption": "明るく元気に",
                    "tts_text": f"<emphasis>{it.get('jp_text') or '行こう！'}</emphasis>",
                }
                for it in items
            ]
            content = json.dumps({"items": out}, ensure_ascii=False)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    cfg = LLMConfig(
        provider="openai_compat",
        base_url="http://mock.llm/v1",
        api_key="sk-test",
        model="gpt-mock",
        vision=False,
    )

    async def _run():
        with ProjectDB(ws / "project.db") as db:
            db.update_speaker_cast("villager_a", enabled=False)
            async with LLMClient(cfg, transport=httpx.MockTransport(_handler)) as client:
                an = await analyze_speakers_with_llm(db, ws, client, speaker_ids=["alice"])
                assert an["analyzed"] == 1
                assert db.get_speaker("alice")["role_tier"] == "main"
                assert db.get_speaker("alice")["voice_caption"] == "明るく元気な若い女性の声。"

                sc = await script_lines_with_llm(db, client, mode="translate_missing")
                assert sc["updated"] == 2  # only alice's 2 missing-jp lines
                sc2 = await script_lines_with_llm(db, client, mode="annotate_style", limit=4)
                assert sc2["updated"] == 4

    asyncio.run(_run())


def test_select_diverse_samples_excludes_r18_when_enough_sfw(tmp_path: Path):
    from rpgv.ai.dossier import select_diverse_samples

    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("shuri", "Shuri", enabled=True)
        rows = []
        # 18 SFW lines in normal maps
        for i in range(18):
            rows.append({
                "loc_key": f"map:001:ev:1:pg:0:idx:{i}",
                "source_file": "Map001.json",
                "event_id": 1,
                "cmd_index": i,
                "raw_text": f"普通の台詞だよ！{i}",
                "clean_text": f"普通の台詞だよ！{i}",
                "text_hash": f"sfw{i:04d}",
                "speaker_id": "shuri",
                "jp_text": f"普通の台詞だよ！{i}",
                "status": "prepared",
            })
        # 10 R18 lines (CG event + heart cues) that are deliberately very long so naive length sampler would pick them
        for i in range(10):
            rows.append({
                "loc_key": f"ce:2001:ev:2001:pg:0:idx:{i}",
                "source_file": "CommonEvents.rvdata2",
                "event_id": 2001,
                "cmd_index": i,
                "picture_name": "ev_cg_01" if i == 0 else "",
                "raw_text": ("すごく長いイベント台詞" * 5) + ("♡" if i % 2 == 0 else ""),
                "clean_text": ("すごく長いイベント台詞" * 5) + ("♡" if i % 2 == 0 else ""),
                "text_hash": f"r18{i:04d}",
                "speaker_id": "shuri",
                "jp_text": ("すごく長いイベント台詞" * 5) + ("♡" if i % 2 == 0 else ""),
                "status": "prepared",
            })
        db.insert_lines(rows)

        samples = select_diverse_samples(db, "shuri", limit=12)
        assert len(samples) == 12
        assert all(s["source_file"] == "Map001.json" for s in samples)
        assert all("♡" not in (s["jp_text"] or "") for s in samples)
