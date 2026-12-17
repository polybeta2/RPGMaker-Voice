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


def test_scripter_scene_context_page_isolation_and_sliding_window(tmp_path: Path):
    """Part B: verifies page_index isolation, narrator context injection, face_changed, and rolling scene_state."""
    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        db.upsert_speaker("narrator", "Narrator", enabled=False)

        rows = [
            # Page 0: narrator + 4 Alice lines (with batch_size=2 -> 2 sequential chunks!)
            {
                "loc_key": "map:001:ev:1:pg:0:idx:0",
                "source_file": "Map001.json",
                "event_id": 1,
                "page_index": 0,
                "cmd_index": 0,
                "speaker_id": "narrator",
                "raw_text": "アリスは頬を赤らめて甘えている。",
                "clean_text": "アリスは頬を赤らめて甘えている。",
                "jp_text": "アリスは頬を赤らめて甘えている。",
                "text_hash": "b_n0",
                "status": "prepared",
            },
        ]
        for idx in range(1, 5):
            rows.append({
                "loc_key": f"map:001:ev:1:pg:0:idx:{idx}",
                "source_file": "Map001.json",
                "event_id": 1,
                "page_index": 0,
                "cmd_index": idx,
                "face_name": "alice_fc1",
                "face_index": 3 if idx < 4 else 7,
                "bgm_name": "sweet_daily",
                "speaker_id": "alice",
                "raw_text": f"台詞その{idx}なのじゃ！",
                "clean_text": f"台詞その{idx}なのじゃ！",
                "jp_text": f"台詞その{idx}なのじゃ！",
                "text_hash": f"b_a{idx}",
                "status": "prepared",
            })
        # Page 1 of the SAME event (must NOT mix with Page 0!)
        rows.append({
            "loc_key": "map:001:ev:1:pg:1:idx:0",
            "source_file": "Map001.json",
            "event_id": 1,
            "page_index": 1,
            "cmd_index": 0,
            "face_name": "alice_fc1",
            "face_index": 0,
            "bgm_name": "boss_battle",
            "speaker_id": "alice",
            "raw_text": "別ページの戦闘台詞だ！",
            "clean_text": "別ページの戦闘台詞だ！",
            "jp_text": "別ページの戦闘台詞だ！",
            "text_hash": "b_p1",
            "status": "prepared",
        })
        db.insert_lines(rows)

        captured_prompts: list[str] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            user_txt = str(body["messages"][-1]["content"])
            captured_prompts.append(user_txt)
            start = user_txt.find("LINES_JSON:") + len("LINES_JSON:")
            items = json.loads(user_txt[start:].strip())
            out = [
                {
                    "line_id": it["line_id"],
                    "jp_text": it["jp_text"],
                    "style_caption": "甘えるように柔らかく語る",
                    "tts_text": it["jp_text"],
                }
                for it in items
            ]
            content = json.dumps(
                {"scene_state": "アリスが甘えながら話している親密な空気", "items": out},
                ensure_ascii=False,
            )
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

        cfg = LLMConfig(
            provider="openai_compat",
            base_url="http://mock.llm/v1",
            api_key="sk-test",
            model="gpt-mock",
            vision=False,
        )

        async def _run():
            async with LLMClient(cfg, transport=httpx.MockTransport(_handler)) as client:
                return await script_lines_with_llm(
                    db,
                    client,
                    mode="annotate_style",
                    batch_size=2,
                    context_overlap=2,
                    concurrency=2,
                )

        res = asyncio.run(_run())
        assert res["updated"] == 5
        assert res["scenes_processed"] == 2  # page 0 and page 1 separated!

        pg0_prompts = [p for p in captured_prompts if "page=0" in p]
        assert len(pg0_prompts) == 2
        # Chunk 1 of page 0 contains narrator stage direction
        assert "アリスは頬を赤らめて甘えている。" in pg0_prompts[0]
        # Chunk 2 of page 0 receives rolling scene_state AND previous annotated lines AND face_changed=true on line 4
        assert "PreviousChunkState: アリスが甘えながら話している親密な空気" in pg0_prompts[1]
        assert "RecentAnnotatedLines" in pg0_prompts[1]
        assert '"face_changed": true' in pg0_prompts[1]


def test_hybrid_scene_director_and_local_fusion(tmp_path: Path):
    """Part C: end-to-end LLM Scene Director beat-map generation + local fusion."""
    from rpgv.ai.scene_director import run_hybrid_scene_annotation

    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        db.update_speaker_cast("alice", role_tier="main", persona_summary="威厳ある魔王")
        db.upsert_speaker("narrator", "Narrator", enabled=False)

        rows = [
            {
                "loc_key": "map:010:ev:5:pg:0:idx:0",
                "source_file": "Map010.rvdata2",
                "event_id": 5,
                "page_index": 0,
                "cmd_index": 0,
                "speaker_id": "narrator",
                "bgm_name": "sweet_inn",
                "raw_text": "アリスは微笑みながら近づいた。",
                "clean_text": "アリスは微笑みながら近づいた。",
                "jp_text": "アリスは微笑みながら近づいた。",
                "text_hash": "hyb_n0",
                "status": "prepared",
            },
            {
                "loc_key": "map:010:ev:5:pg:0:idx:1",
                "source_file": "Map010.rvdata2",
                "event_id": 5,
                "page_index": 0,
                "cmd_index": 1,
                "face_name": "alice_fc1",
                "face_index": 3,
                "bgm_name": "sweet_inn",
                "speaker_id": "alice",
                "raw_text": "ふふ、今日はよく頑張ったのじゃ。",
                "clean_text": "ふふ、今日はよく頑張ったのじゃ。",
                "jp_text": "ふふ、今日はよく頑張ったのじゃ。",
                "text_hash": "hyb_a1",
                "status": "prepared",
            },
            {
                "loc_key": "map:010:ev:5:pg:0:idx:2",
                "source_file": "Map010.rvdata2",
                "event_id": 5,
                "page_index": 0,
                "cmd_index": 2,
                "face_name": "alice_fc1",
                "face_index": 3,
                "bgm_name": "sweet_inn",
                "speaker_id": "alice",
                "raw_text": "余の膝で少し休むが良い！",
                "clean_text": "余の膝で少し休むが良い！",
                "jp_text": "余の膝で少し休むが良い！",
                "text_hash": "hyb_a2",
                "status": "prepared",
            },
            {
                "loc_key": "map:010:ev:5:pg:0:idx:3",
                "source_file": "Map010.rvdata2",
                "event_id": 5,
                "page_index": 0,
                "cmd_index": 3,
                "face_name": "alice_fc1",
                "face_index": 3,
                "bgm_name": "sweet_inn",
                "speaker_id": "alice",
                "raw_text": "誰にも邪魔はさせんぞ。",
                "clean_text": "誰にも邪魔はさせんぞ。",
                "jp_text": "誰にも邪魔はさせんぞ。",
                "text_hash": "hyb_a3",
                "status": "prepared",
            },
        ]
        db.insert_lines(rows)
        lids = [
            int(r["line_id"])
            for r in db.conn.execute("SELECT line_id FROM lines ORDER BY cmd_index ASC").fetchall()
        ]

        seen_transcripts: list[str] = []

        def _director_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            user_txt = str(body["messages"][-1]["content"])
            seen_transcripts.append(user_txt)
            payload = {
                "scene_mood": "二人きりで甘え合う温かい空気",
                "beats": [
                    {
                        "start_line_id": lids[0],
                        "end_line_id": lids[-1],
                        "mood_tag": "affectionate",
                        "mood_ja": "甘え・労わり",
                        "speaker_moods": {
                            "alice": "甘えるように柔らかく、強がっても温かさを残す"
                        },
                    }
                ],
            }
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": json.dumps(payload, ensure_ascii=False)}}]},
            )

        cfg = LLMConfig(
            provider="openai_compat",
            base_url="http://mock.llm/v1",
            api_key="sk-test",
            model="gpt-mock",
            vision=False,
        )

        async def _run():
            async with LLMClient(cfg, transport=httpx.MockTransport(_director_handler)) as client:
                return await run_hybrid_scene_annotation(
                    db,
                    client,
                    min_scene_lines=3,
                )

        res = asyncio.run(_run())
        assert res["stage1_director"]["directed"] == 1
        assert res["stage1_director"]["beats_created"] == 1
        assert res["updated"] == 3
        assert res["scene_beats_applied"] == 3
        assert "アリスは微笑みながら近づいた。" in seen_transcripts[0]
        assert "bgm=sweet_inn" in seen_transcripts[0]

        a2 = db.conn.execute("SELECT style_caption, tts_text FROM lines WHERE line_id = ?", (lids[2],)).fetchone()
        assert "甘えるように柔らかく" in a2["style_caption"]
        assert "<forceful>" not in a2["tts_text"]


def test_scene_director_compact_alias_and_cross_page_fingerprint_reuse(tmp_path: Path):
    """V3 optimizations: compact S1/S2 alias mapping + 0-token cross-page >=80% fingerprint reuse."""
    from rpgv.ai.scene_director import run_hybrid_scene_annotation

    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("spk_alice_small", "爱丽丝（小）", enabled=True)
        db.upsert_speaker("spk_alice_adult", "爱丽丝（大）", enabled=True)
        db.upsert_speaker("spk_maid", "女仆", enabled=True)

        # Page 0 (6 lines): intro conflict (2 lines) + battle/aftermath (4 lines)
        shared_lines = [
            ("spk_maid", "くっ……不覚を取るとは……"),
            ("spk_alice_small", "大人しくここを通すがいい。"),
            ("spk_maid", "主人がお会いになられます。"),
            ("spk_alice_small", "気は抜くなよ。"),
        ]
        rows = [
            {
                "loc_key": "m23:69:0:0", "source_file": "Map023.rvdata2", "event_id": 69, "page_index": 0, "cmd_index": 0,
                "speaker_id": "spk_maid", "raw_text": "お帰り下さい。", "clean_text": "お帰り下さい。", "jp_text": "お帰り下さい。",
                "text_hash": "p0_0", "status": "prepared",
            },
            {
                "loc_key": "m23:69:0:1", "source_file": "Map023.rvdata2", "event_id": 69, "page_index": 0, "cmd_index": 1,
                "speaker_id": "spk_maid", "raw_text": "餌となってもらいましょう！", "clean_text": "餌となってもらいましょう！", "jp_text": "餌となってもらいましょう！",
                "text_hash": "p0_1", "status": "prepared",
            },
        ]
        for idx, (sid, txt) in enumerate(shared_lines, start=2):
            rows.append({
                "loc_key": f"m23:69:0:{idx}", "source_file": "Map023.rvdata2", "event_id": 69, "page_index": 0, "cmd_index": idx,
                "speaker_id": sid, "raw_text": txt, "clean_text": txt, "jp_text": txt,
                "text_hash": f"p0_{idx}", "status": "prepared",
            })
        # Page 1 (5 lines): 1 different rematch intro + 4 identical shared lines (80% overlap, different Alice form!)
        rows.append({
            "loc_key": "m23:69:1:0", "source_file": "Map023.rvdata2", "event_id": 69, "page_index": 1, "cmd_index": 0,
            "speaker_id": "spk_maid", "raw_text": "何度来ても無駄です！", "clean_text": "何度来ても無駄です！", "jp_text": "何度来ても無駄です！",
            "text_hash": "p1_0", "status": "prepared",
        })
        for idx, (sid, txt) in enumerate(shared_lines, start=1):
            p1_sid = "spk_alice_adult" if sid == "spk_alice_small" else sid
            rows.append({
                "loc_key": f"m23:69:1:{idx}", "source_file": "Map023.rvdata2", "event_id": 69, "page_index": 1, "cmd_index": idx,
                "speaker_id": p1_sid, "raw_text": txt, "clean_text": txt, "jp_text": txt,
                "text_hash": f"p1_{idx}", "status": "prepared",
            })
        db.insert_lines(rows)
        p0_lids = [int(r["line_id"]) for r in db.conn.execute("SELECT line_id FROM lines WHERE page_index=0 ORDER BY cmd_index")]

        api_calls = 0
        seen_prompts: list[str] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            nonlocal api_calls
            api_calls += 1
            body = json.loads(request.content.decode("utf-8"))
            user_txt = str(body["messages"][-1]["content"])
            seen_prompts.append(user_txt)
            # LLM replies using compact aliases S1 (spk_maid) & S2 (spk_alice_small)!
            payload = {
                "scene_mood": "門前での対峙から招き入れへの緊迫",
                "beats": [
                    {
                        "start_line_id": p0_lids[0],
                        "end_line_id": p0_lids[1],
                        "why": "門番が敵意を露わにする",
                        "mood_tag": "tense",
                        "mood_ja": "敵意ある門番",
                        "speaker_moods": {"S1": "冷たく威圧的に脅す声"},
                    },
                    {
                        "start_line_id": p0_lids[2],
                        "end_line_id": p0_lids[-1],
                        "why": "敗北後に中へ招く",
                        "mood_tag": "serious",
                        "mood_ja": "敗北と警戒",
                        "speaker_moods": {
                            "S1": "悔しさを噛み締め恭しく語る",
                            "S2": "警戒を滲ませ低く忠告する",
                        },
                    },
                ],
            }
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": json.dumps(payload, ensure_ascii=False)}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 60, "total_tokens": 180},
                },
            )

        cfg = LLMConfig(provider="openai_compat", base_url="http://mock.llm/v1", api_key="k", model="mock-flash", vision=False)

        async def _run():
            async with LLMClient(cfg, transport=httpx.MockTransport(_handler)) as cli:
                return await run_hybrid_scene_annotation(db, cli, min_scene_lines=3)

        res = asyncio.run(_run())
        d1 = res["stage1_director"]
        assert api_calls == 1  # Page 1 reused Page 0 at 0 LLM cost!
        assert d1["directed"] == 2
        assert d1["reused_scenes"] == 1
        assert d1["token_usage"]["total_tokens"] == 180
        # Compact alias used in prompt (no verbose spk_alice_small hash repeated per line)
        assert "S1=" in seen_prompts[0] and "spk_alice_small" not in seen_prompts[0]

        # Verify Page 1 beats: leading rematch line inherits preceding tense beat, AND spk_alice_small remaps to spk_alice_adult!
        b_p1 = db.get_scene_beat("Map023.rvdata2", 69, 1)
        assert b_p1 is not None and b_p1["model_used"].endswith(":reused")
        assert b_p1["beats"][0]["mood_tag"] == "tense"
        assert "spk_maid" in b_p1["beats"][0]["speaker_moods"]
        assert "spk_alice_adult" in b_p1["beats"][1]["speaker_moods"]

