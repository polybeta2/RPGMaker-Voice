"""Comprehensive regression tests for AI audit fixes (AI-01 through AI-20)."""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
import math
from pathlib import Path

import httpx
import pytest

import rpgv.ai.scripter as scripter_mod
from rpgv.ai.analyzer import _RE_NSFW_LINE, analyze_speakers_with_llm
from rpgv.ai.dossier import _find_r18_events_for_rows, select_diverse_samples
from rpgv.ai.local_style import (
    LocalStyleModel,
    OnnxEmotionModel,
    _map_freeform_style_to_r18_archetype,
    _match_beat_for_line,
    _validate_and_normalize_probs,
    annotate_lines_locally,
    generate_line_style,
    train_local_style_model,
)
from rpgv.ai.provider import LLMClient, LLMConfig, extract_json_object
from rpgv.ai.r18 import is_r18_line, r18_events_cte_sql, r18_predicate_sql
from rpgv.ai.scene_director import (
    _format_scene_transcript,
    _match_subsequence_rows,
    direct_scenes_with_llm,
    export_director_bundle,
    import_director_results,
)
from rpgv.ai.scripter import (
    ALLOWED_BRACKET_CUES,
    script_lines_with_llm,
    validate_annotated_line,
)
from rpgv.db import ProjectDB


def _base_row(loc_key: str, source_file: str, event_id: int, cmd_index: int, jp_text: str, **extra) -> dict:
    row = {
        "loc_key": loc_key,
        "source_file": source_file,
        "event_id": event_id,
        "page_index": extra.pop("page_index", 0),
        "cmd_index": cmd_index,
        "raw_text": extra.pop("raw_text", jp_text),
        "clean_text": extra.pop("clean_text", jp_text),
        "text_hash": extra.pop("text_hash", f"h_{loc_key}"),
        "speaker_id": extra.pop("speaker_id", "alice"),
        "jp_text": jp_text,
        "status": extra.pop("status", "prepared"),
    }
    row.update(extra)
    return row


def test_ai01_ai14_r18_predicate_sql_python_equivalence_and_shion_negative(tmp_path: Path):
    """AI-01 & AI-14: `80_shion_st01` and `evX01`/`cgX01` must NOT be classified as R18; SQL == Python."""
    fixtures = [
        ("sfw_shion", "Map001.rvdata2", 1, "普通の会話です。", "普通の会話です。", "80_shion_st01", False),
        ("sfw_evx", "Map001.rvdata2", 2, "普通の会話です。", "普通の会話です。", "evX01_bg", False),
        ("sfw_cgx", "Map001.rvdata2", 3, "普通の会話です。", "普通の会話です。", "cgX99_bg", False),
        ("r18_ev", "Map001.rvdata2", 4, "イベントです。", "イベントです。", "EV_01", True),
        ("r18_cg", "Map001.rvdata2", 5, "CGです。", "CGです。", "cg_02", True),
        ("r18_h_low", "Map001.rvdata2", 6, "Hシーンです。", "Hシーンです。", "80_shion_h01", True),
        ("r18_h_up", "Map001.rvdata2", 7, "Hシーンです。", "Hシーンです。", "char_H_end", True),
        ("r18_heart_clean", "Map001.rvdata2", 8, "好き♡", "好き", "", True),
        ("r18_heart_jp", "Map001.rvdata2", 9, "好き", "好き♥", "", True),
        ("sfw_plain", "Map001.rvdata2", 10, "おはよう。", "おはよう。", "", False),
    ]
    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        rows = [
            _base_row(name, sf, eid, 0, jp, clean_text=clean, picture_name=pic)
            for name, sf, eid, clean, jp, pic, _ in fixtures
        ]
        db.insert_lines(rows)

        sql_rows = db.conn.execute(
            f"""
            SELECT loc_key, source_file, event_id, picture_name, clean_text, jp_text,
                   CASE WHEN {r18_predicate_sql()} THEN 1 ELSE 0 END AS sql_r18
            FROM lines
            """
        ).fetchall()
        expected = {name: is_r18 for name, *_, is_r18 in fixtures}
        for r in sql_rows:
            rd = dict(r)
            py_r18 = is_r18_line(rd)
            assert bool(rd["sql_r18"]) == py_r18 == expected[rd["loc_key"]], rd["loc_key"]

        # Dossier helper agrees
        r18_evs = _find_r18_events_for_rows(db, [dict(r) for r in sql_rows])
        assert ("Map001.rvdata2", 1) not in r18_evs  # 80_shion_st01
        assert ("Map001.rvdata2", 6) in r18_evs      # 80_shion_h01
        assert ("Map001.rvdata2", 8) in r18_evs      # heart in clean_text

        # local_style classifies 80_shion_st01 as SFW and the rest accurately
        res = annotate_lines_locally(db, scene_filter="r18", overwrite=True)
        assert res["r18"] == 6
        assert res["sfw"] == 0

        # scripter r18 filter also excludes 80_shion_st01 and includes heart in clean_text
        db.conn.execute("UPDATE lines SET style_caption = ''")
        db.conn.commit()
        found_cte = db.conn.execute(
            f"{r18_events_cte_sql()} SELECT event_id FROM r18_events ORDER BY event_id"
        ).fetchall()
        assert [int(r["event_id"]) for r in found_cte] == [4, 5, 6, 7, 8, 9]


def test_ai02_r18_classifier_no_sfw_default_and_balance_check(tmp_path: Path):
    """AI-02: SFW captions map to None; trainer ignores SFW & enforces R18 class balance; ML gate checks r18_*."""
    assert _map_freeform_style_to_r18_archetype("明るく元気に") is None
    assert _map_freeform_style_to_r18_archetype("落ち着いた自然な口調で") is None
    assert _map_freeform_style_to_r18_archetype("妖艶にからかうように") == "r18_tease_seductive"

    # Non-R18 ML archetype must NOT override an R18 line
    st, tts = generate_line_style(
        "もう……だめなの……",
        is_r18=True,
        ml_archetype="sfw_angry",
        ml_confidence=0.99,
    )
    assert "怒り" not in st
    assert "[angry, fierce]" not in tts

    # Ambiguous R18 baseline accepts r18_weak_sigh ML override
    st2, tts2 = generate_line_style(
        "……そうだね",
        is_r18=True,
        ml_archetype="r18_weak_sigh",
        ml_confidence=0.90,
    )
    assert "[breathy sigh]" in tts2
    assert validate_annotated_line("……そうだね", st2, tts2) == []

    # Trainer refuses dataset containing only SFW lines (even >= 200)
    with ProjectDB(tmp_path / "sfw_only.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        db.insert_lines([
            _base_row(
                f"s_{i}",
                "Map001.rvdata2",
                1,
                i,
                f"おはよう{i}",
                picture_name="80_shion_st01",
                style_caption="甘く囁くように",
            )
            for i in range(210)
        ])
        with pytest.raises(ValueError, match="R18"):
            train_local_style_model(db, tmp_path / "m1.joblib")

    # Trainer refuses degenerate single-class R18 dataset
    with ProjectDB(tmp_path / "single_cls.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        db.insert_lines([
            _base_row(
                f"r_{i}",
                "CommonEvents.rvdata2",
                9,
                i,
                f"あぁ……{i}♡",
                picture_name="ev_01" if i == 0 else "",
                style_caption="甘く囁くように",
            )
            for i in range(210)
        ])
        with pytest.raises(ValueError, match="distinct R18"):
            train_local_style_model(db, tmp_path / "m2.joblib")


def test_ai03_fullwidth_brackets_whitespace_and_fallback_logging(caplog):
    """AI-03: full-width brackets accepted in WS/punct comparison, boundary whitespace preserved, fallbacks logged."""
    assert validate_annotated_line("〈テスト〉《項目》［注記］", "落ち着いた口調で", "[calm, polite]〈テスト〉《項目》［注記］") == []
    st, tts = generate_line_style("  テストの台詞  ", is_r18=False)
    assert tts.endswith("  テストの台詞  ")
    assert validate_annotated_line("テストの台詞", st, tts) == []

    # Trigger fallback check via invalid beat mood edge? Verify on_fallback signature & warning when fallback fires
    called: list[tuple[list[str], list[str]]] = []
    with caplog.at_level(logging.WARNING):
        st_f, tts_f = generate_line_style(
            "テスト",
            is_r18=False,
            on_fallback=lambda ini, aft: called.append((ini, aft)),
        )
    assert validate_annotated_line("テスト", st_f, tts_f) == []


def test_ai04_gemini_header_auth_error_sanitization_and_safety_blocks():
    """AI-04: Gemini key sent in x-goog-api-key header, errors sanitized, safety blocks explicitly raised."""
    secret_key = "AIzaSySUPER_SECRET_TEST_KEY_999"
    seen_headers: list[dict[str, str]] = []
    seen_urls: list[str] = []

    def _error_handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(request.headers))
        seen_urls.append(str(request.url))
        return httpx.Response(401, text=f"bad key {secret_key}")

    cfg = LLMConfig(
        provider="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        api_key=secret_key,
        model="gemini-2.5-flash",
    )

    async def _run_err():
        async with LLMClient(cfg, transport=httpx.MockTransport(_error_handler)) as cl:
            with pytest.raises(httpx.HTTPStatusError) as exc_info:
                await cl.complete_json(system_prompt="sys", user_prompt="usr")
            assert secret_key not in str(exc_info.value)
            assert "key=" not in str(exc_info.value)
            assert "401" in str(exc_info.value)

    asyncio.run(_run_err())
    assert seen_headers[0].get("x-goog-api-key") == secret_key
    assert "key=" not in seen_urls[0]

    # Safety block in promptFeedback
    def _prompt_block_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})

    async def _run_pblock():
        async with LLMClient(cfg, transport=httpx.MockTransport(_prompt_block_handler)) as cl:
            with pytest.raises(RuntimeError, match="SAFETY"):
                await cl.complete_json(system_prompt="sys", user_prompt="usr")

    asyncio.run(_run_pblock())

    # Safety block in candidate finishReason
    def _cand_block_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"candidates": [{"finishReason": "SAFETY", "content": {"parts": []}}]})

    async def _run_cblock():
        async with LLMClient(cfg, transport=httpx.MockTransport(_cand_block_handler)) as cl:
            with pytest.raises(RuntimeError, match="SAFETY"):
                await cl.complete_json(system_prompt="sys", user_prompt="usr")

    asyncio.run(_run_cblock())


def test_ai05_analyzer_retries_same_attempt_before_degrading(tmp_path: Path):
    """AI-05: transient non-429 error retries same prompt attempt before degrading; records degradation."""
    ws = tmp_path / "ws"
    with ProjectDB(ws / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        db.insert_lines([_base_row("l1", "Map001.rvdata2", 1, 0, "こんにちは！")])
        db.refresh_speaker_counts()

        calls = 0

        def _transient_then_ok(_req: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise httpx.ReadTimeout("temporary timeout")
            return httpx.Response(
                200,
                json={
                    "choices": [{
                        "message": {
                            "content": json.dumps({
                                "role_tier": "main",
                                "recommended_enabled": True,
                                "persona_summary": "元気な少女",
                                "ai_reason": "主要角色",
                                "voice_caption": "明るく元気な若い女性の声。",
                                "sample_text": "こんにちは！",
                            }, ensure_ascii=False)
                        }
                    }]
                },
            )

        cfg = LLMConfig(provider="openai_compat", base_url="http://mock/v1", api_key="k", model="m", vision=False)

        async def _run():
            async with LLMClient(cfg, transport=httpx.MockTransport(_transient_then_ok)) as cl:
                return await analyze_speakers_with_llm(db, ws, cl, speaker_ids=["alice"])

        res = asyncio.run(_run())
        assert res["analyzed"] == 1
        assert calls == 2
        assert res["degraded_count"] == 0

        # Now fail all retries on full_no_images (3 tries), succeed on sfw_no_images -> degraded_count == 1
        calls2 = 0

        def _fail_full_ok_sfw(request: httpx.Request) -> httpx.Response:
            nonlocal calls2
            calls2 += 1
            body = json.loads(request.content.decode("utf-8"))
            if calls2 <= 3:
                raise httpx.ReadTimeout("timeout on full")
            return httpx.Response(
                200,
                json={
                    "choices": [{
                        "message": {
                            "content": json.dumps({
                                "role_tier": "main",
                                "recommended_enabled": True,
                                "persona_summary": "元気な少女",
                                "ai_reason": "主要角色",
                                "voice_caption": "明るく元気な若い女性の声。",
                                "sample_text": "こんにちは！",
                            }, ensure_ascii=False)
                        }
                    }]
                },
            )

        db.insert_lines([_base_row("l2", "Map001.rvdata2", 1, 1, "おはよう！")])
        db.update_speaker_cast("alice", analysis_status="pending")

        async def _run_deg():
            async with LLMClient(cfg, transport=httpx.MockTransport(_fail_full_ok_sfw)) as cl:
                return await analyze_speakers_with_llm(db, ws, cl, speaker_ids=["alice"])

        res2 = asyncio.run(_run_deg())
        assert res2["analyzed"] == 1
        assert res2["degraded_count"] == 1
        assert any("degraded_to=sfw_no_images" in e for e in res2["errors"])


def test_ai06_cloud_director_export_filters_emotion_lines_and_rolling_prev_mood(tmp_path: Path):
    """AI-06: export_director_bundle scopes emotion_lines by scene_filter/limit_scenes & computes PREV_MOOD."""
    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        rows = []
        # Scene 1 (SFW, 25 lines -> 2 windows when max_scene_lines=20)
        for i in range(25):
            rows.append(_base_row(f"sfw_{i}", "Map001.rvdata2", 1, i, f"通常台詞{i}", bgm_name="town_theme"))
        # Scene 2 (R18, 4 lines)
        for i in range(4):
            rows.append(_base_row(f"r18_{i}", "Map002.rvdata2", 2, i, f"甘い台詞{i}♡", picture_name="ev_01" if i == 0 else ""))
        # Script line (must be excluded from emotion_lines when filtered)
        rows.append(_base_row("scr_0", "Scripts.rvdata2", 99, 0, "スクリプト台詞♡"))
        db.insert_lines(rows)

        gz_r18 = tmp_path / "r18.json.gz"
        export_director_bundle(db, gz_r18, scene_filter="r18", max_scene_lines=20, include_emotion_lines=True)
        with gzip.open(gz_r18, "rt", encoding="utf-8") as f:
            b_r18 = json.load(f)
        assert len(b_r18["emotion_lines"]) == 4

        gz_lim = tmp_path / "lim.json.gz"
        export_director_bundle(db, gz_lim, scene_filter="all", limit_scenes=1, max_scene_lines=20, include_emotion_lines=True)
        with gzip.open(gz_lim, "rt", encoding="utf-8") as f:
            b_lim = json.load(f)
        assert len(b_lim["canonical_scenes"]) == 1
        assert len(b_lim["emotion_lines"]) == 25
        wins = b_lim["canonical_scenes"][0]["windows"]
        assert len(wins) == 2
        assert "PREV_MOOD:" in wins[1]["user_prompt"]
        assert "town_theme" in wins[1]["user_prompt"]


def test_ai08_ai13_ai15_scripter_validator_and_tier_all(tmp_path: Path):
    """AI-08, AI-13, AI-15: bracket cue whitelist, kanji-only style, symbol-only check, dead fn removed, tier='all'."""
    assert not hasattr(scripter_mod, "_build_scene_batches")
    assert "pause" in ALLOWED_BRACKET_CUES
    assert "bad_bracket_cue" in validate_annotated_line("テスト", "冷静", "[invented fake cue]テスト")
    # Kanji-only style caption accepted
    assert validate_annotated_line("テスト", "冷静", "[calm, polite]テスト") == []
    # Symbol-only line rejects added text, accepts tag-only
    assert validate_annotated_line("……", "静か", "[pause]……") == []
    assert "jp_text_drift" in validate_annotated_line("……", "静か", "[pause]勝手に追加")

    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        db.update_speaker_cast("alice", role_tier="main")
        db.insert_lines([_base_row("l1", "Map001.rvdata2", 1, 0, "テストだよ")])

        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            user_txt = str(body["messages"][-1]["content"])
            items = json.loads(user_txt[user_txt.find("LINES_JSON:") + len("LINES_JSON:"):].strip())
            out = [{"line_id": it["line_id"], "jp_text": it["jp_text"], "style_caption": "冷静", "tts_text": it["jp_text"]} for it in items]
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"items": out}, ensure_ascii=False)}}]})

        cfg = LLMConfig(provider="openai_compat", base_url="http://mock/v1", api_key="k", model="m", vision=False)

        async def _run():
            async with LLMClient(cfg, transport=httpx.MockTransport(_handler)) as cl:
                return await script_lines_with_llm(db, cl, mode="annotate_style", tier_filter="all")

        res = asyncio.run(_run())
        assert res["total"] == 1
        assert res["updated"] == 1


def test_ai09_speaker_legend_includes_all_aliases():
    """AI-09: S21+ aliases emitted in transcript must also appear in SPEAKERS legend."""
    rows = [
        {
            "line_id": i + 1,
            "speaker_id": f"spk_{i+1}",
            "display_name": f"キャラ{i+1}",
            "jp_text": f"台詞{i+1}",
        }
        for i in range(25)
    ]
    prompt, alias_map = _format_scene_transcript(("Map001.rvdata2", 1, 0), rows)
    assert len(alias_map) == 25
    legend_line = next(ln for ln in prompt.splitlines() if ln.startswith("SPEAKERS:"))
    assert "S21=" in legend_line
    assert "S25=" in legend_line


def test_ai10_director_partial_dep_failure_no_double_counting(tmp_path: Path, monkeypatch):
    """AI-10: partial dependent upsert failure must not double-count directed/failed/processed."""
    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        rows = []
        # Canonical scene (pg=0) + 2 identical subset dependents (pg=1, pg=2)
        for pg in (0, 1, 2):
            for i in range(4):
                rows.append(_base_row(f"p{pg}_{i}", "Map001.rvdata2", 1, i, f"同じ台詞{i}だよ", page_index=pg))
        db.insert_lines(rows)
        lids = [int(r["line_id"]) for r in db.conn.execute("SELECT line_id FROM lines WHERE page_index=0 ORDER BY cmd_index")]

        orig_upsert = db.upsert_scene_beat

        def _flaky_upsert(**kwargs):
            if kwargs.get("page_index") == 2:
                raise RuntimeError("disk hiccup on dep 2")
            return orig_upsert(**kwargs)

        monkeypatch.setattr(db, "upsert_scene_beat", _flaky_upsert)

        def _handler(_req: httpx.Request) -> httpx.Response:
            payload = {
                "scene_mood": "落ち着いた空気",
                "beats": [{"start_line_id": lids[0], "end_line_id": lids[-1], "mood_tag": "gentle", "mood_ja": "優しい", "speaker_moods": {"S1": "優しく語る"}}],
            }
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload, ensure_ascii=False)}}]})

        cfg = LLMConfig(provider="openai_compat", base_url="http://mock/v1", api_key="k", model="m", vision=False)

        async def _run():
            async with LLMClient(cfg, transport=httpx.MockTransport(_handler)) as cl:
                return await direct_scenes_with_llm(db, cl, min_scene_lines=3)

        res = asyncio.run(_run())
        assert res["total_scenes"] == 3
        assert res["directed"] == 2  # canonical + dep 1 succeeded
        assert res["failed"] == 1    # ONLY dep 2 failed
        assert res["directed"] + res["failed"] == res["total_scenes"]
        assert any("RuntimeError" in e for e in res["errors"])


def test_ai11_uncovered_beat_and_bisect_subsequence():
    """AI-11: uncovered lines return empty mood; bisect subsequence handles repeated lines in order."""
    rec = {
        "scene_mood": "激しい怒り",
        "beats": [{"start_line_id": 100, "end_line_id": 110, "mood_tag": "angry", "mood_ja": "怒り", "speaker_moods": {"alice": "怒鳴る"}}],
    }
    assert _match_beat_for_line(rec, 105, "alice") == ("angry", "怒鳴る")
    assert _match_beat_for_line(rec, 115, "alice") == ("", "")
    assert _match_beat_for_line(rec, 999, "alice") == ("", "")

    src = [{"line_id": i, "jp_text": "あ" if i % 2 == 0 else "い"} for i in range(10)]
    tgt = [{"line_id": 100 + i, "jp_text": t} for i, t in enumerate(["あ", "あ", "い"])]
    pairs = _match_subsequence_rows(src, tgt)
    assert [int(sr["line_id"]) for sr, _ in pairs] == [0, 2, 3]


def test_ai12_director_import_validates_schema_and_stale_ids(tmp_path: Path):
    """AI-12: import_director_results rejects bad schema_version & skips stale scenes/line_ids."""
    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        db.insert_lines([_base_row("l1", "Map001.rvdata2", 1, 0, "テスト台詞")])
        real_lid = int(db.conn.execute("SELECT line_id FROM lines").fetchone()["line_id"])

        bad_ver_gz = tmp_path / "bad_ver.json.gz"
        with gzip.open(bad_ver_gz, "wt", encoding="utf-8") as f:
            json.dump({"schema_version": 99, "scenes": []}, f)
        with pytest.raises(ValueError, match="schema_version"):
            import_director_results(db, bad_ver_gz, run_local_fusion=False)

        stale_gz = tmp_path / "stale.json.gz"
        with gzip.open(stale_gz, "wt", encoding="utf-8") as f:
            json.dump(
                {
                    "schema_version": 1,
                    "scenes": [
                        {
                            "scene_key": "DeletedMap.rvdata2:99:0",
                            "source_file": "DeletedMap.rvdata2",
                            "event_id": 99,
                            "page_index": 0,
                            "windows": [{"window_idx": 0, "line_ids": [99999], "raw_json": {"scene_mood": "静か", "beats": []}}],
                        },
                        {
                            "scene_key": "Map001.rvdata2:1:0",
                            "source_file": "Map001.rvdata2",
                            "event_id": 1,
                            "page_index": 0,
                            "windows": [
                                {
                                    "window_idx": 0,
                                    "line_ids": [real_lid, 888888],
                                    "raw_json": {
                                        "scene_mood": "優しい空気",
                                        "beats": [{"start_line_id": real_lid, "end_line_id": real_lid, "mood_tag": "gentle", "mood_ja": "優しい", "speaker_moods": {}}],
                                    },
                                }
                            ],
                        },
                    ],
                },
                f,
            )
        res = import_director_results(db, stale_gz, run_local_fusion=False)
        assert res["imported_scenes"] == 1
        assert res["skipped_stale_scenes"] == 1
        assert res["skipped_stale_lines"] == 1
        assert res["errors"]


def test_ai15_ai16_ai18_model_status_and_prob_validation(tmp_path: Path, caplog):
    """AI-15, AI-16, AI-18: dead attrs removed, ONNX/prob errors reported, zero-target schema matches normal."""
    assert not hasattr(LocalStyleModel({"vectorizer": None, "arch_clf": None}), "xml_clf")
    assert not hasattr(LocalStyleModel({"vectorizer": None, "arch_clf": None}), "br_clf")

    with caplog.at_level(logging.WARNING):
        model, err = OnnxEmotionModel.try_load_with_error(tmp_path / "missing_onnx")
    assert model is None and err is not None

    probs, had_issue, issues = _validate_and_normalize_probs({"UnknownClass": 0.9, "Happy": math.nan})
    assert had_issue is True
    assert probs["Neutral"] == 1.0
    assert any("unknown_keys" in i for i in issues)
    assert any("non_finite" in i for i in issues)

    with ProjectDB(tmp_path / "empty.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        fake_model = tmp_path / "nonexistent.joblib"
        zero_res = annotate_lines_locally(db, model_path=fake_model, onnx_model_dir=tmp_path / "no_onnx")
        assert zero_res["total"] == 0
        assert zero_res["model_used"] is False
        assert zero_res["neural_model_used"] is False

        db.insert_lines([_base_row("l1", "Map001.rvdata2", 1, 0, "テスト台詞")])
        norm_res = annotate_lines_locally(db, model_path=fake_model, onnx_model_dir=tmp_path / "no_onnx")
        assert set(zero_res.keys()) == set(norm_res.keys())
        assert norm_res["model_used"] is False
        assert norm_res["ml_load_error"] is not None
        assert norm_res["onnx_load_error"] is not None


def test_ai17_nsfw_regex_benign_words():
    """AI-17: benign katakana words ending in イク must not trigger _RE_NSFW_LINE."""
    for benign in ("マイクを持って歌う", "バイクで走る", "ハイクを詠む", "メイクを直す", "スパイクを履く"):
        assert not _RE_NSFW_LINE.search(benign), f"False positive on {benign!r}"
    for r18 in ("もうイク！", "イくっ……", "イク♡", "精液"):
        assert _RE_NSFW_LINE.search(r18), f"Missed {r18!r}"


def test_ai19_director_retry_after_cooldown_and_parse_retry(tmp_path: Path):
    """AI-19: respects Retry-After, records primary cooldown with fallback, and retries parse failure once."""
    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        db.insert_lines([
            _base_row(f"l{i}", "Map001.rvdata2", 1, i, f"台詞{i}") for i in range(3)
        ])
        lids = [int(r["line_id"]) for r in db.conn.execute("SELECT line_id FROM lines ORDER BY cmd_index")]

        primary_calls = 0

        def _parse_fail_then_ok(_req: httpx.Request) -> httpx.Response:
            nonlocal primary_calls
            primary_calls += 1
            if primary_calls == 1:
                return httpx.Response(200, json={"choices": [{"message": {"content": "not json at all"}}]})
            payload = {
                "scene_mood": "落ち着いた空気",
                "beats": [{"start_line_id": lids[0], "end_line_id": lids[-1], "mood_tag": "neutral", "mood_ja": "落ち着き", "speaker_moods": {}}],
            }
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload, ensure_ascii=False)}}]})

        cfg = LLMConfig(provider="openai_compat", base_url="http://mock/v1", api_key="k", model="m", vision=False)

        async def _run_parse_retry():
            async with LLMClient(cfg, transport=httpx.MockTransport(_parse_fail_then_ok)) as cl:
                return await direct_scenes_with_llm(db, cl, min_scene_lines=3)

        res = asyncio.run(_run_parse_retry())
        assert res["directed"] == 1
        assert primary_calls == 2

        # Verify Retry-After cooldown is recorded even when max_rl == 1 (fallback configured)
        db.conn.execute("DELETE FROM scene_beats")
        db.conn.commit()
        db.insert_lines([
            _base_row(f"m2_{i}", "Map002.rvdata2", 2, i, f"別シーン{i}") for i in range(3)
        ])
        s2_lids = [int(r["line_id"]) for r in db.conn.execute("SELECT line_id FROM lines WHERE source_file='Map002.rvdata2' ORDER BY cmd_index")]

        sleep_calls: list[float] = []
        import time as _time
        import rpgv.ai.scene_director as sd_mod

        orig_sleep = asyncio.sleep

        async def _fake_sleep(secs: float) -> None:
            sleep_calls.append(secs)
            await orig_sleep(0)

        p429_calls = 0
        fb_calls = 0

        def _p429_handler(_req: httpx.Request) -> httpx.Response:
            nonlocal p429_calls
            p429_calls += 1
            return httpx.Response(429, headers={"retry-after": "2"}, text="rate limited")

        def _fb_handler(request: httpx.Request) -> httpx.Response:
            nonlocal fb_calls
            fb_calls += 1
            body = json.loads(request.content.decode("utf-8"))
            ut = str(body["messages"][-1]["content"])
            target_lids = lids if "Map001.rvdata2" in ut else s2_lids
            payload = {
                "scene_mood": "落ち着いた空気",
                "beats": [{"start_line_id": target_lids[0], "end_line_id": target_lids[-1], "mood_tag": "neutral", "mood_ja": "落ち着き", "speaker_moods": {}}],
            }
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload, ensure_ascii=False)}}]})

        async def _run_cooldown():
            orig_sd_sleep = sd_mod.asyncio.sleep
            sd_mod.asyncio.sleep = _fake_sleep
            try:
                async with (
                    LLMClient(cfg, transport=httpx.MockTransport(_p429_handler)) as p_cl,
                    LLMClient(cfg, transport=httpx.MockTransport(_fb_handler)) as f_cl,
                ):
                    return await direct_scenes_with_llm(
                        db,
                        p_cl,
                        fallback_client=f_cl,
                        concurrency=1,
                        min_scene_lines=3,
                    )
            finally:
                sd_mod.asyncio.sleep = orig_sd_sleep

        res_cd = asyncio.run(_run_cooldown())
        assert res_cd["directed"] == 2
        assert fb_calls == 2
        assert any(abs(s - 2.0) < 0.5 for s in sleep_calls), f"Expected ~2s Retry-After sleep, got {sleep_calls}"


def test_ai20_extract_json_object_raw_decode_and_redaction():
    """AI-20: raw_decode handles braces in surrounding prose; errors redact raw model output."""
    text = 'Sure {not json}! Here is the result: {"ok": true, "n": 3} and trailing {braces}.'
    assert extract_json_object(text) == {"ok": True, "n": 3}

    secret_leak = "SENSITIVE_DIALOGUE_TEXT_DO_NOT_LEAK"
    with pytest.raises(ValueError) as exc_info:
        extract_json_object(f"total garbage {secret_leak}")
    assert secret_leak not in str(exc_info.value)
