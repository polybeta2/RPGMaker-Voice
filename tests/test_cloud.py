import asyncio
from pathlib import Path
import httpx
from rpgv.cloud.audio_post import generate_mock_ogg, check_audio_quality, probe_audio_stats
from rpgv.cloud.tts_client import IrodoriTTSClient, run_batch_synthesis
from rpgv.db import ProjectDB


def test_mock_ogg_and_quality_gate(tmp_path: Path):
    ogg = tmp_path / "sample.ogg"
    dur_ms = generate_mock_ogg(ogg, duration_sec=0.5)
    assert ogg.exists()
    assert 350 <= dur_ms <= 650
    probed_ms, max_db = probe_audio_stats(ogg)
    assert 350 <= probed_ms <= 650
    assert max_db > -45.0
    assert check_audio_quality("こんにちは", 800, -16.0) is None
    assert check_audio_quality("こんにちは", 800, -60.0) == "near_silence"
    assert check_audio_quality("こんにちは", 25000, -16.0) == "duration_too_long"


def test_dry_run_batch_synthesis(tmp_path: Path):
    db = ProjectDB(tmp_path / "project.db")
    db.init_schema()
    db.upsert_speaker("alice", "アリス", enabled=True)
    db.insert_lines([
        {
            "loc_key": "map:001:ev:1:pg:0:idx:0",
            "source_file": "Map001.json",
            "map_id": 1, "event_id": 1, "page_index": 0, "cmd_index": 0,
            "face_name": "", "face_index": 0, "raw_speaker": "アリス",
            "raw_text": "こんにちは！", "clean_text": "こんにちは！",
            "text_hash": "1111222233334444", "speaker_id": "alice",
            "jp_text": "こんにちは！", "jp_source": "native",
            "style_caption": "明るく", "tts_text": "こんにちは！",
            "dedup_key": "deadbeef00001111", "status": "prepared",
        }
    ])
    stats = asyncio.run(run_batch_synthesis(db, tmp_path, client=None, dry_run=True))
    assert stats["succeeded"] == 1
    assert (tmp_path / "audio" / "alice" / "deadbeef00001111.ogg").exists()
    db.close()


def test_tts_client_payload_and_auth():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["auth"] = request.headers.get("authorization")
        captured["path"] = request.url.path
        captured["body"] = request.read().decode("utf-8")
        return httpx.Response(200, content=b"RIFFmockwav")

    async def _go():
        transport = httpx.MockTransport(handler)
        async with IrodoriTTSClient("https://demo.trycloudflare.com", "secret-tok", transport=transport) as c:
            data = await c.synthesize(
                text="こんにちは",
                voice="alice",
                style_caption="優しく",
                seed=42,
            )
            assert data == b"RIFFmockwav"

    asyncio.run(_go())
    import json
    assert captured["auth"] == "Bearer secret-tok"
    assert captured["path"] == "/v1/audio/speech"
    parsed = json.loads(captured["body"])
    assert parsed["irodori"]["style_caption"] == "優しく"
    assert parsed["irodori"]["seed"] == 42


def test_batch_synthesis_respects_cancel_event(tmp_path: Path):
    cancel = asyncio.Event()
    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        db.insert_lines([
            {
                "loc_key": f"map:001:ev:1:pg:0:idx:{i}",
                "source_file": "Map001.json",
                "cmd_index": i,
                "raw_text": f"台詞{i}",
                "clean_text": f"台詞{i}",
                "text_hash": f"{i:016x}",
                "speaker_id": "alice",
                "jp_text": f"台詞{i}",
                "tts_text": f"台詞{i}",
                "dedup_key": f"dk_{i:04d}",
                "status": "prepared",
            }
            for i in range(6)
        ])

        seen: list[dict] = []

        def _on_item(item: dict) -> None:
            seen.append(item)
            if len(seen) >= 2:
                cancel.set()

        res = asyncio.run(
            run_batch_synthesis(
                db,
                tmp_path,
                client=None,
                dry_run=True,
                concurrency=1,
                cancel_event=cancel,
                on_item_done=_on_item,
            )
        )
        assert res["cancelled"] is True
        assert 2 <= res["succeeded"] < 6
        assert len(seen) == res["succeeded"]


def test_supporting_non_r18_filter_and_locked_voice(tmp_path: Path):
    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("hero", "Hero", enabled=True)
        db.update_speaker_cast("hero", role_tier="main", ref_audio_path="cast/hero.wav")
        db.upsert_speaker("supp_ok", "SuppOK", enabled=True)
        db.update_speaker_cast("supp_ok", role_tier="supporting", ref_audio_path="cast/supp_ok.wav")
        db.upsert_speaker("supp_nolock", "SuppNoLock", enabled=True)
        db.update_speaker_cast("supp_nolock", role_tier="supporting")

        db.insert_lines([
            {
                "loc_key": "map:001:ev:1:pg:0:idx:0",
                "source_file": "Map001.json",
                "event_id": 1,
                "cmd_index": 0,
                "raw_text": "普通の会話です。",
                "clean_text": "普通の会話です。",
                "text_hash": "a001",
                "speaker_id": "supp_ok",
                "jp_text": "普通の会話です。",
                "tts_text": "普通の会話です。",
                "dedup_key": "dk_supp_sfw",
                "status": "prepared",
            },
            {
                "loc_key": "ce:2001:ev:2001:pg:0:idx:0",
                "source_file": "CommonEvents.rvdata2",
                "event_id": 2001,
                "cmd_index": 0,
                "picture_name": "ev_test_h1",
                "raw_text": "イベントシーン。",
                "clean_text": "イベントシーン。",
                "text_hash": "a002",
                "speaker_id": "supp_ok",
                "jp_text": "イベントシーン。",
                "tts_text": "イベントシーン。",
                "dedup_key": "dk_supp_r18",
                "status": "prepared",
            },
            {
                "loc_key": "map:001:ev:2:pg:0:idx:0",
                "source_file": "Map001.json",
                "event_id": 2,
                "cmd_index": 0,
                "raw_text": "主人公の台詞。",
                "clean_text": "主人公の台詞。",
                "text_hash": "a003",
                "speaker_id": "hero",
                "jp_text": "主人公の台詞。",
                "tts_text": "主人公の台詞。",
                "dedup_key": "dk_main_sfw",
                "status": "prepared",
            },
            {
                "loc_key": "map:001:ev:3:pg:0:idx:0",
                "source_file": "Map001.json",
                "event_id": 3,
                "cmd_index": 0,
                "raw_text": "未ロック配角。",
                "clean_text": "未ロック配角。",
                "text_hash": "a004",
                "speaker_id": "supp_nolock",
                "jp_text": "未ロック配角。",
                "tts_text": "未ロック配角。",
                "dedup_key": "dk_supp_nolock",
                "status": "prepared",
            },
        ])

        groups = db.get_pending_synth_groups(
            tier_filter="supporting",
            scene_filter="non_r18",
            require_locked_voice=True,
        )
        assert [g["dedup_key"] for g in groups] == ["dk_supp_sfw"]

        r18_groups = db.get_pending_synth_groups(
            tier_filter="supporting",
            scene_filter="r18",
            require_locked_voice=True,
        )
        assert [g["dedup_key"] for g in r18_groups] == ["dk_supp_r18"]
