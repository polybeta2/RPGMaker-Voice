"""Tests for zero-cost local Python + optional distilled ML style_caption & Irodori-TTS v5 tag engine."""

from __future__ import annotations

import re
from pathlib import Path

from rpgv.ai.local_style import (
    OnnxEmotionModel,
    PersonaProfile,
    annotate_lines_locally,
    generate_line_style,
    infer_persona_profile,
    train_local_style_model,
)
from rpgv.ai.scripter import validate_annotated_line
from rpgv.db import ProjectDB

_RE_STRIP = re.compile(r"</?[a-zA-Z0-9_]+>|\[[^\[\]]+\]")


def test_sfw_rules_preserve_text_and_apply_irodori_v5_tags():
    cases = [
        ("（馬鹿に皮肉は通じませんか……）", PersonaProfile(cool=True), "<whisper>"),
        ("……っと、当事者が仲間にいるではないか。", PersonaProfile(dignified=True), "<soft>……っと、</soft>"),
        ("ぐすっ……ぐすん……", PersonaProfile(shy=True), "[trembling breath]"),
        ("そんなわけないでしょ……！\nおかしい、どこに消えたのだ……！？", PersonaProfile(), "[sharp gasp]"),
        ("裏山は、村の北だったよね。\n急がないと、ハンスさんが……！", PersonaProfile(), "<fast>"),
        ("……いつまで過去の憎悪に踊らされているのです！\nしがらみなど捨て、未来に目を向けなさい！", PersonaProfile(dignified=True), "<forceful>"),
        ("ふふっ、数千人が収容できる広さはあるぞ。\nこの城を、拠点として使うが良い。", PersonaProfile(dignified=True), "[soft breathy chuckle]"),
        ("裏山でみんなが集めた品物だよ。\nどしどし買っていってね♪", PersonaProfile(cheerful=True), "[cheerful, animated]"),
    ]
    for jp, prof, expected_substr in cases:
        style, tts = generate_line_style(jp, is_r18=False, persona=prof)
        assert expected_substr in tts, f"Expected {expected_substr!r} in {tts!r}"
        assert _RE_STRIP.sub("", tts) == jp, f"Verbatim JP altered: {tts!r}"
        assert validate_annotated_line(jp, style, tts) == [], f"Invalid annotation: {style!r} / {tts!r}"


def test_persona_differentiates_identical_sfw_lines():
    jp = "その宝玉だが、今は行方不明ではなかったか？\n過去に、ラミア族とスキュラ族の争いで――"
    p_young = infer_persona_profile("元気な少女", "明るい少女の声")
    p_queen = infer_persona_profile("威厳ある魔王・女王", "冷たく重厚な声")
    st1, tts1 = generate_line_style(jp, is_r18=False, persona=p_young)
    st2, tts2 = generate_line_style(jp, is_r18=False, persona=p_queen)
    assert st1 != st2
    assert "<slow>" in tts2
    assert _RE_STRIP.sub("", tts1) == jp
    assert _RE_STRIP.sub("", tts2) == jp


def test_r18_dignified_short_line_avoids_contradictory_tags_and_slow_pause():
    """Regression: dignified persona on a short comma-split line must not emit conflicting
    `[authoritative, alluring]` or wrap the whole short clause in `<slow>`."""
    jp = "余の部屋で作ってもらおう、ほらほら……"
    style, tts = generate_line_style(jp, is_r18=True, persona=PersonaProfile(dignified=True), ev_stage="mid")
    assert "[authoritative, alluring]" not in tts
    assert "[alluring, calm]" in tts
    assert "<slow>" not in tts
    assert _RE_STRIP.sub("", tts) == jp
    assert validate_annotated_line(jp, style, tts) == []


def test_r18_rules_cover_teasing_breathless_and_stutter():
    r18_cases = [
        ("ふふっ……どうかしら？　気持ちいいでしょう♡", PersonaProfile(seductive=True), "[soft breathy giggle]"),
        ("あ、あんっ……や、やめて……っ", PersonaProfile(shy=True), "[trembling breath]"),
        ("んぁっ……はぁ……っ！", PersonaProfile(), "[breathy panting]"),
        ("きゃっ……やめてっ！！", PersonaProfile(), "[sharp gasp]"),
    ]
    for jp, prof, expected in r18_cases:
        style, tts = generate_line_style(jp, is_r18=True, persona=prof, ev_stage="mid")
        assert expected in tts, f"Expected {expected!r} in {tts!r}"
        assert _RE_STRIP.sub("", tts) == jp
        assert validate_annotated_line(jp, style, tts) == []


def test_db_batch_auto_style_and_distilled_model_roundtrip(tmp_path: Path):
    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        db.update_speaker_cast("alice", role_tier="main", persona_summary="威厳ある魔王の少女")

        rows = []
        # 220 synthetic pre-annotated rows so train_local_style_model can distill
        for i in range(220):
            is_tease = i % 2 == 0
            jp = f"ふふっ、どうかしら？{i}♡" if is_tease else f"はぁ……んぁっ……{i}っ"
            st = "妖艶にからかうように甘く囁く" if is_tease else "息を乱しながら甘く喘ぐ"
            rows.append({
                "loc_key": f"ce:2001:ev:2001:pg:0:idx:{i}",
                "source_file": "CommonEvents.rvdata2",
                "event_id": 2001,
                "cmd_index": i,
                "picture_name": "ev_test_1" if i == 0 else "",
                "raw_text": jp,
                "clean_text": jp,
                "text_hash": f"h{i:05d}",
                "speaker_id": "alice",
                "jp_text": jp,
                "style_caption": st,
                "tts_text": jp,
                "dedup_key": f"dk_pre_{i}",
                "status": "prepared",
            })
        # 2 unannotated rows (1 SFW, 1 R18) + 1 already done row (must NOT be touched!)
        rows.extend([
            {
                "loc_key": "map:001:ev:1:pg:0:idx:0",
                "source_file": "Map001.rvdata2",
                "event_id": 1,
                "cmd_index": 0,
                "raw_text": "余に刃向かうとはいい度胸だ！",
                "clean_text": "余に刃向かうとはいい度胸だ！",
                "text_hash": "sfw_u1",
                "speaker_id": "alice",
                "jp_text": "余に刃向かうとはいい度胸だ！",
                "status": "prepared",
            },
            {
                "loc_key": "ce:2001:ev:2001:pg:0:idx:999",
                "source_file": "CommonEvents.rvdata2",
                "event_id": 2001,
                "cmd_index": 999,
                "raw_text": "ほら、もっと近くに来なさい……♡",
                "clean_text": "ほら、もっと近くに来なさい……♡",
                "text_hash": "r18_u1",
                "speaker_id": "alice",
                "jp_text": "ほら、もっと近くに来なさい……♡",
                "status": "prepared",
            },
            {
                "loc_key": "map:001:ev:2:pg:0:idx:0",
                "source_file": "Map001.rvdata2",
                "event_id": 2,
                "cmd_index": 0,
                "raw_text": "すでに合成済みの台詞。",
                "clean_text": "すでに合成済みの台詞。",
                "text_hash": "done_1",
                "speaker_id": "alice",
                "jp_text": "すでに合成済みの台詞。",
                "tts_text": "すでに合成済みの台詞。",
                "dedup_key": "dk_done_1",
                "status": "done",
            },
        ])
        db.insert_lines(rows)

        model_path = tmp_path / "style.joblib"
        train_res = train_local_style_model(db, model_path, max_features=5000)
        assert model_path.exists()
        assert train_res["val_accuracy"] >= 0.9

        res = annotate_lines_locally(db, scene_filter="all", model_path=model_path)
        assert res["updated"] == 2
        assert res["sfw"] == 1
        assert res["r18"] == 1
        assert res["model_used"] is True

        # Ensure status='done' line was NOT modified
        done_row = db.conn.execute("SELECT style_caption, status FROM lines WHERE loc_key='map:001:ev:2:pg:0:idx:0'").fetchone()
        assert done_row["status"] == "done"
        assert done_row["style_caption"] == ""


def test_universal_neural_emotion_fusion_covers_all_10_classes(tmp_path: Path):
    # Graceful fallback when ONNX directory is missing
    assert OnnxEmotionModel.try_load(tmp_path / "does_not_exist") is None

    # Plain ambiguous SFW lines without punctuation cues gain rich emotion via neural_emotion
    cases = [
        ("そんなこと、二度と口にしないでください。", "Angry", 0.78, "[angry, fierce]"),
        ("まったく、汚らわしい話ですね。", "Disgusted", 0.72, "[disgusted, cold]"),
        ("そ、そんなに見つめられると困ります。", "Embarrassed", 0.75, "[embarrassed, flustered]"),
        ("誰か……そこにいるのですか。", "Fearful", 0.74, "[fearful, trembling]"),
        ("今日はとてもいい天気ですね。", "Happy", 0.80, "[cheerful, animated]"),
        ("もう二度と会えないのですね……", "Sad", 0.76, "[sorrowful, soft]"),
        ("えっ、あなたがその勇者様だったのですか。", "Surprised", 0.78, "[astonished, flustered]"),
        ("ここは港町の宿屋です。", "Neutral", 0.85, "[calm, polite]"),
        # Game-agnostic intimate detection even when is_r18=False (no ev_/cg_/♡ cues!)
        ("はぁ……もっと近くに来て……", "Sexual1", 0.82, "[breathless, breathy]"),
        ("んっ……あぁ……", "Sexual2", 0.80, "[breathy moan]"),
    ]
    for jp, emo, conf, expected in cases:
        style, tts = generate_line_style(
            jp,
            is_r18=False,
            persona=PersonaProfile(),
            neural_emotion=emo,
            neural_confidence=conf,
        )
        assert expected in tts, f"For {emo}: expected {expected!r} in {tts!r}"
        assert _RE_STRIP.sub("", tts) == jp
        assert validate_annotated_line(jp, style, tts) == []

    # Hard structural cues (inner thought) are NOT overwritten by neural emotion
    st, tts = generate_line_style(
        "（まずいな、今すぐ逃げないと……）",
        is_r18=False,
        neural_emotion="Fearful",
        neural_confidence=0.90,
    )
    assert "<whisper>" in tts
    assert validate_annotated_line("（まずいな、今すぐ逃げないと……）", st, tts) == []

    # Happy multi-exclamation clears leftover <forceful> tag
    st_h, tts_h = generate_line_style(
        "やったぁ！　ついに勝ったよ！",
        is_r18=False,
        neural_emotion="Happy",
        neural_confidence=0.95,
    )
    assert "[cheerful, animated]" in tts_h
    assert "<forceful>" not in tts_h
    assert validate_annotated_line("やったぁ！　ついに勝ったよ！", st_h, tts_h) == []


def test_real_universal_onnx_model_if_present():
    model_dir = Path(__file__).resolve().parent.parent / "models" / "universal_style_ja"
    model = OnnxEmotionModel.try_load(model_dir)
    if model is None:
        return  # Optional local artifact; skip cleanly in clean CI checkouts

    texts = [
        "よくも仲間を傷つけたな！　絶対に許さない！",
        "やったぁ！　ついに魔王城の扉が開いたよ！　みんなありがとう！",
        "ごめんね……私、約束を守れなかった……もう会えないんだね。",
        "えっ！？　まさか、あなたが伝説の勇者様だったんですか！？",
    ]
    labels, confs, probs = model.predict_batch(texts, batch_size=4)
    assert labels == ["Angry", "Happy", "Sad", "Surprised"]
    assert all(c >= 0.70 for c in confs)
    assert all(abs(sum(p.values()) - 1.0) < 0.02 for p in probs)


def test_scene_smoothing_prevents_affectionate_to_authoritative_whiplash(tmp_path: Path):
    """Part A: proud archaic character speaking affectionately with locked face must NOT snap to <forceful>."""
    from rpgv.ai.local_style import smooth_scene_emotions

    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        db.update_speaker_cast("alice", role_tier="main", persona_summary="威厳ある魔王の少女")
        db.upsert_speaker("narrator", "Narrator", enabled=False)

        # Same scene (Map001, ev=10, pg=0): affectionate scene with narrator cue & locked blushing face (alice_fc1:3)
        rows = [
            {
                "loc_key": "map:001:ev:10:pg:0:idx:0",
                "source_file": "Map001.rvdata2",
                "event_id": 10,
                "page_index": 0,
                "cmd_index": 0,
                "speaker_id": "narrator",
                "bgm_name": "sweet_daily",
                "raw_text": "アリスは頬を赤らめて甘えるようにすり寄ってきた。",
                "clean_text": "アリスは頬を赤らめて甘えるようにすり寄ってきた。",
                "jp_text": "アリスは頬を赤らめて甘えるようにすり寄ってきた。",
                "text_hash": "sc_n0",
                "status": "prepared",
            },
            {
                "loc_key": "map:001:ev:10:pg:0:idx:1",
                "source_file": "Map001.rvdata2",
                "event_id": 10,
                "page_index": 0,
                "cmd_index": 1,
                "face_name": "alice_fc1",
                "face_index": 3,
                "bgm_name": "sweet_daily",
                "scene_cues": "balloon:heart",
                "speaker_id": "alice",
                "raw_text": "うふふ、ルカったら可愛いのじゃ♪",
                "clean_text": "うふふ、ルカったら可愛いのじゃ♪",
                "jp_text": "うふふ、ルカったら可愛いのじゃ♪",
                "text_hash": "sc_a1",
                "status": "prepared",
            },
            {
                # Archaic pronoun + single exclamation + command-like wording, STILL same blushing face!
                "loc_key": "map:001:ev:10:pg:0:idx:2",
                "source_file": "Map001.rvdata2",
                "event_id": 10,
                "page_index": 0,
                "cmd_index": 2,
                "face_name": "alice_fc1",
                "face_index": 3,
                "bgm_name": "sweet_daily",
                "speaker_id": "alice",
                "raw_text": "ほら、余のそばから離れるでないぞ！",
                "clean_text": "ほら、余のそばから離れるでないぞ！",
                "jp_text": "ほら、余のそばから離れるでないぞ！",
                "text_hash": "sc_a2",
                "status": "prepared",
            },
            {
                # Explicit turning point: face changes to angry expression + shake + anger balloon!
                "loc_key": "map:001:ev:10:pg:0:idx:3",
                "source_file": "Map001.rvdata2",
                "event_id": 10,
                "page_index": 0,
                "cmd_index": 3,
                "face_name": "alice_fc1",
                "face_index": 7,
                "bgm_name": "boss_battle",
                "scene_cues": "shake,balloon:anger",
                "speaker_id": "alice",
                "raw_text": "貴様、余の大切な者を傷つけるとは許さん！！",
                "clean_text": "貴様、余の大切な者を傷つけるとは許さん！！",
                "jp_text": "貴様、余の大切な者を傷つけるとは許さん！！",
                "text_hash": "sc_a3",
                "status": "prepared",
            },
        ]
        db.insert_lines(rows)

        # Verify smoothing detects face lock on line 2 and explicit turning point on line 3
        db_rows = [dict(r) for r in db.conn.execute("SELECT * FROM lines ORDER BY cmd_index ASC").fetchall()]
        sm = smooth_scene_emotions(db_rows)
        l2_id = db_rows[2]["line_id"]
        l3_id = db_rows[3]["line_id"]
        assert sm[l2_id]["face_locked"] is True
        assert sm[l2_id]["scene_mood"] in ("affectionate", "playful")
        assert sm[l3_id]["face_changed"] is True

        res = annotate_lines_locally(db, scene_filter="non_r18", scene_smoothing=True)
        assert res["scene_smoothing"] is True
        l2 = db.conn.execute("SELECT style_caption, tts_text FROM lines WHERE line_id = ?", (l2_id,)).fetchone()
        l3 = db.conn.execute("SELECT style_caption, tts_text FROM lines WHERE line_id = ?", (l3_id,)).fetchone()
        # Line 2 MUST stay warm/playful-strict without harsh <forceful>
        assert "<forceful>" not in l2["tts_text"]
        assert "甘える" in l2["style_caption"] or "可愛" in l2["style_caption"]
        assert validate_annotated_line(db_rows[2]["jp_text"], l2["style_caption"], l2["tts_text"]) == []
        # Line 3 MUST switch to angry/forceful after face_changed + shake + balloon:anger
        assert "<forceful>" in l3["tts_text"]
        assert validate_annotated_line(db_rows[3]["jp_text"], l3["style_caption"], l3["tts_text"]) == []


def test_local_style_fuses_persisted_scene_beat_maps(tmp_path: Path):
    """Part C fusion: cached scene_beats guide local style_caption while keeping verbatim tts_text."""
    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        db.update_speaker_cast("alice", role_tier="main", persona_summary="威厳ある魔王")
        db.insert_lines([
            {
                "loc_key": "map:005:ev:2:pg:0:idx:0",
                "source_file": "Map005.rvdata2",
                "event_id": 2,
                "page_index": 0,
                "cmd_index": 0,
                "speaker_id": "alice",
                "raw_text": "余の隣に座るが良い！",
                "clean_text": "余の隣に座るが良い！",
                "jp_text": "余の隣に座るが良い！",
                "text_hash": "beat_a1",
                "status": "prepared",
            }
        ])
        lid = int(db.conn.execute("SELECT line_id FROM lines").fetchone()["line_id"])
        db.upsert_scene_beat(
            source_file="Map005.rvdata2",
            event_id=2,
            page_index=0,
            scene_mood="甘え合う二人きりの空気",
            beats=[{
                "start_line_id": lid,
                "end_line_id": lid,
                "mood_tag": "affectionate",
                "mood_ja": "甘え・親密",
                "speaker_moods": {"alice": "甘えるように柔らかく、強がっても可愛らしさを残す"},
            }],
            model_used="mock-director",
        )
        assert db.count_scene_beats() == 1

        res = annotate_lines_locally(db, use_scene_beats=True, scene_smoothing=True)
        assert res["scene_beats_applied"] == 1
        row = db.conn.execute("SELECT style_caption, tts_text FROM lines WHERE line_id = ?", (lid,)).fetchone()
        assert "甘えるように柔らかく" in row["style_caption"]
        assert "<forceful>" not in row["tts_text"]
        assert _RE_STRIP.sub("", row["tts_text"]) == "余の隣に座るが良い！"
        assert validate_annotated_line("余の隣に座るが良い！", row["style_caption"], row["tts_text"]) == []


def test_beat_fusion_dedup_deadpan_and_cheerful_double_excl():
    """Live-audit regression: no duplicate 強がり suffix, no forced laugh on robotic speakers, cheerful !! rule."""
    # 1. Shopkeeper / Sonia cheerful double exclamation should NOT be stern/commanding
    st_shop, tts_shop = generate_line_style("お見事！　はい、賞品だよ！")
    assert "明るく" in st_shop and "[cheerful, animated]" in tts_shop
    assert "<forceful>" not in tts_shop

    st_sonia, tts_sonia = generate_line_style("よぉし！　私の腕前を見せてあげるわ！")
    assert "明るく" in st_sonia and "<forceful>" not in tts_sonia

    # 2. Duplicate stem suppression: speaker_beat_mood already mentions 強がり
    st_dup, _ = generate_line_style(
        "余は子供ではない！",
        persona=infer_persona_profile("威厳ある魔王"),
        scene_mood="playful",
        speaker_beat_mood="はしゃぎを隠さず、強がりも可愛く",
    )
    assert st_dup == "はしゃぎを隠さず、強がりも可愛く"

    # 3. Deadpan/robotic speaker keeps verbatim mood without forced playful laugh suffix
    st_bot, _ = generate_line_style(
        "メイドVSメカめいド……",
        scene_mood="playful",
        speaker_beat_mood="機械的に淡々と実況する",
    )
    assert st_bot == "機械的に淡々と実況する"


def test_p0_r18_serious_onnx_soft_calibration():
    """P0: ONNX sensual/warm evidence overrides SLM R18 `serious` over-prediction when Angry/Fearful is low."""
    from rpgv.ai.local_style import smooth_scene_emotions

    rows = [
        {"line_id": 1, "speaker_id": "s1", "jp_text": "ふふっ、もっと近くにおいで……", "is_r18": True},
        {"line_id": 2, "speaker_id": "s1", "jp_text": "逃がさないからね。", "is_r18": False},
    ]
    raw_probs = {
        1: {"Sexual1": 0.55, "Sexual2": 0.15, "Happy": 0.12, "Neutral": 0.10, "Angry": 0.03, "Fearful": 0.05},
        2: {"Sexual1": 0.55, "Sexual2": 0.15, "Happy": 0.12, "Neutral": 0.10, "Angry": 0.03, "Fearful": 0.05},
    }
    sm = smooth_scene_emotions(rows, raw_probs_by_lid=raw_probs, beat_mood_by_lid={1: "serious", 2: "serious"})
    assert sm[1]["scene_mood"] == "intimate"
    assert sm[2]["scene_mood"] == "serious"  # SFW respects SLM beat tag


def test_p0_truncated_json_beat_salvage_and_p1_mood_first_order():
    """P0 truncated JSON salvage recovers closed beats; P1 Mood-First puts why & mood_ja before mood_tag."""
    import importlib.util

    w_spec = importlib.util.spec_from_file_location(
        "cloud_director_worker", Path(__file__).resolve().parents[1] / "colab" / "cloud_director_worker.py"
    )
    assert w_spec and w_spec.loader
    w_mod = importlib.util.module_from_spec(w_spec)
    w_spec.loader.exec_module(w_mod)

    truncated = (
        '{"scene_mood":"甘くからかう空気","beats":['
        '{"start_line_id":1,"end_line_id":5,"why":"軽口","mood_ja":"甘くからかう","mood_tag":"playful","speaker_moods":{"S1":"優しく笑う"}},'
        '{"start_line_id":6,"end_line_id":12,"why":"途切れたビート","mood_ja":"甘い'
    )
    salvaged = w_mod._extract_json_obj(truncated)
    assert salvaged is not None
    assert salvaged["scene_mood"] == "甘くからかう空気"
    assert len(salvaged["beats"]) == 1
    assert salvaged["beats"][0]["mood_tag"] == "playful"

    p_spec = importlib.util.spec_from_file_location(
        "prepare_sft_dataset", Path(__file__).resolve().parents[1] / "scripts" / "prepare_sft_dataset.py"
    )
    assert p_spec and p_spec.loader
    p_mod = importlib.util.module_from_spec(p_spec)
    p_spec.loader.exec_module(p_mod)

    reordered = p_mod._reorder_beat_mood_first({
        "scene_mood": "test",
        "beats": [
            {
                "start_line_id": 1,
                "end_line_id": 5,
                "why": "x",
                "mood_tag": "gentle",
                "mood_ja": "優しい",
                "speaker_moods": {"S1": "穏やか"},
            }
        ],
    })
    keys = list(reordered["beats"][0].keys())
    assert keys.index("why") < keys.index("mood_ja") < keys.index("mood_tag") < keys.index("speaker_moods")




