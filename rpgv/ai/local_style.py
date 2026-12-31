"""Zero-cost local Python + universal CPU ONNX neural style_caption & Irodori-TTS v5 tag generator.

Grounded in:
1. Official Aratako/Irodori-TTS v5 inference spec (`docs/inference.md` & `docs/tags.csv` Tier-1 vocabulary)
2. Universal Japanese anime/RPG + everyday dialogue emotion classifier (`modernbert-ja-30m` INT8 ONNX,
   trained on public Galgame_Speech_SER_16kHz + WRIME v2; runs on CPU via `onnxruntime` + `tokenizers`, zero PyTorch)
3. Structural clause-level Japanese prosody rules (pauses, asides, inner thoughts, emphasis, stutters, persona)
4. Optional compact (<10 MB) per-game scikit-learn char-ngram booster distilled from workspace annotations.

Guarantees:
- Exact verbatim preservation of `jp_text` (zero Japanese characters altered/dropped)
- 100% balanced XML tags & Tier-1 English bracket cues (zero invalid tags)
- Zero API calls, zero PyTorch/GPU requirement on user PC.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

from rpgv.ai.r18 import r18_events_cte_sql, r18_predicate_sql
from rpgv.ai.scripter import validate_annotated_line
from rpgv.db import ProjectDB
from rpgv.script.chunks import compute_dedup_key

logger = logging.getLogger(__name__)

AutoSceneFilter = Literal["all", "r18", "non_r18"]

# --- Structural Japanese linguistic patterns ---
_RE_SMALL_KANA = re.compile(r"[ぁぃぅぇぉァィゥェォ]")
_RE_STUTTER = re.compile(r"([ぁ-んァ-ン])[、,・…]+(\1)")
_RE_ASIDE_OPEN = re.compile(r"^((?:…+|――+)(?:っと|おっと|おっ|あっと|んっ?)[、,。]?)")
_RE_INNER_THOUGHT = re.compile(r"^[（(](.+)[）)]$", re.DOTALL)
_RE_SOB = re.compile(r"ぐすっ|ぐすん|ひっく|うぅっ|しくしく|うわぁん|えぐっ|うっ……")
_RE_LAUGH_WARM = re.compile(r"うふふ|えへへ|あはは|キャハハ|きゃはは|アハハ|エヘヘ|にひひ")
_RE_LAUGH_TEASE = re.compile(r"ふふふ|ふふっ|くくっ|くくく|ククク|フフフ|ほほほ|おほほ|くすっ|くすくす")
_RE_SIGH_WORD = re.compile(r"はぁ…|ふぅ…|やれやれ|まったく|相変わらず|しょうがない|仕方ない|困った|疲れた")
_RE_URGENT = re.compile(r"急がないと|急げ|時間がない|逃げろ|逃げて|やばい|まずい|早く|待って|助けて|危ない|気をつけて")
_RE_SHOCK = re.compile(r"そんなわけ|まさか|うそ|嘘|信じられ|なんですって|なんだって|えっ！？|なっ！？|ばかな|馬鹿な|ありえない")
_RE_COMMAND = re.compile(
    r"(?:なさい|しろ|せよ|やめろ|黙れ|下がれ|聞け|見ろ|出せ|来い|行け|せんぞ|許さん|覚悟しろ|のじゃ|がいい)[！!]*$"
)
_RE_SCOLD = re.compile(r"愚か|馬鹿|貴様|許さない|許さん|ふざけるな|いい加減に|何をしている|いつまで")
_RE_ARCHAIC = re.compile(r"余[はがをの]|我[はがをの]|貴様|のじゃ|せんぞ|おらん|おらぬ|たる|ゆえに|であれ")
_RE_POLITE = re.compile(r"(?:です|ます|ました|ません|でしょうか|ください|下さい|ございます|ましょう)[。！？!?…♡♥♪]*$")
_RE_PLEAD = re.compile(r"お願い|やめて|許して|助けて|だめ|ダメ|もう無理|無理っ|ごめん|すみません|嫌っ|いやっ")
_RE_DEFLATED_END = re.compile(r"(?:じゃない|ない|無理|だめ|ダメ|かな|かも|けど|のに|のにね|だけ|だけど|なぁ|なあ)…+$")
_RE_PAIN_WORD = re.compile(r"苦し|痛い|痛っ|くっ…|ぐっ…|うぐっ|ぎゃ|きゃっ|いやぁ|やだぁ")
_RE_TEASE_WORD = re.compile(r"どうかしら|どうかな|気持ちいい|いいでしょ|可愛い|かわいい|お似合い|逃げる|ほら[、,]|さあ[、,]")
_RE_EMPHASIS_ADVERB = re.compile(r"(絶対に|必ず|決して|本当に|まったく|厚かましくも|盗人のように|どしどし|今すぐ|余の沽券)")

# Stage direction / narrator & BGM / scene-cue emotion detectors (Part A + D)
_RE_NARRATOR_AFFECTION = re.compile(
    r"頬を赤らめ|照れ|甘え|すり寄|抱きつ|寄り添|微笑|優しく|くすくす|可愛|うっとり|顔を赤く|撫で|キス|口づけ"
)
_RE_NARRATOR_TENSE = re.compile(r"殺気|睨み|剣を抜|襲い掛|爆発|震え|悲鳴|血|倒れ|怒鳴|激昂|敵意|戦闘")
_RE_NARRATOR_SAD = re.compile(r"涙|泣き|すすり|悲し|俯き|寂し|別れ|失っ|項垂れ|静かに目を閉じ")

_RE_BGM_BATTLE = re.compile(r"boss|battle|crisis|danger|enemy|war|fight|chaos|attack|sitenno|combat|urgent", re.IGNORECASE)
_RE_BGM_SAD = re.compile(r"sad|sorrow|requiem|elegy|cry|tear|melancholy|memory|tragic|lonely|farewell", re.IGNORECASE)
_RE_BGM_WARM = re.compile(r"sweet|love|romance|gentle|warm|inn|town|village|daily|peace|comedy|fun|happy|heal|home|mura", re.IGNORECASE)
_RE_BGM_INTIMATE = re.compile(r"ero|ecchi|night|seduce|lust|tempt|h_scene|scene_h|pink|bedroom", re.IGNORECASE)
_RE_BGM_TENSE = re.compile(r"horror|dark|creepy|dungeon|ominous|mystery|castle|demon|maou|cave|danger", re.IGNORECASE)
_RE_BEAT_WARM = re.compile(
    r"可愛|照れ|ツンデレ|食い気|飄々|微笑|優し|お茶目|甘え|軽口|ウキウキ|リラックス|ほのぼの|"
    r"弾む|楽し|嬉し|強がり|親しみ|温か|柔らか|和やか|冗談|ツッコ|上機嫌|無邪気|はしゃ|"
    r"偉ぶり|偉そう|浮かれ|食いしん坊"
)
_RE_BEAT_CALM = re.compile(r"冷静|淡々|分析|理知的|機械的|落ち着|穏やか|静か|丁寧|平坦")

EMOTION_CLASSES: tuple[str, ...] = (
    "Angry",
    "Disgusted",
    "Embarrassed",
    "Fearful",
    "Happy",
    "Sad",
    "Surprised",
    "Neutral",
    "Sexual1",
    "Sexual2",
)

# Canonical archetype -> (Japanese style_caption, Tier-1 English delivery tag)
ARCHETYPE_MAP: dict[str, tuple[str, str]] = {
    # SFW archetypes
    "sfw_neutral": ("落ち着いた自然な口調で", "calm, conversational"),
    "sfw_polite": ("落ち着いた丁寧な口調で", "calm, polite"),
    "sfw_dignified": ("威厳をもって落ち着いた口調で", "authoritative, calm"),
    "sfw_gentle": ("優しく穏やかな口調で", "gentle, warm"),
    "sfw_affectionate": ("甘えるように柔らかな口調で", "affectionate, warm"),
    "sfw_playful_strict": ("甘えるような柔らかな空気を保ちつつ、少し強がる口調で", "playful, assertive"),
    "sfw_gentle_firm": ("優しさと落ち着きを保ちつつ、芯のある口調で", "gentle, steady"),
    "sfw_tease_proud": ("余裕と可愛げを滲ませながら、得意げに語る", "playful, boastful"),
    "sfw_warm_reassure": ("相手を気遣うように温かく寄り添う声で", "warm, reassuring"),
    "sfw_cheerful": ("明るく軽快に弾む声で", "cheerful, animated"),
    "sfw_playful": ("楽しげにお茶目な口調で", "playful, amused"),
    "sfw_teasing": ("余裕をもってからかうように", "playful, teasing"),
    "sfw_proud": ("誇り高く堂々と言い切るように", "boastful, assertive"),
    "sfw_serious": ("真剣に落ち着いた口調で", "serious, measured"),
    "sfw_command": ("威厳と迫力をもって力強く命じる", "stern, commanding"),
    "sfw_angry": ("怒りを込めて厳しく叱責するように", "angry, fierce"),
    "sfw_disgusted": ("呆れと嫌悪を滲ませて冷たく語る", "disgusted, cold"),
    "sfw_fearful": ("怯えるように震える声で語る", "fearful, trembling"),
    "sfw_embarrassed": ("照れくさそうに戸惑いながら語る", "embarrassed, flustered"),
    "sfw_urgent": ("危機感と焦りを込めて切迫した様子で", "alarmed, urgent"),
    "sfw_surprised": ("驚いて動揺しながら声を上げる", "astonished, flustered"),
    "sfw_hesitant": ("戸惑いながら控えめに言葉を紡ぐ", "hesitant, shy"),
    "sfw_sad": ("切なげに声を落として静かに語る", "sorrowful, soft"),
    "sfw_crying": ("涙ぐみながら小さくしゃくり上げる", "tearful, trembling"),
    "sfw_whisper": ("声を潜めて静かに小さく呟く", "hushed, reflective"),
    "sfw_sigh": ("呆れたように息をつきながら語る", "exasperated, calm"),
    # R18 archetypes (all strictly using Aratako docs/tags.csv Tier-1 delivery tags)
    "r18_tease_seductive": ("妖艶にからかうように甘く囁く", "alluring, teasing"),
    "r18_whisper_sweet": ("甘く誘うように艶やかに囁く", "affectionate, breathy"),
    "r18_dignified_cold": ("余裕と威厳を保ち艶やかに見下ろす", "alluring, calm"),
    "r18_pant_sweet": ("息を乱しながら甘く喘ぐ", "breathless, breathy"),
    "r18_shy_tremble": ("恥ずかしそうに震える声で", "bashful, trembling"),
    "r18_desperate_plead": ("切羽詰まった震える声で必死に訴える", "anxious, breathless"),
    "r18_pain_gasp": ("苦しげに息を詰まらせて声を漏らす", "breathless, strained"),
    "r18_scream_panic": ("慌てて甲高く動揺した声を上げる", "alarmed, flustered"),
    "r18_weak_sigh": ("切なげに弱々しく吐息を漏らす", "breathy, weak"),
    "r18_flustered": ("戸惑いながら息を乱して慌てる", "flustered, breathless"),
    "r18_tremble_breath": ("息を乱しながら震える声で", "breathy, trembling"),
}

_BEAT_MOOD_PRIORS: dict[str, dict[str, float]] = {
    "affectionate": {"Happy": 0.40, "Embarrassed": 0.30, "Sexual1": 0.12, "Neutral": 0.18},
    "playful": {"Happy": 0.58, "Embarrassed": 0.12, "Neutral": 0.30},
    "gentle": {"Happy": 0.36, "Neutral": 0.48, "Embarrassed": 0.10, "Sad": 0.06},
    "comedic": {"Happy": 0.55, "Surprised": 0.20, "Neutral": 0.25},
    "intimate": {"Sexual1": 0.45, "Embarrassed": 0.25, "Sexual2": 0.15, "Happy": 0.15},
    "sad": {"Sad": 0.62, "Neutral": 0.26, "Fearful": 0.12},
    "tense": {"Fearful": 0.40, "Angry": 0.28, "Surprised": 0.14, "Neutral": 0.18},
    "angry": {"Angry": 0.64, "Disgusted": 0.16, "Neutral": 0.20},
    "serious": {"Neutral": 0.58, "Angry": 0.16, "Fearful": 0.14, "Sad": 0.12},
    "neutral": {"Neutral": 0.72, "Happy": 0.14, "Sad": 0.14},
}

_WARM_SCENE_MOODS = frozenset({"affectionate", "playful", "gentle", "comedic", "intimate"})


_EMOTION_CLASS_SET = frozenset(EMOTION_CLASSES)


def _validate_and_normalize_probs(raw: dict[str, float]) -> tuple[dict[str, float], bool, list[str]]:
    """Validate emotion probability mapping, returning `(normalized, used_fallback, issues)`."""
    issues: list[str] = []
    if not isinstance(raw, dict):
        issues.append("non_dict_probs")
        out = {c: 0.0 for c in EMOTION_CLASSES}
        out["Neutral"] = 1.0
        return out, True, issues

    unknown_keys = [str(k) for k in raw.keys() if k not in _EMOTION_CLASS_SET]
    if unknown_keys:
        issues.append(f"unknown_keys:{','.join(sorted(unknown_keys)[:5])}")

    out: dict[str, float] = {}
    for c in EMOTION_CLASSES:
        v_raw = raw.get(c, 0.0)
        try:
            v = float(v_raw)
        except (TypeError, ValueError):
            issues.append(f"invalid_value:{c}")
            v = 0.0
        if not math.isfinite(v):
            issues.append(f"non_finite:{c}")
            v = 0.0
        out[c] = max(0.0, v)

    tot = sum(out.values())
    if tot <= 1e-9:
        issues.append("zero_sum")
        out["Neutral"] = 1.0
        return out, True, issues
    return {c: v / tot for c, v in out.items()}, bool(issues), issues


def _normalize_probs(raw: dict[str, float]) -> dict[str, float]:
    out, had_issue, issues = _validate_and_normalize_probs(raw)
    if had_issue:
        logger.warning("Emotion probability normalization issue (%s); falling back/clamping.", "; ".join(issues))
    return out


def _infer_bgm_prior(bgm_name: str) -> dict[str, float] | None:
    b = (bgm_name or "").strip()
    if not b:
        return None
    if _RE_BGM_INTIMATE.search(b):
        return _normalize_probs({"Sexual1": 0.42, "Embarrassed": 0.28, "Happy": 0.15, "Neutral": 0.15})
    if _RE_BGM_BATTLE.search(b):
        return _normalize_probs({"Angry": 0.38, "Fearful": 0.28, "Surprised": 0.12, "Neutral": 0.22})
    if _RE_BGM_SAD.search(b):
        return _normalize_probs({"Sad": 0.55, "Neutral": 0.30, "Fearful": 0.15})
    if _RE_BGM_WARM.search(b):
        return _normalize_probs({"Happy": 0.48, "Neutral": 0.38, "Embarrassed": 0.14})
    if _RE_BGM_TENSE.search(b):
        return _normalize_probs({"Fearful": 0.38, "Neutral": 0.42, "Angry": 0.20})
    return None


def _infer_cue_signals(scene_cues: str) -> tuple[dict[str, float] | None, bool]:
    """Parse comma-separated RPG Maker scene cues into (emotion_prior, is_turning_point)."""
    raw = (scene_cues or "").strip().lower()
    if not raw:
        return None, False
    tokens = [t.strip() for t in raw.split(",") if t.strip()]
    acc: dict[str, float] = {c: 0.0 for c in EMOTION_CLASSES}
    has_emo = False
    turning_point = False
    for tok in tokens:
        if tok == "balloon:heart":
            acc["Happy"] += 0.45
            acc["Embarrassed"] += 0.35
            acc["Sexual1"] += 0.20
            has_emo = True
        elif tok == "balloon:anger":
            acc["Angry"] += 0.78
            acc["Disgusted"] += 0.22
            has_emo = True
            turning_point = True
        elif tok == "balloon:sweat":
            acc["Embarrassed"] += 0.48
            acc["Fearful"] += 0.32
            acc["Neutral"] += 0.20
            has_emo = True
        elif tok == "balloon:exclamation":
            acc["Surprised"] += 0.75
            acc["Fearful"] += 0.15
            acc["Neutral"] += 0.10
            has_emo = True
            turning_point = True
        elif tok == "balloon:music":
            acc["Happy"] += 0.80
            acc["Neutral"] += 0.20
            has_emo = True
        elif tok in ("balloon:silence", "balloon:frustration"):
            acc["Sad"] += 0.40
            acc["Disgusted"] += 0.25
            acc["Neutral"] += 0.35
            has_emo = True
        elif tok in ("shake", "flash") or tok.startswith("se:"):
            turning_point = True
            if tok in ("shake", "flash"):
                acc["Surprised"] += 0.30
                acc["Fearful"] += 0.25
                acc["Angry"] += 0.20
                acc["Neutral"] += 0.25
                has_emo = True
    return (_normalize_probs(acc) if has_emo else None), turning_point


def _synthesize_rule_probs(text: str, *, is_narrator: bool = False, is_r18: bool = False) -> dict[str, float]:
    """Fallback soft emotion vector when ONNX probabilities are absent (works in pure-rule mode too)."""
    raw = (text or "").strip()
    scores: dict[str, float] = {"Neutral": 0.45}
    if not raw:
        return _normalize_probs(scores)

    if is_narrator:
        if _RE_NARRATOR_AFFECTION.search(raw):
            return _normalize_probs({"Happy": 0.42, "Embarrassed": 0.36, "Sexual1": 0.12, "Neutral": 0.10})
        if _RE_NARRATOR_TENSE.search(raw):
            return _normalize_probs({"Angry": 0.38, "Fearful": 0.34, "Surprised": 0.18, "Neutral": 0.10})
        if _RE_NARRATOR_SAD.search(raw):
            return _normalize_probs({"Sad": 0.65, "Neutral": 0.25, "Fearful": 0.10})
        return _normalize_probs({"Neutral": 0.80, "Happy": 0.10, "Sad": 0.10})

    n_heart = raw.count("♡") + raw.count("♥")
    n_excl = raw.count("！") + raw.count("!")
    if n_heart >= 1:
        scores["Sexual1"] = scores.get("Sexual1", 0.0) + (0.50 if is_r18 else 0.28)
        scores["Embarrassed"] = scores.get("Embarrassed", 0.0) + 0.32
        scores["Happy"] = scores.get("Happy", 0.0) + 0.30
    if _RE_LAUGH_WARM.search(raw) or "♪" in raw:
        scores["Happy"] = scores.get("Happy", 0.0) + 0.65
    if _RE_LAUGH_TEASE.search(raw) or _RE_TEASE_WORD.search(raw):
        scores["Happy"] = scores.get("Happy", 0.0) + 0.48
        scores["Embarrassed"] = scores.get("Embarrassed", 0.0) + 0.15
    if _RE_SOB.search(raw):
        scores["Sad"] = scores.get("Sad", 0.0) + 0.78
    if _RE_SHOCK.search(raw) or "！？" in raw:
        scores["Surprised"] = scores.get("Surprised", 0.0) + 0.68
    if _RE_SCOLD.search(raw) and n_excl >= 1:
        scores["Angry"] = scores.get("Angry", 0.0) + 0.62
    if _RE_URGENT.search(raw) and n_excl >= 1:
        scores["Fearful"] = scores.get("Fearful", 0.0) + 0.58
    if _RE_STUTTER.search(raw):
        scores["Embarrassed"] = scores.get("Embarrassed", 0.0) + 0.34
        scores["Fearful"] = scores.get("Fearful", 0.0) + 0.22
    if _RE_DEFLATED_END.search(raw):
        scores["Sad"] = scores.get("Sad", 0.0) + 0.35
    if is_r18 and len(_RE_SMALL_KANA.findall(raw)) >= 1:
        scores["Sexual1"] = scores.get("Sexual1", 0.0) + 0.45
        scores["Sexual2"] = scores.get("Sexual2", 0.0) + 0.25
    return _normalize_probs(scores)


def _derive_scene_mood(
    probs: dict[str, float],
    *,
    cues: str = "",
    beat_mood_tag: str = "",
    is_r18: bool = False,
) -> str:
    tag = (beat_mood_tag or "").strip().lower()
    warm_mass = probs.get("Happy", 0.0) + probs.get("Embarrassed", 0.0) + probs.get("Sexual1", 0.0)
    sensual_mass = probs.get("Sexual1", 0.0) + probs.get("Sexual2", 0.0)
    harsh_mass = probs.get("Angry", 0.0) + probs.get("Fearful", 0.0)
    if tag in _BEAT_MOOD_PRIORS:
        # P0 R18 calibration: if SLM defaulted an R18 beat to `serious`, let strong ONNX
        # sensual/warm/heart evidence override `serious` when Angry+Fearful is clearly low.
        if (
            is_r18
            and tag == "serious"
            and harsh_mass < 0.22
            and (
                "balloon:heart" in (cues or "").lower()
                or sensual_mass >= 0.48
                or warm_mass >= 0.55
            )
        ):
            pass
        else:
            return tag
    if "balloon:heart" in (cues or "").lower():
        return "affectionate"
    if sensual_mass >= 0.44:
        return "intimate"
    if warm_mass >= 0.46 and (
        probs.get("Embarrassed", 0.0) >= 0.15 or probs.get("Sexual1", 0.0) >= 0.12
    ):
        return "affectionate"
    if probs.get("Happy", 0.0) >= 0.42:
        return "playful"
    if probs.get("Sad", 0.0) >= 0.42:
        return "sad"
    if probs.get("Fearful", 0.0) >= 0.42:
        return "tense"
    if probs.get("Angry", 0.0) >= 0.48:
        return "angry"
    return tag if tag in _BEAT_MOOD_PRIORS else ""


def smooth_scene_emotions(
    scene_rows: list[dict[str, Any]],
    *,
    raw_probs_by_lid: dict[int, dict[str, float]] | None = None,
    beat_mood_by_lid: dict[int, str] | None = None,
) -> dict[int, dict[str, Any]]:
    """Scene-level bidirectional context + same-speaker expression-anchored emotion smoothing.

    Preserves continuity across a scene so an affectionate/playful scene does not abruptly snap
    into harsh/commanding delivery just because a single line uses archaic pronouns or '!'.
    """
    n = len(scene_rows)
    if n == 0:
        return {}

    raw_map = raw_probs_by_lid or {}
    beat_map = beat_mood_by_lid or {}

    # 1. Build base per-line 10-class distributions (ONNX softmax or rule fallback + cue/BGM/beat priors)
    base_probs: list[dict[str, float]] = []
    cue_turns: list[bool] = []
    for r in scene_rows:
        lid = int(r["line_id"])
        sid = str(r.get("speaker_id") or "narrator")
        is_narr = sid == "narrator"
        text = str(r.get("jp_text") or r.get("clean_text") or "")
        is_r18 = bool(r.get("is_r18"))

        if lid in raw_map and raw_map[lid]:
            p, had_issue, issues = _validate_and_normalize_probs(raw_map[lid])
            if had_issue:
                logger.warning(
                    "Line %s emotion probability issue (%s); normalized/clamped.",
                    lid,
                    "; ".join(issues),
                )
        else:
            p = _synthesize_rule_probs(text, is_narrator=is_narr, is_r18=is_r18)

        cue_p, is_turn = _infer_cue_signals(str(r.get("scene_cues") or ""))
        cue_turns.append(is_turn)
        if cue_p is not None:
            p = _normalize_probs({c: 0.65 * p[c] + 0.35 * cue_p[c] for c in EMOTION_CLASSES})

        bgm_p = _infer_bgm_prior(str(r.get("bgm_name") or ""))
        if bgm_p is not None:
            p = _normalize_probs({c: 0.88 * p[c] + 0.12 * bgm_p[c] for c in EMOTION_CLASSES})

        btag = (beat_map.get(lid) or "").strip().lower()
        if btag in _BEAT_MOOD_PRIORS:
            bp = _normalize_probs(_BEAT_MOOD_PRIORS[btag])
            # P0 R18 calibration: dampen SLM `serious` prior when ONNX/rules strongly indicate
            # sensual/warm/playful R18 delivery with no combat/shock turn.
            bw = 0.38
            if (
                is_r18
                and btag == "serious"
                and not is_turn
                and (p["Sexual1"] + p["Sexual2"] + p["Happy"] + p["Embarrassed"]) >= 0.50
                and (p["Angry"] + p["Fearful"]) < 0.25
            ):
                bw = 0.12
            p = _normalize_probs({c: (1.0 - bw) * p[c] + bw * bp[c] for c in EMOTION_CLASSES})

        base_probs.append(p)

    # 2. Detect scene turning points (face change, picture/BGM change, shake/flash/anger/exclamation)
    face_locked_flags: list[bool] = [False] * n
    face_changed_flags: list[bool] = [False] * n
    scene_break_flags: list[bool] = [False] * n
    last_face_by_spk: dict[str, tuple[str, int]] = {}
    prev_pic = ""
    prev_bgm = ""
    for i, r in enumerate(scene_rows):
        sid = str(r.get("speaker_id") or "narrator")
        fn = str(r.get("face_name") or "")
        fi = int(r.get("face_index") or 0)
        pic = str(r.get("picture_name") or "")
        bgm = str(r.get("bgm_name") or "")
        if fn:
            cur_face = (fn, fi)
            prev_face = last_face_by_spk.get(sid)
            if prev_face is not None:
                if cur_face == prev_face:
                    face_locked_flags[i] = True
                else:
                    face_changed_flags[i] = True
            last_face_by_spk[sid] = cur_face
        if (pic and prev_pic and pic != prev_pic) or (bgm and prev_bgm and bgm != prev_bgm) or cue_turns[i]:
            scene_break_flags[i] = True
        if pic:
            prev_pic = pic
        if bgm:
            prev_bgm = bgm

    # 3. Forward-backward neighborhood context (stops at explicit scene breaks!)
    ctx_probs: list[dict[str, float]] = []
    for i in range(n):
        acc = {c: 0.0 for c in EMOTION_CLASSES}
        w_sum = 0.0
        for step in range(1, 5):
            j = i - step
            if j < 0:
                break
            if scene_break_flags[j + 1]:
                break
            w = 0.55 ** step
            for c in EMOTION_CLASSES:
                acc[c] += w * base_probs[j][c]
            w_sum += w
        for step in range(1, 4):
            j = i + step
            if j >= n:
                break
            if scene_break_flags[j]:
                break
            w = 0.45 ** step
            for c in EMOTION_CLASSES:
                acc[c] += w * base_probs[j][c]
            w_sum += w
        ctx_probs.append(_normalize_probs(acc) if w_sum > 0 else base_probs[i])

    # 4. Sequential same-speaker inertia pass with face-lock anchoring & hostile-whiplash guard
    spk_state: dict[str, dict[str, float]] = {}
    out: dict[int, dict[str, Any]] = {}
    for i, r in enumerate(scene_rows):
        lid = int(r["line_id"])
        sid = str(r.get("speaker_id") or "narrator")
        p_self = base_probs[i]
        p_ctx = ctx_probs[i]
        prev_s = spk_state.get(sid)

        if prev_s is None:
            p_smooth = _normalize_probs({c: 0.72 * p_self[c] + 0.28 * p_ctx[c] for c in EMOTION_CLASSES})
        else:
            if face_locked_flags[i] and not scene_break_flags[i]:
                w_self, w_spk, w_ctx = 0.44, 0.36, 0.20
            elif face_changed_flags[i] or scene_break_flags[i]:
                w_self, w_spk, w_ctx = 0.76, 0.12, 0.12
            else:
                w_self, w_spk, w_ctx = 0.56, 0.24, 0.20

            prev_warm = prev_s["Happy"] + prev_s["Embarrassed"] + prev_s["Sexual1"]
            if (
                prev_warm >= 0.48
                and not face_changed_flags[i]
                and not scene_break_flags[i]
                and p_self["Angry"] < 0.78
                and "balloon:anger" not in str(r.get("scene_cues") or "").lower()
            ):
                p_self = _normalize_probs({
                    c: (p_self[c] * 0.45 if c in ("Angry", "Disgusted") else p_self[c])
                    for c in EMOTION_CLASSES
                })

            p_smooth = _normalize_probs({
                c: w_self * p_self[c] + w_spk * prev_s[c] + w_ctx * p_ctx[c]
                for c in EMOTION_CLASSES
            })

        spk_state[sid] = p_smooth
        top_emo = max(EMOTION_CLASSES, key=lambda c: p_smooth[c])
        top_conf = float(p_smooth[top_emo])
        scene_mood = _derive_scene_mood(
            p_smooth,
            cues=str(r.get("scene_cues") or ""),
            beat_mood_tag=beat_map.get(lid, ""),
            is_r18=bool(r.get("is_r18")),
        )
        out[lid] = {
            "emotion": top_emo,
            "confidence": round(top_conf, 4),
            "probs": p_smooth,
            "scene_mood": scene_mood,
            "face_locked": face_locked_flags[i],
            "face_changed": face_changed_flags[i],
        }
    return out


def _fuse_beat_style_caption(
    base_caption: str,
    speaker_beat_mood: str,
    *,
    arch: str,
) -> str:
    """Blend a Scene Beat Map's speaker mood with a local archetype caption cleanly (<=64 chars)."""
    beat = (speaker_beat_mood or "").strip().rstrip("。、, ")
    if not beat:
        return base_caption
    if len(beat) > 48:
        beat = beat[:46].rstrip("。、, ")

    # When the LLM already wrote a tailored per-speaker beat mood, keep it verbatim for
    # baseline/ambient archetypes instead of tacking on redundant suffixes.
    if arch in (
        "sfw_neutral",
        "sfw_polite",
        "sfw_dignified",
        "sfw_serious",
        "sfw_gentle",
        "sfw_affectionate",
        "sfw_playful",
    ):
        return beat

    # Protect deadpan / robotic / stoic delivery directions from playful/cheerful/hesitant suffixes
    is_deadpan = any(k in beat for k in ("機械的", "淡々", "無表情", "平坦", "抑揚を抑え"))
    if is_deadpan and arch in (
        "sfw_cheerful",
        "sfw_playful_strict",
        "sfw_tease_proud",
        "sfw_teasing",
        "sfw_hesitant",
        "sfw_embarrassed",
    ):
        return beat

    # (nuance_suffix, dedup_stems): skip suffix if any stem already appears in `beat`
    nuance_map: dict[str, tuple[str, tuple[str, ...]]] = {
        "sfw_playful_strict": ("少し強がりながら", ("強が", "偉そう", "誇り", "尊大", "威厳")),
        "sfw_tease_proud": ("得意げにからかいながら", ("得意", "からか", "誇", "余裕", "茶化")),
        "sfw_gentle_firm": ("芯を込めて", ("芯", "決意", "力強")),
        "sfw_surprised": ("驚いて声を上げながら", ("驚", "動揺", "慌て", "悲鳴")),
        "sfw_urgent": ("焦って急かすように", ("焦", "急", "必死", "切迫")),
        "sfw_angry": ("怒りを滲ませて", ("怒", "憤", "激", "睨", "凄み", "殺意")),
        "sfw_command": ("力強く言い切るように", ("力強", "言い切", "命じ", "宣言", "断固")),
        "sfw_crying": ("涙ぐみながら", ("涙", "泣")),
        "sfw_sad": ("切なく声を落として", ("切な", "悲し", "寂し", "沈", "落と", "失意", "翳り")),
        "sfw_whisper": ("声を潜めて囁くように", ("囁", "潜め", "小声", "呟")),
        "sfw_sigh": ("小さく息をつきながら", ("息", "ため息", "呆れ")),
        "sfw_hesitant": ("少し戸惑いながら", ("戸惑", "迷い", "気弱", "控えめ", "遠慮")),
        "sfw_embarrassed": ("照れくさそうに", ("照れ", "恥ずかし")),
        "sfw_fearful": ("怯えて震える声で", ("怯え", "震え", "怖")),
        "sfw_cheerful": ("明るく弾む声で", ("明る", "弾む", "はしゃ", "陽気", "無邪気", "上機嫌", "ウキウキ")),
        "sfw_teasing": ("からかうように", ("からか", "茶化", "含み笑", "妖艶")),
        "r18_pant_sweet": ("息を乱しながら甘く喘ぐ", ("喘", "息を乱")),
        "r18_tease_seductive": ("妖艶にからかいながら", ("妖艶", "からか")),
        "r18_shy_tremble": ("恥ずかしそうに震えながら", ("恥ずかし", "震え")),
        "r18_desperate_plead": ("切羽詰まって訴えながら", ("切羽", "必死", "訴え")),
        "r18_pain_gasp": ("苦しげに息を詰まらせて", ("苦し", "痛")),
        "r18_scream_panic": ("慌てて甲高く動揺しながら", ("慌て", "動揺", "悲鳴")),
        "r18_weak_sigh": ("弱々しく吐息を漏らしながら", ("弱々", "吐息")),
        "r18_flustered": ("息を乱して戸惑いながら", ("戸惑", "乱し")),
        "r18_tremble_breath": ("息を乱して震えながら", ("震え", "乱し")),
    }
    entry = nuance_map.get(arch)
    if not entry:
        return beat
    nuance, stems = entry
    if nuance[:4] in beat or any(st in beat for st in stems):
        return beat
    combined = f"{beat}、{nuance}"
    if len(combined) <= 64:
        return combined
    return beat


@dataclass(frozen=True)
class PersonaProfile:
    dignified: bool = False
    seductive: bool = False
    cheerful: bool = False
    gentle: bool = False
    shy: bool = False
    cool: bool = False
    male_young: bool = False


def infer_persona_profile(persona_summary: str = "", voice_caption: str = "") -> PersonaProfile:
    blob = f"{persona_summary or ''} {voice_caption or ''}"
    return PersonaProfile(
        dignified=any(k in blob for k in ("威厳", "女王", "魔王", "尊大", "古風", "重厚", "傲慢", "支配", "冷徹", "神")),
        seductive=any(k in blob for k in ("妖艶", "色気", "魅惑", "艶", "お姉さん", "蠱惑", "色っぽ", "淫")),
        cheerful=any(k in blob for k in ("元気", "明るい", "明るめ", "無邪気", "天真", "活発", "陽気", "幼い", "少女")),
        gentle=any(k in blob for k in ("穏やか", "優し", "おっとり", "上品", "丁寧", "清楚", "慈愛", "聖女")),
        shy=any(k in blob for k in ("内気", "臆病", "気弱", "控えめ", "恥ずかし", "照れ", "引っ込み")),
        cool=any(k in blob for k in ("冷静", "クール", "無表情", "淡々", "寡黙", "理知的", "知略")),
        male_young=any(k in blob for k in ("少年", "勇者", "青年", "男性", "男の子")),
    )


def extract_struct_features(jp: str, persona: str = "") -> list[float]:
    """Compact 18-dim numerical feature vector shared by rule engine and optional distilled ML model."""
    n = max(1, len(jp))
    p = persona or ""
    return [
        min(jp.count("！") + jp.count("!"), 4) / 4.0,
        min(jp.count("？") + jp.count("?"), 3) / 3.0,
        min(jp.count("…"), 6) / 6.0,
        min(jp.count("♡") + jp.count("♥"), 3) / 3.0,
        min(len(_RE_SMALL_KANA.findall(jp)), 6) / 6.0,
        1.0 if _RE_STUTTER.search(jp) else 0.0,
        1.0 if jp.rstrip("…！？!?♡♥」』） ").endswith(("っ", "ッ")) else 0.0,
        1.0 if ("～" in jp or "ー" in jp) else 0.0,
        min(n, 60) / 60.0,
        1.0 if n <= 8 else 0.0,
        1.0 if n >= 24 else 0.0,
        1.0 if (_RE_LAUGH_WARM.search(jp) or _RE_LAUGH_TEASE.search(jp)) else 0.0,
        1.0 if _RE_PLEAD.search(jp) else 0.0,
        1.0 if _RE_TEASE_WORD.search(jp) else 0.0,
        1.0 if any(k in p for k in ("威厳", "女王", "魔王", "尊大", "冷", "傲慢")) else 0.0,
        1.0 if any(k in p for k in ("妖艶", "色気", "魅惑", "淫", "お姉さん", "成熟")) else 0.0,
        1.0 if any(k in p for k in ("幼", "少女", "ロリ", "元気", "天真")) else 0.0,
        1.0 if any(k in p for k in ("少年", "勇者", "青年", "男")) else 0.0,
    ]


class OnnxEmotionModel:
    """Universal game-agnostic Japanese dialogue emotion classifier running on CPU via onnxruntime + tokenizers.

    Zero PyTorch dependency. Auto-loads `model_int8.onnx`, `tokenizer.json`, and `labels.json`
    from a model directory (default: `models/universal_style_ja`).
    """

    def __init__(self, model_dir: Path, *, num_threads: int | None = None) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.model_dir = Path(model_dir)
        onnx_path = self.model_dir / "model_int8.onnx"
        tok_path = self.model_dir / "tokenizer.json"
        lbl_path = self.model_dir / "labels.json"
        if not (onnx_path.exists() and tok_path.exists() and lbl_path.exists()):
            raise FileNotFoundError(
                f"Universal ONNX model artifacts missing in {self.model_dir} "
                "(expected model_int8.onnx, tokenizer.json, labels.json)"
            )

        meta = json.loads(lbl_path.read_text(encoding="utf-8"))
        self.id2label: dict[int, str] = {int(k): str(v) for k, v in meta["id2label"].items()}
        self.max_length: int = int(meta.get("max_length", 96))
        self.fixed_seq_len: int | None = int(meta["fixed_seq_len"]) if meta.get("fixed_seq_len") else None
        self.pad_token_id: int = int(meta.get("pad_token_id", 3))
        self.bos_token_id: int | None = meta.get("bos_token_id")
        self.eos_token_id: int | None = meta.get("eos_token_id")

        self.tokenizer = Tokenizer.from_file(str(tok_path))
        self.tokenizer.enable_truncation(max_length=self.max_length)
        self.tokenizer.no_padding()

        # Verify whether tokenizer.json post-processor already emits BOS/EOS tokens
        probe_ids = self.tokenizer.encode("テスト").ids
        self._needs_manual_bos = bool(
            self.bos_token_id is not None and (not probe_ids or probe_ids[0] != self.bos_token_id)
        )
        self._needs_manual_eos = bool(
            self.eos_token_id is not None and (not probe_ids or probe_ids[-1] != self.eos_token_id)
        )

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = num_threads or min(4, max(1, os.cpu_count() or 2))
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_opts,
            providers=["CPUExecutionProvider"],
        )

    @classmethod
    def try_load_with_error(cls, model_dir: Path | None) -> tuple["OnnxEmotionModel | None", str | None]:
        if not model_dir:
            return None, None
        p = Path(model_dir)
        if not (p / "model_int8.onnx").exists():
            return None, f"FileNotFoundError: model_int8.onnx not found in {p}"
        try:
            return cls(p), None
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            logger.warning("Failed to load ONNX emotion model from %s: %s", p, err)
            return None, err

    @classmethod
    def try_load(cls, model_dir: Path | None) -> "OnnxEmotionModel | None":
        model, _ = cls.try_load_with_error(model_dir)
        return model

    def _encode_ids(self, texts: list[str]) -> list[list[int]]:
        encs = self.tokenizer.encode_batch(texts)
        out: list[list[int]] = []
        max_len = self.max_length
        for e in encs:
            ids = list(e.ids)
            if self._needs_manual_bos and self.bos_token_id is not None:
                ids = [self.bos_token_id] + ids
            if self._needs_manual_eos and self.eos_token_id is not None:
                ids = ids + [self.eos_token_id]
            if len(ids) > max_len:
                if self.eos_token_id is not None and ids[-1] == self.eos_token_id:
                    ids = ids[: max_len - 1] + [self.eos_token_id]
                else:
                    ids = ids[:max_len]
            out.append(ids)
        return out

    def predict_batch(
        self,
        texts: list[str],
        *,
        batch_size: int = 64,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> tuple[list[str], list[float], list[dict[str, float]]]:
        """Run length-bucketed CPU inference; returns (top_labels, top_probs, prob_dicts)."""
        import numpy as np

        n = len(texts)
        if n == 0:
            return [], [], []

        all_ids = self._encode_ids(texts)
        order = sorted(range(n), key=lambda i: len(all_ids[i]))

        top_labels: list[str] = [""] * n
        top_probs: list[float] = [0.0] * n
        prob_dicts: list[dict[str, float]] = [{} for _ in range(n)]

        done = 0
        for start in range(0, n, batch_size):
            chunk_idx = order[start : start + batch_size]
            seqs = [all_ids[i] for i in chunk_idx]
            bs = len(seqs)
            max_l = self.fixed_seq_len if self.fixed_seq_len is not None else max(1, max(len(s) for s in seqs))

            input_ids = np.full((bs, max_l), self.pad_token_id, dtype=np.int64)
            attn_mask = np.zeros((bs, max_l), dtype=np.int64)
            for r_i, s in enumerate(seqs):
                ln = len(s)
                if ln > 0:
                    input_ids[r_i, :ln] = s
                    attn_mask[r_i, :ln] = 1

            logits = self.session.run(
                None,
                {"input_ids": input_ids, "attention_mask": attn_mask},
            )[0]
            # Numerically stable softmax
            shifted = logits - np.max(logits, axis=-1, keepdims=True)
            exp_v = np.exp(shifted)
            probs = exp_v / np.sum(exp_v, axis=-1, keepdims=True)

            for r_i, orig_i in enumerate(chunk_idx):
                row_p = probs[r_i]
                best_id = int(np.argmax(row_p))
                top_labels[orig_i] = self.id2label[best_id]
                top_probs[orig_i] = float(row_p[best_id])
                prob_dicts[orig_i] = {
                    self.id2label[c]: round(float(row_p[c]), 4) for c in range(len(row_p))
                }

            done += bs
            if on_progress and (done % 2048 < batch_size or done == n):
                on_progress(done, n)

        return top_labels, top_probs, prob_dicts


class LocalStyleModel:
    """Optional compact (<10 MB) CPU-only scikit-learn char-ngram booster trained from workspace R18 annotations."""

    def __init__(self, bundle: dict[str, Any]) -> None:
        self.vectorizer = bundle["vectorizer"]
        self.arch_clf = bundle["arch_clf"]

    @classmethod
    def load(cls, path: Path) -> "LocalStyleModel":
        import joblib

        return cls(joblib.load(path))

    def predict_batch(self, texts: list[str], personas: list[str]) -> tuple[list[str], list[float]]:
        from scipy.sparse import csr_matrix, hstack

        X_txt = self.vectorizer.transform(texts)
        X_num = csr_matrix([extract_struct_features(t, p) for t, p in zip(texts, personas)])
        X = hstack([X_txt, X_num]).tocsr()
        preds = list(self.arch_clf.predict(X))
        # Margin confidence from decision_function (higher = stronger certainty)
        scores = self.arch_clf.decision_function(X)
        confs: list[float] = []
        for row in scores:
            if hasattr(row, "__len__"):
                s_sorted = sorted(float(v) for v in row)
                margin = s_sorted[-1] - s_sorted[-2] if len(s_sorted) >= 2 else s_sorted[-1]
                confs.append(margin)
            else:
                confs.append(abs(float(row)))
        return preds, confs


def _map_freeform_style_to_r18_archetype(style: str) -> str | None:
    checks: list[tuple[str, tuple[str, ...]]] = [
        ("r18_scream_panic", ("悲鳴", "叫", "裏返", "絶叫", "甲高")),
        ("r18_pant_sweet", ("喘", "絶頂", "快楽", "蕩", "恍惚", "悶")),
        ("r18_shy_tremble", ("恥", "照れ", "赤面")),
        ("r18_desperate_plead", ("切羽詰", "必死", "懇願", "涙", "泣")),
        ("r18_pain_gasp", ("苦し", "痛", "息を詰", "息を呑", "怯", "怖")),
        ("r18_tease_seductive", ("からか", "挑発", "妖艶", "艶", "誘", "蠱惑")),
        ("r18_dignified_cold", ("威厳", "冷た", "冷酷", "見下", "尊大", "低く", "厳格")),
        ("r18_whisper_sweet", ("囁", "甘", "うっとり", "吐息")),
        ("r18_weak_sigh", ("弱々", "消え入", "切な", "力なく", "ため息")),
        ("r18_flustered", ("戸惑", "慌て", "焦", "動揺", "狼狽")),
        ("r18_tremble_breath", ("震", "息")),
    ]
    for code, kws in checks:
        if any(k in style for k in kws):
            return code
    return None


def train_local_style_model(
    db: ProjectDB,
    out_path: Path,
    *,
    max_features: int = 20000,
    test_ratio: float = 0.12,
    max_dominant_class_ratio: float = 0.90,
) -> dict[str, Any]:
    """Distill a compact (<10 MB) CPU-only char-ngram R18 style classifier from true R18 DB annotations."""
    import joblib
    import numpy as np
    from scipy.sparse import csr_matrix, hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import SGDClassifier
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import train_test_split

    t0 = time.monotonic()
    cte_sql = r18_events_cte_sql()
    is_r18_expr = f"(re.event_id IS NOT NULL OR {r18_predicate_sql('l')})"
    rows = db.conn.execute(
        f"""
        {cte_sql}
        SELECT l.jp_text, l.style_caption, COALESCE(s.persona_summary, '') AS persona
        FROM lines l
        LEFT JOIN speakers s ON s.speaker_id = l.speaker_id
        LEFT JOIN r18_events re ON re.source_file = l.source_file AND re.event_id = l.event_id
        WHERE l.status != 'skipped'
          AND l.style_caption != ''
          AND l.jp_text IS NOT NULL
          AND l.jp_text != ''
          AND {is_r18_expr}
        """
    ).fetchall()

    texts: list[str] = []
    personas: list[str] = []
    y_arch: list[str] = []
    dropped_unmapped = 0
    for r in rows:
        mapped = _map_freeform_style_to_r18_archetype(r["style_caption"])
        if mapped is None:
            dropped_unmapped += 1
            continue
        texts.append(r["jp_text"])
        personas.append(r["persona"])
        y_arch.append(mapped)

    if len(texts) < 200:
        raise ValueError(
            f"Need at least 200 mapped R18 annotated rows to train a local model "
            f"(found {len(texts)} mapped out of {len(rows)} R18 rows, dropped {dropped_unmapped} unmapped)."
        )

    class_counts = Counter(y_arch)
    if len(class_counts) < 2:
        raise ValueError(
            f"Need at least 2 distinct R18 archetype classes to train a local model (found {dict(class_counts)})."
        )
    dominant_cls, dominant_cnt = class_counts.most_common(1)[0]
    dominant_ratio = dominant_cnt / float(len(y_arch))
    if dominant_ratio > max_dominant_class_ratio:
        raise ValueError(
            f"Degenerate R18 class balance: '{dominant_cls}' accounts for {dominant_ratio * 100:.1f}% "
            f"(max allowed {max_dominant_class_ratio * 100:.1f}%)."
        )

    idx = np.arange(len(texts))
    stratify = y_arch if min(class_counts.values()) >= 2 else None
    tr_idx, te_idx = train_test_split(idx, test_size=test_ratio, random_state=42, stratify=stratify)

    vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(1, 3),
        max_features=max_features,
        sublinear_tf=True,
        min_df=3,
        dtype=np.float32,
    )
    X_tr_txt = vec.fit_transform([texts[i] for i in tr_idx])
    X_te_txt = vec.transform([texts[i] for i in te_idx])
    X_tr = hstack([X_tr_txt, csr_matrix([extract_struct_features(texts[i], personas[i]) for i in tr_idx], dtype=np.float32)]).tocsr()
    X_te = hstack([X_te_txt, csr_matrix([extract_struct_features(texts[i], personas[i]) for i in te_idx], dtype=np.float32)]).tocsr()

    clf = SGDClassifier(
        loss="modified_huber",
        alpha=1.5e-5,
        max_iter=30,
        tol=1e-3,
        class_weight="balanced",
        random_state=42,
    )
    clf.fit(X_tr, [y_arch[i] for i in tr_idx])
    pred = clf.predict(X_te)
    acc = float(accuracy_score([y_arch[i] for i in te_idx], pred))
    f1_w = float(f1_score([y_arch[i] for i in te_idx], pred, average="weighted"))

    # Refit on 100% of rows for production bundle
    X_all = hstack([vec.transform(texts), csr_matrix([extract_struct_features(t, p) for t, p in zip(texts, personas)], dtype=np.float32)]).tocsr()
    clf.fit(X_all, y_arch)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vec, "arch_clf": clf}, out_path, compress=3)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    return {
        "samples": len(texts),
        "dropped_unmapped": dropped_unmapped,
        "class_distribution": dict(class_counts.most_common()),
        "vocab": len(vec.vocabulary_),
        "val_accuracy": round(acc, 4),
        "val_weighted_f1": round(f1_w, 4),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "model_path": str(out_path),
        "size_mb": round(size_mb, 2),
    }


def _insert_mid_pause(text: str) -> str:
    """Insert one natural [pause] at a newline or mid-sentence ellipsis pivot on longer lines."""
    if len(text) < 18 or "[pause]" in text:
        return text
    if "\n" in text:
        head, tail = text.split("\n", 1)
        if len(head.strip()) >= 6 and len(tail.strip()) >= 6:
            return f"{head}\n[pause]{tail}"
    # Mid-sentence ellipsis pivot
    m = re.search(r"……(?!$)", text)
    if m and 5 <= m.end() <= len(text) - 5:
        return f"{text[:m.end()]}[pause]{text[m.end():]}"
    return text


def _wrap_clause(text: str, tag: str, *, mode: Literal["full", "last_line", "first_line", "excl_line"] = "full") -> str:
    """Wrap exact text (or one line of multi-line text) in a balanced XML scoped tag without altering any chars."""
    if not text or f"<{tag}>" in text:
        return text
    if mode == "full" or "\n" not in text:
        return f"<{tag}>{text}</{tag}>"
    head, tail = text.split("\n", 1)
    if mode == "excl_line":
        head_has = ("！" in head or "!" in head)
        tail_has = ("！" in tail or "!" in tail)
        mode = "first_line" if (head_has and not tail_has) else "last_line"
    if mode == "last_line" and tail.strip():
        return f"{head}\n<{tag}>{tail}</{tag}>"
    if mode == "first_line" and head.strip():
        return f"<{tag}>{head}</{tag}>\n{tail}"
    return f"<{tag}>{text}</{tag}>"


_R18_AMBIGUOUS_BASELINES: frozenset[str] = frozenset({
    "r18_whisper_sweet",
    "r18_flustered",
    "r18_shy_tremble",
    "r18_tremble_breath",
    "r18_weak_sigh",
})


def generate_line_style(
    jp_text: str,
    *,
    is_r18: bool = False,
    persona: PersonaProfile | None = None,
    ev_stage: Literal["early", "mid", "climax", ""] = "",
    ml_archetype: str | None = None,
    ml_confidence: float = 0.0,
    neural_emotion: str | None = None,
    neural_confidence: float = 0.0,
    scene_mood: str = "",
    speaker_beat_mood: str = "",
    scene_cues: str = "",
    bgm_name: str = "",
    on_fallback: Callable[[list[str], list[str]], None] | None = None,
) -> tuple[str, str]:
    """Generate (style_caption, tts_text) locally with zero API calls and 100% Aratako Tier-1 tags.

    Supports scene-level continuity (`scene_mood`, `speaker_beat_mood`, `scene_cues`, `bgm_name`)
    so lexical register (e.g. archaic pronouns `余`/`のじゃ`) never causes tonal whiplash inside
    affectionate/playful scenes. Strictly preserves every character and boundary whitespace of `jp_text`.
    """
    orig = jp_text or ""
    raw = orig.strip()
    if not raw:
        return ("落ち着いた自然な口調で", "")
    lead_ws_len = len(orig) - len(orig.lstrip())
    lead_ws = orig[:lead_ws_len]
    trail_ws_len = len(orig) - len(orig.rstrip())
    trail_ws = orig[len(orig) - trail_ws_len :] if trail_ws_len > 0 else ""

    prof = persona or PersonaProfile()
    norm_scene_mood = (scene_mood or "").strip().lower()
    beat_txt = (speaker_beat_mood or "").strip()
    beat_is_warm = bool(_RE_BEAT_WARM.search(beat_txt))
    beat_is_calm = bool(_RE_BEAT_CALM.search(beat_txt))
    is_warm_scene = (
        norm_scene_mood in _WARM_SCENE_MOODS
        or ("balloon:heart" in (scene_cues or "").lower())
        or beat_is_warm
    )
    has_anger_cue = "balloon:anger" in (scene_cues or "").lower()
    n_excl_pre = raw.count("！") + raw.count("!")
    is_genuinely_hostile = bool(
        has_anger_cue
        or (_RE_SCOLD.search(raw) and n_excl_pre >= 2)
        or (neural_emotion == "Angry" and neural_confidence >= 0.86 and n_excl_pre >= 1)
    )
    n = len(raw)
    n_excl = raw.count("！") + raw.count("!")
    n_q = raw.count("？") + raw.count("?")
    n_ell = raw.count("…")
    n_heart = raw.count("♡") + raw.count("♥")
    n_small = len(_RE_SMALL_KANA.findall(raw))
    has_stutter = bool(_RE_STUTTER.search(raw))
    ends_tsu = raw.rstrip("…！？!?♡♥」』） ").endswith(("っ", "ッ"))
    has_tilde = ("～" in raw or "ー" in raw)
    has_note = "♪" in raw
    has_dash = "――" in raw
    has_newline = "\n" in raw

    # ============================================================
    # 1. Decide Archetype (SFW vs R18) + Optional ML Booster Blend
    # ============================================================
    event_prefix = ""
    scoped_tag: str | None = None
    scoped_mode: Literal["full", "last_line", "first_line", "excl_line"] = "full"
    add_mid_pause = False

    if not is_r18:
        # --- SFW Dialogue Directing Rules ---
        if _RE_INNER_THOUGHT.match(raw):
            arch = "sfw_whisper"
            scoped_tag = "whisper"
            if n_ell >= 2 or _RE_SIGH_WORD.search(raw):
                event_prefix = "[breathy sigh]"
        elif _RE_SOB.search(raw):
            arch = "sfw_crying"
            event_prefix = "[trembling breath]"
            scoped_tag = "soft"
        elif _RE_SHOCK.search(raw) or ("！？" in raw and n_excl >= 1):
            arch = "sfw_surprised"
            event_prefix = "[sharp gasp]"
            if n >= 10:
                scoped_tag = "fast"
                scoped_mode = "last_line" if has_newline else "full"
        elif _RE_URGENT.search(raw) and n_excl >= 1:
            arch = "sfw_urgent"
            scoped_tag = "fast"
            scoped_mode = "last_line" if has_newline else "full"
        elif (_RE_SCOLD.search(raw) or _RE_COMMAND.search(raw)) and n_excl >= 1:
            if is_warm_scene and not is_genuinely_hostile:
                arch = "sfw_playful_strict"
            else:
                arch = "sfw_angry" if _RE_SCOLD.search(raw) else "sfw_command"
                scoped_tag = "forceful"
                scoped_mode = "last_line" if has_newline else "full"
        elif _RE_LAUGH_TEASE.search(raw):
            arch = "sfw_teasing" if (prof.seductive or prof.dignified or n_ell >= 2) else "sfw_playful"
            event_prefix = "[soft breathy chuckle]"
            if n_ell >= 3 and has_newline:
                scoped_tag = "soft"
                scoped_mode = "last_line"
        elif _RE_LAUGH_WARM.search(raw) or has_note:
            arch = "sfw_cheerful" if (has_note or n_excl >= 1 or prof.cheerful) else "sfw_playful"
            if _RE_LAUGH_WARM.search(raw):
                event_prefix = "[soft breathy giggle]"
        elif n_excl >= 2:
            if is_warm_scene and not is_genuinely_hostile:
                arch = "sfw_tease_proud" if (prof.dignified or _RE_ARCHAIC.search(raw)) else "sfw_cheerful"
            elif prof.dignified or _RE_ARCHAIC.search(raw):
                arch = "sfw_proud"
                scoped_tag = "forceful"
                scoped_mode = "last_line" if has_newline else "full"
            elif (
                prof.cheerful
                or raw.endswith(("よ！", "ね！", "わ！", "だよ！", "ぜ！", "ますよ！", "ください！", "下さい！"))
                or any(k in raw for k in ("お見事", "よぉし", "よーし", "よし！", "やった", "わーい", "おめでとう", "ありがとう"))
            ):
                arch = "sfw_cheerful"
            else:
                arch = "sfw_command"
                scoped_tag = "forceful"
                scoped_mode = "last_line" if has_newline else "full"
        elif n_excl == 1:
            if is_warm_scene and not is_genuinely_hostile:
                if _RE_ARCHAIC.search(raw) or prof.dignified:
                    arch = "sfw_playful_strict"
                elif norm_scene_mood == "affectionate":
                    arch = "sfw_affectionate"
                else:
                    arch = "sfw_cheerful"
            elif _RE_ARCHAIC.search(raw) or prof.dignified:
                arch = "sfw_proud"
                scoped_tag = "forceful" if n >= 14 else None
                scoped_mode = "excl_line" if has_newline else "full"
            elif prof.cheerful or raw.endswith(("よ！", "ね！", "だよ！", "下さい！", "ください！")):
                arch = "sfw_cheerful"
            else:
                arch = "sfw_serious"
        elif has_stutter:
            arch = "sfw_hesitant"
            event_prefix = "[nervous laugh]" if "残念" in raw else "[soft inhalation]"
            scoped_tag = "soft"
        elif _RE_SIGH_WORD.search(raw) and (n_ell >= 2 or n_q >= 1):
            arch = "sfw_sigh"
            event_prefix = "[breathy sigh]"
            if has_newline:
                add_mid_pause = True
        elif _RE_DEFLATED_END.search(raw):
            arch = "sfw_sad" if any(k in raw for k in ("壊れ", "手に入らない", "無理", "だめ", "ダメ", "死")) else "sfw_hesitant"
            if arch == "sfw_sad":
                event_prefix = "[soft sigh]"
            scoped_tag = "soft"
            scoped_mode = "last_line" if has_newline else "full"
        elif has_dash:
            arch = "sfw_dignified" if prof.dignified else "sfw_serious"
            if prof.dignified or prof.seductive:
                scoped_tag = "slow"
                scoped_mode = "last_line" if has_newline else "full"
            add_mid_pause = has_newline
        elif n_q >= 1:
            if prof.dignified:
                arch = "sfw_dignified"
                if has_newline:
                    add_mid_pause = True
            elif prof.seductive:
                arch = "sfw_teasing"
            elif prof.shy:
                arch = "sfw_hesitant"
            else:
                arch = "sfw_serious" if n >= 20 else "sfw_neutral"
                add_mid_pause = has_newline or (n_ell >= 2 and n >= 20)
        elif n_ell >= 2:
            if prof.gentle or prof.seductive:
                arch = "sfw_gentle"
                scoped_tag = "soft"
                scoped_mode = "last_line" if has_newline else "full"
            elif prof.dignified:
                arch = "sfw_dignified"
                scoped_tag = "slow"
                scoped_mode = "last_line" if has_newline else "full"
            else:
                arch = "sfw_hesitant"
                add_mid_pause = n >= 18
        else:
            # Plain statement — adapt cleanly to scene mood first, then speaker persona
            if norm_scene_mood == "affectionate":
                arch = "sfw_tease_proud" if (_RE_ARCHAIC.search(raw) and has_tilde) else "sfw_affectionate"
            elif norm_scene_mood == "gentle":
                arch = "sfw_warm_reassure" if prof.gentle else "sfw_gentle"
            elif norm_scene_mood == "playful":
                arch = "sfw_tease_proud" if (prof.dignified or _RE_ARCHAIC.search(raw)) else "sfw_playful"
            elif norm_scene_mood == "sad":
                arch = "sfw_sad"
                scoped_tag = "soft"
                scoped_mode = "last_line" if has_newline else "full"
            elif prof.dignified or _RE_ARCHAIC.search(raw):
                arch = "sfw_dignified"
            elif prof.seductive:
                arch = "sfw_teasing" if has_tilde else "sfw_gentle"
            elif prof.cheerful and n <= 28:
                arch = "sfw_cheerful"
            elif prof.gentle:
                arch = "sfw_gentle"
            elif _RE_POLITE.search(raw):
                arch = "sfw_polite"
            else:
                arch = "sfw_neutral"
            if has_newline and n >= 26:
                add_mid_pause = True

        # --- Universal Neural Emotion Fusion (SFW + unflagged intimate lines) ---
        # Preserve hard unambiguous structural cues (inner thoughts, sobbing, explicit laughs),
        # while letting the universal Japanese emotion model drive semantic affect on everything else.
        is_hard_sfw = bool(
            _RE_INNER_THOUGHT.match(raw)
            or _RE_SOB.search(raw)
            or _RE_LAUGH_TEASE.search(raw)
            or _RE_LAUGH_WARM.search(raw)
            or has_note
        )
        is_baseline_sfw = arch in (
            "sfw_neutral",
            "sfw_polite",
            "sfw_dignified",
            "sfw_gentle",
            "sfw_serious",
            "sfw_hesitant",
        )
        if neural_emotion and not is_hard_sfw:
            if neural_emotion in ("Sexual1", "Sexual2") and (
                neural_confidence >= 0.62
                or (neural_confidence >= 0.50 and (n_small >= 1 or n_ell >= 2 or has_stutter or has_tilde))
            ):
                # Game-agnostic intimate/breathy detection (works even without ev_/cg_/♡ heuristics!)
                if neural_emotion == "Sexual2":
                    arch = "r18_pant_sweet"
                    event_prefix = "[breathy moan]"
                    scoped_tag = "soft" if n_excl == 0 else None
                elif n_small >= 1 or neural_confidence >= 0.75:
                    arch = "r18_pant_sweet"
                    event_prefix = "[breathy panting]"
                    scoped_tag = "soft" if n_excl == 0 else None
                else:
                    arch = "r18_whisper_sweet"
                    scoped_tag = "soft"
            elif (is_baseline_sfw and neural_confidence >= 0.36) or (
                neural_emotion != "Neutral" and neural_confidence >= 0.58
            ):
                if neural_emotion == "Angry":
                    if is_warm_scene and not is_genuinely_hostile:
                        arch = "sfw_playful_strict"
                        if scoped_tag == "forceful":
                            scoped_tag = None
                    elif (
                        n_excl == 0
                        and not _RE_SCOLD.search(raw)
                        and not has_anger_cue
                        and (
                            beat_is_calm
                            or n_q >= 1
                            or (bool(beat_txt) and norm_scene_mood not in ("angry", "tense"))
                        )
                    ):
                        # Guard: calm/interrogative/archaic lines without '!' shouldn't flip to stern commanding
                        arch = "sfw_dignified" if prof.dignified else "sfw_serious"
                        if scoped_tag == "forceful":
                            scoped_tag = None
                    else:
                        arch = "sfw_command" if (prof.dignified or _RE_COMMAND.search(raw)) else "sfw_angry"
                        if n_excl >= 1 or neural_confidence >= 0.70:
                            scoped_tag = "forceful"
                            scoped_mode = "last_line" if has_newline else "full"
                elif neural_emotion == "Disgusted":
                    if neural_confidence >= 0.55 or n_ell >= 2 or n_excl >= 1:
                        arch = "sfw_disgusted"
                        if n_ell >= 2 and not event_prefix:
                            event_prefix = "[breathy sigh]"
                        if scoped_tag == "forceful":
                            scoped_tag = None
                elif neural_emotion == "Embarrassed":
                    arch = "sfw_embarrassed"
                    if (has_stutter or n_ell >= 2) and not event_prefix:
                        event_prefix = "[nervous laugh]" if n_q == 0 else "[soft inhalation]"
                    if n_excl == 0:
                        scoped_tag = "soft"
                        scoped_mode = "last_line" if has_newline else "full"
                    elif scoped_tag == "forceful":
                        scoped_tag = None
                elif neural_emotion == "Fearful":
                    if _RE_URGENT.search(raw) or n_excl >= 2:
                        arch = "sfw_urgent"
                        scoped_tag = "fast"
                        scoped_mode = "last_line" if has_newline else "full"
                    elif neural_confidence >= 0.55 or n_ell >= 2 or has_stutter:
                        arch = "sfw_fearful"
                        if neural_confidence >= 0.60 or n_ell >= 2 or has_stutter:
                            event_prefix = "[trembling breath]"
                        if n_excl == 0:
                            scoped_tag = "soft"
                            scoped_mode = "last_line" if has_newline else "full"
                        elif scoped_tag == "forceful":
                            scoped_tag = None
                elif neural_emotion == "Happy":
                    if norm_scene_mood == "affectionate":
                        arch = "sfw_playful_strict" if (n_excl >= 1 and (prof.dignified or _RE_ARCHAIC.search(raw))) else "sfw_affectionate"
                    elif prof.seductive and (n_q >= 1 or _RE_TEASE_WORD.search(raw) or has_tilde):
                        arch = "sfw_teasing"
                    elif prof.gentle and n_excl == 0:
                        arch = "sfw_gentle"
                    elif n_excl >= 1 or prof.cheerful or neural_confidence >= 0.65:
                        arch = "sfw_cheerful"
                    else:
                        arch = "sfw_playful"
                    if scoped_tag == "forceful":
                        scoped_tag = None
                elif neural_emotion == "Sad":
                    arch = "sfw_sad"
                    if neural_confidence >= 0.68 and n_ell >= 2 and not event_prefix:
                        event_prefix = "[soft sigh]"
                    scoped_tag = "soft"
                    scoped_mode = "last_line" if has_newline else "full"
                elif neural_emotion == "Surprised":
                    arch = "sfw_surprised"
                    if (neural_confidence >= 0.58 or n_excl >= 1 or n_q >= 1) and not event_prefix:
                        event_prefix = "[sharp gasp]"
                    if n >= 10 and n_excl >= 1:
                        scoped_tag = "fast"
                        scoped_mode = "last_line" if has_newline else "full"
                elif neural_emotion == "Neutral":
                    # Preserve scene mood if active, else persona-tuned calm baseline
                    if norm_scene_mood == "affectionate":
                        arch = "sfw_playful_strict" if (n_excl >= 1 and (prof.dignified or _RE_ARCHAIC.search(raw))) else "sfw_affectionate"
                    elif norm_scene_mood == "gentle":
                        arch = "sfw_gentle"
                    elif norm_scene_mood == "playful":
                        arch = "sfw_playful"
                    elif prof.dignified or _RE_ARCHAIC.search(raw):
                        arch = "sfw_dignified"
                    elif prof.gentle:
                        arch = "sfw_gentle"
                    elif _RE_POLITE.search(raw):
                        arch = "sfw_polite"
                    elif prof.cool:
                        arch = "sfw_serious"
                    else:
                        arch = "sfw_neutral"
    else:
        # --- R18 Scene Directing Rules (mined from 93k annotated lines) ---
        if n_excl >= 2 and (n_small >= 1 or ends_tsu or _RE_PAIN_WORD.search(raw) or _RE_PLEAD.search(raw)):
            arch = "r18_scream_panic"
            event_prefix = "[sharp gasp]"
            scoped_tag = "forceful" if n <= 24 else "fast"
            scoped_mode = "last_line" if has_newline else "full"
        elif n_small >= 2 or (n_small >= 1 and (n_heart >= 1 or n_ell >= 2 or ends_tsu)):
            if _RE_PAIN_WORD.search(raw):
                arch = "r18_pain_gasp"
                event_prefix = "[breathy gasp]"
            elif n_excl >= 2 or ev_stage == "climax":
                arch = "r18_pant_sweet"
                event_prefix = "[breathy moan]" if (n_heart >= 1 or n_small >= 3) else "[breathy panting]"
            else:
                arch = "r18_pant_sweet"
                event_prefix = "[breathy panting]"
            scoped_tag = "soft" if n_excl == 0 else None
        elif _RE_LAUGH_TEASE.search(raw) or _RE_LAUGH_WARM.search(raw):
            arch = "r18_tease_seductive"
            event_prefix = "[soft breathy giggle]"
            scoped_tag = "soft"
            scoped_mode = "last_line" if has_newline else "full"
        elif n_heart >= 1:
            if n >= 16 or n_q >= 1 or _RE_TEASE_WORD.search(raw) or prof.seductive:
                arch = "r18_tease_seductive"
                event_prefix = "[soft breathy giggle]" if n >= 16 else "[whispering softly]"
                scoped_tag = "whisper" if n <= 18 else "soft"
            else:
                arch = "r18_whisper_sweet"
                event_prefix = "[breathy moan]" if (ends_tsu or n_ell >= 2) else "[soft breathy giggle]"
                scoped_tag = "soft"
        elif has_stutter:
            if _RE_PLEAD.search(raw):
                arch = "r18_desperate_plead"
                event_prefix = "[trembling breath]"
            elif n_excl >= 1:
                arch = "r18_flustered"
                event_prefix = "[sharp gasp]"
                scoped_tag = "fast"
            else:
                arch = "r18_shy_tremble"
                event_prefix = "[trembling breath]"
                scoped_tag = "soft"
        elif _RE_PLEAD.search(raw):
            arch = "r18_desperate_plead"
            event_prefix = "[trembling breath]"
            scoped_tag = "soft" if n_excl == 0 else "fast"
        elif ends_tsu:
            if n_excl >= 1:
                arch = "r18_pain_gasp" if _RE_PAIN_WORD.search(raw) else "r18_flustered"
                event_prefix = "[breathy gasp]"
                scoped_tag = "fast" if n >= 10 else None
            else:
                arch = "r18_tremble_breath"
                event_prefix = "[trembling breath]"
                scoped_tag = "soft"
        elif n >= 22 and (n_q >= 1 or _RE_TEASE_WORD.search(raw) or prof.seductive):
            arch = "r18_tease_seductive"
            event_prefix = "[soft breathy giggle]" if n_q >= 1 else ""
            scoped_tag = "slow" if (prof.dignified and (has_newline or n >= 28)) else "soft"
            scoped_mode = "last_line" if has_newline else "full"
            add_mid_pause = True
        elif prof.dignified and n >= 18 and n_small == 0 and not has_stutter:
            arch = "r18_dignified_cold"
            # Avoid wrapping short single-line comma clauses in <slow>, which triggers ~1s dead pauses & register jumps
            scoped_tag = "slow" if (has_newline or n >= 28) else None
            scoped_mode = "last_line" if has_newline else "full"
            add_mid_pause = n >= 24
        elif n_ell >= 3 or n <= 9:
            arch = "r18_weak_sigh" if (n <= 10 and n_excl == 0) else "r18_shy_tremble"
            event_prefix = "[breathy sigh]" if arch == "r18_weak_sigh" else "[trembling breath]"
            scoped_tag = "soft"
        elif n_excl >= 1:
            arch = "r18_flustered"
            event_prefix = "[breathy gasp]"
            scoped_tag = "fast"
            scoped_mode = "last_line" if has_newline else "full"
        else:
            arch = "r18_whisper_sweet"
            scoped_tag = "soft"
            add_mid_pause = n >= 22

        # Universal neural emotion fusion for R18 lines (works across ANY game without per-game LLM distillation)
        if (
            neural_emotion
            and neural_confidence >= 0.45
            and arch in ("r18_whisper_sweet", "r18_flustered", "r18_shy_tremble", "r18_tremble_breath", "r18_weak_sigh")
        ):
            if neural_emotion == "Sexual2":
                arch = "r18_pant_sweet"
                event_prefix = "[breathy moan]"
            elif neural_emotion == "Sexual1" and (neural_confidence >= 0.65 or n_small >= 1):
                arch = "r18_pant_sweet"
                if not event_prefix:
                    event_prefix = "[breathy panting]"
            elif neural_emotion == "Embarrassed":
                arch = "r18_shy_tremble"
                if not event_prefix:
                    event_prefix = "[trembling breath]"
                scoped_tag = "soft"
            elif neural_emotion == "Fearful":
                arch = "r18_pain_gasp" if _RE_PAIN_WORD.search(raw) else "r18_desperate_plead"
                if not event_prefix:
                    event_prefix = "[trembling breath]"
            elif neural_emotion in ("Angry", "Disgusted"):
                arch = "r18_dignified_cold" if prof.dignified else "r18_flustered"
                if arch == "r18_dignified_cold":
                    scoped_tag = "slow" if (has_newline or n >= 28) else None
            elif neural_emotion == "Happy":
                arch = "r18_tease_seductive"
                if not event_prefix and (n >= 14 or n_q >= 1):
                    event_prefix = "[soft breathy giggle]"
            elif neural_emotion == "Surprised":
                arch = "r18_scream_panic" if n_excl >= 2 else "r18_flustered"
                if not event_prefix:
                    event_prefix = "[sharp gasp]"
            elif neural_emotion == "Sad":
                arch = "r18_weak_sigh"
                if not event_prefix:
                    event_prefix = "[breathy sigh]"
                scoped_tag = "soft"

        # Blend optional per-game distilled R18 ML prediction when confident and structural cues were ambiguous
        if (
            ml_archetype
            and ml_archetype.startswith("r18_")
            and ml_archetype in ARCHETYPE_MAP
            and ml_confidence >= 0.45
            and arch in _R18_AMBIGUOUS_BASELINES
        ):
            arch = ml_archetype
            if arch == "r18_tease_seductive" and not event_prefix:
                event_prefix = "[soft breathy giggle]"
            elif arch == "r18_pant_sweet" and not event_prefix:
                event_prefix = "[breathy panting]"
            elif arch == "r18_pain_gasp" and not event_prefix:
                event_prefix = "[breathy gasp]"
            elif arch == "r18_scream_panic":
                event_prefix = "[sharp gasp]"
                scoped_tag = "forceful"
            elif arch == "r18_shy_tremble" and not event_prefix:
                event_prefix = "[trembling breath]"
                scoped_tag = "soft"
            elif arch == "r18_desperate_plead" and not event_prefix:
                event_prefix = "[trembling breath]"
            elif arch == "r18_weak_sigh" and not event_prefix:
                event_prefix = "[breathy sigh]"
                scoped_tag = "soft"
            elif arch == "r18_tremble_breath" and not event_prefix:
                event_prefix = "[trembling breath]"
                scoped_tag = "soft"
            elif arch == "r18_flustered" and not event_prefix:
                event_prefix = "[breathy gasp]"
            elif arch == "r18_dignified_cold":
                scoped_tag = "slow" if (has_newline or n >= 28) else None
            elif arch == "r18_whisper_sweet":
                scoped_tag = "soft"

    style_caption, delivery_tag = ARCHETYPE_MAP[arch]
    if speaker_beat_mood:
        fused = _fuse_beat_style_caption(style_caption, speaker_beat_mood, arch=arch)
        if not validate_annotated_line(raw, fused, raw):
            style_caption = fused

    # ============================================================
    # 2. Assemble tts_text (100% verbatim jp_text + valid tags)
    # ============================================================
    # Convert any literal ASCII brackets in original RPG text to full-width ［］
    # so Irodori-TTS v5 never mistakes game UI brackets for broken English cue tags.
    body = raw.replace("[", "［").replace("]", "］")

    # Special SFW opening aside (`……っと、`, `……おっと、`, `……おっ、`)
    aside_m = _RE_ASIDE_OPEN.match(body) if not is_r18 else None
    if aside_m and len(body) > len(aside_m.group(1)) + 4 and scoped_tag in (None, "slow", "soft"):
        aside = aside_m.group(1)
        rest = body[len(aside):]
        body = f"<soft>{aside}</soft>{rest}"
    else:
        if add_mid_pause:
            body = _insert_mid_pause(body)
        if scoped_tag:
            body = _wrap_clause(body, scoped_tag, mode=scoped_mode)
        elif not is_r18 and n >= 16:
            # Highlight one strong stance adverb via <emphasis> if no other scoped tag is active
            em = _RE_EMPHASIS_ADVERB.search(body)
            if em:
                body = f"{body[:em.start()]}<emphasis>{em.group(1)}</emphasis>{body[em.end():]}"

    # Prepend Tier-1 delivery tag + optional event tag (per Aratako docs/inference.md)
    prefix = f"[{delivery_tag}]"
    if event_prefix and event_prefix != prefix:
        prefix = f"{prefix}{event_prefix}"
    tts_text = f"{prefix}{lead_ws}{body}{trail_ws}"

    # Self-verify zero character drift & valid tags; log and revalidate on fallback
    val_issues = validate_annotated_line(raw, style_caption, tts_text)
    if val_issues:
        safe_body = raw.replace("[", "［").replace("]", "］")
        tts_text = f"[{delivery_tag}]{lead_ws}{safe_body}{trail_ws}"
        fallback_issues = validate_annotated_line(raw, style_caption, tts_text)
        logger.warning(
            "generate_line_style fallback triggered (initial=%s, after_fallback=%s)",
            val_issues,
            fallback_issues,
        )
        if on_fallback is not None:
            on_fallback(val_issues, fallback_issues)

    return style_caption, tts_text


def _match_beat_for_line(
    beat_record: dict[str, Any] | None,
    line_id: int,
    speaker_id: str,
    display_name: str = "",
) -> tuple[str, str]:
    """Return (mood_tag, speaker_beat_mood) from a persisted scene_beats record for `line_id`.

    Returns `("", "")` for uncovered out-of-range lines instead of inheriting an unrelated beat's mood.
    """
    if not beat_record:
        return "", ""
    beats = beat_record.get("beats") or []
    matched: dict[str, Any] | None = None
    for b in beats:
        if not isinstance(b, dict):
            continue
        try:
            s_id = int(b.get("start_line_id") or 0)
            e_id = int(b.get("end_line_id") or 0)
        except (TypeError, ValueError):
            continue
        if s_id <= line_id <= e_id:
            matched = b
            break

    if matched is None:
        return "", ""

    mood_tag = str(matched.get("mood_tag") or "").strip().lower()
    spk_map = matched.get("speaker_moods") or {}
    spk_mood = ""
    if isinstance(spk_map, dict):
        for key in (speaker_id, display_name, speaker_id.lower(), display_name.lower()):
            if key and key in spk_map and str(spk_map[key]).strip():
                spk_mood = str(spk_map[key]).strip()
                break
        if not spk_mood and display_name:
            # Case-insensitive fallback lookup
            dn_low = display_name.lower()
            for k, v in spk_map.items():
                if str(k).strip().lower() in (speaker_id.lower(), dn_low) and str(v).strip():
                    spk_mood = str(v).strip()
                    break
    if not spk_mood:
        spk_mood = str(matched.get("mood_ja") or beat_record.get("scene_mood") or "").strip()
    return mood_tag, spk_mood


def annotate_lines_locally(
    db: ProjectDB,
    *,
    scene_filter: AutoSceneFilter = "all",
    tier_filter: str | None = None,
    speaker_filter: str | None = None,
    overwrite: bool = False,
    skip_done: bool = True,
    model_path: Path | None = None,
    onnx_model_dir: Path | None = None,
    precomputed_neural_probs: dict[int, dict[str, float]] | None = None,
    scene_smoothing: bool = True,
    use_scene_beats: bool = True,
    limit: int | None = None,
    dry_run: bool = False,
    on_progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Batch-annotate lines locally in Python at 0 API cost.

    Combines universal CPU ONNX 10-class emotion probabilities, scene-level bidirectional +
    expression-anchored temporal smoothing, BGM/Balloon/Shake RPG Maker cues, optional
    LLM Scene Beat Maps (`scene_beats`), and verbatim Japanese prosody rules.
    """
    t0 = time.monotonic()

    clauses = [
        "l.status != 'skipped'",
        "(s.enabled IS NULL OR s.enabled = 1)",
        "l.jp_text IS NOT NULL AND l.jp_text != ''",
    ]
    params: list[Any] = []
    if skip_done:
        clauses.append("l.status != 'done'")
    if not overwrite:
        clauses.append("(l.style_caption IS NULL OR l.style_caption = '')")
    if speaker_filter:
        clauses.append("l.speaker_id = ?")
        params.append(speaker_filter)
    if tier_filter and tier_filter != "all":
        clauses.append("s.role_tier = ?")
        params.append(tier_filter)

    cte_sql = r18_events_cte_sql()
    is_r18_expr = f"(re.event_id IS NOT NULL OR {r18_predicate_sql('l')})"
    if scene_filter == "r18":
        clauses.append(is_r18_expr)
    elif scene_filter == "non_r18":
        clauses.append(f"NOT {is_r18_expr}")

    lim_sql = f"LIMIT {int(limit)}" if limit and limit > 0 else ""
    rows = db.conn.execute(
        f"""
        {cte_sql}
        SELECT l.line_id, l.source_file, l.event_id, l.page_index, l.cmd_index,
               l.face_name, l.face_index, l.picture_name,
               COALESCE(l.bgm_name, '') AS bgm_name,
               COALESCE(l.scene_cues, '') AS scene_cues,
               l.speaker_id, l.jp_text, l.clean_text, l.status,
               COALESCE(s.display_name, l.speaker_id, '') AS display_name,
               COALESCE(s.persona_summary, '') AS persona_summary,
               COALESCE(s.voice_caption, '') AS voice_caption,
               CASE WHEN {is_r18_expr} THEN 1 ELSE 0 END AS is_r18
        FROM lines l
        LEFT JOIN speakers s ON s.speaker_id = l.speaker_id
        LEFT JOIN r18_events re ON re.source_file = l.source_file AND re.event_id = l.event_id
        WHERE {' AND '.join(clauses)}
        ORDER BY l.source_file ASC, l.event_id ASC, l.page_index ASC, l.cmd_index ASC, l.line_id ASC
        {lim_sql}
        """,
        params,
    ).fetchall()

    total = len(rows)
    if total == 0:
        return {
            "total": 0,
            "updated": 0,
            "sfw": 0,
            "r18": 0,
            "elapsed_sec": 0.0,
            "lines_per_sec": 0.0,
            "model_used": False,
            "neural_model_used": False,
            "onnx_load_error": None,
            "ml_load_error": None,
            "validation_fallbacks": 0,
            "validation_failures": 0,
            "scene_smoothing": scene_smoothing,
            "scene_beats_applied": 0,
            "neural_emotion_dist": {},
            "dry_run": dry_run,
            "top_styles": [],
        }

    # Precompute speaker persona profiles & per-scene stage progression
    persona_cache: dict[str, PersonaProfile] = {}
    ev_lids: dict[tuple[str, int, int], list[int]] = defaultdict(list)
    target_scenes: set[tuple[str, Any, int]] = set()
    for r in rows:
        sid = r["speaker_id"] or "narrator"
        if sid not in persona_cache:
            persona_cache[sid] = infer_persona_profile(r["persona_summary"], r["voice_caption"])
        s_tuple = (str(r["source_file"]), r["event_id"], int(r["page_index"] or 0))
        target_scenes.add(s_tuple)
        if r["is_r18"] and r["event_id"] is not None:
            ev_lids[(str(r["source_file"]), int(r["event_id"]), int(r["page_index"] or 0))].append(int(r["line_id"]))

    ev_stage_map: dict[int, Literal["early", "mid", "climax"]] = {}
    for _, lids in ev_lids.items():
        n_ev = len(lids)
        if n_ev >= 6:
            for idx, lid in enumerate(lids):
                frac = idx / float(n_ev)
                ev_stage_map[lid] = "early" if frac < 0.33 else ("mid" if frac < 0.67 else "climax")

    # Load optional Scene Beat Maps (Part C hybrid cache)
    scene_beats_map: dict[str, dict[str, Any]] = db.get_all_scene_beats() if use_scene_beats else {}
    beat_mood_by_lid: dict[int, str] = {}
    speaker_beat_mood_by_lid: dict[int, str] = {}
    if scene_beats_map:
        for r in rows:
            skey = db.make_scene_key(str(r["source_file"]), r["event_id"], int(r["page_index"] or 0))
            rec = scene_beats_map.get(skey)
            if rec:
                lid = int(r["line_id"])
                sid = str(r["speaker_id"] or "narrator")
                m_tag, spk_m = _match_beat_for_line(rec, lid, sid, str(r["display_name"] or ""))
                if m_tag:
                    beat_mood_by_lid[lid] = m_tag
                if spk_m:
                    speaker_beat_mood_by_lid[lid] = spk_m

    # Universal ONNX emotion model (reuse cloud GPU precomputed probs when available!)
    neural_preds: dict[int, tuple[str, float]] = {}
    raw_probs_by_lid: dict[int, dict[str, float]] = {}
    neural_dist: Counter[str] = Counter()
    missing_onnx_rows: list[Any] = []
    if precomputed_neural_probs:
        for r in rows:
            lid = int(r["line_id"])
            pd = precomputed_neural_probs.get(lid)
            if pd:
                best_lbl = max(pd.items(), key=lambda kv: kv[1])[0]
                best_conf = float(pd[best_lbl])
                neural_preds[lid] = (best_lbl, best_conf)
                raw_probs_by_lid[lid] = pd
                neural_dist[best_lbl] += 1
            else:
                missing_onnx_rows.append(r)
    else:
        missing_onnx_rows = list(rows)

    onnx_load_error: str | None = None
    if missing_onnx_rows and onnx_model_dir:
        onnx_model, onnx_load_error = OnnxEmotionModel.try_load_with_error(onnx_model_dir)
        if onnx_model is not None:
            all_texts = [r["jp_text"] for r in missing_onnx_rows]
            n_labels, n_confs, n_prob_dicts = onnx_model.predict_batch(all_texts, batch_size=64)
            for r, nl, nc, pd in zip(missing_onnx_rows, n_labels, n_confs, n_prob_dicts):
                lid = int(r["line_id"])
                neural_preds[lid] = (nl, nc)
                raw_probs_by_lid[lid] = pd
                neural_dist[nl] += 1

    # Scene-level temporal smoothing + expression anchor + narrator/stage-cue context (Part A)
    smoothed_by_lid: dict[int, dict[str, Any]] = {}
    if scene_smoothing:
        # Fetch full ordered scene rows (including narrators & neighbor lines) for accurate context
        by_scene_rows: dict[tuple[str, Any, int], list[dict[str, Any]]] = defaultdict(list)
        target_files = sorted({sf for sf, _, _ in target_scenes})
        # Chunk file queries to stay safely below SQLite parameter limit
        for f_start in range(0, len(target_files), 400):
            f_chunk = target_files[f_start : f_start + 400]
            ph = ",".join("?" for _ in f_chunk)
            ctx_rows = db.conn.execute(
                f"""
                SELECT line_id, source_file, event_id, page_index, cmd_index,
                       face_name, face_index, picture_name,
                       COALESCE(bgm_name, '') AS bgm_name,
                       COALESCE(scene_cues, '') AS scene_cues,
                       speaker_id, jp_text, clean_text
                FROM lines
                WHERE status != 'skipped' AND source_file IN ({ph})
                ORDER BY source_file ASC, event_id ASC, page_index ASC, cmd_index ASC, line_id ASC
                """,
                f_chunk,
            ).fetchall()
            for cr in ctx_rows:
                st = (str(cr["source_file"]), cr["event_id"], int(cr["page_index"] or 0))
                if st in target_scenes:
                    by_scene_rows[st].append(dict(cr))

        # Mark r18 flag for scene rows that are targets
        r18_lids = {int(r["line_id"]) for r in rows if r["is_r18"]}
        for st, s_rows in by_scene_rows.items():
            # Skip script word tables (unrelated isolated battle/present phrases, not dialogue scenes)
            if st[0].startswith("Scripts."):
                continue
            for sr in s_rows:
                sr["is_r18"] = int(sr["line_id"]) in r18_lids
            res_map = smooth_scene_emotions(
                s_rows,
                raw_probs_by_lid=raw_probs_by_lid,
                beat_mood_by_lid=beat_mood_by_lid,
            )
            smoothed_by_lid.update(res_map)

    # Optional distilled ML batch prediction for R18 lines
    ml_preds: dict[int, tuple[str, float]] = {}
    ml_load_error: str | None = None
    if model_path:
        mp = Path(model_path)
        if not mp.exists():
            ml_load_error = f"FileNotFoundError: {mp}"
            logger.warning("Local style model not found: %s", mp)
        else:
            try:
                model = LocalStyleModel.load(mp)
                r18_rows = [r for r in rows if r["is_r18"]]
                if r18_rows:
                    preds, confs = model.predict_batch(
                        [r["jp_text"] for r in r18_rows],
                        [r["persona_summary"] for r in r18_rows],
                    )
                    for r, p, c in zip(r18_rows, preds, confs):
                        ml_preds[int(r["line_id"])] = (p, c)
            except Exception as exc:
                ml_load_error = f"{type(exc).__name__}: {exc}"
                logger.warning("Failed to load local style model from %s: %s", mp, ml_load_error)

    updates: list[tuple[str, str, str, str, int]] = []
    sfw_cnt = 0
    r18_cnt = 0
    beat_hits = 0
    validation_fallbacks = 0
    validation_failures = 0
    style_dist: Counter[str] = Counter()

    def _record_fallback(_initial: list[str], after: list[str]) -> None:
        nonlocal validation_fallbacks, validation_failures
        validation_fallbacks += 1
        if after:
            validation_failures += 1

    for idx, r in enumerate(rows, start=1):
        lid = int(r["line_id"])
        sid = r["speaker_id"] or "narrator"
        is_r18 = bool(r["is_r18"])
        ml_arch, ml_conf = ml_preds.get(lid, (None, 0.0))

        sm = smoothed_by_lid.get(lid)
        if sm is not None:
            # Use smoothed neural emotion when ONNX ran, or strong smoothed cue/beat emotion
            if lid in neural_preds:
                n_emo, n_conf = sm["emotion"], sm["confidence"]
            else:
                n_emo, n_conf = (sm["emotion"], sm["confidence"]) if sm["confidence"] >= 0.45 else (None, 0.0)
            s_mood = sm["scene_mood"]
        else:
            n_emo, n_conf = neural_preds.get(lid, (None, 0.0))
            s_mood = beat_mood_by_lid.get(lid, "")

        spk_beat = speaker_beat_mood_by_lid.get(lid, "")
        if spk_beat or lid in beat_mood_by_lid:
            beat_hits += 1

        style_caption, tts_text = generate_line_style(
            r["jp_text"],
            is_r18=is_r18,
            persona=persona_cache[sid],
            ev_stage=ev_stage_map.get(lid, ""),
            ml_archetype=ml_arch,
            ml_confidence=ml_conf,
            neural_emotion=n_emo,
            neural_confidence=n_conf,
            scene_mood=s_mood,
            speaker_beat_mood=spk_beat,
            scene_cues=str(r["scene_cues"] or ""),
            bgm_name=str(r["bgm_name"] or ""),
            on_fallback=_record_fallback,
        )
        if is_r18:
            r18_cnt += 1
        else:
            sfw_cnt += 1
        style_dist[style_caption] += 1

        dk = compute_dedup_key(sid, tts_text, style_caption)
        new_status = "prepared" if r["status"] in ("pending", "failed") else r["status"]
        updates.append((style_caption, tts_text, dk, new_status, lid))

        if on_progress and (idx % 5000 == 0 or idx == total):
            on_progress(idx, total)

    if not dry_run and updates:
        with db.conn:
            db.conn.executemany(
                """
                UPDATE lines
                SET style_caption = ?,
                    tts_text = ?,
                    dedup_key = ?,
                    status = ?,
                    updated_at = datetime('now')
                WHERE line_id = ?
                """,
                updates,
            )
            db.bump_rev(commit=False)

    elapsed = max(0.001, time.monotonic() - t0)
    return {
        "total": total,
        "updated": 0 if dry_run else len(updates),
        "sfw": sfw_cnt,
        "r18": r18_cnt,
        "elapsed_sec": round(elapsed, 2),
        "lines_per_sec": round(total / elapsed, 1),
        "model_used": bool(ml_preds),
        "neural_model_used": bool(neural_preds),
        "onnx_load_error": onnx_load_error,
        "ml_load_error": ml_load_error,
        "validation_fallbacks": validation_fallbacks,
        "validation_failures": validation_failures,
        "scene_smoothing": scene_smoothing,
        "scene_beats_applied": beat_hits,
        "neural_emotion_dist": dict(neural_dist.most_common()) if neural_dist else {},
        "dry_run": dry_run,
        "top_styles": style_dist.most_common(12),
    }
