"""Shared text normalization, cross-language hash, control-code cleaning, and event command grouping."""

from __future__ import annotations

import re
from typing import Any, Iterable

from pydantic import BaseModel

# RPG Maker message control codes
_RE_SPEAKER_TAG = re.compile(r"\\n<([^>]+)>", re.IGNORECASE)
_RE_ACTOR_VAR = re.compile(r"\\N\[(\d+)\]", re.IGNORECASE)
_RE_CONTROL_PARAM = re.compile(r"\\(?:C|I|V|P|G|PX|PY|FS|FN|OC|OW|S)\[[^\]]*\]", re.IGNORECASE)
_RE_CONTROL_SIMPLE = re.compile(r"\\[\.\|\!\^\{\}\$\>\<\\]")
_WS_CLASS = r"\s\u00a0\u3000\u2000-\u200a\u202f\u205f\u1680\u2028\u2029\ufeff"
_RE_WHITESPACE = re.compile(rf"[{_WS_CLASS}]+")
_RE_WS_TRIM = re.compile(rf"^[{_WS_CLASS}]+|[{_WS_CLASS}]+$")
# Pure punctuation / symbols / whitespace / ASCII digits
_RE_NON_CONTENT = re.compile(
    r"^[\s\d\W_…・。、！？!?ー―─━－\-~～「」『』（）()【】\[\]\"'.,:;<>/*+=#%@&^|]+$"
)
# Single ASCII letter placeholders used by click-wait hooks (e.g. wasabi_check "a")
_RE_SINGLE_ASCII_PLACEHOLDER = re.compile(r"^[a-zA-Z]$")

DEFAULT_SYSTEM_SKIP_PATTERNS = [
    r"^(?:セーブ|ロード|オートセーブ)しました",
    r"^(?:データ|ファイル)を(?:セーブ|ロード)",
    r"^(?:Game Saved|Saved!|Now Loading)",
    r"^本游戏中的所有角色都超过",
    r"^游戏发生故障时",
    r"^请发送信息至以下邮箱",
    r"^请输入主人公的姓名",
    r"^Please enter\s+your name",
    r"^You entered\s+.+continue\?",
]


# Standard RPG Maker balloon icon IDs (command 213: Show Balloon Icon)
_BALLOON_ICON_NAMES: dict[int, str] = {
    1: "exclamation",
    2: "question",
    3: "music",
    4: "heart",
    5: "anger",
    6: "sweat",
    7: "frustration",
    8: "silence",
    9: "lightbulb",
    10: "zzz",
}

# Notable dramatic SE filename keywords (command 250: Play SE); skips noisy cursor/menu ticks
_RE_DRAMATIC_SE = re.compile(
    r"(?:damage|slash|blow|crash|thunder|scream|heart|kiss|slap|gasp|boom|explosion|"
    r"shock|bell|cry|laugh|cough|hit|sword|gun|magic|dark|roar|growl|monster|fall|collapse|"
    r"door|knock|kiss|moan|pant|heartbeat|alarm|warning|surprise|stomp|punch|kick)",
    re.IGNORECASE,
)


def _decode_audio_str(val: Any) -> str:
    if val is None:
        return ""
    if hasattr(val, "text"):
        val = getattr(val, "text")
    if isinstance(val, bytes):
        for enc in ("utf-8", "cp932", "gb18030"):
            try:
                return val.decode(enc).strip()
            except UnicodeDecodeError:
                continue
        return val.decode("utf-8", errors="replace").strip()
    return str(val).strip()


def _extract_audio_name(param: Any) -> str:
    """Extract BGM/SE filename from MV/MZ dict, RGSS RubyObject (@name), or string."""
    if param is None:
        return ""
    if isinstance(param, str):
        return param.strip()
    if isinstance(param, dict):
        return _decode_audio_str(param.get("name"))
    attrs = getattr(param, "attributes", None)
    if isinstance(attrs, dict):
        for k in ("@name", b"@name", "name", b"name"):
            if k in attrs:
                return _decode_audio_str(attrs[k])
    return ""


class ExtractedLine(BaseModel):
    loc_key: str
    source_file: str
    map_id: int | None = None
    event_id: int | None = None
    page_index: int = 0
    cmd_index: int
    face_name: str = ""
    face_index: int = 0
    picture_name: str = ""
    bgm_name: str = ""
    scene_cues: str = ""
    raw_speaker: str = ""
    raw_text: str
    clean_text: str
    text_hash: str
    skip_reason: str | None = None


def strip_control_codes(text: str, actor_names: dict[int, str] | None = None) -> tuple[str, str]:
    """Strip RPG Maker control codes and expand \\N[id]. Returns (cleaned, inline_speaker)."""
    inline_speaker = ""
    m = _RE_SPEAKER_TAG.search(text)
    if m:
        inline_speaker = m.group(1).strip()
        text = _RE_SPEAKER_TAG.sub("", text)

    actors = actor_names or {}

    def _replace_actor(match: re.Match[str]) -> str:
        aid = int(match.group(1))
        return actors.get(aid, f"Actor{aid}")

    text = _RE_ACTOR_VAR.sub(_replace_actor, text)
    text = _RE_CONTROL_PARAM.sub("", text)
    text = _RE_CONTROL_SIMPLE.sub("", text)
    # Clean per-line trailing spaces while preserving line breaks
    lines = [ln.strip() for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    cleaned = "\n".join(ln for ln in lines if ln != "").strip()
    return cleaned, inline_speaker


def normalize_for_hash(text: str) -> str:
    """Canonical normalization identical across Python, JS (MV/MZ), and Ruby (VX Ace)."""
    s = _RE_SPEAKER_TAG.sub("", text)
    s = _RE_CONTROL_PARAM.sub("", s)
    s = _RE_CONTROL_SIMPLE.sub("", s)
    s = _RE_WHITESPACE.sub(" ", s)
    s = _RE_WS_TRIM.sub("", s)
    return s


def fnv1a_djb2_hash(text: str) -> str:
    """Deterministic 16-char lowercase hex hash (FNV-1a-32 + DJB2-32) over normalized UTF-8 bytes."""
    norm = normalize_for_hash(text)
    data = norm.encode("utf-8")
    fnv = 0x811C9DC5
    djb = 5381
    for b in data:
        fnv = ((fnv ^ b) * 0x01000193) & 0xFFFFFFFF
        djb = (((djb << 5) + djb) + b) & 0xFFFFFFFF
    return f"{fnv:08x}{djb:08x}"


def clean_rpg_text(
    raw: str,
    actor_names: dict[int, str] | None = None,
    extra_skip_patterns: list[str] | None = None,
) -> tuple[str, str, str | None]:
    """Return (clean_text, inline_speaker, skip_reason)."""
    cleaned, inline_speaker = strip_control_codes(raw, actor_names)
    if not cleaned:
        return "", inline_speaker, "empty"
    if _RE_SINGLE_ASCII_PLACEHOLDER.match(cleaned):
        return cleaned, inline_speaker, "placeholder_text"
    if _RE_NON_CONTENT.match(cleaned):
        return cleaned, inline_speaker, "punctuation_only"
    patterns = DEFAULT_SYSTEM_SKIP_PATTERNS + (extra_skip_patterns or [])
    for pat in patterns:
        if re.search(pat, cleaned, re.IGNORECASE):
            return cleaned, inline_speaker, "system_text"
    return cleaned, inline_speaker, None


def extract_command_list(
    commands: Iterable[tuple[int, list[Any]]],
    *,
    scope_prefix: str,
    source_file: str,
    map_id: int | None,
    event_id: int | None,
    page_index: int,
    actor_names: dict[int, str],
    extra_skip_patterns: list[str] | None = None,
) -> list[ExtractedLine]:
    """Group contiguous 101 + 401... event commands into ExtractedLine items with native RPG Maker scene signals."""
    cmd_list = list(commands)
    results: list[ExtractedLine] = []
    active_pics: dict[int, str] = {}
    last_pic_name = ""
    last_pic_idx = -999
    current_bgm = ""
    # Pending one-shot director cues: list of (cmd_index, cue_label) attached to the next nearby dialogue block
    pending_cues: list[tuple[int, str]] = []
    i = 0
    n = len(cmd_list)

    def _resolve_picture(cur_idx: int) -> str:
        if last_pic_name and (cur_idx - last_pic_idx) <= 6:
            return last_pic_name
        if len(active_pics) == 1:
            return next(iter(active_pics.values()))
        return ""

    def _consume_cues(cur_idx: int) -> str:
        nonlocal pending_cues
        if not pending_cues:
            return ""
        kept: list[str] = []
        seen: set[str] = set()
        for c_idx, label in pending_cues:
            if (cur_idx - c_idx) <= 8 and label not in seen:
                seen.add(label)
                kept.append(label)
        pending_cues = []
        return ",".join(kept)

    while i < n:
        code, params = cmd_list[i]
        if code == 241:
            # Play BGM: params[0] = AudioFile / RPG::BGM
            if params:
                current_bgm = _extract_audio_name(params[0])
            i += 1
            continue
        if code == 242:
            # Fadeout BGM
            current_bgm = ""
            i += 1
            continue
        if code == 213:
            # Show Balloon Icon: params[0]=character_id, params[1]=balloon_id
            if len(params) >= 2:
                try:
                    bid = int(params[1])
                except (TypeError, ValueError):
                    bid = 0
                bname = _BALLOON_ICON_NAMES.get(bid)
                if bname:
                    pending_cues.append((i, f"balloon:{bname}"))
            i += 1
            continue
        if code == 224:
            # Screen Flash
            pending_cues.append((i, "flash"))
            i += 1
            continue
        if code == 225:
            # Screen Shake
            pending_cues.append((i, "shake"))
            i += 1
            continue
        if code == 250:
            # Play SE: only capture notable dramatic SEs (skip UI ticks)
            if params:
                se_name = _extract_audio_name(params[0])
                if se_name and _RE_DRAMATIC_SE.search(se_name):
                    pending_cues.append((i, f"se:{se_name}"))
            i += 1
            continue
        if code == 231:
            # Show Picture: params[0]=picture_id, params[1]=name
            if len(params) >= 2 and isinstance(params[1], str) and params[1].strip():
                try:
                    slot = int(params[0])
                except (TypeError, ValueError):
                    slot = 0
                pic = params[1].strip()
                active_pics[slot] = pic
                last_pic_name = pic
                last_pic_idx = i
            i += 1
            continue
        if code == 235:
            # Erase Picture: params[0]=picture_id
            if len(params) >= 1:
                try:
                    slot = int(params[0])
                except (TypeError, ValueError):
                    slot = -1
                erased = active_pics.pop(slot, None)
                if erased and erased == last_pic_name:
                    last_pic_name = ""
                    last_pic_idx = -999
            i += 1
            continue
        if code == 101:
            start_idx = i
            pic_name = _resolve_picture(start_idx)
            cues_str = _consume_cues(start_idx)
            face_name = str(params[0]) if len(params) > 0 and params[0] is not None else ""
            face_index = int(params[1]) if len(params) > 1 and isinstance(params[1], int) else 0
            mz_speaker = str(params[4]).strip() if len(params) > 4 and params[4] is not None else ""
            i += 1
            text_lines: list[str] = []
            while i < n and cmd_list[i][0] == 401:
                p = cmd_list[i][1]
                text_lines.append(str(p[0]) if p else "")
                i += 1
            if not text_lines:
                continue
            raw_text = "\n".join(text_lines)
            clean_text, inline_speaker, skip_reason = clean_rpg_text(
                raw_text, actor_names, extra_skip_patterns
            )
            raw_speaker = mz_speaker or inline_speaker
            loc_key = f"{scope_prefix}:idx:{start_idx}"
            results.append(
                ExtractedLine(
                    loc_key=loc_key,
                    source_file=source_file,
                    map_id=map_id,
                    event_id=event_id,
                    page_index=page_index,
                    cmd_index=start_idx,
                    face_name=face_name,
                    face_index=face_index,
                    picture_name=pic_name,
                    bgm_name=current_bgm,
                    scene_cues=cues_str,
                    raw_speaker=raw_speaker,
                    raw_text=raw_text,
                    clean_text=clean_text,
                    text_hash=fnv1a_djb2_hash(raw_text),
                    skip_reason=skip_reason,
                )
            )
        elif code == 401:
            # Orphan 401 block without preceding 101
            start_idx = i
            pic_name = _resolve_picture(start_idx)
            cues_str = _consume_cues(start_idx)
            text_lines = []
            while i < n and cmd_list[i][0] == 401:
                p = cmd_list[i][1]
                text_lines.append(str(p[0]) if p else "")
                i += 1
            raw_text = "\n".join(text_lines)
            clean_text, inline_speaker, skip_reason = clean_rpg_text(
                raw_text, actor_names, extra_skip_patterns
            )
            loc_key = f"{scope_prefix}:idx:{start_idx}"
            results.append(
                ExtractedLine(
                    loc_key=loc_key,
                    source_file=source_file,
                    map_id=map_id,
                    event_id=event_id,
                    page_index=page_index,
                    cmd_index=start_idx,
                    picture_name=pic_name,
                    bgm_name=current_bgm,
                    scene_cues=cues_str,
                    raw_speaker=inline_speaker,
                    raw_text=raw_text,
                    clean_text=clean_text,
                    text_hash=fnv1a_djb2_hash(raw_text),
                    skip_reason=skip_reason,
                )
            )
        else:
            i += 1

    return results
