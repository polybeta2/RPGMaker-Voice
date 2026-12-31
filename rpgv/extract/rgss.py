"""Read-only Ruby Marshal 4.8 dialogue extractor for RPG Maker XP / VX / VX Ace."""

from __future__ import annotations

import re
import zlib
from pathlib import Path
from typing import Any

from rubymarshal.classes import RubyObject, RubyString, Symbol

from rpgv.extract.common import ExtractedLine, clean_rpg_text, extract_command_list, fnv1a_djb2_hash
from rpgv.extract.marshal_safe import marshal_loads

_RE_MAP_FILE = re.compile(r"^Map(\d+)\.(?:rvdata2|rvdata|rxdata)$", re.IGNORECASE)
_RE_OVER_MAP_DIR = re.compile(r"^Map(\d*)$", re.IGNORECASE)
_RE_SCRIPT_WORD_TUPLE = re.compile(
    r':([a-zA-Z0-9_]+)\s*=>\s*\[\s*"((?:\\.|[^"\\])*)"\s*,\s*"([^"]*)"\s*,\s*(\d+)\s*\]'
)


def _resolve_rgss_map_id(data_dir: Path, map_path: Path, raw_num: int) -> int:
    """Resolve effective map_id supporting over-999 map directories (Data/Map/Data -> +1000, Data/Map2/Data -> +2000)."""
    rel_parts = map_path.relative_to(data_dir).parts
    if len(rel_parts) >= 2:
        m = _RE_OVER_MAP_DIR.match(rel_parts[0])
        if m:
            # Data/Map/Data/Map001.rvdata2 -> dir_id=1 -> +1000; Data/Map2/Data/Map001 -> dir_id=2 -> +2000
            # Only apply 1000*dir_id offset if nested under a Data subdir OR colliding with root Map files
            dir_id = int(m.group(1)) if m.group(1) else 1
            if len(rel_parts) >= 3 and rel_parts[1].lower() == "data":
                return dir_id * 1000 + raw_num
    return raw_num


def _decode_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, RubyString):
        raw = val.text
        if isinstance(raw, bytes):
            for enc in ("utf-8", "cp932", "gb18030"):
                try:
                    return raw.decode(enc)
                except UnicodeDecodeError:
                    continue
            return raw.decode("utf-8", errors="replace")
        return str(raw)
    if isinstance(val, bytes):
        for enc in ("utf-8", "cp932", "gb18030"):
            try:
                return val.decode(enc)
            except UnicodeDecodeError:
                continue
        return val.decode("utf-8", errors="replace")
    if isinstance(val, Symbol):
        return _decode_str(val.name)
    return str(val)


def _get_attr(obj: Any, attr: str, default: Any = None) -> Any:
    if isinstance(obj, RubyObject):
        attrs = obj.attributes
        if attr in attrs:
            return attrs[attr]
        key_b = attr.encode("utf-8")
        if key_b in attrs:
            return attrs[key_b]
    if isinstance(obj, dict):
        if attr in obj:
            return obj[attr]
        if attr.lstrip("@") in obj:
            return obj[attr.lstrip("@")]
    return default


def _load_marshal_tolerant(path: Path) -> Any:
    raw = path.read_bytes()
    return marshal_loads(raw)


def _extract_event_commands(raw_list: Any) -> list[tuple[int, list[Any]]]:
    if not isinstance(raw_list, list):
        return []
    out: list[tuple[int, list[Any]]] = []
    for cmd in raw_list:
        code = _get_attr(cmd, "@code")
        if code is None:
            continue
        params_raw = _get_attr(cmd, "@parameters", []) or []
        params: list[Any] = []
        for p in params_raw:
            if isinstance(p, (bytes, RubyString)):
                params.append(_decode_str(p))
            else:
                params.append(p)
        out.append((int(code), params))
    return out


def _find_single_data_file(data_dir: Path, stem: str) -> Path | None:
    for ext in (".rvdata2", ".rvdata", ".rxdata"):
        p = data_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def _load_actors(data_dir: Path, overrides: dict[str, str] | None = None) -> dict[int, str]:
    actors: dict[int, str] = {}
    ap = _find_single_data_file(data_dir, "Actors")
    if ap is not None:
        try:
            raw = _load_marshal_tolerant(ap)
            if isinstance(raw, list):
                for item in raw:
                    if item is None:
                        continue
                    aid = _get_attr(item, "@id")
                    name = _decode_str(_get_attr(item, "@name", "")).strip()
                    if aid is not None and name:
                        actors[int(aid)] = name
        except Exception:
            pass
    for k, v in (overrides or {}).items():
        if str(k).isdigit() and v:
            actors[int(k)] = v
    return actors


_RE_RUBY_ESCAPE = re.compile(
    r"\\(?:"
    r"u\{([0-9a-fA-F]+(?:\s+[0-9a-fA-F]+)*)\}"
    r"|u([0-9a-fA-F]{4})"
    r"|((?:x[0-9a-fA-F]{1,2})(?:\\x[0-9a-fA-F]{1,2})*)"
    r"|([0-7]{1,3})"
    r"|([\\abefnrstv\"'0])"
    r"|(.)"
    r")"
)
_RUBY_SIMPLE_ESCAPES = {
    "\\": "\\",
    "a": "\a",
    "b": "\b",
    "e": "\x1b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "s": " ",
    "t": "\t",
    "v": "\v",
    '"': '"',
    "'": "'",
    "0": "\x00",
}


def _unescape_ruby_double_quoted(s: str) -> str:
    """Single-pass unescaper for Ruby double-quoted string literals."""
    def _repl(m: re.Match[str]) -> str:
        u_brace, u_hex, x_run, oct_run, simple, other = m.groups()
        if u_brace is not None:
            chars: list[str] = []
            for part in u_brace.split():
                cp = int(part, 16)
                if 0 <= cp <= 0x10FFFF:
                    chars.append(chr(cp))
            return "".join(chars)
        if u_hex is not None:
            cp = int(u_hex, 16)
            return chr(cp) if 0 <= cp <= 0x10FFFF else m.group(0)
        if x_run is not None:
            raw_bytes = bytes(int(h, 16) for h in re.findall(r"x([0-9a-fA-F]{1,2})", x_run))
            try:
                return raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                return raw_bytes.decode("latin-1")
        if oct_run is not None:
            return chr(int(oct_run, 8) & 0xFF)
        if simple is not None:
            return _RUBY_SIMPLE_ESCAPES.get(simple, simple)
        return other if other is not None else m.group(0)

    return _RE_RUBY_ESCAPE.sub(_repl, s)


def extract_rgss_script_words(
    data_dir: Path,
    *,
    actor_names: dict[int, str] | None = None,
    extra_skip_patterns: list[str] | None = None,
    script_filter: list[str] | None = None,
) -> list[ExtractedLine]:
    """Extract Paradox-style Ruby word tables (`:key => ["text", "face", idx]`) from Scripts.rvdata2."""
    scripts_path = _find_single_data_file(Path(data_dir), "Scripts")
    if scripts_path is None:
        return []
    scripts = marshal_loads(scripts_path.read_bytes())
    if not isinstance(scripts, list):
        return []

    filters = [f.strip().lower() for f in (script_filter or []) if f.strip()]
    actors = actor_names or {}
    results: list[ExtractedLine] = []

    for script_idx, entry in enumerate(scripts):
        if not isinstance(entry, list) or len(entry) < 3:
            continue
        name = _decode_str(entry[1]).strip()
        if filters and not any(f in name.lower() for f in filters):
            continue
        raw_z = entry[2].text if isinstance(entry[2], RubyString) else entry[2]
        if not isinstance(raw_z, (bytes, bytearray)):
            continue
        try:
            src = zlib.decompress(raw_z).decode("utf-8", errors="replace")
        except Exception:
            continue
        if "=>" not in src or '", "' not in src and '","' not in src:
            # Fast pre-check before running regex on huge scripts
            if '=> [' not in src and '=>[' not in src:
                continue

        safe_slug = re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower() or f"s{script_idx}"
        seen_in_script: set[tuple[str, str, int]] = set()
        ordinal = 0
        for m in _RE_SCRIPT_WORD_TUPLE.finditer(src):
            raw_text = _unescape_ruby_double_quoted(m.group(2))
            face_name = m.group(3).strip()
            face_index = int(m.group(4))
            clean_text, inline_speaker, skip_reason = clean_rpg_text(
                raw_text, actors, extra_skip_patterns
            )
            if skip_reason:
                continue
            sig = (clean_text, face_name, face_index)
            if sig in seen_in_script:
                continue
            seen_in_script.add(sig)
            loc_key = f"script:{safe_slug}:idx:{ordinal}"
            ordinal += 1
            results.append(
                ExtractedLine(
                    loc_key=loc_key,
                    source_file=f"Scripts.rvdata2/{name}",
                    map_id=None,
                    event_id=script_idx,
                    page_index=0,
                    cmd_index=ordinal - 1,
                    face_name=face_name,
                    face_index=face_index,
                    raw_speaker=inline_speaker,
                    raw_text=raw_text,
                    clean_text=clean_text,
                    text_hash=fnv1a_djb2_hash(raw_text),
                    skip_reason=None,
                )
            )
    return results


def extract_rgss(
    data_dir: Path,
    *,
    include_troops: bool = False,
    include_script_words: bool = False,
    script_words_filter: list[str] | None = None,
    actor_overrides: dict[str, str] | None = None,
    extra_skip_patterns: list[str] | None = None,
) -> tuple[list[ExtractedLine], dict[int, str]]:
    data_dir = Path(data_dir)
    actors = _load_actors(data_dir, actor_overrides)
    all_lines: list[ExtractedLine] = []

    # 1. Recursively scan Map*.rvdata2/rvdata/rxdata (supports over-999 Data/Map/Data & Data/Map2/Data)
    map_files: list[tuple[int, Path]] = []
    for p in data_dir.rglob("Map*.*"):
        m = _RE_MAP_FILE.match(p.name)
        if m:
            eff_id = _resolve_rgss_map_id(data_dir, p, int(m.group(1)))
            map_files.append((eff_id, p))
    map_files.sort(key=lambda t: (t[0], str(t[1])))

    seen_map_ids: set[int] = set()
    for map_id, mpath in map_files:
        if map_id in seen_map_ids:
            continue
        seen_map_ids.add(map_id)
        try:
            rmap = _load_marshal_tolerant(mpath)
        except Exception:
            continue
        events = _get_attr(rmap, "@events")
        if not isinstance(events, dict):
            continue
        rel_source = str(mpath.relative_to(data_dir)).replace("\\", "/")
        for ev_key in sorted(events.keys(), key=lambda x: int(x) if isinstance(x, int) else 0):
            ev = events[ev_key]
            if ev is None:
                continue
            ev_id = _get_attr(ev, "@id", ev_key)
            pages = _get_attr(ev, "@pages") or []
            for pg_idx, page in enumerate(pages):
                if page is None:
                    continue
                cmds = _extract_event_commands(_get_attr(page, "@list"))
                if not cmds:
                    continue
                scope = f"map:{map_id:03d}:ev:{int(ev_id)}:pg:{pg_idx}"
                all_lines.extend(
                    extract_command_list(
                        cmds,
                        scope_prefix=scope,
                        source_file=rel_source,
                        map_id=map_id,
                        event_id=int(ev_id),
                        page_index=pg_idx,
                        actor_names=actors,
                        extra_skip_patterns=extra_skip_patterns,
                    )
                )

    # 2. CommonEvents (keyed by authoritative runtime array index arr_idx; falls back to @id only for slot 0)
    ce_path = _find_single_data_file(data_dir, "CommonEvents")
    if ce_path is not None:
        ce_list = _load_marshal_tolerant(ce_path)
        if isinstance(ce_list, list):
            for arr_idx, ev in enumerate(ce_list):
                if ev is None:
                    continue
                raw_ce_id = _get_attr(ev, "@id")
                ce_id = arr_idx if arr_idx > 0 else (int(raw_ce_id) if raw_ce_id is not None else 0)
                if ce_id <= 0:
                    continue
                cmds = _extract_event_commands(_get_attr(ev, "@list"))
                if not cmds:
                    continue
                scope = f"common:{int(ce_id):03d}"
                all_lines.extend(
                    extract_command_list(
                        cmds,
                        scope_prefix=scope,
                        source_file=ce_path.name,
                        map_id=None,
                        event_id=int(ce_id),
                        page_index=0,
                        actor_names=actors,
                        extra_skip_patterns=extra_skip_patterns,
                    )
                )

    # 3. Troops (optional)
    if include_troops:
        tr_path = _find_single_data_file(data_dir, "Troops")
        if tr_path is not None:
            tr_list = _load_marshal_tolerant(tr_path)
            if isinstance(tr_list, list):
                for tr in tr_list:
                    if tr is None:
                        continue
                    tr_id = _get_attr(tr, "@id")
                    if tr_id is None:
                        continue
                    pages = _get_attr(tr, "@pages") or []
                    for pg_idx, page in enumerate(pages):
                        if page is None:
                            continue
                        cmds = _extract_event_commands(_get_attr(page, "@list"))
                        if not cmds:
                            continue
                        scope = f"troop:{int(tr_id):03d}:pg:{pg_idx}"
                        all_lines.extend(
                            extract_command_list(
                                cmds,
                                scope_prefix=scope,
                                source_file=tr_path.name,
                                map_id=None,
                                event_id=int(tr_id),
                                page_index=pg_idx,
                                actor_names=actors,
                                extra_skip_patterns=extra_skip_patterns,
                            )
                        )

    # 4. Custom Ruby script word tables (e.g. Monmusu Quest Paradox DownWords/Present/SkillWords/Follower)
    if include_script_words:
        all_lines.extend(
            extract_rgss_script_words(
                data_dir,
                actor_names=actors,
                extra_skip_patterns=extra_skip_patterns,
                script_filter=script_words_filter,
            )
        )

    return all_lines, actors
