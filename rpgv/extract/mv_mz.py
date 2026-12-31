"""Read-only dialogue extractor for RPG Maker MV and MZ (JSON)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from rpgv.extract.common import ExtractedLine, extract_command_list

_RE_MAP_ID = re.compile(r"^Map(\d+)\.json$", re.IGNORECASE)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _load_actors(data_dir: Path, overrides: dict[str, str] | None = None) -> dict[int, str]:
    actors: dict[int, str] = {}
    actors_path = data_dir / "Actors.json"
    if actors_path.exists():
        raw = _read_json(actors_path)
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict) and item.get("id") is not None:
                    name = str(item.get("name") or "").strip()
                    if name:
                        actors[int(item["id"])] = name
    for k, v in (overrides or {}).items():
        if str(k).isdigit() and v:
            actors[int(k)] = v
    return actors


def _iter_cmds(raw_list: list[dict[str, Any]] | None) -> list[tuple[int, list[Any]]]:
    out: list[tuple[int, list[Any]]] = []
    for cmd in raw_list or []:
        if isinstance(cmd, dict) and "code" in cmd:
            out.append((int(cmd["code"]), list(cmd.get("parameters") or [])))
    return out


def extract_mv_mz(
    data_dir: Path,
    *,
    include_troops: bool = False,
    actor_overrides: dict[str, str] | None = None,
    extra_skip_patterns: list[str] | None = None,
) -> tuple[list[ExtractedLine], dict[int, str]]:
    data_dir = Path(data_dir)
    actors = _load_actors(data_dir, actor_overrides)
    all_lines: list[ExtractedLine] = []

    # 1. Maps
    map_files: list[tuple[int, Path]] = []
    for p in data_dir.glob("Map*.json"):
        m = _RE_MAP_ID.match(p.name)
        if m:
            map_files.append((int(m.group(1)), p))
    map_files.sort(key=lambda t: t[0])

    for map_id, mpath in map_files:
        mdata = _read_json(mpath)
        events = mdata.get("events") if isinstance(mdata, dict) else None
        if isinstance(events, list):
            ev_iter = [(ev.get("id"), ev) for ev in events if isinstance(ev, dict)]
        elif isinstance(events, dict):
            ev_iter = [(int(k), ev) for k, ev in events.items() if isinstance(ev, dict)]
        else:
            ev_iter = []
        for ev_id, ev in ev_iter:
            if ev_id is None:
                continue
            for pg_idx, page in enumerate(ev.get("pages") or []):
                if not isinstance(page, dict):
                    continue
                scope = f"map:{map_id:03d}:ev:{int(ev_id)}:pg:{pg_idx}"
                all_lines.extend(
                    extract_command_list(
                        _iter_cmds(page.get("list")),
                        scope_prefix=scope,
                        source_file=mpath.name,
                        map_id=map_id,
                        event_id=int(ev_id),
                        page_index=pg_idx,
                        actor_names=actors,
                        extra_skip_patterns=extra_skip_patterns,
                    )
                )

    # 2. CommonEvents (keyed by authoritative runtime array index arr_idx; falls back to ev["id"] only for slot 0)
    ce_path = data_dir / "CommonEvents.json"
    if ce_path.exists():
        ce_list = _read_json(ce_path)
        if isinstance(ce_list, list):
            for arr_idx, ev in enumerate(ce_list):
                if not isinstance(ev, dict):
                    continue
                raw_ce_id = ev.get("id")
                ce_id = arr_idx if arr_idx > 0 else (int(raw_ce_id) if raw_ce_id is not None else 0)
                if ce_id <= 0:
                    continue
                scope = f"common:{ce_id:03d}"
                all_lines.extend(
                    extract_command_list(
                        _iter_cmds(ev.get("list")),
                        scope_prefix=scope,
                        source_file=ce_path.name,
                        map_id=None,
                        event_id=ce_id,
                        page_index=0,
                        actor_names=actors,
                        extra_skip_patterns=extra_skip_patterns,
                    )
                )

    # 3. Troops (optional)
    if include_troops:
        tr_path = data_dir / "Troops.json"
        if tr_path.exists():
            tr_list = _read_json(tr_path)
            if isinstance(tr_list, list):
                for tr in tr_list:
                    if not isinstance(tr, dict) or tr.get("id") is None:
                        continue
                    tr_id = int(tr["id"])
                    for pg_idx, page in enumerate(tr.get("pages") or []):
                        if not isinstance(page, dict):
                            continue
                        scope = f"troop:{tr_id:03d}:pg:{pg_idx}"
                        all_lines.extend(
                            extract_command_list(
                                _iter_cmds(page.get("list")),
                                scope_prefix=scope,
                                source_file=tr_path.name,
                                map_id=None,
                                event_id=tr_id,
                                page_index=pg_idx,
                                actor_names=actors,
                                extra_skip_patterns=extra_skip_patterns,
                            )
                        )

    return all_lines, actors
