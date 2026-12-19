"""Build voice_manifest.json mapping loc_key and cross-language text_hash to relative voice paths."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rpgv.config import WorkspaceConfig
from rpgv.db import ProjectDB
from rpgv.extract.common import fnv1a_djb2_hash
from rpgv.inject.audio_sync import atomic_write_text


def _strip_ext(relpath: str) -> str:
    p = relpath.replace("\\", "/")
    for ext in (".ogg", ".m4a", ".wav"):
        if p.lower().endswith(ext):
            return p[: -len(ext)]
    return p


def _fetch_manifest_rows(db: ProjectDB) -> list[dict[str, Any]]:
    if hasattr(db, "conn"):
        sql = """
            SELECT loc_key, text_hash, alt_text_hash, raw_text, clean_text, jp_text, audio_relpath
            FROM lines
            WHERE status = 'done' AND audio_relpath IS NOT NULL
            ORDER BY line_id ASC
        """
        return [dict(r) for r in db.conn.execute(sql).fetchall()]
    return db.get_done_lines_for_manifest()


def build_manifest(db: ProjectDB, cfg: WorkspaceConfig) -> dict[str, Any]:
    rows = _fetch_manifest_rows(db)
    by_loc: dict[str, str] = {}
    by_hash: dict[str, str] = {}
    stems: list[str] = []

    for r in rows:
        stem = _strip_ext(r["audio_relpath"])
        stems.append(stem)
        by_loc[r["loc_key"]] = stem

    # Deterministic priority insertion into by_hash so secondary/alt hashes never shadow primary hashes:
    # 1. Stored text_hash
    # 2. Fresh raw_text hash (matches JS/Ruby runtime passing raw \N[n]/\C[n]/\V[n] text)
    # 3. Fresh clean_text hash (matches runtimes/hooks passing actor-expanded text & legacy DBs)
    # 4. Fresh jp_text hash (guards against stale alt_text_hash after jp_text edits)
    # 5. Stored alt_text_hash (e.g. translated/CN alt hash)
    def _put(h: str | None, stem: str) -> None:
        if h and h not in by_hash:
            by_hash[h] = stem

    for r, stem in zip(rows, stems):
        _put(r.get("text_hash"), stem)
    for r, stem in zip(rows, stems):
        raw_t = r.get("raw_text")
        if raw_t:
            _put(fnv1a_djb2_hash(str(raw_t)), stem)
    for r, stem in zip(rows, stems):
        clean_t = r.get("clean_text")
        if clean_t:
            _put(fnv1a_djb2_hash(str(clean_t)), stem)
    for r, stem in zip(rows, stems):
        jp_t = r.get("jp_text")
        if jp_t:
            _put(fnv1a_djb2_hash(str(jp_t)), stem)
    for r, stem in zip(rows, stems):
        _put(r.get("alt_text_hash"), stem)

    return {
        "version": 1,
        "game_slug": cfg.slug,
        "voice_dir": "voice",
        "default_volume": int(cfg.default_volume),
        "stop_previous_on_next": bool(cfg.stop_previous_on_next),
        "protagonist_speakers": [str(s) for s in (cfg.protagonist_speakers or []) if str(s).strip()],
        "mute_protagonist_default": bool(cfg.mute_protagonist_default),
        "by_loc": by_loc,
        "by_hash": by_hash,
    }


def write_manifest(manifest: dict[str, Any], out_path: Path) -> None:
    atomic_write_text(out_path, json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
