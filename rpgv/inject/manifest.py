"""Build voice_manifest.json mapping loc_key and cross-language text_hash to relative voice paths."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rpgv.config import WorkspaceConfig
from rpgv.db import ProjectDB


def _strip_ext(relpath: str) -> str:
    p = relpath.replace("\\", "/")
    for ext in (".ogg", ".m4a", ".wav"):
        if p.lower().endswith(ext):
            return p[: -len(ext)]
    return p


def build_manifest(db: ProjectDB, cfg: WorkspaceConfig) -> dict[str, Any]:
    rows = db.get_done_lines_for_manifest()
    by_loc: dict[str, str] = {}
    by_hash: dict[str, str] = {}

    for r in rows:
        stem = _strip_ext(r["audio_relpath"])
        by_loc[r["loc_key"]] = stem
        th = r.get("text_hash")
        if th and th not in by_hash:
            by_hash[th] = stem
        alt_h = r.get("alt_text_hash")
        if alt_h and alt_h not in by_hash:
            by_hash[alt_h] = stem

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
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
