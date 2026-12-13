"""Non-destructive MV / MZ voice player injector and byte-identical uninstaller."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from rpgv.config import WorkspaceConfig
from rpgv.db import ProjectDB
from rpgv.inject.manifest import build_manifest, write_manifest

PLUGIN_NAME = "RPGVoicePlayer"
_RE_PLUGINS_ARRAY = re.compile(r"(var\s+\$plugins\s*=\s*)(\[.*\])(\s*;?\s*)$", re.DOTALL)


def _resolve_mv_mz_base(cfg: WorkspaceConfig) -> Path:
    data_dir = Path(cfg.data_dir)
    # data_dir is either <game>/www/data or <game>/data
    if data_dir.name.lower() == "data":
        return data_dir.parent
    game_dir = Path(cfg.game_dir)
    if (game_dir / "www" / "js").exists():
        return game_dir / "www"
    return game_dir


def _copy_done_audio(db: ProjectDB, workspace_dir: Path, target_voice_dir: Path) -> int:
    audio_src = workspace_dir / "audio"
    done_rows = db.get_done_lines_for_manifest()
    unique_rels = sorted({r["audio_relpath"] for r in done_rows if r.get("audio_relpath")})
    copied = 0
    for rel in unique_rels:
        src = audio_src / rel
        if not src.exists():
            continue
        dst = target_voice_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied += 1
        # Also copy optional .m4a sibling if present
        m4a_src = src.with_suffix(".m4a")
        if m4a_src.exists():
            shutil.copy2(m4a_src, dst.with_suffix(".m4a"))
    return copied


def inject_mv_mz(
    cfg: WorkspaceConfig,
    db: ProjectDB,
    workspace_dir: Path,
    templates_dir: Path,
) -> dict[str, Any]:
    base = _resolve_mv_mz_base(cfg)
    plugins_dir = base / "js" / "plugins"
    plugins_js = base / "js" / "plugins.js"
    manifest_path = base / "data" / "voice_manifest.json"
    voice_dir = base / "audio" / "voice"

    if not plugins_js.exists():
        raise FileNotFoundError(f"MV/MZ plugins.js not found: {plugins_js}")

    # 1. Backup plugins.js once (never overwrite existing backup)
    bak_path = plugins_js.with_suffix(".js.rpgv.bak")
    if not bak_path.exists():
        shutil.copy2(plugins_js, bak_path)

    # 2. Copy RPGVoicePlayer.js template
    plugins_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(templates_dir / f"{PLUGIN_NAME}.js", plugins_dir / f"{PLUGIN_NAME}.js")

    # 3. Build & write manifest
    manifest = build_manifest(db, cfg)
    write_manifest(manifest, manifest_path)

    # 4. Copy audio files
    copied = _copy_done_audio(db, workspace_dir, voice_dir)

    # 5. Idempotently register RPGVoicePlayer in plugins.js
    raw_js = plugins_js.read_text(encoding="utf-8-sig")
    m = _RE_PLUGINS_ARRAY.search(raw_js)
    if not m:
        raise RuntimeError(f"Could not parse $plugins array in {plugins_js}")
    prefix = raw_js[: m.start(2)]
    arr = json.loads(m.group(2))
    arr = [p for p in arr if not (isinstance(p, dict) and p.get("name") == PLUGIN_NAME)]
    arr.append(
        {
            "name": PLUGIN_NAME,
            "status": True,
            "description": "RPGMaker-Voice non-destructive AI voice player (F7 mute, F8 volume)",
            "parameters": {
                "defaultVolume": str(cfg.default_volume),
                "stopPreviousOnNext": "true" if cfg.stop_previous_on_next else "false",
            },
        }
    )
    entries_str = ",\n".join(json.dumps(item, ensure_ascii=False) for item in arr)
    new_js = f"{prefix}[\n{entries_str}\n];\n"
    plugins_js.write_text(new_js, encoding="utf-8")

    return {
        "engine": cfg.engine,
        "audio_files": copied,
        "manifest_locs": len(manifest["by_loc"]),
        "manifest_hashes": len(manifest["by_hash"]),
        "plugin_path": str(plugins_dir / f"{PLUGIN_NAME}.js"),
    }


def uninstall_mv_mz(cfg: WorkspaceConfig) -> dict[str, Any]:
    base = _resolve_mv_mz_base(cfg)
    plugins_js = base / "js" / "plugins.js"
    bak_path = plugins_js.with_suffix(".js.rpgv.bak")
    plugin_file = base / "js" / "plugins" / f"{PLUGIN_NAME}.js"
    manifest_path = base / "data" / "voice_manifest.json"
    voice_dir = base / "audio" / "voice"

    restored = False
    if bak_path.exists():
        shutil.copy2(bak_path, plugins_js)
        bak_path.unlink()
        restored = True
    if plugin_file.exists():
        plugin_file.unlink()
    if manifest_path.exists():
        manifest_path.unlink()
    if voice_dir.exists():
        shutil.rmtree(voice_dir)

    return {"restored_plugins_js": restored, "base_dir": str(base)}
