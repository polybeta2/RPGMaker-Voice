"""Non-destructive MV / MZ voice player injector and byte-identical uninstaller."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

from rpgv.config import WorkspaceConfig
from rpgv.db import ProjectDB
from rpgv.inject.audio_sync import (
    atomic_write_bytes,
    atomic_write_text,
    cleanup_tracked_voice_files,
    load_inject_meta,
    save_inject_meta,
    sha256_bytes,
    sha256_file,
    sync_done_audio,
)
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


def _parse_plugins_js(raw_js: str, path: Path) -> tuple[str, list[Any], str]:
    m = _RE_PLUGINS_ARRAY.search(raw_js)
    if not m:
        raise RuntimeError(f"Could not parse $plugins array in {path}")
    arr = json.loads(m.group(2))
    if not isinstance(arr, list):
        raise RuntimeError(f"Unexpected $plugins value type in {path}: {type(arr)}")
    return raw_js[: m.start(2)], arr, raw_js[m.end(2) :]


def _format_plugins_js(prefix: str, arr: list[Any], suffix: str) -> str:
    if not arr:
        return f"{prefix}[]{suffix}"
    entries_str = ",\n".join(json.dumps(item, ensure_ascii=False) for item in arr)
    return f"{prefix}[\n{entries_str}\n]{suffix}"


def _strip_plugin_entry(raw_js: str, path: Path) -> tuple[str, bool]:
    prefix, arr, suffix = _parse_plugins_js(raw_js, path)
    filtered = [p for p in arr if not (isinstance(p, dict) and p.get("name") == PLUGIN_NAME)]
    changed = len(filtered) != len(arr)
    out_js = _format_plugins_js(prefix, filtered, suffix)
    # Round-trip validate output
    _, check_arr, _ = _parse_plugins_js(out_js, path)
    if any(isinstance(p, dict) and p.get("name") == PLUGIN_NAME for p in check_arr):
        raise RuntimeError(f"Failed to remove {PLUGIN_NAME} from {path}")
    return out_js, changed


def _is_valid_plugins_backup(bak_path: Path, meta: dict[str, Any] | None) -> bool:
    if not bak_path.exists() or not bak_path.is_file():
        return False
    try:
        size = bak_path.stat().st_size
        if size == 0:
            return False
        if meta and meta.get("orig_sha256"):
            if meta.get("orig_size") is not None and size != int(meta["orig_size"]):
                return False
            return sha256_file(bak_path) == str(meta["orig_sha256"])
        raw_js = bak_path.read_text(encoding="utf-8-sig")
        _parse_plugins_js(raw_js, bak_path)
        return True
    except Exception:
        return False


def _copy_done_audio(
    db: ProjectDB,
    workspace_dir: Path,
    target_voice_dir: Path,
    *,
    created_files: set[str] | None = None,
    created_dirs: set[str] | None = None,
) -> int:
    return sync_done_audio(
        db,
        workspace_dir,
        target_voice_dir,
        max_workers=2,
        include_m4a_siblings=True,
        created_files=created_files,
        created_dirs=created_dirs,
    )


def inject_mv_mz(
    cfg: WorkspaceConfig,
    db: ProjectDB,
    workspace_dir: Path,
    templates_dir: Path,
) -> dict[str, Any]:
    base = _resolve_mv_mz_base(cfg)
    plugins_dir = base / "js" / "plugins"
    plugins_js = base / "js" / "plugins.js"
    bak_path = plugins_js.with_suffix(".js.rpgv.bak")
    meta_path = plugins_js.with_suffix(".js.rpgv.meta.json")
    manifest_path = base / "data" / "voice_manifest.json"
    voice_dir = base / "audio" / "voice"

    if not plugins_js.exists():
        raise FileNotFoundError(f"MV/MZ plugins.js not found: {plugins_js}")

    cur_bytes = plugins_js.read_bytes()
    cur_sha = sha256_bytes(cur_bytes)
    raw_js = cur_bytes.decode("utf-8-sig")
    prefix, arr, _suffix = _parse_plugins_js(raw_js, plugins_js)
    had_existing_entry = any(isinstance(p, dict) and p.get("name") == PLUGIN_NAME for p in arr)

    # 1. Backup plugins.js atomically with integrity check & external-update refresh
    meta = load_inject_meta(meta_path)
    bak_ok = _is_valid_plugins_backup(bak_path, meta)
    backup_refreshed = False
    if meta is None:
        if bak_ok:
            orig_bytes = bak_path.read_bytes()
            orig_sha = sha256_bytes(orig_bytes)
            orig_size = len(orig_bytes)
        else:
            if had_existing_entry:
                cleaned_js, _ = _strip_plugin_entry(raw_js, plugins_js)
                orig_bytes = cleaned_js.encode("utf-8")
            else:
                orig_bytes = cur_bytes
            atomic_write_bytes(bak_path, orig_bytes)
            orig_sha = sha256_bytes(orig_bytes)
            orig_size = len(orig_bytes)
            backup_refreshed = True
    else:
        expected_inj = meta.get("injected_sha256")
        if expected_inj and cur_sha != str(expected_inj):
            # Target changed externally (e.g. game patch) after prior inject -> refresh backup cleanly
            if had_existing_entry:
                cleaned_js, _ = _strip_plugin_entry(raw_js, plugins_js)
                orig_bytes = cleaned_js.encode("utf-8")
            else:
                orig_bytes = cur_bytes
            atomic_write_bytes(bak_path, orig_bytes)
            orig_sha = sha256_bytes(orig_bytes)
            orig_size = len(orig_bytes)
            backup_refreshed = True
            print(
                f"  [inject] Detected external update to {plugins_js.name}; refreshed backup from updated file",
                file=sys.stderr,
                flush=True,
            )
        elif not bak_ok:
            if had_existing_entry:
                cleaned_js, _ = _strip_plugin_entry(raw_js, plugins_js)
                orig_bytes = cleaned_js.encode("utf-8")
            else:
                orig_bytes = cur_bytes
            atomic_write_bytes(bak_path, orig_bytes)
            orig_sha = sha256_bytes(orig_bytes)
            orig_size = len(orig_bytes)
            backup_refreshed = True
        else:
            orig_sha = str(meta["orig_sha256"]) if meta.get("orig_sha256") else sha256_file(bak_path)
            orig_size = int(meta["orig_size"]) if meta.get("orig_size") is not None else bak_path.stat().st_size

    voice_dir_existed_before = (
        bool(meta["voice_dir_existed_before"])
        if meta and "voice_dir_existed_before" in meta
        else voice_dir.exists()
    )
    created_files: set[str] = set(str(x) for x in (meta.get("created_files") or [])) if meta else set()
    created_dirs: set[str] = set(str(x) for x in (meta.get("created_dirs") or [])) if meta else set()

    # 2. Copy RPGVoicePlayer.js template atomically
    plugins_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(plugins_dir / f"{PLUGIN_NAME}.js", (templates_dir / f"{PLUGIN_NAME}.js").read_bytes())

    # 3. Build & write manifest atomically
    manifest = build_manifest(db, cfg)
    write_manifest(manifest, manifest_path)

    # 4. Copy audio files (tracking created files/dirs)
    copied = _copy_done_audio(
        db,
        workspace_dir,
        voice_dir,
        created_files=created_files,
        created_dirs=created_dirs,
    )

    # 5. Idempotently register RPGVoicePlayer in plugins.js and commit atomically
    filtered = [p for p in arr if not (isinstance(p, dict) and p.get("name") == PLUGIN_NAME)]
    filtered.append(
        {
            "name": PLUGIN_NAME,
            "status": True,
            "description": "RPGMaker-Voice non-destructive AI voice player (F7 mute, F8 volume)",
            "rpgv_managed": True,
            "parameters": {
                "defaultVolume": str(cfg.default_volume),
                "stopPreviousOnNext": "true" if cfg.stop_previous_on_next else "false",
            },
        }
    )
    new_js = _format_plugins_js(prefix, filtered, ";\n")
    new_bytes = new_js.encode("utf-8")
    # Round-trip validate before writing
    _parse_plugins_js(new_js, plugins_js)
    atomic_write_bytes(plugins_js, new_bytes)

    save_inject_meta(
        meta_path,
        {
            "version": 1,
            "orig_sha256": orig_sha,
            "orig_size": orig_size,
            "injected_sha256": sha256_bytes(new_bytes),
            "voice_dir_existed_before": voice_dir_existed_before,
            "created_files": sorted(created_files),
            "created_dirs": sorted(created_dirs),
        },
    )

    return {
        "engine": cfg.engine,
        "audio_files": copied,
        "manifest_locs": len(manifest["by_loc"]),
        "manifest_hashes": len(manifest["by_hash"]),
        "plugin_path": str(plugins_dir / f"{PLUGIN_NAME}.js"),
        "backup_refreshed": backup_refreshed,
    }


def uninstall_mv_mz(cfg: WorkspaceConfig) -> dict[str, Any]:
    base = _resolve_mv_mz_base(cfg)
    plugins_js = base / "js" / "plugins.js"
    bak_path = plugins_js.with_suffix(".js.rpgv.bak")
    meta_path = plugins_js.with_suffix(".js.rpgv.meta.json")
    plugin_file = base / "js" / "plugins" / f"{PLUGIN_NAME}.js"
    manifest_path = base / "data" / "voice_manifest.json"
    voice_dir = base / "audio" / "voice"

    meta = load_inject_meta(meta_path)
    restored = False
    cleaned_in_place = False
    plugins_js_handled = False
    if _is_valid_plugins_backup(bak_path, meta):
        atomic_write_bytes(plugins_js, bak_path.read_bytes())
        bak_path.unlink()
        restored = True
        plugins_js_handled = True
    elif plugins_js.exists():
        raw_js = plugins_js.read_text(encoding="utf-8-sig")
        cleaned_js, changed = _strip_plugin_entry(raw_js, plugins_js)
        if changed:
            atomic_write_text(plugins_js, cleaned_js, encoding="utf-8")
            cleaned_in_place = True
        plugins_js_handled = True

    if plugins_js_handled and plugin_file.exists():
        plugin_file.unlink()
    if manifest_path.exists():
        manifest_path.unlink()
    removed_audio = cleanup_tracked_voice_files(voice_dir, meta)
    if meta_path.exists():
        meta_path.unlink()

    return {
        "restored_plugins_js": restored,
        "restored_from_backup": restored,
        "cleaned_in_place": cleaned_in_place,
        "removed_audio_files": removed_audio,
        "base_dir": str(base),
    }
