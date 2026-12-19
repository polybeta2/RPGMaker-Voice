"""Non-destructive RPG Maker VX Ace (RGSS3) voice injector with Marshal round-trip verification."""

from __future__ import annotations

import re
import sys
import zlib
from pathlib import Path
from typing import Any

from rubymarshal.classes import RubyString, Symbol

from rpgv.config import WorkspaceConfig
from rpgv.db import ProjectDB
from rpgv.extract.marshal_safe import BinarySafeReader, BinarySafeWriter, marshal_dumps, marshal_loads
from rpgv.inject.audio_sync import (
    atomic_write_bytes,
    cleanup_tracked_voice_files,
    load_inject_meta,
    save_inject_meta,
    sha256_bytes,
    sha256_file,
    sync_done_audio,
)
from rpgv.inject.manifest import build_manifest, write_manifest

SCRIPT_NAME = "RPGVoicePlayer"
SCRIPT_ID = 987654321
_RGSS_MAIN_RE = re.compile(r"\brgss_main\b")


def _vxace_paths(cfg: WorkspaceConfig, *, for_inject: bool = False) -> tuple[Path, Path, Path, Path, Path, Path, Path, Path]:
    game_dir = Path(cfg.game_dir)
    if cfg.decrypted_dir:
        game_data_dir = game_dir / "Data"
        game_scripts = game_data_dir / "Scripts.rvdata2"
        if for_inject and not game_scripts.exists():
            raise RuntimeError(
                "Encrypted RGSS archive injection is not supported: "
                f"'{game_scripts}' is missing from game_dir (decrypted_dir='{cfg.decrypted_dir}'). "
                "Decrypt/extract the RGSS archive into Data/ before injecting."
            )
        data_dir = game_data_dir
    else:
        data_dir = Path(cfg.data_dir) if cfg.data_dir else (game_dir / "Data")
    audio_dir = Path(cfg.audio_dir) if cfg.audio_dir else (game_dir / "Audio")
    scripts_path = data_dir / "Scripts.rvdata2"
    bak_path = scripts_path.with_suffix(".rvdata2.rpgv.bak")
    meta_path = scripts_path.with_suffix(".rvdata2.rpgv.meta.json")
    manifest_path = data_dir / "voice_manifest.json"
    manifest_rvdata_path = data_dir / "voice_manifest.rvdata2"
    prefs_path = data_dir / "rpgvoice_prefs.txt"
    voice_dir = audio_dir / "Voice"
    return data_dir, scripts_path, bak_path, meta_path, manifest_path, manifest_rvdata_path, prefs_path, voice_dir


def _entry_name(entry: Any) -> str:
    if not isinstance(entry, list) or len(entry) < 2:
        return ""
    name = entry[1]
    if isinstance(name, RubyString):
        t = name.text
        return t.decode("utf-8", errors="replace") if isinstance(t, bytes) else str(t)
    if isinstance(name, bytes):
        return name.decode("utf-8", errors="replace")
    return str(name)


def _entry_code_text(entry: Any) -> str:
    if not isinstance(entry, list) or len(entry) < 3:
        return ""
    raw = entry[2].text if isinstance(entry[2], RubyString) else entry[2]
    if not isinstance(raw, (bytes, bytearray)) or not raw:
        return ""
    try:
        return zlib.decompress(raw).decode("utf-8", errors="replace")
    except Exception:
        return ""


def _has_active_rgss_main(code: str) -> bool:
    in_block_comment = False
    for line in code.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("=begin"):
            in_block_comment = True
            continue
        if in_block_comment:
            if stripped.startswith("=end"):
                in_block_comment = False
            continue
        if stripped.startswith("#"):
            continue
        if _RGSS_MAIN_RE.search(stripped):
            return True
    return False


def _find_main_insert_index(cleaned: list[Any]) -> int:
    """Find the right slot to inject RPGVoicePlayer before the game enters rgss_main."""
    for idx, entry in enumerate(cleaned):
        if _has_active_rgss_main(_entry_code_text(entry)):
            return idx
    for idx in range(len(cleaned) - 1, -1, -1):
        if _entry_name(cleaned[idx]).strip().lower() == "main":
            return idx
    return len(cleaned)


def _is_valid_vxace_backup(bak_path: Path, meta: dict[str, Any] | None) -> bool:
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
        data = marshal_loads(bak_path.read_bytes())
        return isinstance(data, list)
    except Exception:
        return False


def _serialize_cleaned_scripts(raw_scripts: list[Any]) -> bytes:
    cleaned = [e for e in raw_scripts if _entry_name(e) != SCRIPT_NAME]
    orig_payloads = [e[2].text if isinstance(e[2], RubyString) else e[2] for e in cleaned]
    serialized = marshal_dumps(cleaned)
    verified = marshal_loads(serialized)
    if not isinstance(verified, list) or len(verified) != len(cleaned):
        raise RuntimeError("Marshal round-trip count mismatch while cleaning Scripts.rvdata2")
    verified_payloads = [e[2].text if isinstance(e[2], RubyString) else e[2] for e in verified]
    if verified_payloads != orig_payloads:
        raise RuntimeError("Marshal round-trip payload check failed while cleaning Scripts.rvdata2")
    return serialized


def _copy_done_audio(
    db: ProjectDB,
    workspace_dir: Path,
    target_voice_dir: Path,
    *,
    max_workers: int = 2,
    created_files: set[str] | None = None,
    created_dirs: set[str] | None = None,
) -> int:
    return sync_done_audio(
        db,
        workspace_dir,
        target_voice_dir,
        max_workers=max_workers,
        include_m4a_siblings=False,
        created_files=created_files,
        created_dirs=created_dirs,
    )


def inject_vxace(
    cfg: WorkspaceConfig,
    db: ProjectDB,
    workspace_dir: Path,
    templates_dir: Path,
) -> dict[str, Any]:
    (
        _data_dir,
        scripts_path,
        bak_path,
        meta_path,
        manifest_path,
        manifest_rvdata_path,
        _prefs_path,
        voice_dir,
    ) = _vxace_paths(cfg, for_inject=True)

    if not scripts_path.exists():
        raise FileNotFoundError(f"VX Ace Scripts.rvdata2 not found: {scripts_path}")

    # 1. Load Scripts.rvdata2 (pure primitive array: [[id, name, zlib_code], ...])
    cur_bytes = scripts_path.read_bytes()
    cur_sha = sha256_bytes(cur_bytes)
    raw_scripts = marshal_loads(cur_bytes)
    if not isinstance(raw_scripts, list):
        raise RuntimeError(f"Unexpected Scripts.rvdata2 root type: {type(raw_scripts)}")

    cleaned = [e for e in raw_scripts if _entry_name(e) != SCRIPT_NAME]
    orig_payloads = [e[2].text if isinstance(e[2], RubyString) else e[2] for e in cleaned]
    had_existing_entry = len(cleaned) != len(raw_scripts)

    # 2. Backup original Scripts.rvdata2 atomically with integrity check & update refresh
    meta = load_inject_meta(meta_path)
    bak_ok = _is_valid_vxace_backup(bak_path, meta)
    backup_refreshed = False
    if meta is None:
        if bak_ok:
            orig_bytes = bak_path.read_bytes()
            orig_sha = sha256_bytes(orig_bytes)
            orig_size = len(orig_bytes)
        else:
            orig_bytes = _serialize_cleaned_scripts(raw_scripts) if had_existing_entry else cur_bytes
            atomic_write_bytes(bak_path, orig_bytes)
            orig_sha = sha256_bytes(orig_bytes)
            orig_size = len(orig_bytes)
            backup_refreshed = bak_path.exists()
    else:
        expected_inj = meta.get("injected_sha256")
        if expected_inj and cur_sha != str(expected_inj):
            # Target changed externally (e.g. game patch) after prior inject -> refresh backup cleanly
            orig_bytes = _serialize_cleaned_scripts(raw_scripts) if had_existing_entry else cur_bytes
            atomic_write_bytes(bak_path, orig_bytes)
            orig_sha = sha256_bytes(orig_bytes)
            orig_size = len(orig_bytes)
            backup_refreshed = True
            print(
                f"  [inject] Detected external update to {scripts_path.name}; refreshed backup from updated file",
                file=sys.stderr,
                flush=True,
            )
        elif not bak_ok:
            orig_bytes = _serialize_cleaned_scripts(raw_scripts) if had_existing_entry else cur_bytes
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

    ruby_src = (templates_dir / f"{SCRIPT_NAME}.rb").read_bytes()
    new_entry = [
        SCRIPT_ID,
        RubyString(SCRIPT_NAME, {Symbol("E"): True}),
        zlib.compress(ruby_src),
    ]

    insert_idx = _find_main_insert_index(cleaned)
    patched = cleaned[:insert_idx] + [new_entry] + cleaned[insert_idx:]

    # 3. Round-trip verify Marshal integrity before touching disk
    serialized = marshal_dumps(patched)
    verified = marshal_loads(serialized)
    if len(verified) != len(cleaned) + 1:
        raise RuntimeError("Marshal round-trip count mismatch")
    verified_others = [
        e[2].text if isinstance(e[2], RubyString) else e[2]
        for e in verified
        if _entry_name(e) != SCRIPT_NAME
    ]
    if verified_others != orig_payloads:
        raise RuntimeError("Marshal round-trip payload integrity check failed")

    # 4. Write manifest (JSON + fast C-loaded Ruby Marshal .rvdata2), copy audio, and commit atomically
    manifest = build_manifest(db, cfg)
    write_manifest(manifest, manifest_path)
    rvdata_bytes = marshal_dumps(manifest)
    rvdata_check = marshal_loads(rvdata_bytes)
    if not isinstance(rvdata_check, dict) or len(rvdata_check.get("by_loc") or {}) != len(manifest["by_loc"]):
        raise RuntimeError("Manifest Marshal round-trip verification failed")
    atomic_write_bytes(manifest_rvdata_path, rvdata_bytes)

    copied = _copy_done_audio(
        db,
        workspace_dir,
        voice_dir,
        created_files=created_files,
        created_dirs=created_dirs,
    )
    atomic_write_bytes(scripts_path, serialized)
    save_inject_meta(
        meta_path,
        {
            "version": 1,
            "orig_sha256": orig_sha,
            "orig_size": orig_size,
            "injected_sha256": sha256_bytes(serialized),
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
        "manifest_rvdata_bytes": len(rvdata_bytes),
        "protagonist_speakers": list(manifest["protagonist_speakers"]),
        "insert_index": insert_idx,
        "scripts_count": len(patched),
        "backup_refreshed": backup_refreshed,
    }


def uninstall_vxace(cfg: WorkspaceConfig) -> dict[str, Any]:
    game_dir = Path(cfg.game_dir)
    (
        _data_dir,
        scripts_path,
        bak_path,
        meta_path,
        manifest_path,
        manifest_rvdata_path,
        prefs_path,
        voice_dir,
    ) = _vxace_paths(cfg, for_inject=False)

    meta = load_inject_meta(meta_path)
    restored = False
    cleaned_in_place = False
    if _is_valid_vxace_backup(bak_path, meta):
        atomic_write_bytes(scripts_path, bak_path.read_bytes())
        bak_path.unlink()
        restored = True
    elif scripts_path.exists():
        raw_scripts = marshal_loads(scripts_path.read_bytes())
        if isinstance(raw_scripts, list):
            if any(_entry_name(e) == SCRIPT_NAME for e in raw_scripts):
                cleaned_bytes = _serialize_cleaned_scripts(raw_scripts)
                atomic_write_bytes(scripts_path, cleaned_bytes)
                cleaned_in_place = True

    if manifest_path.exists():
        manifest_path.unlink()
    if manifest_rvdata_path.exists():
        manifest_rvdata_path.unlink()
    if prefs_path.exists():
        prefs_path.unlink()
    removed_audio = cleanup_tracked_voice_files(voice_dir, meta)
    if meta_path.exists():
        meta_path.unlink()

    return {
        "restored_scripts": restored,
        "restored_from_backup": restored,
        "cleaned_in_place": cleaned_in_place,
        "removed_audio_files": removed_audio,
        "game_dir": str(game_dir),
    }
