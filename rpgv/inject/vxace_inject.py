"""Non-destructive RPG Maker VX Ace (RGSS3) voice injector with Marshal round-trip verification."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import re
import shutil
import zlib
from pathlib import Path
from typing import Any

from rubymarshal.classes import RubyString, Symbol

from rpgv.config import WorkspaceConfig
from rpgv.db import ProjectDB
from rpgv.extract.marshal_safe import BinarySafeReader, BinarySafeWriter, marshal_dumps, marshal_loads
from rpgv.inject.manifest import build_manifest, write_manifest

SCRIPT_NAME = "RPGVoicePlayer"
SCRIPT_ID = 987654321
_RGSS_MAIN_RE = re.compile(r"\brgss_main\b")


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
    # 1. Prefer inserting right before the first script that actually executes `rgss_main`
    #    (handles custom wrappers like WF-RGSS Exit-EX where stock `Main` is commented out as `×Main`).
    for idx, entry in enumerate(cleaned):
        if _has_active_rgss_main(_entry_code_text(entry)):
            return idx
    # 2. Fallback: look for a script named "Main"
    for idx in range(len(cleaned) - 1, -1, -1):
        if _entry_name(cleaned[idx]).strip().lower() == "main":
            return idx
    return len(cleaned)


def _copy_done_audio(
    db: ProjectDB,
    workspace_dir: Path,
    target_voice_dir: Path,
    *,
    max_workers: int = 12,
) -> int:
    audio_src = workspace_dir / "audio"
    done_rows = db.get_done_lines_for_manifest()
    unique_rels = sorted({r["audio_relpath"] for r in done_rows if r.get("audio_relpath")})
    if not unique_rels:
        return 0

    # Pre-create all unique target subdirectories once to avoid per-file mkdir contention
    parent_dirs = {(target_voice_dir / rel).parent for rel in unique_rels}
    for d in parent_dirs:
        d.mkdir(parents=True, exist_ok=True)

    def _copy_one(rel: str) -> int:
        src = audio_src / rel
        if not src.exists():
            return 0
        dst = target_voice_dir / rel
        if dst.exists():
            try:
                if dst.stat().st_size == src.stat().st_size:
                    return 1
            except OSError:
                pass
        shutil.copy2(src, dst)
        return 1

    copied = 0
    total = len(unique_rels)
    if max_workers <= 1 or total < 64:
        for rel in unique_rels:
            copied += _copy_one(rel)
        return copied

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for i, res in enumerate(pool.map(_copy_one, unique_rels, chunksize=64), 1):
            copied += res
            if i % 25000 == 0 or i == total:
                print(f"  [inject] synced {i}/{total} audio files ({i * 100.0 / total:.1f}%)...", flush=True)
    return copied


def inject_vxace(
    cfg: WorkspaceConfig,
    db: ProjectDB,
    workspace_dir: Path,
    templates_dir: Path,
) -> dict[str, Any]:
    game_dir = Path(cfg.game_dir)
    data_dir = game_dir / "Data"
    audio_dir = game_dir / "Audio"
    scripts_path = data_dir / "Scripts.rvdata2"
    manifest_path = data_dir / "voice_manifest.json"
    manifest_rvdata_path = data_dir / "voice_manifest.rvdata2"
    voice_dir = audio_dir / "Voice"

    if not scripts_path.exists():
        raise FileNotFoundError(f"VX Ace Scripts.rvdata2 not found: {scripts_path}")

    # 1. Backup original Scripts.rvdata2 once
    bak_path = scripts_path.with_suffix(".rvdata2.rpgv.bak")
    if not bak_path.exists():
        shutil.copy2(scripts_path, bak_path)

    # 2. Load Scripts.rvdata2 (pure primitive array: [[id, name, zlib_code], ...])
    raw_scripts = marshal_loads(scripts_path.read_bytes())
    if not isinstance(raw_scripts, list):
        raise RuntimeError(f"Unexpected Scripts.rvdata2 root type: {type(raw_scripts)}")

    # Remove any previous RPGVoicePlayer entry for idempotency
    cleaned = [e for e in raw_scripts if _entry_name(e) != SCRIPT_NAME]
    orig_payloads = [e[2].text if isinstance(e[2], RubyString) else e[2] for e in cleaned]

    ruby_src = (templates_dir / f"{SCRIPT_NAME}.rb").read_bytes()
    new_entry = [
        SCRIPT_ID,
        RubyString(SCRIPT_NAME, {Symbol("E"): True}),
        zlib.compress(ruby_src),
    ]

    # Insert right before the active `rgss_main` script (or `Main` fallback)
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

    # 4. Write manifest (both JSON and fast C-loaded Ruby Marshal .rvdata2), copy audio, and commit Scripts.rvdata2
    manifest = build_manifest(db, cfg)
    write_manifest(manifest, manifest_path)
    rvdata_bytes = marshal_dumps(manifest)
    rvdata_check = marshal_loads(rvdata_bytes)
    if not isinstance(rvdata_check, dict) or len(rvdata_check.get("by_loc") or {}) != len(manifest["by_loc"]):
        raise RuntimeError("Manifest Marshal round-trip verification failed")
    manifest_rvdata_path.write_bytes(rvdata_bytes)

    copied = _copy_done_audio(db, workspace_dir, voice_dir)
    scripts_path.write_bytes(serialized)

    return {
        "engine": cfg.engine,
        "audio_files": copied,
        "manifest_locs": len(manifest["by_loc"]),
        "manifest_hashes": len(manifest["by_hash"]),
        "manifest_rvdata_bytes": len(rvdata_bytes),
        "protagonist_speakers": list(manifest["protagonist_speakers"]),
        "insert_index": insert_idx,
        "scripts_count": len(patched),
    }


def uninstall_vxace(cfg: WorkspaceConfig) -> dict[str, Any]:
    game_dir = Path(cfg.game_dir)
    data_dir = game_dir / "Data"
    scripts_path = data_dir / "Scripts.rvdata2"
    bak_path = scripts_path.with_suffix(".rvdata2.rpgv.bak")
    manifest_path = data_dir / "voice_manifest.json"
    manifest_rvdata_path = data_dir / "voice_manifest.rvdata2"
    prefs_path = data_dir / "rpgvoice_prefs.txt"
    voice_dir = game_dir / "Audio" / "Voice"

    restored = False
    if bak_path.exists():
        shutil.copy2(bak_path, scripts_path)
        bak_path.unlink()
        restored = True
    if manifest_path.exists():
        manifest_path.unlink()
    if manifest_rvdata_path.exists():
        manifest_rvdata_path.unlink()
    if prefs_path.exists():
        prefs_path.unlink()
    if voice_dir.exists():
        shutil.rmtree(voice_dir)

    return {"restored_scripts": restored, "game_dir": str(game_dir)}
