"""RPG Maker engine detection and optional decrypter dispatch (LynxShu & uuksu)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from pydantic import BaseModel

from rpgv.config import EngineType


class GameDetection(BaseModel):
    engine: EngineType
    root_dir: Path
    data_dir: Path | None = None
    audio_dir: Path | None = None
    encrypted: bool = False
    archive_path: Path | None = None
    mtool_json: Path | None = None
    jp_source_dir: Path | None = None


def _find_mtool_json(game_dir: Path) -> Path | None:
    candidates = sorted(
        game_dir.glob("*_translated.json"),
        key=lambda p: p.stat().st_size if p.exists() else 0,
        reverse=True,
    )
    return candidates[0] if candidates else None


def _find_bundled_jp_source(game_dir: Path, engine: EngineType) -> Path | None:
    """Auto-detect bundled original Japanese language patch folders (e.g. 补丁/其他语言/jp/Data)."""
    jp_folder_names = {"jp", "ja", "japanese", "jpn", "日文", "日语", "日本語"}
    target_sub = "data" if engine in ("mv", "mz") else "Data"
    for cand in game_dir.rglob("*"):
        if not cand.is_dir():
            continue
        if cand.name.lower() in jp_folder_names:
            if (cand / target_sub).is_dir() or (cand / "www" / "data").is_dir():
                # Ensure it isn't the root directory itself
                if cand.resolve() != game_dir.resolve():
                    return cand
    return None


def _has_rgss_maps(data_dir: Path, ext: str) -> bool:
    if not data_dir.exists():
        return False
    for p in data_dir.rglob(f"*{ext}"):
        if p.name.lower().startswith(("map", "commonevents", "actors")):
            return True
    return False


def detect_game(game_dir: Path) -> GameDetection:
    root = Path(game_dir).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Game directory not found: {root}")

    mtool_json = _find_mtool_json(root)

    # 1. Check MV / MZ layout (www/ or root data/)
    for base in (root / "www", root):
        data_dir = base / "data"
        js_dir = base / "js"
        audio_dir = base / "audio"
        sys_json = data_dir / "System.json"
        if sys_json.exists():
            is_mz = (js_dir / "rmmz_core.js").exists()
            if not is_mz:
                try:
                    sys_data = json.loads(sys_json.read_text(encoding="utf-8-sig"))
                    if "advanced" in sys_data:
                        is_mz = True
                except Exception:
                    pass
            engine: EngineType = "mz" if is_mz else "mv"
            # Check if encrypted media exists (note: JSON data itself is normally plain)
            enc_exts = (".png_", ".ogg_") if is_mz else (".rpgmvp", ".rpgmvo", ".rpgmvm")
            has_encrypted_media = any(
                any(base.rglob(f"*{ext}")) for ext in enc_exts
            ) if base.exists() else False
            return GameDetection(
                engine=engine,
                root_dir=root,
                data_dir=data_dir,
                audio_dir=audio_dir if audio_dir.exists() else base / "audio",
                encrypted=has_encrypted_media,
                mtool_json=mtool_json,
                jp_source_dir=_find_bundled_jp_source(root, engine),
            )

    # 2. Check RGSS (VX Ace / VX / XP)
    data_dir = root / "Data"
    audio_dir = root / "Audio"
    rgss_specs: list[tuple[EngineType, str, str]] = [
        ("vxace", ".rvdata2", ".rgss3a"),
        ("vx", ".rvdata", ".rgss2a"),
        ("xp", ".rxdata", ".rgssad"),
    ]
    for engine, data_ext, arch_ext in rgss_specs:
        has_plain = _has_rgss_maps(data_dir, data_ext)
        archives = sorted(root.glob(f"*{arch_ext}"))
        archive = archives[0] if archives else None
        if has_plain:
            return GameDetection(
                engine=engine,
                root_dir=root,
                data_dir=data_dir,
                audio_dir=audio_dir if audio_dir.exists() else root / "Audio",
                encrypted=False,
                archive_path=archive,
                mtool_json=mtool_json,
                jp_source_dir=_find_bundled_jp_source(root, engine),
            )
        if archive is not None:
            return GameDetection(
                engine=engine,
                root_dir=root,
                data_dir=None,
                audio_dir=audio_dir if audio_dir.exists() else root / "Audio",
                encrypted=True,
                archive_path=archive,
                mtool_json=mtool_json,
                jp_source_dir=_find_bundled_jp_source(root, engine),
            )

    raise ValueError(f"Unsupported or unrecognized RPG Maker directory: {root}")


def _find_lynxshu_cli(tools_dir: Path) -> list[str] | None:
    exe = shutil.which("rpgmaker-decrypter")
    if exe:
        return [exe]
    local_dir = tools_dir / "lynxshu"
    for candidate in (
        local_dir / "out" / "main" / "cli.js",
        local_dir / "dist" / "cli.js",
    ):
        if candidate.exists():
            return ["node", str(candidate)]
    return None


def _find_uuksu_cli(tools_dir: Path) -> list[str] | None:
    local_dir = tools_dir / "uuksu"
    for name in ("RPGMakerDecrypter-cli.exe", "RPGMakerDecrypter.exe"):
        cand = local_dir / name
        if cand.exists():
            return [str(cand)]
    exe = shutil.which("RPGMakerDecrypter-cli") or shutil.which("RPGMakerDecrypter")
    if exe:
        return [exe]
    return None


def decrypt_if_needed(
    detection: GameDetection,
    decrypted_dir: Path,
    tools_dir: Path,
) -> Path:
    """Return a readable data_dir, invoking external decrypter only if data is locked in an archive."""
    if detection.data_dir is not None and detection.data_dir.exists():
        # For MV/MZ, data/*.json is plaintext even when img/audio are encrypted.
        return detection.data_dir

    if detection.engine in ("mv", "mz"):
        cli = _find_lynxshu_cli(tools_dir)
        if not cli:
            raise RuntimeError(
                "Encrypted MV/MZ project requires LynxShu/RPGMakerDecrypter. "
                f"Install it into {tools_dir / 'lynxshu'} (https://github.com/LynxShu/RPGMakerDecrypter)."
            )
        decrypted_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [*cli, "decode-dir", str(detection.root_dir), "-o", str(decrypted_dir)],
            check=True,
        )
        for cand in (decrypted_dir / "www" / "data", decrypted_dir / "data"):
            if cand.exists():
                return cand
        raise RuntimeError(f"Decrypted MV/MZ output missing data/ directory in {decrypted_dir}")

    # RGSS (XP / VX / VX Ace) archive extraction via uuksu/RPGMakerDecrypter
    if detection.archive_path is None:
        raise RuntimeError(f"No readable Data/ and no RGSS archive found in {detection.root_dir}")

    cli = _find_uuksu_cli(tools_dir)
    if not cli:
        raise RuntimeError(
            f"Encrypted {detection.engine.upper()} archive ({detection.archive_path.name}) requires "
            f"uuksu/RPGMakerDecrypter in {tools_dir / 'uuksu'} "
            "(https://github.com/uuksu/RPGMakerDecrypter/releases)."
        )
    decrypted_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [*cli, str(detection.archive_path), "--output", str(decrypted_dir)],
        check=True,
    )
    out_data = decrypted_dir / "Data"
    if out_data.exists():
        return out_data
    return decrypted_dir
