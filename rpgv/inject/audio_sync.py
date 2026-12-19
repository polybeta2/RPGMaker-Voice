"""Fast, incremental, USB/HDD-friendly audio synchronization for game injection."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from rpgv.db import ProjectDB


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write bytes via sibling temp file + flush/fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.rpgv.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    atomic_write_bytes(path, text.encode(encoding))


def load_inject_meta(meta_path: Path) -> dict[str, Any] | None:
    if not meta_path.exists():
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def save_inject_meta(meta_path: Path, meta: dict[str, Any]) -> None:
    atomic_write_text(meta_path, json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def cleanup_tracked_voice_files(voice_dir: Path, meta: dict[str, Any] | None) -> int:
    """Remove ONLY voice files/dirs tracked in injection metadata; never destroy pre-existing audio."""
    if not meta:
        return 0
    if not voice_dir.exists():
        return 0
    removed = 0
    voice_root = voice_dir.resolve()
    for rel in meta.get("created_files") or []:
        rel_norm = str(rel).replace("\\", "/").lstrip("/")
        if not rel_norm:
            continue
        candidate = (voice_dir / rel_norm).resolve()
        try:
            if not candidate.is_relative_to(voice_root):
                continue
        except ValueError:
            continue
        if candidate.is_file():
            try:
                candidate.unlink()
                removed += 1
            except OSError:
                pass
    # Remove tracked subdirectories deepest-first ONLY when empty
    tracked_dirs = sorted(
        {str(d).replace("\\", "/").strip("/") for d in (meta.get("created_dirs") or []) if str(d).strip("/")},
        key=lambda s: s.count("/"),
        reverse=True,
    )
    for drel in tracked_dirs:
        candidate = (voice_dir / drel).resolve()
        try:
            if not candidate.is_relative_to(voice_root) or candidate == voice_root:
                continue
        except ValueError:
            continue
        if candidate.is_dir():
            try:
                candidate.rmdir()
            except OSError:
                pass
    # Only remove voice_dir itself when the injector created it and it is now empty
    if not meta.get("voice_dir_existed_before", True) and voice_dir.is_dir():
        try:
            voice_dir.rmdir()
        except OSError:
            pass
    return removed


def scan_audio_tree(root: Path) -> dict[str, int]:
    """Recursive os.scandir returning ``{rel_posix: file_size}`` with zero extra stat syscalls on Windows."""
    sizes: dict[str, int] = {}
    if not root.exists():
        return sizes
    stack: list[tuple[str, Path]] = [("", root)]
    while stack:
        prefix, cur_dir = stack.pop()
        try:
            with os.scandir(cur_dir) as it:
                for entry in it:
                    rel = f"{prefix}/{entry.name}" if prefix else entry.name
                    if entry.is_dir(follow_symlinks=False):
                        stack.append((rel, Path(entry.path)))
                    elif entry.is_file(follow_symlinks=False):
                        sizes[rel] = entry.stat(follow_symlinks=False).st_size
        except OSError:
            continue
    return sizes


def _try_robocopy_fast_path(
    audio_src: Path,
    target_voice_dir: Path,
    expected_count: int,
    *,
    threads: int = 16,
) -> bool:
    """Use Windows native ``robocopy /S /MT:N`` for 3-4x faster small-file sync (especially on UASP USB HDDs)."""
    if os.name != "nt":
        return False
    robocopy_bin = shutil.which("robocopy")
    if not robocopy_bin:
        return False

    target_voice_dir.mkdir(parents=True, exist_ok=True)
    mt = max(1, min(64, int(threads)))
    cmd = [
        robocopy_bin,
        str(audio_src),
        str(target_voice_dir),
        "/S",
        f"/MT:{mt}",
        "/R:2",
        "/W:1",
        "/NFL",
        "/NDL",
        "/NP",
        "/NJH",
    ]
    print(
        f"  [inject] Windows robocopy /MT:{mt} fast-path syncing {expected_count} audio files...",
        file=sys.stderr,
        flush=True,
    )
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            check=False,
        )
    except OSError:
        return False

    # Robocopy exit codes 0..7 indicate success (bitmask of copied/skipped/extra); >= 8 indicates failure.
    if proc.returncode < 8:
        elapsed = max(0.01, time.monotonic() - t0)
        print(
            f"  [inject] robocopy completed {expected_count} files in {elapsed:.1f}s "
            f"({expected_count / elapsed:.0f} files/s, rc={proc.returncode})",
            file=sys.stderr,
            flush=True,
        )
        return True

    print(
        f"  [inject] robocopy returned error rc={proc.returncode}; falling back to Python incremental sync",
        file=sys.stderr,
        flush=True,
    )
    return False


def _record_missing_dirs(target_voice_dir: Path, rel_dir: str, created_dirs: set[str] | None) -> None:
    if created_dirs is None or not rel_dir:
        return
    parts = rel_dir.split("/")
    cur = target_voice_dir
    acc: list[str] = []
    for part in parts:
        acc.append(part)
        cur = cur / part
        if not cur.exists():
            created_dirs.add("/".join(acc))


def sync_done_audio(
    db: ProjectDB,
    workspace_dir: Path,
    target_voice_dir: Path,
    *,
    max_workers: int = 2,
    include_m4a_siblings: bool = False,
    robocopy_threshold: int = 512,
    robocopy_threads: int = 16,
    created_files: set[str] | None = None,
    created_dirs: set[str] | None = None,
) -> int:
    """Incrementally sync locally-present ``done`` audio files to ``target_voice_dir``.

    - Preserves pre-existing files in ``target_voice_dir`` whose source is absent locally
      (safe for incremental re-synthesis where unchanged audio already lives in the game folder).
    - On Windows, uses ``robocopy /S /MT:16`` when syncing >= ``robocopy_threshold`` files
      and ``workspace_dir/audio`` is an exact subset of the wanted files (zero leakage).
    - Falls back to directory-grouped ``os.scandir`` + ``shutil.copyfile`` everywhere else.
    """
    audio_src = workspace_dir / "audio"
    done_rows = db.get_done_lines_for_manifest()
    unique_rels = sorted(
        {str(r["audio_relpath"]).replace("\\", "/").lstrip("/") for r in done_rows if r.get("audio_relpath")}
    )
    if not unique_rels:
        return 0

    src_sizes = scan_audio_tree(audio_src)
    by_dir: dict[str, list[tuple[str, str, int]]] = {}
    local_primary = 0
    local_total_files = 0
    seen_rels: set[str] = set()

    def _add_wanted(rel_path: str, is_primary: bool) -> None:
        nonlocal local_primary, local_total_files
        if rel_path in seen_rels:
            return
        sz = src_sizes.get(rel_path)
        if sz is None:
            p = audio_src / rel_path
            if not p.exists():
                return
            sz = p.stat().st_size
        seen_rels.add(rel_path)
        if is_primary:
            local_primary += 1
        local_total_files += 1
        parent, _, fname = rel_path.rpartition("/")
        by_dir.setdefault(parent, []).append((rel_path, fname, sz))

    for rel in unique_rels:
        _add_wanted(rel, is_primary=True)
        if include_m4a_siblings and rel.lower().endswith(".ogg"):
            m4a_rel = rel[:-4] + ".m4a"
            if m4a_rel in src_sizes or (audio_src / m4a_rel).exists():
                _add_wanted(m4a_rel, is_primary=False)

    if not by_dir:
        return 0

    # Fast-path: Windows native robocopy when audio_src matches seen_rels as an exact set (zero leakage)
    if os.name == "nt" and local_total_files >= robocopy_threshold and set(src_sizes.keys()) == seen_rels:
        preexisting_dst: set[str] = set()
        if created_files is not None and target_voice_dir.exists():
            preexisting_dst = set(scan_audio_tree(target_voice_dir).keys())
        if created_dirs is not None:
            for parent in by_dir:
                _record_missing_dirs(target_voice_dir, parent, created_dirs)
        if _try_robocopy_fast_path(audio_src, target_voice_dir, local_total_files, threads=robocopy_threads):
            if created_files is not None:
                created_files.update(seen_rels - preexisting_dst)
            return local_primary

    target_voice_dir.mkdir(parents=True, exist_ok=True)

    # Directory-grouped copy keeps NTFS MFT updates localized (critical on HDD/USB drives).
    t0 = time.monotonic()
    last_log = t0
    synced_files = 0
    copied_new = 0
    skipped_same = 0
    copied_bytes = 0

    def _copy_batch(src_dst_sizes: list[tuple[Path, Path, int]]) -> tuple[int, int]:
        n = 0
        b = 0
        for s, d, sz in src_dst_sizes:
            shutil.copyfile(s, d)
            n += 1
            b += sz
        return n, b

    def _maybe_log(force: bool = False) -> None:
        nonlocal last_log
        if local_total_files < 64:
            return
        now = time.monotonic()
        if force or (now - last_log) >= 15.0:
            elapsed = max(0.01, now - t0)
            rate = synced_files / elapsed
            mb_s = (copied_bytes / (1024 * 1024)) / elapsed
            rem = max(0, local_total_files - synced_files)
            eta_s = int(rem / rate) if rate > 0 else 0
            print(
                f"  [inject] synced {synced_files}/{local_total_files} "
                f"({synced_files * 100.0 / local_total_files:.1f}%) "
                f"| new={copied_new} cached={skipped_same} | {rate:.0f} files/s ({mb_s:.1f} MB/s) | ETA {eta_s}s",
                file=sys.stderr,
                flush=True,
            )
            last_log = now

    pool = ThreadPoolExecutor(max_workers=max(1, max_workers)) if max_workers > 1 else None
    try:
        for parent in sorted(by_dir):
            items = by_dir[parent]
            dst_dir = target_voice_dir / parent if parent else target_voice_dir
            _record_missing_dirs(target_voice_dir, parent, created_dirs)
            dst_dir.mkdir(parents=True, exist_ok=True)

            dst_sizes: dict[str, int] = {}
            try:
                with os.scandir(dst_dir) as it:
                    for f in it:
                        if f.is_file(follow_symlinks=False):
                            dst_sizes[f.name] = f.stat(follow_symlinks=False).st_size
            except OSError:
                pass

            pending: list[tuple[Path, Path, int]] = []
            for rel, fname, sz in items:
                if dst_sizes.get(fname) == sz:
                    synced_files += 1
                    skipped_same += 1
                else:
                    pending.append((audio_src / rel, dst_dir / fname, sz))
                    if created_files is not None and fname not in dst_sizes:
                        created_files.add(rel)

            for start in range(0, len(pending), 512):
                sub = pending[start : start + 512]
                if pool is None or len(sub) < 16:
                    n, b = _copy_batch(sub)
                    synced_files += n
                    copied_new += n
                    copied_bytes += b
                else:
                    workers = min(max_workers, len(sub))
                    chunk = max(1, (len(sub) + workers - 1) // workers)
                    slices = [sub[i : i + chunk] for i in range(0, len(sub), chunk)]
                    for n, b in pool.map(_copy_batch, slices):
                        synced_files += n
                        copied_new += n
                        copied_bytes += b
                _maybe_log(force=False)

            _maybe_log(force=(synced_files == local_total_files))
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    return local_primary
