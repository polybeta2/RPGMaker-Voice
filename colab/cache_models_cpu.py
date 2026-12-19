"""Colab FREE CPU script: cache concrete (symlink-free) Irodori-TTS v5 model files to Google Drive.

Google Drive FUSE breaks Hugging Face hub POSIX symlinks across sessions, so we download
directly into `local_dir` (real files, zero symlinks) and verify safetensors integrity before flush.
Consumes 0 GPU compute units. Safe to re-run (idempotent).
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

DRIVE_ROOT = Path("/content/drive/MyDrive/Irodori-TTS")
MODELS_DIR = DRIVE_ROOT / "models"
OLD_HF_CACHE = DRIVE_ROOT / "hf_cache"
TMP_DL = Path("/tmp/hf_dl")

# Explicit pinned version specs & model revisions (override via env vars for exact SHA pinning)
HF_HUB_SPEC = os.environ.get("RPGV_HF_HUB_SPEC", "huggingface_hub>=0.24,<1.0")
SAFETENSORS_SPEC = os.environ.get("RPGV_SAFETENSORS_SPEC", "safetensors>=0.4.5,<1.0")

# (repo_id, drive_folder, revision_env_var, default_revision)
TARGETS = [
    ("Aratako/Irodori-TTS-v5-Small", "v5-Small", "RPGV_REV_V5_SMALL", "main"),
    ("Aratako/Irodori-TTS-v5-Small-MF", "v5-Small-MF", "RPGV_REV_V5_SMALL_MF", "main"),
    ("Aratako/Semantic-DACVAE-Japanese-32dim", "dacvae", "RPGV_REV_DACVAE", "main"),
]


def run(cmd: list[str], cwd: Path | None = None, check: bool = True) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=check)


def verify_safetensors_in(directory: Path) -> None:
    from safetensors import safe_open

    found = list(directory.rglob("*.safetensors"))
    if found:
        for sf in found:
            size_mb = sf.stat().st_size / (1024 * 1024)
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                n_keys = len(list(f.keys()))
            print(f"    [verified] {sf.name}: {size_mb:.1f} MB, {n_keys} tensors", flush=True)
        return
    # Codec repos may ship .pt / .pth / .bin weights
    others = [p for p in directory.rglob("*") if p.is_file() and p.stat().st_size > 1_000_000]
    if not others:
        raise RuntimeError(f"No weight files found in {directory}")
    for wf in others:
        print(f"    [verified] {wf.name}: {wf.stat().st_size / (1024 * 1024):.1f} MB", flush=True)


def main() -> None:
    if not Path("/content/drive/MyDrive").exists():
        print("[ERROR] Google Drive is not mounted. Run `colab drivemount` first.", file=sys.stderr)
        sys.exit(1)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if OLD_HF_CACHE.exists():
        print(f"[clean] Removing broken symlink-based {OLD_HF_CACHE} ...", flush=True)
        shutil.rmtree(OLD_HF_CACHE, ignore_errors=True)

    print("=== [1/3] Installing pinned huggingface_hub & safetensors ===", flush=True)
    run([sys.executable, "-m", "pip", "install", "-q", HF_HUB_SPEC, SAFETENSORS_SPEC])

    from huggingface_hub import snapshot_download

    print(f"\n=== [2/3] Downloading {len(TARGETS)} models to local SSD then atomically swapping to Drive ===", flush=True)
    for repo_id, folder, rev_env, default_rev in TARGETS:
        revision = (os.environ.get(rev_env) or default_rev).strip() or default_rev
        drive_target = MODELS_DIR / folder
        local_stage = TMP_DL / folder
        if local_stage.exists():
            shutil.rmtree(local_stage, ignore_errors=True)
        local_stage.mkdir(parents=True, exist_ok=True)

        print(f"--> Downloading {repo_id}@{revision} to local NVMe {local_stage} ...", flush=True)
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            local_dir=str(local_stage),
            ignore_patterns=["*.md", ".gitattributes"],
        )
        # Remove .cache metadata folder before syncing to Drive
        dot_cache = local_stage / ".cache"
        if dot_cache.exists():
            shutil.rmtree(dot_cache, ignore_errors=True)

        verify_safetensors_in(local_stage)

        # Atomic temp-dir copy + swap on Drive so existing good copy is preserved on failure
        drive_tmp = MODELS_DIR / f".{folder}.tmp.{os.getpid()}"
        drive_bak = MODELS_DIR / f".{folder}.bak.{os.getpid()}"
        if drive_tmp.exists():
            shutil.rmtree(drive_tmp, ignore_errors=True)
        if drive_bak.exists():
            shutil.rmtree(drive_bak, ignore_errors=True)

        print(f"    [copy] Staging concrete files to {drive_tmp} ...", flush=True)
        try:
            shutil.copytree(local_stage, drive_tmp, symlinks=False)
            subprocess.run(["sync"], check=False)
            verify_safetensors_in(drive_tmp)

            had_old = drive_target.exists()
            if had_old:
                os.replace(drive_target, drive_bak)
            try:
                os.replace(drive_tmp, drive_target)
            except Exception:
                if had_old and drive_bak.exists() and not drive_target.exists():
                    os.replace(drive_bak, drive_target)
                raise
            if had_old and drive_bak.exists():
                shutil.rmtree(drive_bak, ignore_errors=True)
            print(f"    [swap] Atomically promoted {drive_target}", flush=True)
        except Exception:
            if drive_tmp.exists():
                shutil.rmtree(drive_tmp, ignore_errors=True)
            raise
        finally:
            shutil.rmtree(local_stage, ignore_errors=True)

    print("\n=== [3/3] Flushing Google Drive FUSE buffers & re-verifying ===", flush=True)
    subprocess.run(["sync"], check=False)
    for _, folder, _, _ in TARGETS:
        verify_safetensors_in(MODELS_DIR / folder)

    print("\n=== Concrete Model Cache Complete (0 GPU CU used, 0 symlinks) ===", flush=True)


if __name__ == "__main__":
    main()
