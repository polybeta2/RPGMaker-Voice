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

TARGETS = [
    ("Aratako/Irodori-TTS-v5-Small", "v5-Small"),
    ("Aratako/Irodori-TTS-v5-Small-MF", "v5-Small-MF"),
    ("Aratako/Semantic-DACVAE-Japanese-32dim", "dacvae"),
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

    print("=== [1/3] Installing huggingface_hub & safetensors ===", flush=True)
    run([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub", "safetensors"])

    from huggingface_hub import snapshot_download

    print(f"\n=== [2/3] Downloading {len(TARGETS)} models to local SSD then copying concrete files to Drive ===", flush=True)
    for repo_id, folder in TARGETS:
        drive_target = MODELS_DIR / folder
        local_stage = TMP_DL / folder
        if local_stage.exists():
            shutil.rmtree(local_stage, ignore_errors=True)
        local_stage.mkdir(parents=True, exist_ok=True)

        print(f"--> Downloading {repo_id} to local NVMe {local_stage} ...", flush=True)
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(local_stage),
            ignore_patterns=["*.md", ".gitattributes"],
        )
        # Remove .cache metadata folder before syncing to Drive
        dot_cache = local_stage / ".cache"
        if dot_cache.exists():
            shutil.rmtree(dot_cache, ignore_errors=True)

        verify_safetensors_in(local_stage)

        print(f"    [copy] Syncing concrete files to {drive_target} ...", flush=True)
        if drive_target.exists():
            shutil.rmtree(drive_target, ignore_errors=True)
        shutil.copytree(local_stage, drive_target, symlinks=False)
        shutil.rmtree(local_stage, ignore_errors=True)

    print("\n=== [3/3] Flushing Google Drive FUSE buffers & re-verifying ===", flush=True)
    subprocess.run(["sync"], check=False)
    for _, folder in TARGETS:
        verify_safetensors_in(MODELS_DIR / folder)

    print("\n=== Concrete Model Cache Complete (0 GPU CU used, 0 symlinks) ===", flush=True)


if __name__ == "__main__":
    main()
