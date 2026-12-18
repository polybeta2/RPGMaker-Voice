"""Stop Irodori-TTS-Server and cloudflared, and wipe /tmp/tts_work cleanly."""

import shutil
import subprocess
from pathlib import Path

WORK_DIR = Path("/tmp/tts_work")
LAUNCH_CFG = Path("/tmp/rpgv_launch.json")


def main() -> None:
    subprocess.run(["pkill", "-f", "remote_synth_chunk.py"], check=False)
    subprocess.run(["pkill", "-f", "fast_runtime_patch.py"], check=False)
    subprocess.run(["pkill", "-f", "irodori_openai_tts"], check=False)
    subprocess.run(["pkill", "-f", "cloudflared tunnel"], check=False)
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR, ignore_errors=True)
    if LAUNCH_CFG.exists():
        LAUNCH_CFG.unlink(missing_ok=True)
    print("[ok] Irodori-TTS-Server stopped and /tmp/tts_work wiped.", flush=True)


if __name__ == "__main__":
    main()
