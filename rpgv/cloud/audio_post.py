"""Local ffmpeg audio post-processing: silence trimming, loudnorm (-16 LUFS), Ogg/M4A encoding, and quality gate."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

_RE_MAX_VOL = re.compile(r"max_volume:\s*(-?\d+(?:\.\d+)?)\s*dB")
_RE_DURATION = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_RE_INLINE_TAGS = re.compile(r"<[^>]+>|\[[^\]]+\]")


def _require_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not found in PATH. Please install ffmpeg.")
    return exe


def probe_audio_stats(audio_path: Path) -> tuple[int, float]:
    """Return (duration_ms, max_volume_db) via ffmpeg volumedetect."""
    ffmpeg = _require_ffmpeg()
    res = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-i",
            str(audio_path),
            "-af",
            "volumedetect",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    stderr = res.stderr or ""
    dur_ms = 0
    m_dur = _RE_DURATION.search(stderr)
    if m_dur:
        h, m, s = int(m_dur.group(1)), int(m_dur.group(2)), float(m_dur.group(3))
        dur_ms = int(round((h * 3600 + m * 60 + s) * 1000))

    max_db = -91.0
    m_vol = _RE_MAX_VOL.search(stderr)
    if m_vol:
        max_db = float(m_vol.group(1))
    return dur_ms, max_db


def check_audio_quality(tts_text: str, duration_ms: int, max_volume_db: float) -> str | None:
    """Return a failure reason string if synthesized audio looks silent/truncated/hallucinated, else None."""
    if duration_ms < 150:
        return "duration_too_short"
    if max_volume_db < -45.0:
        return "near_silence"

    plain = _RE_INLINE_TAGS.sub("", tts_text or "").strip()
    char_count = max(1, len(re.sub(r"\s+", "", plain)))
    dur_sec = duration_ms / 1000.0

    if char_count <= 4:
        if dur_sec > 6.0:
            return "duration_too_long"
        return None

    min_sec = max(0.25, char_count * 0.045)
    max_sec = max(4.5, char_count * 1.35 + 2.0)
    if dur_sec < min_sec:
        return "duration_too_short"
    if dur_sec > max_sec:
        return "duration_too_long"
    return None


def process_wav_to_ogg(
    in_wav: Path,
    out_ogg: Path,
    *,
    also_m4a: bool = False,
) -> tuple[int, float]:
    """Trim leading/trailing silence, normalize loudness (-16 LUFS), and encode to Ogg Vorbis (and optional M4A)."""
    ffmpeg = _require_ffmpeg()
    out_ogg = Path(out_ogg)
    out_ogg.parent.mkdir(parents=True, exist_ok=True)

    # Atomic temp file inside target directory
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".ogg", dir=str(out_ogg.parent))
    os.close(fd)
    tmp_ogg = Path(tmp_name)
    tmp_m4a: Path | None = None

    af = (
        "silenceremove=start_periods=1:start_duration=0.02:start_threshold=-50dB,"
        "areverse,"
        "silenceremove=start_periods=1:start_duration=0.05:start_threshold=-50dB,"
        "areverse,"
        "loudnorm=I=-16:TP=-1.5:LRA=11"
    )
    try:
        res = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(in_wav),
                "-af",
                af,
                "-ar",
                "44100",
                "-ac",
                "1",
                "-c:a",
                "libvorbis",
                "-q:a",
                "5",
                str(tmp_ogg),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0 or not tmp_ogg.exists() or tmp_ogg.stat().st_size == 0:
            # Fallback without silenceremove if extremely quiet/short clip
            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(in_wav),
                    "-af",
                    "loudnorm=I=-16:TP=-1.5:LRA=11",
                    "-ar",
                    "44100",
                    "-ac",
                    "1",
                    "-c:a",
                    "libvorbis",
                    "-q:a",
                    "5",
                    str(tmp_ogg),
                ],
                check=True,
            )
        dur_ms, max_db = probe_audio_stats(tmp_ogg)

        out_m4a = out_ogg.with_suffix(".m4a")
        if also_m4a:
            fd2, tmp2 = tempfile.mkstemp(prefix=".tmp_", suffix=".m4a", dir=str(out_ogg.parent))
            os.close(fd2)
            tmp_m4a = Path(tmp2)
            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(tmp_ogg),
                    "-c:a",
                    "aac",
                    "-b:a",
                    "128k",
                    str(tmp_m4a),
                ],
                check=True,
            )
            tmp_m4a.replace(out_m4a)
            tmp_m4a = None

        # Replace OGG last so M4A and OGG are never left mixed on encode failure
        tmp_ogg.replace(out_ogg)
        return dur_ms, max_db
    finally:
        if tmp_m4a is not None and tmp_m4a.exists():
            tmp_m4a.unlink(missing_ok=True)
        if tmp_ogg.exists():
            tmp_ogg.unlink(missing_ok=True)


def generate_mock_ogg(
    out_ogg: Path,
    *,
    duration_sec: float = 0.4,
    also_m4a: bool = False,
) -> int:
    """Generate a gentle short sine-tone Ogg for zero-GPU dry-run pipeline verification."""
    ffmpeg = _require_ffmpeg()
    out_ogg = Path(out_ogg)
    out_ogg.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".ogg", dir=str(out_ogg.parent))
    os.close(fd)
    tmp_ogg = Path(tmp_name)
    tmp_m4a: Path | None = None
    try:
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency=520:duration={duration_sec:.2f}",
                "-af",
                "volume=-18dB,afade=t=in:st=0:d=0.05,afade=t=out:st="
                f"{max(0.05, duration_sec - 0.08):.2f}:d=0.08",
                "-ar",
                "44100",
                "-ac",
                "1",
                "-c:a",
                "libvorbis",
                "-q:a",
                "4",
                str(tmp_ogg),
            ],
            check=True,
        )
        dur_ms, _ = probe_audio_stats(tmp_ogg)
        if also_m4a:
            out_m4a = out_ogg.with_suffix(".m4a")
            fd2, tmp2 = tempfile.mkstemp(prefix=".tmp_", suffix=".m4a", dir=str(out_ogg.parent))
            os.close(fd2)
            tmp_m4a = Path(tmp2)
            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(tmp_ogg),
                    "-c:a",
                    "aac",
                    "-b:a",
                    "96k",
                    str(tmp_m4a),
                ],
                check=True,
            )
            tmp_m4a.replace(out_m4a)
            tmp_m4a = None
        tmp_ogg.replace(out_ogg)
        return dur_ms
    finally:
        if tmp_m4a is not None and tmp_m4a.exists():
            tmp_m4a.unlink(missing_ok=True)
        if tmp_ogg.exists():
            tmp_ogg.unlink(missing_ok=True)
