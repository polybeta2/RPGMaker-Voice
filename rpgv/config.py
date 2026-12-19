"""Workspace and cloud configuration models."""

from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
WORKSPACES_DIR = ROOT_DIR / "workspaces"
TOOLS_DIR = ROOT_DIR / "tools"
TEMPLATES_DIR = ROOT_DIR / "templates"
COLAB_DIR = ROOT_DIR / "colab"
MODELS_DIR = ROOT_DIR / "models"
WEB_DIST_DIR = ROOT_DIR / "web" / "dist"
DEFAULT_CLOUD_STATE_PATH = ROOT_DIR / ".cloud_state.json"

EngineType = Literal["mz", "mv", "vxace", "vx", "xp"]

_RE_VALID_SLUG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def validate_slug(slug: str) -> str:
    """Validate a workspace/speaker slug to prevent path traversal."""
    if not isinstance(slug, str):
        raise ValueError("Invalid slug: must be a string")
    if not slug or slug != slug.strip():
        raise ValueError(f"Invalid slug: {slug!r}")
    if slug in (".", "..") or "/" in slug or "\\" in slug or ".." in slug or "\x00" in slug:
        raise ValueError(f"Invalid slug: {slug!r}")
    if not _RE_VALID_SLUG.fullmatch(slug):
        raise ValueError(f"Invalid slug: {slug!r} (expected ^[A-Za-z0-9][A-Za-z0-9._-]{{0,63}}$)")
    return slug


def safe_workspace_dir(slug: str, workspaces_dir: Path | None = None) -> Path:
    """Return resolved workspace directory under root, raising ValueError on traversal."""
    valid = validate_slug(slug)
    root = (Path(workspaces_dir) if workspaces_dir is not None else WORKSPACES_DIR).resolve()
    target = (root / valid).resolve()
    if target == root or not target.is_relative_to(root):
        raise ValueError(f"Workspace path escapes root directory: {slug!r}")
    return target


def write_secret_file(path: Path, content: str) -> None:
    """Atomically write sensitive text content with owner-only (0o600) permissions on POSIX."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".secret", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        try:
            os.chmod(tmp_path, 0o600)
        except OSError:
            pass
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def save_cloud_state(state: "CloudState", path: Path = DEFAULT_CLOUD_STATE_PATH) -> None:
    """Persist CloudState with restricted 0o600 file permissions on POSIX."""
    write_secret_file(path, state.model_dump_json(indent=2))


def slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_\-\u4e00-\u9fff\u3040-\u30ff]+", "_", name.strip())
    s = re.sub(r"_+", "_", s).strip("_").lower()
    return s or "game"


def workspace_dir(slug: str) -> Path:
    return safe_workspace_dir(slug, WORKSPACES_DIR)


class WorkspaceConfig(BaseModel):
    slug: str
    game_dir: str
    engine: EngineType
    data_dir: str
    audio_dir: str = ""
    decrypted_dir: str = ""
    jp_source_dir: str = ""
    mtool_json: str = ""
    actor_name_overrides: dict[str, str] = Field(default_factory=dict)
    skip_patterns: list[str] = Field(default_factory=list)
    narrator_enabled: bool = False
    default_volume: int = 90
    stop_previous_on_next: bool = True
    protagonist_speakers: list[str] = Field(default_factory=list)
    mute_protagonist_default: bool = False


class CloudState(BaseModel):
    session: str
    gpu: str
    mode: Literal["cast", "synth", "full"]
    url: str
    api_key: str
    checkpoint: str = ""
    backend: Literal["colab", "local", "external"] = "colab"
    ports: list[int] = Field(default_factory=lambda: [8088])
    pid: int = 0
    started_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def public_dict(self) -> dict[str, Any]:
        """Return a JSON-safe representation that omits secrets (api_key)."""
        data = self.model_dump(exclude={"api_key"})
        data["has_api_key"] = bool(self.api_key)
        return data


class CastEntry(BaseModel):
    speaker_id: str
    display_name: str
    aliases: list[str] = Field(default_factory=list)
    face_key: str = ""
    role_tier: str = "unknown"
    persona_summary: str = ""
    ai_reason: str = ""
    portrait_path: str = ""
    portraits: list[str] = Field(default_factory=list)
    analysis_status: str = "pending"
    voice_caption: str = ""
    sample_text: str = ""
    ref_audio_path: str = ""
    ref_text: str = ""
    line_count: int = 0
    enabled: bool = True


def save_workspace_config(cfg: WorkspaceConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")


def load_workspace_config(path: Path) -> WorkspaceConfig:
    return WorkspaceConfig.model_validate_json(path.read_text(encoding="utf-8"))


def save_cast_entries(entries: list[CastEntry], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [e.model_dump() for e in entries]
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_cast_entries(path: Path) -> list[CastEntry]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [CastEntry.model_validate(item) for item in raw]
