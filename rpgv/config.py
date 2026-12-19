"""Workspace and cloud configuration models."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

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


def slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_\-\u4e00-\u9fff\u3040-\u30ff]+", "_", name.strip())
    s = re.sub(r"_+", "_", s).strip("_").lower()
    return s or "game"


def workspace_dir(slug: str) -> Path:
    return WORKSPACES_DIR / slug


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
