# RPGMaker-Voice Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `<repo_root>` (a reusable 6-stage CLI toolkit + Colab CPU/L4 `Irodori-TTS-Server` pipeline + non-destructive MV/MZ & VX Ace voice injectors) and the global `rpgmaker-voice` Antigravity skill, then verify progressively across all three RPG Maker test games on `F:\`.

**Architecture:** Local Python orchestrator (`rpgv`) manages isolated per-game workspaces (`project.db` SQLite state machine, decrypter routing, read-only JSON/Ruby-Marshal extraction, dual-track JP resolution + AI chunk scripting, ffmpeg post-processing, and backup-protected plugin injection), while Google Colab provides zero-GPU CPU model caching to Google Drive (`MyDrive/Irodori-TTS/hf_cache`) and stateless L4 GPU inference via `Aratako/Irodori-TTS-Server` behind a Bearer-authenticated `cloudflared --protocol http2` tunnel.

**Tech Stack:** Python 3.11+ (`click`, `pydantic`, `httpx`, `rubymarshal`, `pytest`), `ffmpeg`, `colab` CLI, `cloudflared`, `Aratako/Irodori-TTS-Server` (`v5-Small` + `v5-Small-MF`), ES5/ES6 JavaScript (MV/MZ plugin), RGSS3 Ruby 1.9.2 (VX Ace script).

**Spec:** `docs\superpowers\specs\2026-12-12-rpgmaker-voice-design.md`

## Global Constraints

- Google Drive caches ONLY public Hugging Face weights (`MyDrive/Irodori-TTS/hf_cache`); game scripts, cast audio, and R18 synthesized audio NEVER touch Google Drive (Colab uses `/tmp/tts_work` only).
- Original game directories are NEVER modified during `init`, `extract`, `prepare`, `cast`, or `synth`; `inject` only writes voice files, `voice_manifest.json`, and a single player script/plugin with mandatory `.rpgv.bak` backups so `uninstall` restores original files byte-identically.
- Cross-language `text_hash` MUST use unsigned 32-bit `FNV-1a` (8 hex) + `DJB2` (8 hex) over UTF-8 bytes of normalized `clean_text` so Python, MV/MZ JavaScript, and RGSS3 Ruby 1.9.2 compute identical 16-char hashes with zero dependencies.
- All Colab sessions MUST be shut down cleanly via `rpgv cloud stop` after GPU work to stop compute unit billing.
- Supported Irodori v5 inline scoped tags are strictly limited to: `<whisper>`, `<emphasis>`, `<soft>`, `<fast>`, `<slow>`, `<stress>`, `<forceful>` (must be balanced); free-form delivery cues use `[...]`.

---

## File Map

| Path | Responsibility |
| --- | --- |
| `pyproject.toml`, `.gitignore` | Package metadata, `rpgv` entry point, ignore `workspaces/` & runtime tokens |
| `rpgv/config.py` | Pydantic models for `WorkspaceConfig`, `CloudState`, `CastEntry` |
| `rpgv/db.py` | SQLite schema init, CRUD, dedup query, run telemetry, atomic status updates |
| `rpgv/detect.py` | Engine detection (MV/MZ/VXAce/VX/XP), encryption check, LynxShu/uuksu dispatch |
| `rpgv/extract/common.py` | Control-code stripping, `\N[id]` expansion, `fnv1a_djb2` hash, skip filters |
| `rpgv/extract/mv_mz.py` | MV/MZ JSON extractor (`Actors`, `Map*`, `CommonEvents`, `Troops`) |
| `rpgv/extract/rgss.py` | Pure-Python tolerant Ruby Marshal 4.8 reader for VX Ace/VX/XP (recursive `Data/**/Map*`) |
| `rpgv/script/speaker.py` | Speaker normalization (MZ param -> prefix -> `(face_name, face_index)` -> `narrator`) & `cast.json` |
| `rpgv/script/jp_resolver.py` | Native JP detection, `--jp-source` alignment, MTool `*_translated.json` reverse lookup |
| `rpgv/script/chunks.py` | Context-windowed JSONL chunk export, tag-balance validation, import & `dedup_key` update |
| `rpgv/cloud/audio_post.py` | `ffmpeg` silence trim + loudnorm (`-16 LUFS`) + Ogg/M4A encoding + audio duration/peak probe + mock tone |
| `rpgv/cloud/tts_client.py` | Async HTTP/2 client for `Irodori-TTS-Server` (`/health`, `/v1/audio/voices`, `/v1/audio/speech`), quality gate & retries |
| `rpgv/cloud/colab_ctl.py` | `colab` CLI wrapper for CPU model caching, L4 server startup/tunnel capture, safe shutdown |
| `colab/cache_models_cpu.py` | Remote Colab CPU script: download 3 HF repos to Drive cache + verify `Irodori-TTS-Server` deps |
| `colab/install_server.py` | Remote Colab GPU script: install `uv`, `cloudflared`, clone `Irodori-TTS-Server`, link Drive `HF_HOME` |
| `colab/start_tts_server.py` | Remote Colab GPU script: start `Irodori-TTS-Server` (`cast`/`synth`/`full`) + random Bearer token + `cloudflared` |
| `colab/stop_tts_server.py` | Remote Colab cleanup script: stop server/tunnel and wipe `/tmp/tts_work` |
| `rpgv/inject/manifest.py` | Build `voice_manifest.json` (`by_loc` + `by_hash` incl. dual-language hashes) |
| `rpgv/inject/mv_mz_inject.py` | Copy audio + manifest + `RPGVoicePlayer.js`, patch/restore `plugins.js` |
| `rpgv/inject/vxace_inject.py` | Copy audio + manifest, Marshal-safe inject/roundtrip-verify/restore `Data/Scripts.rvdata2` |
| `templates/RPGVoicePlayer.js` | MV/MZ standalone `WebAudio` voice player plugin |
| `templates/RPGVoicePlayer.rb` | VX Ace RGSS3 Ruby 1.9.2 hook + mini JSON parser + `F7`/`F8` hotkeys |
| `rpgv/cli.py`, `rpgv/__main__.py` | Unified Click CLI (`init`, `extract`, `prepare`, `cast`, `cloud`, `synth`, `inject`, `uninstall`, `status`) |
| `~/.agents/skills/rpgmaker-voice/SKILL.md` | Formulaic SOP skill for future AI-driven game voicing |

---

### Task 1: Project Scaffold, Config & SQLite State Machine

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `rpgv\__init__.py`
- Create: `rpgv\config.py`
- Create: `rpgv\db.py`
- Test: `tests\test_db.py`

**Interfaces:**
- Produces:
  - `WorkspaceConfig(BaseModel)` with `slug`, `game_dir`, `engine`, `data_dir`, `decrypted_dir`, `jp_source_dir`, `mtool_json`, `actor_name_overrides`, `skip_patterns`, `narrator_enabled`
  - `CloudState(BaseModel)` with `session`, `gpu`, `mode`, `url`, `api_key`, `started_at`
  - `ProjectDB(db_path: Path)` with methods `init_schema()`, `upsert_speakers(...)`, `insert_lines(...)`, `get_lines(...)`, `get_pending_synth_groups(...)`, `mark_dedup_done(...)`, `mark_line_failed(...)`, `get_status_summary()`, `start_run(...)`, `finish_run(...)`

- [ ] **Step 1: Install missing dev/runtime packages (`rubymarshal`, `pytest`) and create `pyproject.toml` + `.gitignore`**

Run:
```powershell
python -m pip install rubymarshal pytest pytest-asyncio
```

Create `.gitignore`:
```gitignore
__pycache__/
*.pyc
.pytest_cache/
*.egg-info/
workspaces/
tools/lynxshu/
tools/uuksu/
.cloud_state.json
```

Create `pyproject.toml`:
```toml
[build-system]
requires = ["setuptools>=68.0"]
build-backend = "setuptools.build_meta"

[project]
name = "rpgmaker-voice"
version = "0.1.0"
description = "Formulaic AI voice-acting pipeline for RPG Maker games using Colab + Irodori-TTS v5"
requires-python = ">=3.11"
dependencies = [
    "click>=8.1",
    "httpx>=0.27",
    "pydantic>=2.6",
    "rubymarshal>=1.2",
]

[project.scripts]
rpgv = "rpgv.cli:main"

[tool.setuptools.packages.find]
include = ["rpgv*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 2: Write the failing test `tests/test_db.py`**

```python
from pathlib import Path
from rpgv.config import WorkspaceConfig, save_workspace_config, load_workspace_config
from rpgv.db import ProjectDB


def test_workspace_config_roundtrip(tmp_path: Path):
    cfg = WorkspaceConfig(
        slug="demo",
        game_dir=str(tmp_path / "game"),
        engine="mv",
        data_dir=str(tmp_path / "game" / "www" / "data"),
        actor_name_overrides={"1": "ルカ"},
    )
    p = tmp_path / "workspace.json"
    save_workspace_config(cfg, p)
    loaded = load_workspace_config(p)
    assert loaded.slug == "demo"
    assert loaded.actor_name_overrides["1"] == "ルカ"


def test_db_schema_dedup_and_status(tmp_path: Path):
    db = ProjectDB(tmp_path / "project.db")
    db.init_schema()
    db.upsert_speaker("alice", "アリス", face_key="Actor1:0", enabled=True)
    db.upsert_speaker("narrator", "Narrator", enabled=False)

    db.insert_lines([
        {
            "loc_key": "map:001:ev:1:pg:0:idx:0",
            "source_file": "Map001.json",
            "map_id": 1,
            "event_id": 1,
            "page_index": 0,
            "cmd_index": 0,
            "face_name": "Actor1",
            "face_index": 0,
            "raw_speaker": "アリス",
            "raw_text": "こんにちは！",
            "clean_text": "こんにちは！",
            "text_hash": "1111222233334444",
            "speaker_id": "alice",
            "jp_text": "こんにちは！",
            "jp_source": "native",
            "style_caption": "明るく",
            "tts_text": "こんにちは！",
            "dedup_key": "dedup_aaa",
            "status": "prepared",
        },
        {
            "loc_key": "map:001:ev:2:pg:0:idx:0",
            "source_file": "Map001.json",
            "map_id": 1,
            "event_id": 2,
            "page_index": 0,
            "cmd_index": 0,
            "face_name": "Actor1",
            "face_index": 0,
            "raw_speaker": "アリス",
            "raw_text": "こんにちは！",
            "clean_text": "こんにちは！",
            "text_hash": "1111222233334444",
            "speaker_id": "alice",
            "jp_text": "こんにちは！",
            "jp_source": "native",
            "style_caption": "明るく",
            "tts_text": "こんにちは！",
            "dedup_key": "dedup_aaa",
            "status": "prepared",
        },
    ])

    groups = db.get_pending_synth_groups()
    assert len(groups) == 1
    assert groups[0]["dedup_key"] == "dedup_aaa"

    updated = db.mark_dedup_done("dedup_aaa", "alice/dedup_aaa.ogg", 1420, "v5-Small-MF")
    assert updated == 2
    summary = db.get_status_summary()
    assert summary["by_status"]["done"] == 2
    assert summary["unique_done"] == 1
```

- [ ] **Step 3: Run test to verify it fails**

Run: `Set-Location <repo_root>; pytest tests/test_db.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'rpgv'`

- [ ] **Step 4: Implement `rpgv/__init__.py`, `rpgv/config.py`, and `rpgv/db.py`**

Implement `rpgv/config.py` with Pydantic v2 models (`WorkspaceConfig`, `CloudState`, `CastEntry`, `ROOT_DIR`, `WORKSPACES_DIR`, `workspace_dir(slug)`, `save_workspace_config`, `load_workspace_config`) and `rpgv/db.py` implementing the exact 3-table schema from Spec Section 4 (`speakers`, `lines`, `runs`) with WAL journal mode and clean transaction helpers. Install package editable: `python -m pip install --no-build-isolation --no-deps -e <repo_root>`.

- [ ] **Step 5: Run test to verify it passes and commit**

Run: `Set-Location <repo_root>; pytest tests/test_db.py -v`
Expected: PASS (2/2)

```powershell
git add pyproject.toml .gitignore rpgv/ tests/test_db.py
git commit -m "feat: scaffold rpgv package, workspace config, and SQLite state machine"
```

---

### Task 2: Engine Detection & Decrypter Router

**Files:**
- Create: `rpgv\detect.py`
- Test: `tests\test_detect.py`

**Interfaces:**
- Consumes: `WorkspaceConfig`
- Produces:
  - `GameDetection(BaseModel)` with `engine: Literal["mz", "mv", "vxace", "vx", "xp"]`, `root_dir: Path`, `data_dir: Path | None`, `audio_dir: Path | None`, `encrypted: bool`, `archive_path: Path | None`, `mtool_json: Path | None`
  - `detect_game(game_dir: Path) -> GameDetection`
  - `decrypt_if_needed(detection: GameDetection, decrypted_dir: Path, tools_dir: Path) -> Path` (returns resolved readable `data_dir`, dispatching to `LynxShu/RPGMakerDecrypter` for MV/MZ or `uuksu/RPGMakerDecrypter` for XP/VX/VX Ace when archives/encrypted assets block reading `Data`)

- [ ] **Step 1: Write the failing test `tests/test_detect.py`**

```python
from pathlib import Path
import json
from rpgv.detect import detect_game


def test_detect_mv(tmp_path: Path):
    (tmp_path / "www" / "data").mkdir(parents=True)
    (tmp_path / "www" / "js").mkdir(parents=True)
    (tmp_path / "www" / "audio").mkdir(parents=True)
    (tmp_path / "www" / "data" / "System.json").write_text(json.dumps({"gameTitle": "Test"}), encoding="utf-8")
    (tmp_path / "www" / "js" / "rpg_core.js").write_text("// mv", encoding="utf-8")
    det = detect_game(tmp_path)
    assert det.engine == "mv"
    assert det.encrypted is False
    assert det.data_dir == tmp_path / "www" / "data"


def test_detect_mz(tmp_path: Path):
    (tmp_path / "data").mkdir(parents=True)
    (tmp_path / "js").mkdir(parents=True)
    (tmp_path / "data" / "System.json").write_text(json.dumps({"advanced": {}}), encoding="utf-8")
    (tmp_path / "js" / "rmmz_core.js").write_text("// mz", encoding="utf-8")
    det = detect_game(tmp_path)
    assert det.engine == "mz"
    assert det.data_dir == tmp_path / "data"


def test_detect_vxace_unpacked_with_mtool(tmp_path: Path):
    (tmp_path / "Data" / "Map").mkdir(parents=True)
    (tmp_path / "Audio").mkdir(parents=True)
    (tmp_path / "Data" / "Map" / "Map001.rvdata2").write_bytes(b"\x04\x08")
    (tmp_path / "demo_translated.json").write_text("{}", encoding="utf-8")
    det = detect_game(tmp_path)
    assert det.engine == "vxace"
    assert det.encrypted is False
    assert det.mtool_json == tmp_path / "demo_translated.json"


def test_detect_vxace_encrypted_archive(tmp_path: Path):
    (tmp_path / "Game.rgss3a").write_bytes(b"RGSSAD\x00\x03")
    det = detect_game(tmp_path)
    assert det.engine == "vxace"
    assert det.encrypted is True
    assert det.archive_path == tmp_path / "Game.rgss3a"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_detect.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `rpgv/detect.py`**

Implement `detect_game()` handling MV (`www/data` or `data` + `rpg_core.js`), MZ (`rmmz_core.js` or `System.json.advanced`), VX Ace (`.rvdata2` or `.rgss3a`), VX (`.rvdata` or `.rgss2a`), XP (`.rxdata` or `.rgssad`), auto-detecting `*_translated.json` (largest match if multiple), and `decrypt_if_needed()` locating/invoking `tools/lynxshu` CLI (`decode-dir`) or `tools/uuksu` CLI (`RPGMakerDecrypter.exe`) with clear install instructions if binary is missing.

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `pytest tests/test_detect.py -v`
Expected: PASS (4/4)

```powershell
git add rpgv/detect.py tests/test_detect.py
git commit -m "feat: add RPG Maker engine detector and decrypter router"
```

---

### Task 3: Cross-Language Normalization, Hash & MV/MZ + RGSS Extractors

**Files:**
- Create: `rpgv\extract\__init__.py`
- Create: `rpgv\extract\common.py`
- Create: `rpgv\extract\mv_mz.py`
- Create: `rpgv\extract\rgss.py`
- Test: `tests\test_extract.py`

**Interfaces:**
- Produces:
  - `ExtractedLine(BaseModel)` with `loc_key`, `source_file`, `map_id`, `event_id`, `page_index`, `cmd_index`, `face_name`, `face_index`, `raw_speaker`, `raw_text`, `clean_text`, `text_hash`, `skip_reason`
  - `fnv1a_djb2_hash(text: str) -> str` (16-char lowercase hex: 8-char FNV-1a-32 + 8-char DJB2-32 over UTF-8 bytes of normalized text)
  - `clean_rpg_text(raw: str, actor_names: dict[int, str]) -> tuple[str, str, str | None]` -> `(clean_text, inline_speaker, skip_reason)`
  - `extract_mv_mz(data_dir: Path, include_troops: bool = False, actor_overrides: dict[str, str] | None = None) -> tuple[list[ExtractedLine], dict[int, str]]`
  - `extract_rgss(data_dir: Path, include_troops: bool = False, actor_overrides: dict[str, str] | None = None) -> tuple[list[ExtractedLine], dict[int, str]]`

- [ ] **Step 1: Write the failing test `tests/test_extract.py`**

```python
import json
from pathlib import Path
from rubymarshal.classes import RubyObject
from rubymarshal.writer import write as marshal_write
from rpgv.extract.common import clean_rpg_text, fnv1a_djb2_hash, normalize_for_hash
from rpgv.extract.mv_mz import extract_mv_mz
from rpgv.extract.rgss import extract_rgss


def test_clean_text_and_hash_deterministic():
    clean, spk, skip = clean_rpg_text(r"\C[2]\n<Alice>\N[1]さん、こんにちは！\.", {1: "ルカ"})
    assert spk == "Alice"
    assert clean == "ルカさん、こんにちは！"
    assert skip is None
    h1 = fnv1a_djb2_hash(clean)
    h2 = fnv1a_djb2_hash("  ルカさん、こんにちは！ \n")
    assert len(h1) == 16
    assert h1 == h2


def test_skip_punctuation_only():
    _, _, skip = clean_rpg_text("……！？", {})
    assert skip == "punctuation_only"


def test_extract_mv_groups_101_and_401(tmp_path: Path):
    (tmp_path / "Actors.json").write_text(json.dumps([None, {"id": 1, "name": "Luka"}]), encoding="utf-8")
    map1 = {
        "events": [
            None,
            {
                "id": 3,
                "pages": [
                    {
                        "list": [
                            {"code": 101, "parameters": ["SlimeFace", 2, 0, 2]},
                            {"code": 401, "parameters": ["Slime"]},
                            {"code": 401, "parameters": ['"No! Stop!"']},
                            {"code": 0, "parameters": []},
                        ]
                    }
                ],
            },
        ]
    }
    (tmp_path / "Map001.json").write_text(json.dumps(map1), encoding="utf-8")
    (tmp_path / "CommonEvents.json").write_text(json.dumps([None]), encoding="utf-8")
    lines, actors = extract_mv_mz(tmp_path)
    assert actors[1] == "Luka"
    assert len(lines) == 1
    assert lines[0].loc_key == "map:001:ev:3:pg:0:idx:0"
    assert lines[0].face_name == "SlimeFace"
    assert lines[0].face_index == 2
    assert "No! Stop!" in lines[0].raw_text


def test_extract_rgss_nested_map_dir(tmp_path: Path):
    (tmp_path / "Map").mkdir()
    cmd101 = RubyObject("RPG::EventCommand", {"@code": 101, "@indent": 0, "@parameters": ["Actor1", 0, 0, 2]})
    cmd401 = RubyObject("RPG::EventCommand", {"@code": 401, "@indent": 0, "@parameters": ["「やめて……！」"]})
    page = RubyObject("RPG::Event::Page", {"@list": [cmd101, cmd401]})
    ev = RubyObject("RPG::Event", {"@id": 5, "@pages": [page]})
    rmap = RubyObject("RPG::Map", {"@events": {5: ev}})
    with (tmp_path / "Map" / "Map002.rvdata2").open("wb") as f:
        marshal_write(f, rmap)

    lines, _ = extract_rgss(tmp_path)
    assert len(lines) == 1
    assert lines[0].loc_key == "map:002:ev:5:pg:0:idx:0"
    assert lines[0].clean_text == "「やめて……！」"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_extract.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `common.py`, `mv_mz.py`, and `rgss.py`**

Key implementation details:
- `common.py`:
  - `normalize_for_hash(text)`: strip RPG Maker control codes, collapse all whitespace runs to single space, strip leading/trailing whitespace.
  - `fnv1a_djb2_hash(text)`:
    - Encode `normalize_for_hash(text)` to UTF-8 bytes.
    - `fnv = 0x811C9DC5`; for `b` in bytes: `fnv = ((fnv ^ b) * 0x01000193) & 0xFFFFFFFF`.
    - `djb = 5381`; for `b` in bytes: `djb = (((djb << 5) + djb) + b) & 0xFFFFFFFF`.
    - Return `f"{fnv:08x}{djb:08x}"`.
  - Group contiguous `101` + `401...` commands cleanly via a shared `extract_command_list()` helper so MV/MZ and RGSS never drift.
- `rgss.py`:
  - Use `rubymarshal.reader.loads` with `registry` tolerant loader (`UserDef` / `RubyObject` fallback for unknown classes such as `Table`, `Tone`, `Color`, `DataEx`), decoding byte strings as UTF-8 with CP932 fallback.
  - Recursively scan `Map*.rvdata2` / `.rvdata` / `.rxdata` across `data_dir` and nested subdirectories (`Map/`, `Map2/`), parsing `map_id` from filename digits `Map(\d+)`.

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `pytest tests/test_extract.py -v`
Expected: PASS (4/4)

```powershell
git add rpgv/extract/ tests/test_extract.py
git commit -m "feat: add MV/MZ and tolerant RGSS Ruby Marshal extractors with cross-language hash"
```

---

### Task 4: Speaker Clustering, Dual-Track JP Resolver & AI Chunk Pipeline

**Files:**
- Create: `rpgv\script\__init__.py`
- Create: `rpgv\script\speaker.py`
- Create: `rpgv\script\jp_resolver.py`
- Create: `rpgv\script\chunks.py`
- Test: `tests\test_script.py`

**Interfaces:**
- Consumes: `ProjectDB`, `ExtractedLine`, `fnv1a_djb2_hash`
- Produces:
  - `detect_speaker_from_line(raw_speaker, raw_text, face_name, face_index) -> tuple[str, str, str]` -> `(speaker_id, display_name, stripped_body_text)`
  - `build_cast_file(db: ProjectDB, cast_path: Path) -> int`
  - `resolve_japanese(db: ProjectDB, mtool_json: Path | None = None, jp_mirror_lines: dict[str, ExtractedLine] | None = None) -> dict[str, int]`
  - `validate_irodori_tags(text: str) -> list[str]` (returns list of validation error strings; empty = valid)
  - `export_ai_chunks(db: ProjectDB, out_dir: Path, chunk_size: int = 60, only_missing_jp: bool = False) -> list[Path]`
  - `import_ai_chunks(db: ProjectDB, in_dir: Path) -> dict[str, int]`
  - `compute_dedup_key(speaker_id: str, tts_text: str, style_caption: str) -> str`

- [ ] **Step 1: Write the failing test `tests/test_script.py`**

```python
import json
from pathlib import Path
from rpgv.db import ProjectDB
from rpgv.script.speaker import detect_speaker_from_line
from rpgv.script.jp_resolver import is_japanese_text, resolve_japanese
from rpgv.script.chunks import validate_irodori_tags, export_ai_chunks, import_ai_chunks


def test_speaker_detection_patterns():
    sid, name, body = detect_speaker_from_line("", 'Slime\n"No! Stop!"', "", 0)
    assert sid == "slime"
    assert name == "Slime"
    assert body == '"No! Stop!"'

    sid2, name2, body2 = detect_speaker_from_line("", "【アリス】\n「行くわよ！」", "Actor1", 0)
    assert name2 == "アリス"
    assert body2 == "「行くわよ！」"

    sid3, _, _ = detect_speaker_from_line("", "何でもない会話", "Monster_02", 3)
    assert sid3.startswith("face_")


def test_irodori_tag_validation():
    assert validate_irodori_tags("[soft breathy giggle]ねえ、<whisper>秘密だよ</whisper>。") == []
    assert validate_irodori_tags("<whisper>unclosed") != []
    assert validate_irodori_tags("<invalid>bad</invalid>") != []


def test_mtool_reverse_lookup_and_chunk_roundtrip(tmp_path: Path):
    db = ProjectDB(tmp_path / "project.db")
    db.init_schema()
    db.upsert_speaker("alice", "アリス", enabled=True)
    db.insert_lines([
        {
            "loc_key": "map:001:ev:1:pg:0:idx:0",
            "source_file": "Map001.rvdata2",
            "map_id": 1, "event_id": 1, "page_index": 0, "cmd_index": 0,
            "face_name": "Alice", "face_index": 0, "raw_speaker": "アリス",
            "raw_text": "这是自由拥抱。", "clean_text": "这是自由拥抱。",
            "text_hash": "aaaabbbbccccdddd", "speaker_id": "alice", "status": "pending",
        },
        {
            "loc_key": "map:001:ev:1:pg:0:idx:2",
            "source_file": "Map001.rvdata2",
            "map_id": 1, "event_id": 1, "page_index": 0, "cmd_index": 2,
            "face_name": "Alice", "face_index": 0, "raw_speaker": "アリス",
            "raw_text": "No! Stop!", "clean_text": "No! Stop!",
            "text_hash": "1111222233334444", "speaker_id": "alice", "status": "pending",
        },
    ])

    mtool = tmp_path / "test_translated.json"
    mtool.write_text(json.dumps({"これはフリーハグです。": "这是自由拥抱。"}, ensure_ascii=False), encoding="utf-8")

    stats = resolve_japanese(db, mtool_json=mtool)
    assert stats["reverse_dict"] == 1
    assert stats["unresolved"] == 1
    assert is_japanese_text("これはフリーハグです。") is True
    assert is_japanese_text("这是自由拥抱。") is False

    chunks_in = tmp_path / "chunks_in"
    chunks_out = tmp_path / "chunks_out"
    chunks_out.mkdir()
    files = export_ai_chunks(db, chunks_in, chunk_size=10, only_missing_jp=True)
    assert len(files) == 1

    rows = [json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    rows[0]["jp_text"] = "やめてっ！"
    rows[0]["style_caption"] = "焦って必死に叫ぶ"
    rows[0]["tts_text"] = "<forceful>やめてっ！</forceful>"
    (chunks_out / "chunk_0001.jsonl").write_text(json.dumps(rows[0], ensure_ascii=False) + "\n", encoding="utf-8")

    imp = import_ai_chunks(db, chunks_out)
    assert imp["imported"] == 1
    assert imp["errors"] == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_script.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `speaker.py`, `jp_resolver.py`, and `chunks.py`**

Implement:
- `speaker.py`: priority-ordered speaker extractor + slug sanitizer + `build_cast_file()` outputting sorted `cast/cast.json` (by line count descending, with sample line picked from clean text).
- `jp_resolver.py`: Kana ratio detector (`is_japanese_text`), streaming/efficient MTool JSON reverse-dictionary builder (full text match + per-line fallback match), `--jp-source` exact `loc_key` aligner, updating `jp_text`, `jp_source`, `alt_text_hash`, and promoting native/resolved lines with `tts_text = jp_text`, `dedup_key`, `status='prepared'` (still exportable for optional style-tag enrichment).
- `chunks.py`: Exports JSONL with `prev_context`/`next_context` (2 lines), strict Irodori v5 tag validator (`<whisper>`, `<emphasis>`, `<soft>`, `<fast>`, `<slow>`, `<stress>`, `<forceful>` balance check + reject RPG control codes `\C[`/`\V[`), and atomic DB import.

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `pytest tests/test_script.py -v`
Expected: PASS (3/3)

```powershell
git add rpgv/script/ tests/test_script.py
git commit -m "feat: add speaker clustering, MTool/JP reverse resolver, and AI chunk pipeline"
```

---

### Task 5: Local Audio Post-Processing & Async TTS Client (with `--dry-run`)

**Files:**
- Create: `rpgv\cloud\__init__.py`
- Create: `rpgv\cloud\audio_post.py`
- Create: `rpgv\cloud\tts_client.py`
- Test: `tests\test_cloud.py`

**Interfaces:**
- Consumes: `ProjectDB`, `CloudState`
- Produces:
  - `process_wav_to_ogg(in_wav: Path, out_ogg: Path, also_m4a: bool = False) -> tuple[int, float]` -> `(duration_ms, max_volume_db)`
  - `generate_mock_ogg(out_ogg: Path, duration_sec: float = 0.4, also_m4a: bool = False) -> int`
  - `check_audio_quality(tts_text: str, duration_ms: int, max_volume_db: float) -> str | None` (returns failure reason or `None`)
  - `IrodoriTTSClient(base_url: str, api_key: str, timeout: float = 180.0)` with async methods `health()`, `upload_voice(voice_id, wav_path)`, `synthesize(text, voice, voice_caption, style_caption, seed) -> bytes`
  - `run_cast_generation(...)` and `run_batch_synthesis(db, workspace_dir, client_or_none, dry_run=False, concurrency=4, limit=None, speaker_filter=None, file_filter=None, also_m4a=False)`

- [ ] **Step 1: Write the failing test `tests/test_cloud.py`**

```python
from pathlib import Path
import asyncio
import httpx
from rpgv.cloud.audio_post import generate_mock_ogg, check_audio_quality, probe_audio_stats
from rpgv.cloud.tts_client import IrodoriTTSClient, run_batch_synthesis
from rpgv.db import ProjectDB


def test_mock_ogg_and_quality_gate(tmp_path: Path):
    ogg = tmp_path / "sample.ogg"
    dur_ms = generate_mock_ogg(ogg, duration_sec=0.5)
    assert ogg.exists()
    assert 350 <= dur_ms <= 650
    probed_ms, max_db = probe_audio_stats(ogg)
    assert 350 <= probed_ms <= 650
    assert max_db > -45.0
    assert check_audio_quality("こんにちは", 800, -16.0) is None
    assert check_audio_quality("こんにちは", 800, -60.0) == "near_silence"
    assert check_audio_quality("こんにちは", 25000, -16.0) == "duration_too_long"


def test_dry_run_batch_synthesis(tmp_path: Path):
    db = ProjectDB(tmp_path / "project.db")
    db.init_schema()
    db.upsert_speaker("alice", "アリス", enabled=True)
    db.insert_lines([
        {
            "loc_key": "map:001:ev:1:pg:0:idx:0",
            "source_file": "Map001.json",
            "map_id": 1, "event_id": 1, "page_index": 0, "cmd_index": 0,
            "face_name": "", "face_index": 0, "raw_speaker": "アリス",
            "raw_text": "こんにちは！", "clean_text": "こんにちは！",
            "text_hash": "1111222233334444", "speaker_id": "alice",
            "jp_text": "こんにちは！", "jp_source": "native",
            "style_caption": "明るく", "tts_text": "こんにちは！",
            "dedup_key": "deadbeef00001111", "status": "prepared",
        }
    ])
    stats = asyncio.run(run_batch_synthesis(db, tmp_path, client=None, dry_run=True))
    assert stats["succeeded"] == 1
    assert (tmp_path / "audio" / "alice" / "deadbeef00001111.ogg").exists()


def test_tts_client_payload_and_auth():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["auth"] = request.headers.get("authorization")
        captured["path"] = request.url.path
        captured["body"] = request.read().decode("utf-8")
        return httpx.Response(200, content=b"RIFFmockwav")

    async def _go():
        transport = httpx.MockTransport(handler)
        async with IrodoriTTSClient("https://demo.trycloudflare.com", "secret-tok", transport=transport) as c:
            data = await c.synthesize(
                text="こんにちは",
                voice="alice",
                style_caption="優しく",
                seed=42,
            )
            assert data == b"RIFFmockwav"

    asyncio.run(_go())
    assert captured["auth"] == "Bearer secret-tok"
    assert captured["path"] == "/v1/audio/speech"
    assert '"style_caption": "優しく"' in captured["body"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_cloud.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `audio_post.py` and `tts_client.py`**

Implement:
- `audio_post.py`: invokes local `ffmpeg` (`shutil.which("ffmpeg")`) for `silenceremove` + `loudnorm=I=-16:TP=-1.5:LRA=11` + `libvorbis -q:a 5 -ar 44100 -ac 1` (and optional `aac` `.m4a`), `volumedetect` + `ffprobe` for exact `duration_ms` and `max_volume_db`, atomic `.tmp` -> final rename, and `generate_mock_ogg()` using `ffmpeg -f lavfi -i sine=frequency=520:duration=...`.
- `tts_client.py`: `httpx.AsyncClient(http2=False or auto)` with Bearer token header, `POST /v1/audio/voices` upload (or `PUT` replace if exists), `POST /v1/audio/speech` exact Irodori-TTS-Server schema, quality-gate retry up to 2 times with bumped seed, grouped by `speaker_id` for batch locality, immediate SQLite commits per completed `dedup_key`.

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `pytest tests/test_cloud.py -v`
Expected: PASS (3/3)

```powershell
git add rpgv/cloud/audio_post.py rpgv/cloud/tts_client.py tests/test_cloud.py
git commit -m "feat: add ffmpeg audio post-processor and async Irodori-TTS client with quality gate"
```

---

### Task 6: Colab Remote Scripts & Local Colab Controller

**Files:**
- Create: `colab\cache_models_cpu.py`
- Create: `colab\install_server.py`
- Create: `colab\start_tts_server.py`
- Create: `colab\stop_tts_server.py`
- Create: `rpgv\cloud\colab_ctl.py`
- Test: `tests\test_colab_ctl.py`

**Interfaces:**
- Consumes: `CloudState`, `colab` CLI (`colab new`, `colab drivemount`, `colab exec`, `colab rm`)
- Produces:
  - `cache_models_on_cpu(session: str = "rpgvoice-cpu", keep_session: bool = False) -> None`
  - `start_gpu_server(mode: Literal["cast", "synth", "full"], gpu: str = "L4", session: str = "rpgvoice-gpu", max_batch_size: int = 4) -> CloudState`
  - `stop_gpu_server(session: str = "rpgvoice-gpu") -> None`
  - `load_cloud_state() -> CloudState | None`

- [ ] **Step 1: Write the failing test `tests/test_colab_ctl.py`**

```python
from pathlib import Path
from rpgv.cloud.colab_ctl import parse_server_banner, save_cloud_state, load_cloud_state


def test_parse_server_banner_json():
    stdout = (
        "[1/2] Starting server...\n"
        'RPGV_CLOUD_JSON={"url": "https://abc-123.trycloudflare.com", "api_key": "tok999", "mode": "synth", "checkpoint": "Aratako/Irodori-TTS-v5-Small-MF"}\n'
        "Done.\n"
    )
    info = parse_server_banner(stdout)
    assert info["url"] == "https://abc-123.trycloudflare.com"
    assert info["api_key"] == "tok999"
    assert info["mode"] == "synth"


def test_cloud_state_persistence(tmp_path: Path):
    state_file = tmp_path / ".cloud_state.json"
    from rpgv.config import CloudState
    st = CloudState(session="rpgvoice-gpu", gpu="L4", mode="synth", url="https://x.trycloudflare.com", api_key="k1")
    save_cloud_state(st, state_file)
    loaded = load_cloud_state(state_file)
    assert loaded is not None
    assert loaded.api_key == "k1"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_colab_ctl.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement the 4 Colab remote scripts and `rpgv/cloud/colab_ctl.py`**

Key implementation details:
- `colab/cache_models_cpu.py`: installs `huggingface_hub` + `uv` if needed, sets `HF_HOME=/content/drive/MyDrive/Irodori-TTS/hf_cache`, calls `snapshot_download` for `Aratako/Irodori-TTS-v5-Small`, `Aratako/Irodori-TTS-v5-Small-MF`, `Aratako/Semantic-DACVAE-Japanese-32dim`, clones `Aratako/Irodori-TTS-Server` to `/tmp/Irodori-TTS-Server` and checks `pyproject.toml` / `uv sync --extra cpu --dry-run` (or fast verify) to confirm zero broken pins.
- `colab/install_server.py`: installs `uv`, `cloudflared` (deb package, matching `<colab_reference_dir>`), `ffmpeg`, clones `Aratako/Irodori-TTS-Server` to `/content/Irodori-TTS-Server`, runs `uv sync --extra cu128`.
- `colab/start_tts_server.py`: accepts env/args (`RPGV_MODE=cast|synth|full`, `RPGV_MAX_BATCH=4`), sets `HF_HOME=/content/drive/MyDrive/Irodori-TTS/hf_cache`, `IRODORI_VOICES_DIR=/tmp/tts_work/voices`, `IRODORI_HOST=127.0.0.1`, `IRODORI_PORT=8088`, random 32-hex `IRODORI_API_KEY`, `IRODORI_MODEL_PRECISION=bf16`, `IRODORI_CODEC_PRECISION=fp32`, `IRODORI_PRELOAD=true`, `IRODORI_ALLOW_NO_REF_VOICE=true`, selects `Aratako/Irodori-TTS-v5-Small` (`cast`/`full`) or `Aratako/Irodori-TTS-v5-Small-MF` (`synth`), waits for `/health` and model preload, launches `cloudflared tunnel --protocol http2 --url http://127.0.0.1:8088 --no-autoupdate`, verifies external `GET <url>/health`, and prints `RPGV_CLOUD_JSON={...}`.
- `colab/stop_tts_server.py`: kills `irodori_openai_tts` and `cloudflared`, `shutil.rmtree("/tmp/tts_work", ignore_errors=True)`.
- `rpgv/cloud/colab_ctl.py`: orchestrates `colab new`, `colab drivemount`, `colab exec --timeout 0 -f ...`, parses `RPGV_CLOUD_JSON=...`, saves `.cloud_state.json`, and implements `stop_gpu_server()` calling `stop_tts_server.py` + `colab rm -s <session>`.

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `pytest tests/test_colab_ctl.py -v`
Expected: PASS (2/2)

```powershell
git add colab/ rpgv/cloud/colab_ctl.py tests/test_colab_ctl.py
git commit -m "feat: add Colab CPU model cache, L4 Irodori-TTS-Server tunnel scripts, and controller"
```

---

### Task 7: Non-Destructive Injectors & Game Player Templates (MV/MZ + VX Ace)

**Files:**
- Create: `rpgv\inject\__init__.py`
- Create: `rpgv\inject\manifest.py`
- Create: `rpgv\inject\mv_mz_inject.py`
- Create: `rpgv\inject\vxace_inject.py`
- Create: `templates\RPGVoicePlayer.js`
- Create: `templates\RPGVoicePlayer.rb`
- Test: `tests\test_inject.py`

**Interfaces:**
- Consumes: `ProjectDB`, `WorkspaceConfig`, `fnv1a_djb2_hash`
- Produces:
  - `build_manifest(db: ProjectDB, game_slug: str) -> dict`
  - `inject_mv_mz(cfg: WorkspaceConfig, db: ProjectDB, workspace_dir: Path, templates_dir: Path) -> dict`
  - `uninstall_mv_mz(cfg: WorkspaceConfig) -> dict`
  - `inject_vxace(cfg: WorkspaceConfig, db: ProjectDB, workspace_dir: Path, templates_dir: Path) -> dict`
  - `uninstall_vxace(cfg: WorkspaceConfig) -> dict`

- [ ] **Step 1: Write the failing test `tests/test_inject.py`**

Include:
1. **Cross-language hash parity test**: runs Node.js against `templates/RPGVoicePlayer.js`'s `fnv1aDjb2` helper AND verifies identical 16-char hash against Python `fnv1a_djb2_hash` on Japanese, Chinese, English, and RPG control-code strings!
2. **MV/MZ inject & byte-identical uninstall test**: creates fake MV game (`www/js/plugins.js`, `www/data/`, `www/audio/`), injects 1 voice line, checks `plugins.js` syntax via `node --check`, checks `RPGVoicePlayer.js` syntax via `node --check`, runs `uninstall_mv_mz`, asserts `plugins.js` bytes identical to original and `audio/voice` removed!
3. **VX Ace inject, Marshal round-trip & byte-identical uninstall test**: creates real Marshal `Data/Scripts.rvdata2` with `[ [1, "Vocab", zlib], [99, "Main", zlib] ]`, injects `RPGVoicePlayer.rb`, re-parses `Scripts.rvdata2` asserting `RPGVoicePlayer` sits right before `Main` and `Vocab`/`Main` bytes are unchanged, runs `uninstall_vxace`, asserts `Scripts.rvdata2` bytes identical to original!

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_inject.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `manifest.py`, `RPGVoicePlayer.js`, `RPGVoicePlayer.rb`, `mv_mz_inject.py`, and `vxace_inject.py`**

Key implementation details:
- `templates/RPGVoicePlayer.js`:
  - Compatible with both MV (`www/` or root) and MZ (`Utils.RPGMAKER_NAME`).
  - Independent `WebAudio` voice player (`_rpgvVoiceAudio`), zero interference with BGM/BGS/ME/SE.
  - Hooks `Game_Interpreter.prototype.setup`, `command117` (tags child interpreter `common:NNN`), `command101` (records `$gameTemp._rpgvPendingLocKey`), `Window_Message.prototype.startMessage` (looks up `by_loc[locKey] || by_hash[hash]`), `Window_Message.prototype.terminateMessage` (stops previous voice cleanly).
  - Hotkeys: `F7` mute toggle, `F8` cycle volume (100/75/50/25%).
  - Exposes `globalThis.__RPGV_TEST__` helper when loaded in Node so pytest directly validates JS hash parity!
- `templates/RPGVoicePlayer.rb`:
  - Pure RGSS3 Ruby 1.9.2, zero stdlib/DLL dependencies.
  - Embedded flat JSON parser reading `Data/voice_manifest.json` (`by_loc` & `by_hash`).
  - Identical `normalize_text` + `fnv1a_djb2` over `.bytes` (`& 0xffffffff`).
  - Hooks `Game_Interpreter#setup`, `command_117`, `setup_reserved_common_event`, `command_101`; plays via `Audio.se_play("Audio/Voice/#{rel}", vol, 100)` with configurable `Audio.se_stop` before voice; `Scene_Base#update` handles `F7`/`F8`.
- `vxace_inject.py`:
  - Strictly preserves original `Data/Scripts.rvdata2` as `Data/Scripts.rvdata2.rpgv.bak` (only on first inject, never overwrites existing `.bak`).
  - Performs round-trip Marshal verification before committing `Scripts.rvdata2`.

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `pytest tests/test_inject.py -v`
Expected: PASS (all tests including Node.js syntax + hash parity + Marshal round-trip + byte-identical uninstall)

```powershell
git add rpgv/inject/ templates/ tests/test_inject.py
git commit -m "feat: add non-destructive MV/MZ and VX Ace voice injectors with backup and rollback"
```

---

### Task 8: Unified CLI (`rpgv`) & Antigravity Formulaic Skill (`rpgmaker-voice`)

**Files:**
- Create: `rpgv\cli.py`
- Create: `rpgv\__main__.py`
- Create: `~/.agents/skills/rpgmaker-voice/SKILL.md`
- Test: `tests\test_cli.py`

**Interfaces:**
- Consumes: all modules from Tasks 1–7
- Produces: complete CLI `rpgv` (`init`, `extract`, `prepare resolve|export-chunks|import-chunks`, `cast generate|lock`, `cloud cache-models|start|stop|status`, `synth`, `inject`, `uninstall`, `status`) + global skill `rpgmaker-voice`

- [ ] **Step 1: Write the failing test `tests/test_cli.py`**

End-to-end Click `CliRunner` test walking a synthetic MV game through `init` -> `extract` -> `prepare resolve` -> `synth --dry-run` -> `inject` -> `status` -> `uninstall` in one test!

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_cli.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `rpgv/cli.py`, `rpgv/__main__.py`, and `~/.agents/skills/rpgmaker-voice/SKILL.md`**

- [ ] **Step 4: Run full pytest suite to verify everything passes and commit**

Run: `Set-Location <repo_root>; pytest -v`
Expected: PASS (100% of unit & integration tests)

```powershell
git add rpgv/cli.py rpgv/__main__.py tests/test_cli.py
git commit -m "feat: add unified rpgv CLI and end-to-end pipeline integration"
```

---

### Task 9: Four-Phase Progressive Real-Game Verification

**Files:**
- No source code changes unless real-game edge cases surface (fix via TDD + commit if found).
- Produces: verification report with real metrics for all 3 test games.

- [ ] **Step 1 (Phase 1 — 0 GPU): Full extraction & resolution stress test on all 3 test games**
  - `rpgv init "<small_mv_game_dir>" --slug monmusu_master` -> `extract` -> `prepare resolve` -> `status`
  - `rpgv init "<medium_vxace_game_dir>" --slug yongzhan_2022` -> `extract` -> `prepare resolve` -> `status`
  - `rpgv init "<mega_vxace_game_dir>" --slug mq_rpg_306` -> `extract` -> `prepare resolve` -> `status`
  - Verify zero crashes across MV JSON, VX Ace `.rvdata2`, 865-file nested `Data/Map/` + `Data/Map2/`, and measure MTool 53.5MB reverse-lookup hit rate!

- [ ] **Step 2 (Phase 2 — 0 GPU): Local `--dry-run` inject & byte-identical uninstall on MV + VX Ace**
  - Run `rpgv synth monmusu_master --dry-run --limit 10` -> `inject` -> verify `plugins.js` + `voice_manifest.json` + `.ogg` -> `uninstall` -> verify original SHA-256 restored.
  - Run `rpgv synth yongzhan_2022 --dry-run --limit 10` -> `inject` -> verify `Scripts.rvdata2` Marshal round-trip + `voice_manifest.json` + `.ogg` -> `uninstall` -> verify original SHA-256 restored.

- [ ] **Step 3 (Phase 3 — 0 GPU CU): Colab free CPU model caching**
  - Run `rpgv cloud cache-models` (triggers `colab new` CPU + `colab drivemount` + `cache_models_cpu.py`) to cache `Irodori-TTS-v5-Small`, `Irodori-TTS-v5-Small-MF`, and `Semantic-DACVAE-Japanese-32dim` to `MyDrive/Irodori-TTS/hf_cache` and confirm `Irodori-TTS-Server` installs cleanly.

- [ ] **Step 4 (Phase 4 — Short L4 session): Live casting, sample voicing, throughput benchmark, and game injection**
  - Prepare ~20–30 sample lines for `monmusu_master` (AI EN->JP + R18 style/tags) and ~10–15 sample lines for `mq_rpg_306` (MTool reverse-lookup authentic JP + style tags).
  - Start L4 `--mode cast` -> generate & lock character reference voices -> switch `--mode synth` -> synthesize samples -> record real L4 throughput (lines/min & estimated CU / 1,000 lines).
  - Immediately run `rpgv cloud stop` to release L4 GPU!
  - Inject real `.ogg` samples into `monmusu_master` and `mq_rpg_306` (leaving safe `.rpgv.bak` backups) so user can launch both games and listen in-game!
