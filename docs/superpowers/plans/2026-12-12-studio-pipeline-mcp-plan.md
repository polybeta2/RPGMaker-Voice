# RPGMaker-Voice Studio, Interactive Pipeline & MCP Server Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a visual 5-stage human-in-the-loop voice-acting Web Studio (`web/` React + Vite + TypeScript + Tailwind), a local Starlette/Uvicorn REST + SSE server (`rpgv/server/`), a visual face/portrait extractor + dual-mode VLM/LLM character analyzer (`rpgv/assets/`, `rpgv/ai/`), and a lightweight 11-tool stdio MCP server (`rpgv/mcp_server.py`) all sharing `rpgv` as the single source of truth.

**Architecture:** All state mutations, SQLite WAL queries, portrait cropping, AI analysis, Colab lifecycle control, batch synthesis, and game injection live in `rpgv/`. Three thin frontends—CLI (`rpgv/cli.py`), Web Studio (`rpgv/server/` + `web/`), and MCP (`rpgv/mcp_server.py`)—call the exact same service layer and synchronize live via a `meta.data_rev` monotonic counter polled every 500ms by the SSE hub.

**Tech Stack:** Python 3.14 (`click`, `pydantic`, `httpx`, `rubymarshal`, `Pillow`, `starlette`, `uvicorn`, `mcp` / `FastMCP`, `pytest`), Node.js v24 (`React 19`, `Vite 6`, `TypeScript 5`, `Tailwind CSS 4`, `lucide-react`).

**Spec:** `docs/superpowers/specs/2026-12-12-studio-pipeline-mcp-design.md`

## Global Constraints

- **Zero R18 data on Google Drive**: Dialogue scripts, portraits, cast WAVs, and generated voice clips remain strictly on local disk (`workspaces/`) and Colab ephemeral `/tmp/tts_work`.
- **Read-only game data**: `Map*.json`, `Map*.rvdata2`, `CommonEvents.*`, and encrypted image archives are never modified; only `inject` writes into the game dir and never overwrites an existing `.rpgv.bak`.
- **Always stop Colab GPU billing**: Automated batch synthesis wraps execution in `try/finally` calling `stop_gpu_server()` when `auto_stop_cloud=True` (default), and the Web UI exposes a persistent Stop GPU button in the top bar.
- **Strict Irodori-TTS v5 tag grammar**: Every `tts_text` update (UI, API, CLI, MCP) must pass `validate_irodori_tags()` — only balanced `<whisper>`, `<emphasis>`, `<soft>`, `<fast>`, `<slow>`, `<stress>`, `<forceful>`, English `[...]` cues, zero leftover RPG Maker control codes.
- **Secret hygiene**: `.env` holds `HF_TOKEN` and `RPGV_LLM_*` credentials; no API response, log, or MCP payload may return plaintext secret values.
- **Backward compatibility**: All 22 existing `pytest` tests and all existing `rpgv` CLI commands must continue passing unchanged; existing workspaces (`monmusu_master`, `yongzhan_2022`, `mq_rpg_306`) must migrate idempotently without data loss.
- **Local bind security**: Web Studio binds `127.0.0.1` by default, media serving is strictly jailed inside `workspaces/<slug>/`, and SQLite uses `WAL` + `busy_timeout=5000`.

---

## File Structure Map

| File | Action | Responsibility |
| --- | --- | --- |
| `rpgv/config.py` | Modify | Extend `CastEntry` with optional analysis/portrait fields; add `WEB_DIST_DIR`. |
| `rpgv/db.py` | Modify | Add `busy_timeout=5000`, `meta` table, idempotent migrations (`role_tier`, `persona_summary`, `ai_reason`, `portrait_path`, `portraits_json`, `analysis_status`, `picture_name`), `data_rev`, `merge_speakers`, `query_lines`, `patch_lines`, `bulk_update_speakers`. |
| `rpgv/script/speaker.py` | Modify | Sync extended `CastEntry` fields between `speakers` table and `cast/cast.json`. |
| `rpgv/pipeline.py` | Create | Shared high-level orchestration (`list_workspaces`, `unpack_workspace`, `prepare_ready_from_jp`, `lock_speaker_candidate`, `lock_custom_ref_audio`, `get_workspace_overview`). |
| `rpgv/extract/common.py` | Modify | Track `231` Show Picture / `235` Erase Picture in `extract_command_list()` and populate `ExtractedLine.picture_name`. |
| `rpgv/assets/__init__.py` | Create | Package init. |
| `rpgv/assets/portraits.py` | Create | MV/MZ `.rpgmvp`/`.png_` XOR decoder, 4×2 face cropper, `231` portrait heuristic filter/ranker, `extract_workspace_assets()`. |
| `rpgv/ai/__init__.py` | Create | Package init. |
| `rpgv/ai/provider.py` | Create | `.env` LLM config load/save/mask, `httpx` multimodal client (`openai_compat` & `gemini`), `test_llm_connection()`. |
| `rpgv/ai/dossier.py` | Create | Diverse 8–15 sample line picker, rule-based NPC pre-screener, `export_character_dossier()`, `apply_character_analyses()`. |
| `rpgv/ai/analyzer.py` | Create | Concurrent VLM/LLM character analysis runner (`analyze_speakers_with_llm()`). |
| `rpgv/ai/scripter.py` | Create | Enabled-speaker scoped `translate_missing` & `annotate_style` runner (`script_lines_with_llm()`). |
| `rpgv/cloud/tts_client.py` | Modify | Add `force` to `run_cast_generation()`; add `cancel_event` and `on_item_done` to `run_batch_synthesis()`. |
| `rpgv/cli.py` | Modify | Add `ui`, `mcp`, `assets extract`, `analyze`, `prepare ready`, `cast merge` commands; store `picture_name` during `extract`. |
| `rpgv/server/__init__.py` | Create | Package init. |
| `rpgv/server/events.py` | Create | `EventHub` SSE pub/sub + 500ms `data_rev` workspace watcher. |
| `rpgv/server/jobs.py` | Create | Async `JobManager` with progress, rate/ETA, ring logs, cancellation, and `try/finally` Colab auto-stop. |
| `rpgv/server/routes.py` | Create | Starlette REST + SSE + workspace-jailed media routes. |
| `rpgv/server/app.py` | Create | Starlette app factory + SPA static hosting + `run_studio_server()`. |
| `rpgv/mcp_server.py` | Create | `FastMCP("rpgmaker-voice")` stdio server with 11 cohesive tools. |
| `web/*` | Create | React 19 + Vite 6 + TypeScript + Tailwind 4 Web Studio (`Unpack`, `Analyze`, `CastRoster`, `Audition`, `SynthInject` + shared shell/modals). |
| `pyproject.toml`, `.gitignore`, `GEMINI.md` | Modify | Add dependencies (`pillow`, `starlette`, `uvicorn`, `mcp`), ignore `web/node_modules/` & `web/dist/`, document Studio & MCP. |
| `tests/test_pipeline_db.py` | Create | Tests for DB migration, `data_rev`, `merge_speakers`, `prepare_ready_from_jp`, `bulk_update_speakers`. |
| `tests/test_portraits.py` | Create | Tests for MV/MZ XOR decryption, 4×2 face crop, `231` extraction, heuristic portrait filtering. |
| `tests/test_ai_dual_mode.py` | Create | Tests for dossier sampling, rule pre-screen, mocked OpenAI/Gemini analyzer, scripter tag validation. |
| `tests/test_server_api.py` | Create | Starlette TestClient tests for REST/SSE/jobs/media/secret masking. |
| `tests/test_mcp_server.py` | Create | End-to-end tests for all 11 MCP tools. |

---

### Task 1: Core DB Migrations, `data_rev`, `CastEntry` Extensions & Pipeline Service

**Files:**
- Modify: `rpgv/config.py:13-71`
- Modify: `rpgv/db.py:11-421`
- Modify: `rpgv/script/speaker.py:147-207`
- Create: `rpgv/pipeline.py`
- Test: `tests/test_pipeline_db.py`

**Interfaces:**
- Consumes: `rpgv/config.py` (`WorkspaceConfig`, `CastEntry`, `WORKSPACES_DIR`, `workspace_dir`), `rpgv/db.py` (`ProjectDB`), `rpgv/script/chunks.py` (`compute_dedup_key`, `validate_irodori_tags`).
- Produces:
  - `CastEntry` fields: `role_tier`, `persona_summary`, `ai_reason`, `portrait_path`, `portraits`, `analysis_status`.
  - `ProjectDB` methods: `get_data_rev() -> int`, `bump_rev() -> int`, `get_meta(key, default="") -> str`, `set_meta(key, value) -> None`, `get_speaker(speaker_id) -> dict | None`, `update_speaker_cast(..., display_name, role_tier, persona_summary, ai_reason, portrait_path, portraits, analysis_status)`, `merge_speakers(source_ids: list[str], target_id: str) -> dict`, `bulk_update_speakers(...) -> int`, `query_lines(...) -> dict`, `patch_lines(updates: list[dict]) -> dict`.
  - `rpgv/pipeline.py`: `list_workspaces() -> list[dict]`, `get_workspace_overview(slug: str) -> dict`, `prepare_ready_from_jp(db: ProjectDB, speaker_filter: str | None = None) -> dict`, `lock_speaker_candidate(ws: Path, db: ProjectDB, speaker_id: str, candidate: int) -> dict`, `lock_custom_ref_audio(ws: Path, db: ProjectDB, speaker_id: str, src_wav: Path, ref_text: str | None = None) -> dict`, `get_speaker_candidates(ws: Path, speaker_id: str) -> list[dict]`.

- [ ] **Step 1: Write failing tests in `tests/test_pipeline_db.py`**

```python
import sqlite3
from pathlib import Path

from rpgv.config import CastEntry, load_cast_entries
from rpgv.db import ProjectDB
from rpgv.pipeline import prepare_ready_from_jp
from rpgv.script.speaker import build_cast_file, sync_cast_file_to_db


def test_idempotent_migration_on_legacy_db(tmp_path: Path):
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE speakers (
            speaker_id TEXT PRIMARY KEY,
            display_name TEXT NOT NULL,
            aliases_json TEXT NOT NULL DEFAULT '[]',
            face_key TEXT,
            voice_caption TEXT NOT NULL DEFAULT '',
            sample_text TEXT NOT NULL DEFAULT '',
            ref_audio_path TEXT,
            ref_text TEXT,
            line_count INTEGER NOT NULL DEFAULT 0,
            enabled INTEGER NOT NULL DEFAULT 1
        );
        CREATE TABLE lines (
            line_id INTEGER PRIMARY KEY AUTOINCREMENT,
            loc_key TEXT NOT NULL UNIQUE,
            source_file TEXT NOT NULL,
            map_id INTEGER,
            event_id INTEGER,
            page_index INTEGER NOT NULL DEFAULT 0,
            cmd_index INTEGER NOT NULL,
            face_name TEXT NOT NULL DEFAULT '',
            face_index INTEGER NOT NULL DEFAULT 0,
            raw_speaker TEXT NOT NULL DEFAULT '',
            raw_text TEXT NOT NULL,
            clean_text TEXT NOT NULL,
            text_hash TEXT NOT NULL,
            alt_text_hash TEXT,
            speaker_id TEXT,
            jp_text TEXT,
            jp_source TEXT,
            style_caption TEXT NOT NULL DEFAULT '',
            tts_text TEXT,
            dedup_key TEXT,
            status TEXT NOT NULL DEFAULT 'pending',
            skip_reason TEXT,
            audio_relpath TEXT,
            duration_ms INTEGER,
            model_used TEXT,
            attempts INTEGER NOT NULL DEFAULT 0,
            error_msg TEXT,
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        );
        INSERT INTO speakers (speaker_id, display_name, line_count, enabled) VALUES ('alice', 'Alice', 2, 1);
        """
    )
    conn.commit()
    conn.close()

    with ProjectDB(db_path) as db:
        db.init_schema()
        db.init_schema()  # second call must stay idempotent
        sp = db.get_speaker("alice")
        assert sp is not None
        assert sp["role_tier"] == "unknown"
        assert sp["analysis_status"] == "pending"
        assert sp["portraits_json"] == "[]"
        rev0 = db.get_data_rev()
        rev1 = db.bump_rev()
        assert rev1 == rev0 + 1


def test_merge_speakers_and_prepare_ready_from_jp(tmp_path: Path):
    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        db.upsert_speaker("face_alice_0", "Actor1:0", enabled=True)
        db.upsert_speaker("villager", "Villager A", enabled=False)
        db.insert_lines([
            {
                "loc_key": "map:001:ev:1:pg:0:idx:0",
                "source_file": "Map001.json",
                "cmd_index": 0,
                "raw_text": "こんにちは",
                "clean_text": "こんにちは",
                "text_hash": "0000000100000001",
                "speaker_id": "alice",
                "jp_text": "こんにちは",
                "jp_source": "native_jp",
                "status": "pending",
            },
            {
                "loc_key": "map:001:ev:1:pg:0:idx:2",
                "source_file": "Map001.json",
                "cmd_index": 2,
                "raw_text": "よろしくね",
                "clean_text": "よろしくね",
                "text_hash": "0000000200000002",
                "speaker_id": "face_alice_0",
                "jp_text": "よろしくね",
                "jp_source": "native_jp",
                "status": "pending",
            },
            {
                "loc_key": "map:001:ev:1:pg:0:idx:4",
                "source_file": "Map001.json",
                "cmd_index": 4,
                "raw_text": "いらっしゃい",
                "clean_text": "いらっしゃい",
                "text_hash": "0000000300000003",
                "speaker_id": "villager",
                "jp_text": "いらっしゃい",
                "jp_source": "native_jp",
                "status": "pending",
            },
        ])
        res = db.merge_speakers(["face_alice_0"], "alice")
        assert res["lines_moved"] == 1
        assert db.get_speaker("face_alice_0") is None
        alice = db.get_speaker("alice")
        assert alice["line_count"] == 2
        assert "Actor1:0" in alice["aliases_json"]

        ready = prepare_ready_from_jp(db)
        assert ready["prepared"] == 2  # villager is disabled, must not be marked ready
        lines = db.get_lines(speaker_id="alice")
        assert all(ln["status"] == "prepared" and ln["dedup_key"] for ln in lines)

        cast_path = tmp_path / "cast.json"
        build_cast_file(db, cast_path)
        db.update_speaker_cast("alice", role_tier="main", persona_summary="Heroine", analysis_status="done")
        build_cast_file(db, cast_path)
        entries = load_cast_entries(cast_path)
        a_entry = next(e for e in entries if e.speaker_id == "alice")
        assert isinstance(a_entry, CastEntry)
        assert a_entry.role_tier == "main"
        assert a_entry.persona_summary == "Heroine"
        sync_cast_file_to_db(db, cast_path)
        assert db.get_speaker("alice")["role_tier"] == "main"


def test_patch_lines_enforces_irodori_tags(tmp_path: Path):
    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        db.insert_lines([
            {
                "loc_key": "map:001:ev:1:pg:0:idx:0",
                "source_file": "Map001.json",
                "cmd_index": 0,
                "raw_text": "Hello",
                "clean_text": "Hello",
                "text_hash": "0000000100000001",
                "speaker_id": "alice",
                "status": "pending",
            }
        ])
        lid = db.get_lines()[0]["line_id"]
        bad = db.patch_lines([{"line_id": lid, "tts_text": "<unknown>やあ</unknown>"}])
        assert bad["updated"] == 0 and bad["errors"] == 1
        good = db.patch_lines([{"line_id": lid, "jp_text": "やあ", "tts_text": "<soft>やあ</soft>", "style_caption": "優しく"}])
        assert good["updated"] == 1 and good["errors"] == 0
        ln = db.get_lines()[0]
        assert ln["status"] == "prepared"
        assert ln["dedup_key"]
```

- [ ] **Step 2: Run test to verify it fails**
Run: `pytest tests/test_pipeline_db.py -v`
Expected: FAIL (`ImportError` / missing methods).

- [ ] **Step 3: Implement updates in `rpgv/config.py`, `rpgv/db.py`, `rpgv/script/speaker.py`, and create `rpgv/pipeline.py`**
- In `rpgv/config.py`: add `WEB_DIST_DIR = ROOT_DIR / "web" / "dist"` and add `role_tier`, `persona_summary`, `ai_reason`, `portrait_path`, `portraits`, `analysis_status` defaults to `CastEntry`.
- In `rpgv/db.py`:
  - Connect with `timeout=10.0`, execute `PRAGMA busy_timeout=5000;`.
  - Add `meta` table and `_migrate_schema()` idempotently adding any missing columns on `speakers` and `lines`.
  - Add `get_meta`, `set_meta`, `get_data_rev`, `bump_rev`, `get_speaker`, `merge_speakers`, `bulk_update_speakers`, `query_lines`, `patch_lines` (validating `tts_text` via `validate_irodori_tags` and computing `dedup_key`).
  - Include `picture_name` in `insert_lines()`.
  - Bump `data_rev` on write operations.
- In `rpgv/script/speaker.py`: update `build_cast_file()` and `sync_cast_file_to_db()` to preserve/sync the new `CastEntry` fields (`role_tier`, `persona_summary`, `ai_reason`, `portrait_path`, `portraits`, `analysis_status`, `display_name`).
- Create `rpgv/pipeline.py` with `list_workspaces`, `get_workspace_overview`, `prepare_ready_from_jp`, `get_speaker_candidates`, `lock_speaker_candidate`, `lock_custom_ref_audio`.

- [ ] **Step 4: Run tests to verify pass**
Run: `pytest tests/test_pipeline_db.py tests/test_db.py tests/test_script_pipeline.py -v`
Expected: All PASS.

- [ ] **Step 5: Commit**
```bash
git add rpgv/config.py rpgv/db.py rpgv/script/speaker.py rpgv/pipeline.py tests/test_pipeline_db.py
git commit -m "feat(core): add idempotent DB migrations, data_rev sync, speaker merge, and pipeline helpers"
```

---

### Task 2: Show Picture (`231`) Extraction & Visual Asset Extractor (`rpgv/assets/portraits.py`)

**Files:**
- Modify: `rpgv/extract/common.py:34-198`
- Modify: `rpgv/cli.py:118-136`
- Create: `rpgv/assets/__init__.py`
- Create: `rpgv/assets/portraits.py`
- Test: `tests/test_portraits.py`

**Interfaces:**
- Consumes: `WorkspaceConfig`, `ProjectDB`, `ExtractedLine`, `PIL.Image`.
- Produces:
  - `ExtractedLine.picture_name: str = ""` populated from `231` Show Picture commands in `extract_command_list()`.
  - `rpgv/assets/portraits.py`:
    - `decrypt_mv_mz_image_bytes(raw: bytes, hex_key: str) -> bytes`
    - `crop_face_image(sheet: Image.Image, face_index: int) -> Image.Image`
    - `is_excluded_picture_name(name: str) -> bool`
    - `extract_workspace_assets(cfg: WorkspaceConfig, db: ProjectDB, ws: Path) -> dict[str, int]`

- [ ] **Step 1: Write failing tests in `tests/test_portraits.py`**

```python
import io
import json
from pathlib import Path
from PIL import Image

from rpgv.assets.portraits import (
    crop_face_image,
    decrypt_mv_mz_image_bytes,
    extract_workspace_assets,
    is_excluded_picture_name,
)
from rpgv.config import WorkspaceConfig
from rpgv.db import ProjectDB
from rpgv.extract.common import extract_command_list


def _make_png_bytes(size=(64, 64), color=(200, 50, 80, 255), transparent_border=False) -> bytes:
    img = Image.new("RGBA", size, (0, 0, 0, 0) if transparent_border else color)
    if transparent_border:
        for x in range(16, size[0] - 16):
            for y in range(10, size[1] - 10):
                img.putpixel((x, y), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_show_picture_231_associated_with_dialogue():
    cmds = [
        (231, [1, "alice_happy", 0, 0, 0, 0, 100, 100, 255, 0]),
        (101, ["Actor1", 0, 0, 2, "Alice"]),
        (401, ["おはよう！"]),
        (235, [1]),
        (101, ["", 0, 0, 2, "Narrator"]),
        (401, ["静かな朝だった。"]),
    ]
    lines = extract_command_list(
        cmds,
        scope_prefix="map:001:ev:1:pg:0",
        source_file="Map001.json",
        map_id=1,
        event_id=1,
        page_index=0,
        actor_names={},
    )
    assert len(lines) == 2
    assert lines[0].picture_name == "alice_happy"
    assert lines[1].picture_name == ""


def test_mv_mz_xor_decrypt_and_face_crop():
    png = _make_png_bytes((576, 288))
    hex_key = "00112233445566778899aabbccddeeff"
    key = bytes.fromhex(hex_key)
    header = b"RPGMV\x00\x00\x00\x00\x03\x01\x00\x00\x00\x00\x00"
    encrypted_body = bytes(b ^ key[i] for i, b in enumerate(png[:16])) + png[16:]
    decrypted = decrypt_mv_mz_image_bytes(header + encrypted_body, hex_key)
    assert decrypted == png

    # Create 4x2 sheet with distinct color in cell index 5 (col=1, row=1)
    sheet = Image.new("RGBA", (576, 288), (10, 10, 10, 255))
    cell = Image.new("RGBA", (144, 144), (255, 0, 128, 255))
    sheet.paste(cell, (144, 144))
    cropped = crop_face_image(sheet, 5)
    assert cropped.size == (144, 144)
    assert cropped.getpixel((72, 72)) == (255, 0, 128, 255)


def test_portrait_heuristic_filtering_and_extraction(tmp_path: Path):
    assert is_excluded_picture_name("BG_Castle")
    assert is_excluded_picture_name("window_frame")
    assert not is_excluded_picture_name("alice_stand_01")

    game_dir = tmp_path / "game"
    (game_dir / "data").mkdir(parents=True)
    (game_dir / "img" / "faces").mkdir(parents=True)
    (game_dir / "img" / "pictures").mkdir(parents=True)
    (game_dir / "data" / "System.json").write_text(json.dumps({"gameTitle": "Test"}), encoding="utf-8")

    (game_dir / "img" / "faces" / "Actor1.png").write_bytes(_make_png_bytes((576, 288)))
    (game_dir / "img" / "pictures" / "alice_stand.png").write_bytes(
        _make_png_bytes((400, 600), transparent_border=True)
    )
    (game_dir / "img" / "pictures" / "bg_room.png").write_bytes(
        _make_png_bytes((816, 624), transparent_border=False)
    )

    ws = tmp_path / "ws"
    cfg = WorkspaceConfig(
        slug="test",
        game_dir=str(game_dir),
        engine="mv",
        data_dir=str(game_dir / "data"),
    )
    with ProjectDB(ws / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", face_key="Actor1:0", enabled=True)
        db.insert_lines([
            {
                "loc_key": "map:001:ev:1:pg:0:idx:0",
                "source_file": "Map001.json",
                "cmd_index": 0,
                "face_name": "Actor1",
                "face_index": 0,
                "picture_name": "alice_stand",
                "raw_text": "やあ",
                "clean_text": "やあ",
                "text_hash": "1111111111111111",
                "speaker_id": "alice",
                "status": "pending",
            },
            {
                "loc_key": "map:001:ev:1:pg:0:idx:2",
                "source_file": "Map001.json",
                "cmd_index": 2,
                "face_name": "Actor1",
                "face_index": 0,
                "picture_name": "bg_room",
                "raw_text": "ここは部屋だよ",
                "clean_text": "ここは部屋だよ",
                "text_hash": "2222222222222222",
                "speaker_id": "alice",
                "status": "pending",
            },
        ])
        stats = extract_workspace_assets(cfg, db, ws)
        assert stats["faces_extracted"] == 1
        assert stats["portraits_extracted"] == 1
        sp = db.get_speaker("alice")
        assert sp["portrait_path"].startswith("assets/")
        portraits = json.loads(sp["portraits_json"])
        assert len(portraits) == 2  # cropped face + alice_stand (bg_room filtered out)
        assert all((ws / rel).exists() for rel in portraits)
```

- [ ] **Step 2: Run test to verify it fails**
Run: `pytest tests/test_portraits.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'rpgv.assets'`).

- [ ] **Step 3: Implement `231` tracking in `rpgv/extract/common.py`, wire `picture_name` in `rpgv/cli.py`, and implement `rpgv/assets/portraits.py`**
- Update `ExtractedLine` to include `picture_name: str = ""`.
- Track active slots (`231` adds `slot -> pic_name`, `235` pops `slot`, track `last_pic = (pic_name, idx)`). Attach `picture_name` on `101+401` if `last_pic` was set within 6 commands OR if exactly 1 non-empty picture slot is active.
- Implement `rpgv/assets/portraits.py` with MV/MZ encryption key reader, XOR decoder, case-insensitive file index for `img/faces`, `img/pictures`, `Graphics/Faces`, `Graphics/Pictures` (and `decrypted/`), 4×2 cropper, 3-stage heuristic ranker (filename denylist, RGBA alpha/aspect check, `<= 40%` speaker spread exclusivity), max-512px thumbnail writer, DB + `cast.json` update + `bump_rev()`.

- [ ] **Step 4: Run tests to verify pass**
Run: `pytest tests/test_portraits.py tests/test_extract.py -v`
Expected: All PASS.

- [ ] **Step 5: Commit**
```bash
git add rpgv/extract/common.py rpgv/cli.py rpgv/assets/ tests/test_portraits.py
git commit -m "feat(assets): add Show Picture 231 tracking, MV/MZ XOR decoder, face cropper, and portrait ranker"
```

---

### Task 3: Dual-Mode AI Engine (`rpgv/ai/` — Provider, Dossier, Analyzer & On-Demand Scripter)

**Files:**
- Create: `rpgv/ai/__init__.py`
- Create: `rpgv/ai/provider.py`
- Create: `rpgv/ai/dossier.py`
- Create: `rpgv/ai/analyzer.py`
- Create: `rpgv/ai/scripter.py`
- Test: `tests/test_ai_dual_mode.py`

**Interfaces:**
- Consumes: `ProjectDB`, `ROOT_DIR`, `validate_irodori_tags`, `compute_dedup_key`, `strip_control_codes`, `build_cast_file`, `sync_cast_file_to_db`.
- Produces:
  - `rpgv/ai/provider.py`: `LLMConfig`, `load_llm_config() -> LLMConfig`, `save_llm_config(...) -> dict`, `masked_llm_config() -> dict`, `LLMClient(cfg, transport=None)` (`complete_json(...)`, `test_connection()`).
  - `rpgv/ai/dossier.py`: `select_diverse_samples(db, speaker_id, limit=12) -> list[dict]`, `pre_screen_minor_speakers(db, min_lines=5) -> dict`, `export_character_dossier(db, ws, ...) -> dict`, `apply_character_analyses(db, ws, items: list[dict]) -> dict`.
  - `rpgv/ai/analyzer.py`: `analyze_speakers_with_llm(db, ws, client, ...) -> dict`.
  - `rpgv/ai/scripter.py`: `script_lines_with_llm(db, client, mode, ...) -> dict`.

- [ ] **Step 1: Write failing tests in `tests/test_ai_dual_mode.py`**

```python
import asyncio
import json
from pathlib import Path
import httpx

from rpgv.ai.analyzer import analyze_speakers_with_llm
from rpgv.ai.dossier import export_character_dossier, pre_screen_minor_speakers
from rpgv.ai.provider import LLMClient, LLMConfig
from rpgv.ai.scripter import script_lines_with_llm
from rpgv.db import ProjectDB


def _seed_db(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    with ProjectDB(ws / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", line_count=12, enabled=True)
        db.upsert_speaker("villager_a", "村民A", line_count=2, enabled=True)
        rows = []
        for i in range(12):
            rows.append({
                "loc_key": f"map:001:ev:1:pg:0:idx:{i}",
                "source_file": "Map001.json",
                "cmd_index": i,
                "raw_text": f"Line {i}!" if i % 3 == 0 else f"Normal line {i}",
                "clean_text": f"Line {i}!" if i % 3 == 0 else f"Normal line {i}",
                "text_hash": f"{i:016x}",
                "speaker_id": "alice",
                "jp_text": f"セリフ{i}！" if i < 10 else None,
                "jp_source": "native_jp" if i < 10 else None,
                "status": "pending",
            })
        for i in range(2):
            rows.append({
                "loc_key": f"map:002:ev:1:pg:0:idx:{i}",
                "source_file": "Map002.json",
                "cmd_index": i,
                "raw_text": "いらっしゃいませ",
                "clean_text": "いらっしゃいませ",
                "text_hash": f"ff{i:014x}",
                "speaker_id": "villager_a",
                "jp_text": "いらっしゃいませ",
                "jp_source": "native_jp",
                "status": "pending",
            })
        db.insert_lines(rows)
        db.refresh_speaker_counts()
    return ws


def test_dossier_export_and_rule_prescreen(tmp_path: Path):
    ws = _seed_db(tmp_path)
    with ProjectDB(ws / "project.db") as db:
        pre = pre_screen_minor_speakers(db, min_lines=5)
        assert pre["pre_screened"] == 1
        v = db.get_speaker("villager_a")
        assert v["role_tier"] == "minor"
        assert v["enabled"] == 0
        assert db.get_speaker("alice")["enabled"] == 1

        res = export_character_dossier(db, ws)
        assert res["count"] >= 1
        dossier_file = Path(res["dossier_path"])
        assert dossier_file.exists()
        data = json.loads(dossier_file.read_text(encoding="utf-8"))
        alice_doc = next(d for d in data["speakers"] if d["speaker_id"] == "alice")
        assert 8 <= len(alice_doc["sample_lines"]) <= 12


def test_mocked_openai_analyzer_and_scripter(tmp_path: Path):
    ws = _seed_db(tmp_path)

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_txt = str(body["messages"][-1]["content"])
        if "voice_caption" in str(body["messages"][0]["content"]):
            content = json.dumps({
                "role_tier": "main",
                "recommended_enabled": True,
                "persona_summary": "元気なヒロイン",
                "ai_reason": "主要角色",
                "voice_caption": "明るく元気な若い女性の声。",
                "sample_text": "一緒に冒険しようね！",
            }, ensure_ascii=False)
        else:
            # Return batch scripting JSON for every line_id mentioned in prompt
            payload_start = user_txt.find("[")
            items = json.loads(user_txt[payload_start:])
            out = [
                {
                    "line_id": it["line_id"],
                    "jp_text": it.get("jp_text") or "行こう！",
                    "style_caption": "明るく元気に",
                    "tts_text": f"<emphasis>{it.get('jp_text') or '行こう！'}</emphasis>",
                }
                for it in items
            ]
            content = json.dumps({"items": out}, ensure_ascii=False)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    cfg = LLMConfig(provider="openai_compat", base_url="http://mock.llm/v1", api_key="sk-test", model="gpt-mock", vision=False)

    async def _run():
        with ProjectDB(ws / "project.db") as db:
            db.update_speaker_cast("villager_a", enabled=False)
            async with LLMClient(cfg, transport=httpx.MockTransport(_handler)) as client:
                an = await analyze_speakers_with_llm(db, ws, client, speaker_ids=["alice"])
                assert an["analyzed"] == 1
                assert db.get_speaker("alice")["role_tier"] == "main"
                assert db.get_speaker("alice")["voice_caption"] == "明るく元気な若い女性の声。"

                sc = await script_lines_with_llm(db, client, mode="translate_missing")
                assert sc["updated"] == 2  # only alice's 2 missing-jp lines
                sc2 = await script_lines_with_llm(db, client, mode="annotate_style", limit=4)
                assert sc2["updated"] == 4

    asyncio.run(_run())
```

- [ ] **Step 2: Run test to verify it fails**
Run: `pytest tests/test_ai_dual_mode.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'rpgv.ai'`).

- [ ] **Step 3: Implement `rpgv/ai/provider.py`, `dossier.py`, `analyzer.py`, `scripter.py`**
- Implement `.env` safe reader/writer preserving existing keys (`HF_TOKEN`) and never echoing plaintext `api_key` in `masked_llm_config()`.
- Support both `openai_compat` (`/chat/completions`) and `gemini` (`/v1beta/models/{model}:generateContent`) with optional base64 PNG attachments (`vision=True`) and robust JSON block extraction (handles raw JSON or ` ```json ... ``` ` fenced responses).
- Implement `export_character_dossier`, `pre_screen_minor_speakers`, `apply_character_analyses` (clamping `role_tier`, trimming `voice_caption` ≤ 200 chars, stripping RPG Maker codes, syncing `cast.json` + `bump_rev()`).
- Implement `analyze_speakers_with_llm` (concurrent with semaphore, `on_progress`, `cancel_event`) and `script_lines_with_llm` (`translate_missing` / `annotate_style`, strictly `speakers.enabled = 1`, `validate_irodori_tags()` gate, immediate per-batch DB commit).

- [ ] **Step 4: Run tests to verify pass**
Run: `pytest tests/test_ai_dual_mode.py -v`
Expected: All PASS.

- [ ] **Step 5: Commit**
```bash
git add rpgv/ai/ tests/test_ai_dual_mode.py
git commit -m "feat(ai): add dual-mode LLM/VLM provider, character dossier, analyzer, and line scripter"
```

---

### Task 4: Synthesis Cancel/Event Hooks & CLI Pipeline Extensions

**Files:**
- Modify: `rpgv/cloud/tts_client.py:102-305`
- Modify: `rpgv/cli.py:1-475`
- Test: `tests/test_tts_client.py` (extend)

**Interfaces:**
- Consumes: `rpgv/pipeline.py`, `rpgv/assets/portraits.py`, `rpgv/ai/*`, `rpgv/server/app.py` (lazy import in `cmd_ui`), `rpgv/mcp_server.py` (lazy import in `cmd_mcp`).
- Produces:
  - `run_cast_generation(..., force: bool = False)` — allows regenerating candidates for a speaker even when a previous reference voice is locked.
  - `run_batch_synthesis(..., cancel_event: asyncio.Event | None = None, on_item_done: Callable[[dict], None] | None = None)` — stops dispatching new work when `cancel_event` is set and reports each finished/failed item with `audio_relpath` & `duration_ms`.
  - CLI commands: `rpgv ui`, `rpgv mcp`, `rpgv assets extract`, `rpgv analyze`, `rpgv prepare ready`, `rpgv cast merge`.

- [ ] **Step 1: Add cancel_event & force-regenerate tests to `tests/test_tts_client.py`**

```python
def test_batch_synthesis_respects_cancel_event(tmp_path: Path):
    cancel = asyncio.Event()
    with ProjectDB(tmp_path / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", enabled=True)
        db.insert_lines([
            {
                "loc_key": f"map:001:ev:1:pg:0:idx:{i}",
                "source_file": "Map001.json",
                "cmd_index": i,
                "raw_text": f"台詞{i}",
                "clean_text": f"台詞{i}",
                "text_hash": f"{i:016x}",
                "speaker_id": "alice",
                "jp_text": f"台詞{i}",
                "tts_text": f"台詞{i}",
                "dedup_key": f"dk_{i:04d}",
                "status": "prepared",
            }
            for i in range(6)
        ])

        seen = []
        def _on_item(item: dict):
            seen.append(item)
            if len(seen) >= 2:
                cancel.set()

        res = asyncio.run(
            run_batch_synthesis(
                db,
                tmp_path,
                client=None,
                dry_run=True,
                concurrency=1,
                cancel_event=cancel,
                on_item_done=_on_item,
            )
        )
        assert res["cancelled"] is True
        assert 2 <= res["succeeded"] < 6
```

- [ ] **Step 2: Run test to verify it fails**
Run: `pytest tests/test_tts_client.py -v`
Expected: FAIL (`unexpected keyword argument 'cancel_event'`).

- [ ] **Step 3: Update `rpgv/cloud/tts_client.py` and `rpgv/cli.py`**
- Add `force: bool = False` to `run_cast_generation()`.
- Add `cancel_event`, `on_item_done`, and `cancelled` return flag to `run_batch_synthesis()`, plus call `db.bump_rev()` on completion.
- Wire `ui`, `mcp`, `assets extract`, `analyze`, `prepare ready`, `cast merge` into `rpgv/cli.py`, and run `extract_workspace_assets()` automatically at the end of `rpgv extract` (with `--no-assets` escape hatch).

- [ ] **Step 4: Run tests to verify pass**
Run: `pytest tests/test_tts_client.py tests/test_pipeline_db.py -v`
Expected: All PASS.

- [ ] **Step 5: Commit**
```bash
git add rpgv/cloud/tts_client.py rpgv/cli.py tests/test_tts_client.py
git commit -m "feat(cli): add synthesis cancellation hooks and new pipeline/ui/mcp CLI commands"
```

---

### Task 5: Local Starlette/Uvicorn REST + SSE Server & Async Job Manager

**Files:**
- Create: `rpgv/server/__init__.py`
- Create: `rpgv/server/events.py`
- Create: `rpgv/server/jobs.py`
- Create: `rpgv/server/routes.py`
- Create: `rpgv/server/app.py`
- Test: `tests/test_server_api.py`

**Interfaces:**
- Consumes: `rpgv/config.py`, `rpgv/db.py`, `rpgv/pipeline.py`, `rpgv/assets/portraits.py`, `rpgv/ai/*`, `rpgv/cloud/*`, `rpgv/inject/*`.
- Produces:
  - `rpgv/server/app.py`: `create_app(workspaces_root: Path | None = None, web_dist: Path | None = None) -> Starlette`, `run_studio_server(host="127.0.0.1", port=8765, open_browser=True)`.
  - REST + SSE endpoints per Spec §6.1 (`/api/health`, `/api/events`, `/api/fs/browse`, `/api/settings/llm`, `/api/workspaces/*`, `/api/cloud/*`, `/api/jobs/*`, `/api/media/{slug}/{relpath:path}`).

- [ ] **Step 1: Write failing tests in `tests/test_server_api.py`**

```python
import time
from pathlib import Path
from starlette.testclient import TestClient

from rpgv.config import WorkspaceConfig, save_workspace_config
from rpgv.db import ProjectDB
from rpgv.server.app import create_app


def _make_workspace(root: Path, slug: str = "demo") -> Path:
    ws = root / slug
    ws.mkdir(parents=True, exist_ok=True)
    save_workspace_config(
        WorkspaceConfig(slug=slug, game_dir=str(root / "game"), engine="mv", data_dir=str(root / "game" / "data")),
        ws / "workspace.json",
    )
    with ProjectDB(ws / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", line_count=3, enabled=True)
        db.upsert_speaker("mob", "村民A", line_count=1, enabled=True)
        db.insert_lines([
            {
                "loc_key": "map:001:ev:1:pg:0:idx:0",
                "source_file": "Map001.json",
                "cmd_index": 0,
                "raw_text": "こんにちは",
                "clean_text": "こんにちは",
                "text_hash": "1111111111111111",
                "speaker_id": "alice",
                "jp_text": "こんにちは",
                "jp_source": "native_jp",
                "status": "pending",
            }
        ])
    return ws


def test_workspace_speakers_lines_and_dry_run_synth_api(tmp_path: Path):
    ws = _make_workspace(tmp_path)
    app = create_app(workspaces_root=tmp_path)
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        w_list = client.get("/api/workspaces").json()["workspaces"]
        assert len(w_list) == 1 and w_list[0]["slug"] == "demo"

        # Patch speaker + verify mask on llm settings
        r = client.patch(
            "/api/workspaces/demo/speakers/alice",
            json={"role_tier": "main", "voice_caption": "元気な声", "enabled": True},
        )
        assert r.status_code == 200
        assert r.json()["speaker"]["role_tier"] == "main"

        # Invalid Irodori tag must return 422
        lid = client.get("/api/workspaces/demo/lines").json()["items"][0]["line_id"]
        bad = client.patch(f"/api/workspaces/demo/lines/{lid}", json={"tts_text": "<badtag>hi</badtag>"})
        assert bad.status_code == 422

        # Zero-token ready + dry-run synth job
        assert client.post("/api/workspaces/demo/prepare/ready").json()["prepared"] == 1
        job_id = client.post("/api/workspaces/demo/synth", json={"dry_run": True}).json()["job"]["job_id"]
        for _ in range(40):
            j = client.get(f"/api/jobs/{job_id}").json()["job"]
            if j["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)
        assert j["status"] == "completed"
        assert j["result"]["succeeded"] == 1

        # Media jail check: path traversal must be rejected
        assert client.get("/api/media/demo/../../secret.txt").status_code in (400, 403, 404)
```

- [ ] **Step 2: Run test to verify it fails**
Run: `pytest tests/test_server_api.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'rpgv.server'`).

- [ ] **Step 3: Implement `rpgv/server/events.py`, `jobs.py`, `routes.py`, `app.py`**
- Implement `EventHub` with async subscriber queues, SSE formatting, and background 500ms `data_rev` watcher across active workspaces.
- Implement `JobManager` supporting `unpack`, `extract`, `assets`, `analyze`, `script`, `cloud_start`, `cloud_stop`, `cast_generate`, `synth` (with `try/finally` auto-stop guard), `inject`, `uninstall`.
- Implement all routes in `rpgv/server/routes.py` with clean JSON error responses, strict `validate_irodori_tags()` 422 handling, `FileResponse` workspace-jailed media endpoint, and local directory browser `/api/fs/browse`.
- Implement `create_app()` and `run_studio_server()` in `rpgv/server/app.py` (with lifespan starting/stopping the `data_rev` watcher and SPA static serving when `web/dist` exists).

- [ ] **Step 4: Run tests to verify pass**
Run: `pytest tests/test_server_api.py -v`
Expected: All PASS.

- [ ] **Step 5: Commit**
```bash
git add rpgv/server/ tests/test_server_api.py
git commit -m "feat(server): add Starlette REST+SSE studio server and async job manager"
```

---

### Task 6: Lightweight Full-Capability stdio MCP Server (`rpgv/mcp_server.py`)

**Files:**
- Create: `rpgv/mcp_server.py`
- Test: `tests/test_mcp_server.py`

**Interfaces:**
- Consumes: `FastMCP` (`mcp.server.fastmcp`), `rpgv/pipeline.py`, `rpgv/db.py`, `rpgv/assets/portraits.py`, `rpgv/ai/*`, `rpgv/cloud/*`, `rpgv/inject/*`.
- Produces:
  - `mcp` (`FastMCP("rpgmaker-voice")`) with 11 tools: `workspace_manage`, `speaker_inspect`, `speaker_update`, `dossier_export`, `ai_analyze_speakers`, `lines_query`, `lines_update`, `cloud_control`, `cast_manage`, `synth_run`, `game_inject`.
  - `run_mcp_server()` entrypoint invoked by `rpgv mcp`.

- [ ] **Step 1: Write failing tests in `tests/test_mcp_server.py`**

```python
import asyncio
import json
from pathlib import Path

from rpgv import mcp_server
from rpgv.config import WorkspaceConfig, save_workspace_config
from rpgv.db import ProjectDB


def test_mcp_tools_end_to_end(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("rpgv.config.WORKSPACES_DIR", tmp_path)
    monkeypatch.setattr("rpgv.pipeline.WORKSPACES_DIR", tmp_path)

    ws = tmp_path / "mcp_demo"
    ws.mkdir(parents=True)
    save_workspace_config(
        WorkspaceConfig(slug="mcp_demo", game_dir=str(tmp_path / "game"), engine="mv", data_dir=str(tmp_path / "game" / "data")),
        ws / "workspace.json",
    )
    with ProjectDB(ws / "project.db") as db:
        db.init_schema()
        db.upsert_speaker("alice", "Alice", line_count=2, enabled=True)
        db.upsert_speaker("npc", "Villager", line_count=1, enabled=True)
        db.insert_lines([
            {
                "loc_key": "map:001:ev:1:pg:0:idx:0",
                "source_file": "Map001.json",
                "cmd_index": 0,
                "raw_text": "こんにちは",
                "clean_text": "こんにちは",
                "text_hash": "1111111111111111",
                "speaker_id": "alice",
                "jp_text": "こんにちは",
                "jp_source": "native_jp",
                "status": "pending",
            }
        ])

    listed = json.loads(mcp_server.workspace_manage(action="list"))
    assert any(w["slug"] == "mcp_demo" for w in listed["workspaces"])

    inspected = json.loads(mcp_server.speaker_inspect(slug="mcp_demo", speaker_id="alice"))
    assert inspected["speaker"]["speaker_id"] == "alice"
    assert len(inspected["sample_lines"]) == 1

    upd = json.loads(
        mcp_server.speaker_update(
            slug="mcp_demo",
            updates=[{"speaker_id": "alice", "role_tier": "main", "voice_caption": "明るい声"}],
            bulk_action={"action": "disable_below_lines", "min_lines": 2},
        )
    )
    assert upd["updated"] == 1
    assert upd["bulk_affected"] == 1

    ready = json.loads(mcp_server.lines_update(slug="mcp_demo", action="mark_ready_from_jp"))
    assert ready["prepared"] == 1

    synth = json.loads(asyncio.run(mcp_server.synth_run(slug="mcp_demo", dry_run=True)))
    assert synth["succeeded"] == 1
```

- [ ] **Step 2: Run test to verify it fails**
Run: `pytest tests/test_mcp_server.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'rpgv.mcp_server'`).

- [ ] **Step 3: Implement `rpgv/mcp_server.py`**
- Register all 11 tools on `FastMCP("rpgmaker-voice")` with clean docstrings, typed parameters, deterministic JSON string returns, absolute image paths in `speaker_inspect`, `validate_irodori_tags` enforcement in `lines_update`, `try/finally` auto-stop in `synth_run`, and `bump_rev()` on every mutation.

- [ ] **Step 4: Run tests to verify pass**
Run: `pytest tests/test_mcp_server.py -v`
Expected: All PASS.

- [ ] **Step 5: Commit**
```bash
git add rpgv/mcp_server.py tests/test_mcp_server.py
git commit -m "feat(mcp): add lightweight 11-tool FastMCP stdio server"
```

---

### Task 7: Node.js Web Studio Frontend (`web/` — React 19 + Vite 6 + TypeScript + Tailwind 4)

**Files:**
- Create: `web/package.json`
- Create: `web/tsconfig.json`
- Create: `web/vite.config.ts`
- Create: `web/index.html`
- Create: `web/src/index.css`
- Create: `web/src/types.ts`
- Create: `web/src/api.ts`
- Create: `web/src/hooks/useStudioEvents.ts`
- Create: `web/src/components/AudioPlayer.tsx`
- Create: `web/src/components/FolderBrowserModal.tsx`
- Create: `web/src/components/NewProjectModal.tsx`
- Create: `web/src/components/SettingsModal.tsx`
- Create: `web/src/components/JobDrawer.tsx`
- Create: `web/src/components/TopBar.tsx`
- Create: `web/src/views/UnpackView.tsx`
- Create: `web/src/views/AnalyzeView.tsx`
- Create: `web/src/views/CastRosterView.tsx`
- Create: `web/src/views/AuditionView.tsx`
- Create: `web/src/views/SynthInjectView.tsx`
- Create: `web/src/App.tsx`
- Create: `web/src/main.tsx`

**Interfaces:**
- Consumes: REST + SSE endpoints from `rpgv/server/routes.py` (`/api/*`).
- Produces: Compiled static SPA in `web/dist/` served by `rpgv ui` and hot-reloading Vite dev server (`npm run dev`, proxying `/api` to `127.0.0.1:8765`).

- [ ] **Step 1: Scaffold `web/` package & install npm dependencies**
Run: `npm install` inside `web/` (`react`, `react-dom`, `lucide-react`, devDeps: `vite`, `@vitejs/plugin-react`, `typescript`, `@types/react`, `@types/react-dom`, `tailwindcss`, `@tailwindcss/vite`).

- [ ] **Step 2: Implement typed API client (`src/types.ts`, `src/api.ts`) & SSE live sync hook (`src/hooks/useStudioEvents.ts`)**
- Handle `job_update`, `job_log`, `cloud_status`, and `workspace_changed` (auto-refreshing active workspace/speakers/lines when edited via MCP or CLI).

- [ ] **Step 3: Implement shared Studio components**
- `TopBar.tsx`: Workspace switcher, `+ 新建游戏` button, persistent Colab GPU live pill (mode, elapsed timer, red `停止计费` button), Jobs badge, LLM Settings button, 5-step pipeline stepper.
- `AudioPlayer.tsx`: Compact inline audio player with play/pause, progress seek bar, time display, error fallback.
- `FolderBrowserModal.tsx`, `NewProjectModal.tsx`, `SettingsModal.tsx`, `JobDrawer.tsx`.

- [ ] **Step 4: Implement the 5 stage views & `App.tsx`**
- `UnpackView.tsx`: Engine/data summary, JP coverage bar, face/portrait counts, one-click Refresh Assets & Re-extract.
- `AnalyzeView.tsx`: Dual-mode API VLM/LLM runner (scope, min-lines, rule pre-screen, vision toggle) + Agent/MCP dossier sync card.
- `CastRosterView.tsx`: Filterable portrait card grid (`main`/`supporting`/`minor`/`system`), one-click bulk presets, slide-over speaker editor (`voice_caption` with 200-char counter, `sample_text`, portrait switcher, sample lines, Merge Speakers modal).
- `AuditionView.tsx`: Colab `cast` start/reuse control, batch candidate generation, inline multi-candidate audio audition rows, one-click Lock ⭐, single-speaker caption tweak + re-roll, custom WAV upload.
- `SynthInjectView.tsx`: Line readiness card + searchable line editor table with live tag error feedback & audio preview; Batch Synthesis dashboard with ETA/CU estimate, sample-30 vs full-run, Dry-Run toggle, auto-stop Colab checkbox (default ON), real-time SSE progress/speed/failed-retry/cancel; one-click Inject & Uninstall panel.

- [ ] **Step 5: Verify TypeScript typecheck & production build**
Run:
```powershell
Set-Location web
npx tsc --noEmit
npm run build
```
Expected: 0 TypeScript errors and `web/dist/index.html` + assets generated cleanly.

- [ ] **Step 6: Commit**
```bash
git add web/package.json web/package-lock.json web/tsconfig.json web/vite.config.ts web/index.html web/src/
git commit -m "feat(web): build React+Vite+TypeScript 5-stage RPGMaker-Voice Web Studio"
```

---

### Task 8: Packaging, Documentation, Full Verification & Live Zero-GPU Smoke Test

**Files:**
- Modify: `pyproject.toml`
- Modify: `.gitignore`
- Modify: `GEMINI.md`
- Modify: `~/.agents/skills/rpgmaker-voice/SKILL.md` (optional/local skill sync if appropriate, keep repo docs authoritative)

- [ ] **Step 1: Update `pyproject.toml`, `.gitignore`, and `GEMINI.md`**
- Add `pillow`, `starlette`, `uvicorn`, `mcp` to `pyproject.toml` dependencies.
- Add `web/node_modules/` and `web/dist/` to `.gitignore`.
- Update `GEMINI.md` with new module layout (`assets/`, `ai/`, `server/`, `mcp_server.py`, `web/`), `rpgv ui`, and `rpgv mcp` setup snippet.

- [ ] **Step 2: Run full Python regression + new test suite**
Run:
```powershell
Set-Location <repo_root>
$env:PYTHONUTF8 = "1"
pytest -v
```
Expected: All existing 22 tests + all new tests PASS (0 failures).

- [ ] **Step 3: Zero-GPU Real Workspace Smoke Test**
- Run `python -m rpgv assets extract monmusu_master` and `python -m rpgv assets extract yongzhan_2022` to verify real game face/portrait extraction on actual RPG Maker MV & VX Ace projects.
- Start `rpgv ui --no-open` briefly and verify `GET /` serves the compiled SPA, `GET /api/workspaces` returns the real workspaces, `GET /api/workspaces/monmusu_master/speakers` returns extracted face/portrait URLs, and `/api/media/...` serves valid PNGs.

- [ ] **Step 4: Commit final docs & config updates**
```bash
git add pyproject.toml .gitignore GEMINI.md
git commit -m "docs: update dependencies, gitignore, and GEMINI.md for Web Studio and MCP server"
```
