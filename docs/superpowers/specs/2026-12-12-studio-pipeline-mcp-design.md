# RPGMaker-Voice Studio, Interactive Pipeline & MCP Server Design

**Date:** 2026-12-12  
**Status:** Approved Design Draft (Pending Written Spec Review)  
**Scope:** Upgrade `<repo_root>` from a CLI prototype into a visual 5-stage human-in-the-loop voice-acting studio backed by a shared Python core, a Node.js (React + Vite + TypeScript + Tailwind) Web UI, a local Starlette/Uvicorn REST + SSE service, and a lightweight full-capability stdio MCP server (`rpgv mcp`).

---

## 1. Goals & Workflow Alignment

Real RPG Maker voicing follows a 5-stage interactive loop rather than blind batch execution:

1. **Unpack & Extract (`Stage 1`)** — Detect engine (MV / MZ / VX Ace / VX / XP), decrypt if archived, read-only extract `101+401` dialogue blocks plus nearby `231` Show Picture hints, run zero-cost Japanese resolution (native JP / JP mirror / MTool reverse dict), and extract cropped character faces + heuristic standing portraits.
2. **AI Character & Visual Analysis (`Stage 2`)** — Aggregate diverse sample dialogue + cropped face/portrait images per speaker. Support **dual-mode** execution: built-in OpenAI-compatible / Gemini VLM/LLM API one-click analysis AND structured local dossier (`profiles/dossier.json`) for direct AI Agent / MCP inspection and write-back. Output character tier (`main`/`supporting`/`minor`/`system`), personality summary, recommended `enabled` flag, Japanese `voice_caption` (≤200 chars), and Japanese `sample_text` (15–35 chars).
3. **Interactive Cast Curation (`Stage 3` — Human Gate #1)** — Visual character roster with portraits, line counts, tier filters, batch enable/disable controls (e.g., disable all `minor` NPCs or speakers with `< N` lines), speaker merging, and inline `voice_caption` / `sample_text` editing.
4. **Colab Audition & Voice Locking (`Stage 4` — Human Gate #2)** — Control Colab L4 (`cast` mode, `v5-Small`) directly from UI/MCP/CLI, generate N voice candidates for enabled unlocked speakers (or single-speaker retry with tweaked caption/seed), audition inline in the browser, and lock canonical `cast/<speaker>.wav` (or bind a local custom `.wav`).
5. **Optional Line Scripting, Full Synthesis & Game Injection (`Stage 5`)** — Strictly scoped to `enabled=1` speakers: optionally mark existing JP lines ready at 0 LLM cost, translate missing JP, or enrich `style_caption` + Irodori v5 tags; switch Colab L4 to `synth` mode (`v5-Small-MF`, `max_batch=12`, FLAC, length-bucketed) with real-time SSE progress, sample audition, failed-line retry, cancellation, and `try/finally` auto-stop; one-click non-destructive `inject` / `uninstall`.

### Hard Invariants (Unchanged & Non-Negotiable)
1. **Zero R18 data on Google Drive**: Dialogue scripts, portraits, cast WAVs, and generated voice clips remain strictly on local disk (`workspaces/`) and Colab ephemeral `/tmp/tts_work`.
2. **Read-only game data**: `Map*.json`, `Map*.rvdata2`, `CommonEvents.*`, and image archives are never modified. Only `inject` writes voice assets/plugins into the game folder and preserves once-only `.rpgv.bak` backups.
3. **Always stop Colab GPU billing**: Automated batch synthesis wraps execution in `try/finally` to call `stop_gpu_server()` when auto-stop is enabled (default `True`), and the Web UI displays a persistent top-bar GPU status pill with an immediate Stop button.
4. **Strict Irodori-TTS v5 tag grammar**: Every `tts_text` update (UI, API, CLI, or MCP) passes `validate_irodori_tags()` (only balanced `<whisper>`, `<emphasis>`, `<soft>`, `<fast>`, `<slow>`, `<stress>`, `<forceful>`, English `[...]` delivery cues, zero leftover RPG Maker control codes).
5. **Secret hygiene**: `.env` holds `HF_TOKEN` and LLM API credentials; API endpoints never echo plaintext API keys back to the browser.

---

## 2. Architecture Overview

All domain logic lives in `rpgv/` as a single source of truth. Three thin frontends consume the exact same core services:

```text
  ┌──────────────────────────┐  ┌──────────────────────────┐  ┌──────────────────────┐
  │  Node.js Web Studio      │  │  Lightweight MCP Server  │  │     rpgv CLI         │
  │  web/ (React+Vite+TS+TW) │  │  rpgv/mcp_server.py      │  │     rpgv/cli.py      │
  └────────────┬─────────────┘  └────────────┬─────────────┘  └──────────┬───────────┘
               │ HTTP REST + SSE             │ Direct Python             │ Direct Python
               ▼                             ▼                           ▼
  ┌──────────────────────────────────────────────────────────────────────────────────┐
  │  rpgv/server/ (Starlette + Uvicorn, 127.0.0.1:8765, serves web/dist + /api/*)   │
  └──────────────────────────────────────────┬───────────────────────────────────────┘
                                             ▼
  ┌──────────────────────────────────────────────────────────────────────────────────┐
  │                        rpgv Core Services (Single Source of Truth)               │
  │  • db.py              SQLite WAL + busy_timeout=5000 + meta.data_rev versioning  │
  │  • pipeline.py        High-level stage operations & speaker merge / ready prep   │
  │  • assets/portraits.py MV/MZ XOR decryptor + 4x2 face crop + 231 portrait ranker │
  │  • ai/                Provider config (.env), dossier I/O, VLM analyzer, scripter│
  │  • cloud/             Colab CLI lifecycle + async TTS client + cancel hook       │
  │  • inject/            MV/MZ & VX Ace non-destructive patcher + rollback          │
  └──────────────────────────────────────────────────────────────────────────────────┘
```

### Live Three-Way Synchronization (Web UI ↔ MCP ↔ CLI)
- `ProjectDB` opens SQLite with `PRAGMA journal_mode=WAL;`, `PRAGMA foreign_keys=ON;`, and `PRAGMA busy_timeout=5000;` so Web Studio, MCP Server, and CLI safely share `project.db` concurrently.
- A `meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)` table tracks `data_rev` (monotonically increasing integer). Every write method in `ProjectDB` / `pipeline.py` bumps `data_rev` and syncs `cast/cast.json` when speaker data changes.
- The Starlette server runs a lightweight 500ms poller on active workspaces' `meta.data_rev` (single PK read, <0.1ms). Whenever an external CLI or MCP call mutates a workspace, the server broadcasts a `workspace_changed` SSE event so open browser tabs automatically refresh affected panels without manual reload.

---

## 3. Database & Config Schema Extensions

All migrations are idempotent (`_ensure_column` checks via `PRAGMA table_info`) so existing workspaces (`monmusu_master`, `yongzhan_2022`, `mq_rpg_306`) upgrade seamlessly with zero data loss.

### `speakers` Table Additions
| Column | Type | Default | Purpose |
| --- | --- | --- | --- |
| `role_tier` | `TEXT` | `'unknown'` | `main`, `supporting`, `minor`, `system`, `unknown` |
| `persona_summary` | `TEXT` | `''` | Concise character personality & speaking style summary |
| `ai_reason` | `TEXT` | `''` | Brief rationale for tier and voice-enable recommendation |
| `portrait_path` | `TEXT` | `NULL` | Workspace-relative path of primary display image (`assets/...`) |
| `portraits_json` | `TEXT` | `'[]'` | JSON array of workspace-relative candidate face/portrait paths |
| `analysis_status` | `TEXT` | `'pending'` | `'pending'` or `'done'` |

### `lines` Table Additions
| Column | Type | Default | Purpose |
| --- | --- | --- | --- |
| `picture_name` | `TEXT` | `''` | Most recent Show Picture (`231`) image name active immediately prior to this dialogue block |

### `meta` Table (New)
```sql
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
```
Stores `data_rev` (integer string), `last_analyzed_at`, and optional stage bookmarks.

### `CastEntry` (`rpgv/config.py`) Additions
Add optional backward-compatible fields with defaults:
- `role_tier: str = "unknown"`
- `persona_summary: str = ""`
- `ai_reason: str = ""`
- `portrait_path: str = ""`
- `portraits: list[str] = Field(default_factory=list)`
- `analysis_status: str = "pending"`

---

## 4. Visual Asset Extraction (`rpgv/assets/portraits.py`)

### 4.1 Read-Only MV/MZ Encrypted Image Decoder
Many MV/MZ games encrypt `img/` assets as `.rpgmvp` (MV) or `.png_` (MZ) while leaving `data/System.json` readable.
- Read `encryptionKey` (32-char hex string = 16 bytes) from `System.json` when present.
- To load an encrypted `.rpgmvp`/`.png_` into Pillow in memory:
  1. Verify/strip the 16-byte RPG Maker header (`52 50 47 4D 56 ...`).
  2. XOR the next 16 bytes with the 16-byte key.
  3. Pass the resulting valid PNG bytes to `PIL.Image.open(BytesIO(...))`.
- Zero files are modified in the game directory, and external decrypters are not required for previewing encrypted MV/MZ faces or portraits.
- For RGSS (VX Ace / VX / XP), locate `Graphics/Faces` and `Graphics/Pictures` under `game_dir` or `workspace/decrypted/`.

### 4.2 4×2 Face Sheet Cropping
- Standard RPG Maker face sheets are 4 columns × 2 rows (`col = face_index % 4`, `row = face_index // 4`).
- Crop rectangle adapts dynamically to sheet dimensions (`cell_w = img.width // 4`, `cell_h = img.height // 2`), supporting MV/MZ (144×144), VX Ace (96×96), and HD sheets.
- Save cached PNGs to `workspaces/<slug>/assets/faces/<safe_face>_<idx>.png`.

### 4.3 Show Picture (`231`) Heuristic Portrait Association
- In `rpgv/extract/common.py`, `extract_command_list()` tracks active pictures while iterating event commands:
  - Code `231` (Show Picture): `params[0]` = slot ID, `params[1]` = picture name (str). Records `(slot -> name)` and tracks `(last_pic_name, cmd_index)`.
  - Code `235` (Erase Picture): removes slot from active map.
  - When emitting a `101+401` `ExtractedLine`, attaches `picture_name` if a `231` picture was shown within the preceding 6 commands (or currently active single picture).
- In `rpgv/assets/portraits.py`, `extract_workspace_assets(cfg, db, ws)` aggregates `picture_name` frequencies per `speaker_id` and applies a 3-stage heuristic filter:
  1. **Filename denylist**: Exclude obvious non-portrait names matching `(?i)(^|_|-)(bg|back|background|black|white|frame|window|ui|menu|effect|fx|shadow|flash|fade|title|map|cg_bg|screen)(_|-\d*|$)`.
  2. **Image geometry & alpha check**: Prefer RGBA images with transparent margins (`alpha_ratio > 0.05`) and non-banner aspect ratios (`0.25 <= w/h <= 2.5`).
  3. **Speaker exclusivity (TF-IDF style)**: Penalize/drop pictures appearing across `> 40%` of distinct speakers (shared dialogue boxes, frames, or backgrounds). Rank remaining pictures by `speaker_count / total_speakers_using_pic` and retain up to **Top 3** portraits per speaker, resized to max edge `512px` PNG in `workspaces/<slug>/assets/portraits/`.
- Each speaker stores its cropped face + top candidate portraits in `portraits_json`, defaulting `portrait_path` to the cropped face if available, otherwise top portrait. Users can switch the primary display portrait in UI or MCP.
- Corrupt or missing images log a warning and skip cleanly without aborting extraction.

---

## 5. Dual-Mode AI Character Analysis & On-Demand Scripting (`rpgv/ai/`)

### 5.1 Unified LLM / VLM Provider (`rpgv/ai/provider.py`)
Zero heavy SDK dependencies — built directly on `httpx.AsyncClient`:
- Supported providers:
  - `openai_compat` — `POST {base_url}/chat/completions` (OpenAI, DeepSeek, OpenRouter, Ollama, vLLM, compatible proxies). Supports image attachments via `image_url` data URIs when `vision_enabled=True`.
  - `gemini` — `POST https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent` with `inline_data` base64 PNG parts for multimodal VLM calls.
- Stored in `.env` (gitignored):
  - `RPGV_LLM_PROVIDER` (`openai_compat` | `gemini`)
  - `RPGV_LLM_BASE_URL`
  - `RPGV_LLM_API_KEY`
  - `RPGV_LLM_MODEL`
  - `RPGV_LLM_VISION` (`true` | `false`)
- Includes `test_llm_connection()` for the UI Settings modal.

### 5.2 Shared Character Dossier (`rpgv/ai/dossier.py`)
Exports `workspaces/<slug>/profiles/dossier.json` (and supports rule-based minor pre-tagging):
- For each speaker, selects **8–15 diverse sample lines** (if available):
  - First appearance line, expressive lines (`!`, `！`, `?`, `？`, `…`, `♡`), longest monologue lines, and evenly spaced representative lines.
  - Each sample includes `clean_text` and `jp_text` (when resolved).
- Includes absolute file paths of `face_image` and up to 2 `portrait_images` so:
  - **Agent / MCP mode**: The coding agent calls `speaker_inspect` or reads `dossier.json`, views the portrait PNGs directly with its native multimodal image reader, and writes structured results back via `speaker_update` MCP tool or `rpgv analyze --import-file`.
  - **API mode**: `rpgv/ai/analyzer.py` reads the exact same dossier, attaches base64 PNGs if vision is enabled, and calls the configured VLM/LLM concurrently (default concurrency 3, with JSON-extraction retry).
- **Rule-based pre-screening (optional, default ON for games with >40 speakers)**:
  - Speakers with `line_count < min_lines` (configurable, default `5`) OR matching generic NPC patterns (`^(?:村民|村人|兵士|衛兵|客|通行人|男|女|老人|子供|少年|少女|システム|system|villager|soldier|guard|man|woman|narrator)[\s\dA-ZＡ-Ｚ０-９]*$`) and no unique face/portrait can be pre-tagged `role_tier='minor'`, `enabled=False`, `ai_reason='Rule pre-screen: low-frequency generic NPC'` at 0 API cost. Users can always override or include them in API analysis.

### 5.3 Structured Analysis Output Contract
```json
{
  "speaker_id": "alice",
  "role_tier": "main",
  "recommended_enabled": true,
  "persona_summary": "自信高傲但内心温柔的年轻魔王，语调优雅略带威严",
  "ai_reason": "核心女主（412句），立绘为黑发金瞳年轻女性",
  "voice_caption": "やや低めで落ち着きと気品のある若い女性の声。堂々としていて少し高飛車だが、時折優しさが滲む話し方。",
  "sample_text": "ふふっ、私に逆らおうだなんて、いい度胸をしているわね。"
}
```
Validation rules before committing to `project.db` + `cast.json`:
- `role_tier` clamped to `{"main", "supporting", "minor", "system", "unknown"}`.
- `voice_caption` trimmed to ≤200 chars, RPG Maker codes stripped.
- `sample_text` trimmed, RPG Maker codes stripped.
- `analysis_status` set to `'done'`.

### 5.4 On-Demand Line Preparation (`rpgv/ai/scripter.py` + `rpgv/pipeline.py`)
Strictly operates on lines where `speakers.enabled = 1` and `lines.status != 'skipped'`:
1. **`prepare_ready_from_jp(db)` (Zero-LLM Track)**: For all enabled speakers' lines that already have `jp_text` (native JP, mirror, or MTool) and status `pending`, sets `tts_text = jp_text`, computes `dedup_key`, and transitions `status = 'prepared'`.
2. **`run_ai_line_scripting(db, mode="translate_missing" | "annotate_style", ...)` (API Track)**:
   - Processes enabled speakers' target lines in context-windowed batches (chunk size 25–40, concurrency 3, cancellation-aware).
   - `translate_missing`: Translates only lines where `jp_text IS NULL OR jp_text = ''` into natural spoken Japanese, preserving character persona from `speakers.persona_summary`.
   - `annotate_style`: Enriches lines with Japanese `style_caption` and Irodori v5 inline tags (`<whisper>`, `<soft>`, `[gasp]`, etc.), strictly validated by `validate_irodori_tags()` (invalid items fall back or retry once rather than corrupting DB).
   - Commits every batch immediately to SQLite for full resumability.
3. **Agent/MCP Track**: Continues supporting `export_ai_chunks` / `import_ai_chunks` AND direct `lines_query` + `lines_update` MCP calls.

---

## 6. Node.js Web Studio (`web/`) & Local Backend (`rpgv/server/`)

### 6.1 Backend Service (`rpgv/server/`)
Built with **Starlette + Uvicorn** (already installed, zero native compilation):
- **`rpgv/server/app.py`**: ASGI app factory binding `127.0.0.1:8765` by default. Serves compiled SPA from `web/dist` (fallback to `index.html` for client routes) when present, plus `/api/*`.
- **`rpgv/server/jobs.py`**: In-memory async `JobManager`:
  - Tracks `job_id`, `slug`, `kind` (`unpack`, `extract`, `assets`, `analyze`, `script`, `cloud_start`, `cloud_stop`, `cast_generate`, `synth`, `inject`, `uninstall`), `status` (`running`, `completed`, `failed`, `cancelled`), `progress` (`done`, `total`, `rate_per_min`, `eta_sec`, `succeeded`, `failed`, `current_label`), `logs` (ring buffer of last 300 lines), and `asyncio.Event` cancellation flag.
  - `run_batch_synthesis()` accepts an optional `cancel_event: asyncio.Event | None` and `on_item_done` callback so the UI can pause/stop mid-batch cleanly and stream newly completed audio links immediately.
  - Auto-stop guard: `synth` job accepts `auto_stop_cloud: bool = True` and wraps execution in `try / finally` calling `stop_gpu_server()` when enabled.
- **`rpgv/server/events.py`**: SSE pub-sub hub (`/api/events`) + 500ms `data_rev` watcher for active workspaces. Emits:
  - `job_update`, `job_log`, `cloud_status`, `workspace_changed`.
- **`rpgv/server/routes.py`**:
  - **System & Settings**:
    - `GET /api/health`
    - `GET /api/fs/browse?path=...` — Local directory/drive browser for picking RPG Maker game folders without typing paths.
    - `GET /api/settings/llm` / `PUT /api/settings/llm` / `POST /api/settings/llm/test` — Masked config read, `.env` write, connectivity probe.
  - **Workspaces & Stage 1**:
    - `GET /api/workspaces` — List all workspaces with summary metrics & engine badges.
    - `POST /api/workspaces` — Launch `init + extract + resolve + assets` job for a new game directory.
    - `GET /api/workspaces/{slug}` — Full workspace config, status summary, stage readiness checklist, cost estimate, and `data_rev`.
    - `POST /api/workspaces/{slug}/extract` / `POST /api/workspaces/{slug}/assets` — Re-extract or refresh faces/portraits.
  - **Stage 2 & 3 (Speakers & Analysis)**:
    - `GET /api/workspaces/{slug}/speakers` — Filterable speaker list (with portrait URLs, candidate audio URLs, locked audio URL, sample lines preview).
    - `GET /api/workspaces/{slug}/speakers/{speaker_id}` — Detailed speaker profile + 15 sample lines + all candidate portraits & audio clips.
    - `PATCH /api/workspaces/{slug}/speakers/{speaker_id}` — Edit `enabled`, `display_name`, `role_tier`, `persona_summary`, `voice_caption`, `sample_text`, `portrait_path`.
    - `POST /api/workspaces/{slug}/speakers/bulk` — Batch actions (`enable_all`, `disable_by_tier`, `disable_below_lines`, `apply_ai_recommendations`, `merge`).
    - `POST /api/workspaces/{slug}/analyze` — Start API VLM/LLM analysis job OR export `profiles/dossier.json`.
  - **Stage 4 (Colab & Audition)**:
    - `GET /api/cloud/status` / `POST /api/cloud/start` / `POST /api/cloud/stop`
    - `POST /api/workspaces/{slug}/cast/generate` — Generate candidates for enabled unlocked speakers (or one speaker with `force=True` and updated caption/seed).
    - `POST /api/workspaces/{slug}/cast/{speaker_id}/lock` — Lock candidate index `N` as canonical reference voice.
    - `POST /api/workspaces/{slug}/cast/{speaker_id}/upload-ref` — Upload a custom local `.wav` as reference audio.
  - **Stage 5 (Lines, Synthesis & Inject)**:
    - `GET /api/workspaces/{slug}/lines` — Paginated, searchable line browser (filter by speaker, status, missing_jp, source_file, query).
    - `PATCH /api/workspaces/{slug}/lines/{line_id}` — Edit `jp_text`, `style_caption`, `tts_text` (runs `validate_irodori_tags` and returns explicit 422 errors if invalid), or reset status to `prepared` for re-synth.
    - `POST /api/workspaces/{slug}/prepare/ready` — Zero-LLM ready transition for enabled speakers' JP lines.
    - `POST /api/workspaces/{slug}/prepare/script` — Start API `translate_missing` or `annotate_style` job for enabled speakers.
    - `POST /api/workspaces/{slug}/synth` — Start batch synthesis job (`concurrency`, `response_format`, `limit`, `speaker`, `dry_run`, `auto_stop_cloud`).
    - `POST /api/workspaces/{slug}/inject` / `POST /api/workspaces/{slug}/uninstall`
  - **Jobs & Media**:
    - `GET /api/jobs` / `GET /api/jobs/{job_id}` / `POST /api/jobs/{job_id}/cancel`
    - `GET /api/media/{slug}/{relpath:path}` — Safe workspace-jailed `FileResponse` serving faces, portraits, cast WAVs, and synthesized OGGs with HTTP `Range` support.

### 6.2 Frontend Application (`web/`)
Tech stack: **React 19 + TypeScript + Vite 6 + Tailwind CSS 4 + Lucide Icons**.
- **Design Language**: Dark audio-studio workbench (`#0f1117` canvas, `#181b24` cards, subtle hairline borders, warm amber/emerald/rose semantic indicators for GPU billing, locked voices, and errors).
- **Persistent Shell**:
  - Top bar: Workspace dropdown + `+ 新建游戏` modal (with interactive local directory browser), **Colab GPU live status pill** (mode, elapsed runtime, red Stop GPU button), active background job drawer toggle, LLM Settings modal.
  - Horizontal 5-step pipeline stepper showing real completion stats per step.
- **5 Focused Views**:
  1. `UnpackView` — Engine/path metadata, Japanese source coverage bar, extracted face/portrait counters, one-click Refresh Assets / Re-extract, live unpack log viewer.
  2. `AnalyzeView` — Dual-mode switcher: API batch VLM/LLM runner (with scope, rule pre-screen threshold, vision toggle, live streaming card results) and Agent/MCP collaboration card (dossier export path, live sync badge showing real-time MCP updates).
  3. `CastRosterView` — Filterable portrait card grid (`main` / `supporting` / `minor` / `system`), one-click bulk presets ("仅启用主角+配角", "关闭路人", "关闭台词 < N 句"), slide-over speaker inspector (portrait switcher, `voice_caption` editor with 200-char counter, `sample_text` editor, sample lines list, Merge Speakers action).
  4. `AuditionView` — Colab `cast` control bar, batch generate candidates button, speaker audition rows with inline HTML5 audio players (`cand_1`, `cand_2`, ... with seek bar & duration), one-click Lock ⭐, inline caption tweak + single-speaker re-roll, custom WAV upload.
  5. `SynthInjectView` — Three stacked cards:
     - **Line Readiness & Inspector**: Enabled-speaker line breakdown, 0-Token Ready / Translate Missing / Style Tag buttons, searchable line editor table with live tag validation & audio playback.
     - **Batch Synthesis Dashboard**: L4 ETA & CU cost estimator, sample-30 vs full-run buttons, Dry-Run toggle, auto-stop Colab checkbox (checked by default), real-time SSE progress bar + speed + recent audio playback + failed-line retry + Cancel button.
     - **Game Injection Panel**: One-click `Inject` / `Uninstall`, `.rpgv.bak` backup badge, injected file counts, and `F7`/`F8` hotkey cheat sheet.

---

## 7. Lightweight Full-Capability MCP Server (`rpgv/mcp_server.py`)

Implemented with `mcp.server.fastmcp.FastMCP("rpgmaker-voice")` over stdio (`python -m rpgv mcp` / `rpgv mcp`).

### Cohesive 11-Tool Surface
1. **`workspace_manage(action, slug?, game_dir?, jp_source?, mtool_json?, include_troops?, narrator?)`**
   - Actions: `list`, `status`, `init`, `extract`, `refresh_assets`.
2. **`speaker_inspect(slug, speaker_id?, tier?, enabled_only?, analysis_status?, min_lines?, search?, limit?)`**
   - Lists filtered speakers, OR when `speaker_id` is given returns full profile, **absolute file paths of cropped face & candidate portraits** (for native multimodal `read_file`), 10–15 diverse sample lines, and candidate/locked audio paths.
3. **`speaker_update(slug, updates?, bulk_action?, merge_from?, merge_into?)`**
   - Batch-updates speakers (`enabled`, `role_tier`, `persona_summary`, `ai_reason`, `voice_caption`, `sample_text`, `display_name`, `portrait_path`), applies bulk presets (`disable_below_lines`, `disable_by_tier`, `enable_tiers`), or merges duplicate speaker IDs. Auto-syncs `cast.json` and bumps `data_rev`.
4. **`dossier_export(slug, only_unanalyzed?, min_lines?, pre_screen_minor?)`**
   - Builds `profiles/dossier.json` and returns stats + file path.
5. **`ai_analyze_speakers(slug, speaker_ids?, only_unanalyzed?, min_lines?, with_images?, pre_screen_minor?)`**
   - Runs configured VLM/LLM API analysis and commits validated profiles.
6. **`lines_query(slug, speaker_id?, status?, missing_jp?, source_file?, search?, offset?, limit?, with_context?)`**
   - Paginated line inspection with optional 2-line surrounding dialogue context.
7. **`lines_update(slug, action, updates?, chunk_size?, only_missing_jp?, speaker?)`**
   - Actions: `patch` (batch update `jp_text`/`style_caption`/`tts_text`/`speaker_id`/`status` with strict Irodori tag validation), `mark_ready_from_jp`, `export_chunks`, `import_chunks`.
8. **`cloud_control(action, mode?, gpu?, max_batch?, reuse?, use_drive?, session?)`**
   - Actions: `status`, `start`, `stop`.
9. **`cast_manage(slug, action, speaker_id?, candidates?, candidate_index?, ref_wav_path?, force?, auto_lock?)`**
   - Actions: `generate`, `list_candidates`, `lock`.
10. **`synth_run(slug, dry_run?, limit?, speaker?, file_filter?, concurrency?, response_format?, m4a?, auto_stop_cloud?)`**
    - Runs batch synthesis with `try/finally` auto-stop guard (`auto_stop_cloud=True` by default for non-dry-run).
11. **`game_inject(slug, action)`**
    - Actions: `inject`, `uninstall`.

### Client Registration Snippet
```json
{
  "mcpServers": {
    "rpgmaker-voice": {
      "command": "python",
      "args": ["-m", "rpgv", "mcp"],
      "cwd": "<path-to-RPGMaker-Voice>"
    }
  }
}
```

---

## 8. CLI Extensions (100% Backward Compatible)

Existing CLI commands remain unchanged. New commands added to `rpgv/cli.py`:
- `rpgv ui [--host 127.0.0.1] [--port 8765] [--no-open]` — Launch local Web Studio server and open browser.
- `rpgv mcp` — Start stdio MCP server.
- `rpgv assets extract <slug>` — Extract/refresh character faces and heuristic portraits.
- `rpgv analyze <slug> [--mode api|dossier] [--min-lines 5] [--only-unanalyzed] [--with-images/--no-images] [--pre-screen/--no-pre-screen]` — Run AI character analysis or export dossier.
- `rpgv prepare ready <slug>` — Transition enabled speakers' existing JP lines directly to `prepared` (0 LLM cost).
- `rpgv cast merge <slug> --from <id1,id2> --into <target_id>` — Merge duplicate speaker IDs cleanly.

---

## 9. Error Handling & Testing Strategy

### Key Failure Modes & Mitigations
- **Concurrent SQLite access (Web UI + MCP + CLI)**: Mitigated via `WAL` + `busy_timeout=5000` and short transactions.
- **Encrypted / missing / malformed game images**: Pure-Python MV/MZ XOR decoder falls back gracefully; Pillow decode errors warn and skip without blocking extraction.
- **Invalid LLM JSON or bad Irodori tags**: Strict JSON extraction + schema normalization + `validate_irodori_tags()` gate; failed items are reported clearly and never corrupt `project.db`.
- **Colab GPU cost leak on crash/cancel**: `try/finally` auto-stop on `synth` jobs + always-visible red Stop GPU button in Web UI top bar + existing wall-clock timeout guards in `stop_gpu_server()`.

### Verification Plan
1. **Python Regression & Unit Tests (`pytest -v`)**:
   - Keep all 22 existing tests passing.
   - Add tests for:
     - `tests/test_pipeline_db.py`: Idempotent schema migration on legacy DBs, `data_rev` bumping, `merge_speakers`, `prepare_ready_from_jp`.
     - `tests/test_portraits.py`: MV/MZ XOR `.rpgmvp`/`.png_` decryption, 4×2 face cropping, Show Picture `231` extraction, filename/alpha/exclusivity portrait heuristic ranking.
     - `tests/test_ai_dual_mode.py`: Dossier generation & diverse line sampling, rule-based minor pre-screening, mocked OpenAI-compat & Gemini VLM analyzer + scripter tag validation.
     - `tests/test_server_api.py`: Starlette TestClient coverage of workspace/speaker/line/settings/media/job/cancel/SSE endpoints and secret masking.
     - `tests/test_mcp_server.py`: End-to-end tool tests for the 11 FastMCP tools including `data_rev` updates, speaker merge, line validation, dry-run synth, and inject/uninstall.
2. **Frontend Build & Typecheck**:
   - `cd web && npx tsc --noEmit && npm run build` passes with zero errors and outputs `web/dist/`.
3. **Real Workspace Zero-GPU Smoke Test**:
   - Run `rpgv assets extract` and `rpgv ui` against existing workspaces (`monmusu_master`, `yongzhan_2022`), verifying real face/portrait rendering, audio playback, MCP live sync, and `dry-run` synthesis in browser.
