"""Starlette REST, SSE, and workspace-jailed media routes for RPGMaker-Voice Web Studio."""

from __future__ import annotations

import asyncio
import json
import os
import re
import string
import tempfile
from pathlib import Path
from typing import Any, Awaitable, Callable

from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.routing import Route

from rpgv.ai.analyzer import analyze_speakers_with_llm
from rpgv.ai.dossier import (
    apply_character_analyses,
    export_character_dossier,
    pre_screen_minor_speakers,
    select_diverse_samples,
)
from rpgv.ai.local_style import annotate_lines_locally
from rpgv.ai.provider import LLMClient, LLMConfig, load_llm_config, masked_llm_config, save_llm_config
from rpgv.ai.scene_director import run_hybrid_scene_annotation
from rpgv.ai.scripter import script_lines_with_llm
from rpgv.assets.portraits import extract_workspace_assets, recommend_merge_candidates
from rpgv.cloud.autodl_ctl import (
    DEFAULT_REMOTE_BASE,
    detect_ssh_backend,
    get_autodl_job_status,
    probe_autodl_host,
    run_autodl_synthesis,
    stop_autodl_worker,
)
from rpgv.cloud.colab_ctl import load_cloud_state, start_gpu_server, stop_gpu_server
from rpgv.cloud.colab_web_ctl import (
    DEFAULT_CHECKPOINT_LINES as COLAB_WEB_DEFAULT_CHECKPOINT_LINES,
    DEFAULT_DRIVE_OUT_DIR as COLAB_WEB_DEFAULT_DRIVE_OUT_DIR,
    _collect_required_voices as _cw_collect_voices,
    export_colab_web_drive,
    generate_colab_web_cell,
    get_colab_web_job_status,
    import_colab_web_bundle,
    pack_browser_drop_bundle,
    probe_colab_web,
    run_colab_web_synthesis,
    stop_colab_web_worker,
)
from rpgv.cloud.kaggle_ctl import (
    cleanup_kaggle_director,
    cleanup_kaggle_resources,
    detect_kaggle_cli,
    get_kaggle_director_status,
    get_kaggle_job_status,
    pull_kaggle_director_results,
    pull_kaggle_results,
    resolve_default_director_model,
    run_kaggle_director,
    run_kaggle_synthesis,
    submit_kaggle_director,
    submit_kaggle_shard,
)
from rpgv.cloud.local_tts import (
    connect_external_tts,
    detect_local_gpu,
    install_local_tts_server,
    start_local_tts_server,
    stop_local_tts_server,
)
from rpgv.cloud.tts_client import IrodoriTTSClient, run_batch_synthesis, run_cast_generation
from rpgv.config import (
    TEMPLATES_DIR,
    TOOLS_DIR,
    CloudState,
    WorkspaceConfig,
    safe_workspace_dir,
    save_workspace_config,
    slugify,
    validate_slug,
)
from rpgv.db import ProjectDB
from rpgv.detect import decrypt_if_needed, detect_game
from rpgv.extract.mv_mz import extract_mv_mz
from rpgv.extract.rgss import extract_rgss
from rpgv.inject.mv_mz_inject import inject_mv_mz, uninstall_mv_mz
from rpgv.inject.vxace_inject import inject_vxace, uninstall_vxace
from rpgv.pipeline import (
    get_workspace_overview,
    list_workspaces,
    lock_custom_ref_audio,
    lock_speaker_candidate,
    open_workspace,
    parse_speaker_row,
    prepare_ready_from_jp,
)
from rpgv.script.jp_resolver import resolve_japanese
from rpgv.script.speaker import assign_speakers_in_db, build_cast_file, sync_cast_file_to_db
from rpgv.server.events import EventHub
from rpgv.server.jobs import DuplicateJobError, JobContext, JobManager, redact_text

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB
_UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MB
_ALLOWED_AUDIO_EXTS = frozenset({".wav", ".ogg", ".flac", ".mp3", ".m4a", ".opus", ".webm"})
_VALID_TIERS = frozenset({"all", "main", "supporting"})
_VALID_SCENE_FILTERS = frozenset({"all", "r18", "non_r18"})
_VALID_ORDERS = frozenset({"asc", "desc"})
_VALID_AUDIO_QUALITY = frozenset({"balanced", "high"})
_VALID_ANALYZE_MODES = frozenset({"api", "dossier", "apply"})
_VALID_SCRIPT_MODES = frozenset({"translate_missing", "annotate_style", "annotate_local", "annotate_hybrid"})
_VALID_CLOUD_MODES = frozenset({"cast", "synth", "full"})
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class _BadRequestError(ValueError):
    """Raised on malformed JSON, invalid types, or invalid request parameters (HTTP 400)."""


def _ws_root(request: Request) -> Path:
    return request.app.state.workspaces_root


def _env_path(request: Request) -> Path:
    return request.app.state.env_path


def _hub(request: Request) -> EventHub:
    return request.app.state.hub


def _jobs(request: Request) -> JobManager:
    return request.app.state.jobs


def _err(message: str, status: int = 400, details: Any = None) -> JSONResponse:
    body: dict[str, Any] = {"error": redact_text(str(message))}
    if details is not None:
        body["details"] = details
    return JSONResponse(body, status_code=status)


def _public_cloud_state(st: CloudState | None) -> dict[str, Any] | None:
    if st is None:
        return None
    return st.public_dict()


async def _json_body(request: Request) -> dict[str, Any]:
    raw_bytes = await request.body()
    if not raw_bytes or not raw_bytes.strip():
        return {}
    try:
        parsed = json.loads(raw_bytes)
    except Exception as exc:
        raise _BadRequestError("Malformed JSON request body.") from exc
    if not isinstance(parsed, dict):
        raise _BadRequestError("JSON request body must be an object.")
    return parsed


def _as_int(
    value: Any,
    default: int,
    *,
    name: str,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if value is None or value == "":
        result = default
    elif isinstance(value, bool):
        raise _BadRequestError(f"Parameter '{name}' must be an integer.")
    else:
        try:
            if isinstance(value, float) and not value.is_integer():
                raise ValueError("non-integer float")
            result = int(str(value).strip()) if isinstance(value, str) else int(value)
        except (TypeError, ValueError) as exc:
            raise _BadRequestError(f"Parameter '{name}' must be an integer.") from exc
    if min_val is not None and result < min_val:
        raise _BadRequestError(f"Parameter '{name}' must be >= {min_val}.")
    if max_val is not None and result > max_val:
        raise _BadRequestError(f"Parameter '{name}' must be <= {max_val}.")
    return result


def _as_opt_int(
    value: Any,
    *,
    name: str,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int | None:
    if value is None or value == "":
        return None
    return _as_int(value, 0, name=name, min_val=min_val, max_val=max_val)


def _as_bool(value: Any, default: bool = False, *, name: str = "flag") -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off", ""):
            return False
    raise _BadRequestError(f"Parameter '{name}' must be a boolean.")


def _validate_ws_slug(slug: str, ws_root: Path) -> tuple[str, Path]:
    clean = validate_slug(slug)
    ws = safe_workspace_dir(clean, ws_root)
    return clean, ws


def _is_valid_audio_magic(header: bytes, ext: str) -> bool:
    if len(header) < 4:
        return False
    if ext == ".wav":
        return len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE"
    if ext in (".ogg", ".opus"):
        return header[:4] == b"OggS"
    if ext == ".flac":
        return header[:4] == b"fLaC"
    if ext == ".mp3":
        return header[:3] == b"ID3" or (header[0] == 0xFF and (header[1] & 0xE0) == 0xE0)
    if ext == ".m4a":
        return len(header) >= 8 and header[4:8] == b"ftyp"
    if ext == ".webm":
        return header[:4] == b"\x1a\x45\xdf\xa3"
    return False


def _bump_db_rev_safe(ws: Path) -> int | None:
    db_path = ws / "project.db"
    if not db_path.exists():
        return None
    try:
        with ProjectDB(db_path) as d:
            d.init_schema()
            return d.bump_rev()
    except Exception:
        return None


def _start_job(
    request: Request,
    *,
    kind: str,
    slug: str,
    runner: Callable[[JobContext], Awaitable[dict[str, Any]]],
) -> JSONResponse:
    try:
        job = _jobs(request).start(kind=kind, slug=slug, runner=runner)
    except DuplicateJobError as exc:
        return JSONResponse(
            {
                "error": str(exc),
                "existing_job_id": exc.existing_job["job_id"],
                "job": exc.existing_job,
            },
            status_code=409,
        )
    return JSONResponse({"job": job}, status_code=202)


# --- Health & SSE ---

async def api_health(request: Request) -> JSONResponse:
    st = await asyncio.to_thread(load_cloud_state)
    return JSONResponse({
        "ok": True,
        "cloud_active": st is not None,
        "cloud": _public_cloud_state(st),
    })


async def api_events(request: Request) -> StreamingResponse:
    return StreamingResponse(
        _hub(request).subscribe(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# --- Local Directory Browser (for picking RPG Maker game folders) ---

def _fs_browse_sync(raw_path: str) -> tuple[int, dict[str, Any]]:
    if not raw_path:
        if os.name == "nt":
            drives = []
            for ch in string.ascii_uppercase:
                p = Path(f"{ch}:\\")
                if p.exists():
                    drives.append({"name": f"{ch}:\\", "path": str(p), "is_dir": True, "is_rpgmaker": False})
            return 200, {"current": "", "parent": "", "entries": drives}
        raw_path = "/"

    target = Path(raw_path)
    if not target.exists() or not target.is_dir():
        return 404, {"error": f"Directory not found: {raw_path}"}

    entries: list[dict[str, Any]] = []
    try:
        for child in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if not child.is_dir():
                continue
            if child.name.startswith(".") or child.name in ("$RECYCLE.BIN", "System Volume Information"):
                continue
            is_rm = (
                (child / "www" / "data" / "System.json").exists()
                or (child / "data" / "System.json").exists()
                or (child / "Data").exists()
                or any(child.glob("*.rgss3a"))
                or any(child.glob("*.rgss2a"))
                or any(child.glob("*.rgssad"))
            )
            entries.append({
                "name": child.name,
                "path": str(child),
                "is_dir": True,
                "is_rpgmaker": is_rm,
            })
            if len(entries) >= 300:
                break
    except PermissionError:
        return 403, {"error": f"Permission denied: {raw_path}"}

    parent = str(target.parent) if target.parent != target else ""
    return 200, {"current": str(target), "parent": parent, "entries": entries}


async def api_fs_browse(request: Request) -> JSONResponse:
    raw_path = (request.query_params.get("path") or "").strip()
    status, payload = await asyncio.to_thread(_fs_browse_sync, raw_path)
    return JSONResponse(payload, status_code=status)


# --- LLM / VLM Settings ---

async def api_get_llm_settings(request: Request) -> JSONResponse:
    res = await asyncio.to_thread(masked_llm_config, env_path=_env_path(request))
    return JSONResponse(res)


async def api_put_llm_settings(request: Request) -> JSONResponse:
    try:
        body = await _json_body(request)
        vision = body.get("vision")
        if vision is not None:
            vision = _as_bool(vision, name="vision")
    except _BadRequestError as exc:
        return _err(str(exc), status=400)

    def _save() -> dict[str, Any]:
        cur = load_llm_config(env_path=_env_path(request))
        new_cfg = LLMConfig(
            provider="gemini" if str(body.get("provider", cur.provider)).lower() == "gemini" else "openai_compat",
            base_url=str(body.get("base_url", cur.base_url)),
            api_key=str(body.get("api_key", "")),
            model=str(body.get("model", cur.model)),
            vision=cur.vision if vision is None else vision,
        )
        return save_llm_config(new_cfg, env_path=_env_path(request), preserve_existing_key_if_empty=True)

    masked = await asyncio.to_thread(_save)
    return JSONResponse(masked)


async def api_test_llm_settings(request: Request) -> JSONResponse:
    cfg = await asyncio.to_thread(load_llm_config, env_path=_env_path(request))
    if not cfg.api_key and "localhost" not in cfg.base_url and "127.0.0.1" not in cfg.base_url:
        return _err("未配置 LLM API Key，请先填写并保存。", status=400)
    try:
        async with LLMClient(cfg, timeout=25.0) as client:
            res = await client.test_connection()
        return JSONResponse(res)
    except Exception as exc:
        return _err(f"连通性测试失败: {type(exc).__name__}", status=502)


# --- Workspaces & Stage 1 ---

async def api_list_workspaces(request: Request) -> JSONResponse:
    ws_list = await asyncio.to_thread(list_workspaces, _ws_root(request))
    return JSONResponse({"workspaces": ws_list})


def _run_extract_pipeline_sync(
    ws: Path,
    cfg: WorkspaceConfig,
    *,
    include_troops: bool = False,
    cancel_event: Any = None,
    log_fn=None,
) -> dict[str, Any]:
    if cancel_event is not None and cancel_event.is_set():
        return {"cancelled": True}
    with ProjectDB(ws / "project.db") as db:
        db.init_schema()
        data_dir = Path(cfg.data_dir)
        if log_fn:
            log_fn(f"Extracting dialogues from {data_dir} ({cfg.engine.upper()})...")
        if cfg.engine in ("mv", "mz"):
            lines, actors = extract_mv_mz(
                data_dir,
                include_troops=include_troops,
                actor_overrides=cfg.actor_name_overrides,
                extra_skip_patterns=cfg.skip_patterns,
            )
        else:
            lines, actors = extract_rgss(
                data_dir,
                include_troops=include_troops,
                actor_overrides=cfg.actor_name_overrides,
                extra_skip_patterns=cfg.skip_patterns,
            )
        if cancel_event is not None and cancel_event.is_set():
            return {"cancelled": True}

        rows = [
            {
                "loc_key": ln.loc_key,
                "source_file": ln.source_file,
                "map_id": ln.map_id,
                "event_id": ln.event_id,
                "page_index": ln.page_index,
                "cmd_index": ln.cmd_index,
                "face_name": ln.face_name,
                "face_index": ln.face_index,
                "picture_name": ln.picture_name,
                "bgm_name": ln.bgm_name,
                "scene_cues": ln.scene_cues,
                "raw_speaker": ln.raw_speaker,
                "raw_text": ln.raw_text,
                "clean_text": ln.clean_text,
                "text_hash": ln.text_hash,
                "status": "skipped" if ln.skip_reason else "pending",
                "skip_reason": ln.skip_reason,
            }
            for ln in lines
        ]
        db.insert_lines(rows)
        if cancel_event is not None and cancel_event.is_set():
            return {"cancelled": True}
        if log_fn:
            log_fn(f"Extracted {len(rows)} blocks ({len(actors)} actors). Assigning speakers...")
        spk_stats = assign_speakers_in_db(db, narrator_enabled=cfg.narrator_enabled)
        if cancel_event is not None and cancel_event.is_set():
            return {"cancelled": True}

        if log_fn:
            log_fn("Resolving native JP / JP mirror / MTool dictionary...")
        jp_mirror = None
        if cfg.jp_source_dir and Path(cfg.jp_source_dir).exists():
            jp_det = detect_game(Path(cfg.jp_source_dir))
            if jp_det.data_dir:
                jp_lines, _ = (
                    extract_mv_mz(jp_det.data_dir)
                    if jp_det.engine in ("mv", "mz")
                    else extract_rgss(jp_det.data_dir)
                )
                jp_mirror = {ln.loc_key: ln for ln in jp_lines}
        mtool_path = Path(cfg.mtool_json) if cfg.mtool_json else None
        jp_stats = resolve_japanese(db, mtool_json=mtool_path, jp_mirror_lines=jp_mirror)
        if cancel_event is not None and cancel_event.is_set():
            return {"cancelled": True}

        if log_fn:
            log_fn("Cropping character faces & ranking Show Picture (231) portraits...")
        asset_stats = extract_workspace_assets(cfg, db, ws)
        build_cast_file(db, ws / "cast" / "cast.json")
        return {
            "blocks": len(rows),
            "actors": len(actors),
            "speakers": spk_stats["speakers"],
            "jp_resolution": jp_stats,
            "assets": asset_stats,
        }


async def api_create_workspace(request: Request) -> JSONResponse:
    try:
        body = await _json_body(request)
        narrator = _as_bool(body.get("narrator_enabled"), False, name="narrator_enabled")
        include_troops = _as_bool(body.get("include_troops"), False, name="include_troops")
        overwrite = _as_bool(body.get("overwrite"), False, name="overwrite")
    except _BadRequestError as exc:
        return _err(str(exc), status=400)

    game_dir_s = str(body.get("game_dir") or "").strip()
    if not game_dir_s:
        return _err("game_dir is required.")
    game_dir = Path(game_dir_s)
    if not game_dir.exists() or not game_dir.is_dir():
        return _err(f"Game directory does not exist: {game_dir_s}", status=404)

    raw_slug = str(body.get("slug") or "").strip() or slugify(game_dir.name)
    try:
        ws_slug, ws = _validate_ws_slug(raw_slug, _ws_root(request))
    except ValueError as exc:
        return _err(f"Invalid workspace slug: {exc}", status=400)

    if (ws / "workspace.json").exists() and not overwrite:
        return _err(
            f"Workspace '{ws_slug}' already exists. Pass overwrite=true to overwrite.",
            status=409,
        )

    try:
        det = await asyncio.to_thread(detect_game, game_dir)
    except Exception as exc:
        return _err(f"Unrecognized RPG Maker game directory: {exc}", status=400)

    jp_source = str(body.get("jp_source_dir") or "").strip()
    mtool_json = str(body.get("mtool_json") or "").strip() or (str(det.mtool_json) if det.mtool_json else "")

    async def _runner(ctx: JobContext) -> dict[str, Any]:
        if ctx.cancel_event.is_set():
            return {"cancelled": True}
        ws.mkdir(parents=True, exist_ok=True)
        ctx.log(f"Detected {det.engine.upper()} at {det.root_dir}")
        decrypted_dir = ws / "decrypted"
        data_dir = await asyncio.to_thread(decrypt_if_needed, det, decrypted_dir, TOOLS_DIR)
        if ctx.cancel_event.is_set():
            return {"cancelled": True}
        cfg = WorkspaceConfig(
            slug=ws_slug,
            game_dir=str(det.root_dir),
            engine=det.engine,
            data_dir=str(data_dir),
            audio_dir=str(det.audio_dir or ""),
            decrypted_dir=str(decrypted_dir) if det.encrypted and det.data_dir is None else "",
            jp_source_dir=jp_source,
            mtool_json=mtool_json,
            narrator_enabled=narrator,
        )
        await asyncio.to_thread(save_workspace_config, cfg, ws / "workspace.json")
        ctx.progress(1, 3, "unpack")
        res = await asyncio.to_thread(
            _run_extract_pipeline_sync,
            ws,
            cfg,
            include_troops=include_troops,
            cancel_event=ctx.cancel_event,
            log_fn=ctx.log,
        )
        if res.get("cancelled"):
            return res
        ctx.progress(3, 3, "done")
        return {"slug": ws_slug, **res}

    resp = _start_job(request, kind="unpack", slug=ws_slug, runner=_runner)
    if resp.status_code == 202:
        data = json.loads(resp.body)
        return JSONResponse({"slug": ws_slug, "job": data["job"]}, status_code=202)
    return resp


async def api_get_workspace(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
    except ValueError as exc:
        return _err(f"Invalid workspace slug: {exc}", status=400)
    try:
        overview = await asyncio.to_thread(get_workspace_overview, slug, _ws_root(request))
        return JSONResponse(overview)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)


async def api_reextract_workspace(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        body = await _json_body(request)
        include_troops = _as_bool(body.get("include_troops"), False, name="include_troops")
    except (ValueError, _BadRequestError) as exc:
        return _err(str(exc), status=400)

    def _open() -> tuple[Path, WorkspaceConfig]:
        ws_p, cfg_p, db_p = open_workspace(slug, _ws_root(request))
        db_p.close()
        return ws_p, cfg_p

    try:
        ws, cfg = await asyncio.to_thread(_open)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

    async def _runner(ctx: JobContext) -> dict[str, Any]:
        return await asyncio.to_thread(
            _run_extract_pipeline_sync,
            ws,
            cfg,
            include_troops=include_troops,
            cancel_event=ctx.cancel_event,
            log_fn=ctx.log,
        )

    return _start_job(request, kind="extract", slug=slug, runner=_runner)


async def api_refresh_assets(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
    except ValueError as exc:
        return _err(str(exc), status=400)

    def _open() -> tuple[Path, WorkspaceConfig]:
        ws_p, cfg_p, db_p = open_workspace(slug, _ws_root(request))
        db_p.close()
        return ws_p, cfg_p

    try:
        ws, cfg = await asyncio.to_thread(_open)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

    async def _runner(ctx: JobContext) -> dict[str, Any]:
        if ctx.cancel_event.is_set():
            return {"cancelled": True}
        ctx.log("Extracting cropped character faces and ranking Show Picture portraits...")

        def _do():
            with ProjectDB(ws / "project.db") as d:
                d.init_schema()
                return extract_workspace_assets(cfg, d, ws)

        res = await asyncio.to_thread(_do)
        ctx.log(f"Assets ready: {res}")
        return res

    return _start_job(request, kind="assets", slug=slug, runner=_runner)


# --- Stage 2 & 3: Speakers & AI Character Analysis ---

async def api_list_speakers(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    qp = request.query_params
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        min_lines = _as_int(qp.get("min_lines"), 0, name="min_lines", min_val=0)
    except (ValueError, _BadRequestError) as exc:
        return _err(str(exc), status=400)

    tier_filter = (qp.get("tier") or "").strip()
    enabled_filter = (qp.get("enabled") or "").strip().lower()
    analysis_filter = (qp.get("analysis_status") or "").strip().lower()
    search = (qp.get("search") or "").strip().lower()

    def _work() -> dict[str, Any]:
        ws, _, db = open_workspace(slug, _ws_root(request))
        try:
            rows = db.get_speakers(enabled_only=False)
            items = []
            for r in rows:
                sp = parse_speaker_row(r, ws)
                if tier_filter and sp["role_tier"] != tier_filter:
                    continue
                if enabled_filter == "true" and not sp["enabled"]:
                    continue
                if enabled_filter == "false" and sp["enabled"]:
                    continue
                if analysis_filter and sp["analysis_status"] != analysis_filter:
                    continue
                if min_lines > 0 and sp["line_count"] < min_lines:
                    continue
                if search:
                    hay = f"{sp['speaker_id']} {sp['display_name']} {sp['persona_summary']} {' '.join(sp['aliases'])}".lower()
                    if search not in hay:
                        continue
                items.append(sp)
            return {"total": len(items), "speakers": items}
        finally:
            db.close()

    try:
        return JSONResponse(await asyncio.to_thread(_work))
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)


async def api_get_speaker(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    sid = request.path_params["speaker_id"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
    except ValueError as exc:
        return _err(str(exc), status=400)

    def _work() -> dict[str, Any] | None:
        ws, _, db = open_workspace(slug, _ws_root(request))
        try:
            row = db.get_speaker(sid)
            if not row:
                return None
            sp = parse_speaker_row(row, ws)
            samples = select_diverse_samples(db, sid, limit=15)
            return {"speaker": sp, "sample_lines": samples}
        finally:
            db.close()

    try:
        res = await asyncio.to_thread(_work)
        if res is None:
            return _err(f"Speaker '{sid}' not found.", status=404)
        return JSONResponse(res)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)


async def api_merge_candidates(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    sid = request.path_params["speaker_id"]
    qp = request.query_params
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        limit = _as_int(qp.get("limit"), 25, name="limit", min_val=1, max_val=200)
    except (ValueError, _BadRequestError) as exc:
        return _err(str(exc), status=400)

    q = (qp.get("q") or "").strip()
    include_visual = (qp.get("visual") or "true").lower() not in ("0", "false", "no")

    def _work() -> list[dict[str, Any]]:
        ws, _, db = open_workspace(slug, _ws_root(request))
        try:
            return recommend_merge_candidates(
                db,
                ws,
                sid,
                query=q,
                limit=limit,
                include_visual=include_visual,
            )
        finally:
            db.close()

    try:
        candidates = await asyncio.to_thread(_work)
        return JSONResponse({"candidates": candidates})
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)


async def api_patch_speaker(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    sid = request.path_params["speaker_id"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        body = await _json_body(request)
        if "enabled" in body and body["enabled"] is not None:
            _as_bool(body["enabled"], name="enabled")
    except (ValueError, _BadRequestError) as exc:
        return _err(str(exc), status=400)

    def _work() -> tuple[dict[str, Any], int]:
        ws, _, db = open_workspace(slug, _ws_root(request))
        try:
            if not db.get_speaker(sid):
                raise KeyError(f"Speaker '{sid}' not found.")
            kwargs: dict[str, Any] = {}
            for field in (
                "display_name",
                "role_tier",
                "persona_summary",
                "ai_reason",
                "portrait_path",
                "analysis_status",
                "voice_caption",
                "sample_text",
            ):
                if field in body and body[field] is not None:
                    val = str(body[field])
                    if field == "voice_caption":
                        val = val[:200]
                    kwargs[field] = val
            if "enabled" in body and body["enabled"] is not None:
                kwargs["enabled"] = _as_bool(body["enabled"], name="enabled")
            db.update_speaker_cast(sid, **kwargs)
            build_cast_file(db, ws / "cast" / "cast.json", refresh_counts=False, lookup_samples=False)
            updated = parse_speaker_row(db.get_speaker(sid), ws)  # type: ignore[arg-type]
            return updated, db.get_data_rev()
        finally:
            db.close()

    try:
        updated, rev = await asyncio.to_thread(_work)
        _hub(request).publish_threadsafe("workspace_changed", {"slug": slug, "data_rev": rev})
        return JSONResponse({"speaker": updated})
    except (FileNotFoundError, KeyError) as exc:
        return _err(str(exc), status=404)
    except ValueError as exc:
        return _err(str(exc), status=400)
    except Exception as exc:
        return _err(f"Update speaker failed: {exc}", status=500)


async def api_bulk_speakers(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        body = await _json_body(request)
        min_lines = _as_int(body.get("min_lines"), 5, name="min_lines", min_val=0)
        only_unanalyzed = _as_bool(body.get("only_unanalyzed"), True, name="only_unanalyzed")
    except (ValueError, _BadRequestError) as exc:
        return _err(str(exc), status=400)

    action = str(body.get("action") or "").strip()

    def _work() -> tuple[dict[str, Any], int]:
        ws, _, db = open_workspace(slug, _ws_root(request))
        try:
            if action == "merge":
                sources = list(body.get("source_ids") or [])
                target = str(body.get("target_id") or "").strip()
                res = db.merge_speakers(sources, target)
                build_cast_file(db, ws / "cast" / "cast.json", refresh_counts=False, lookup_samples=False)
                return res, db.get_data_rev()
            if action == "pre_screen_minor":
                res = pre_screen_minor_speakers(
                    db,
                    min_lines=min_lines,
                    only_unanalyzed=only_unanalyzed,
                )
                build_cast_file(db, ws / "cast" / "cast.json", refresh_counts=False, lookup_samples=False)
                return res, db.get_data_rev()
            affected = db.bulk_update_speakers(
                action,
                min_lines=min_lines,
                tiers=body.get("tiers"),
                speaker_ids=body.get("speaker_ids"),
            )
            build_cast_file(db, ws / "cast" / "cast.json", refresh_counts=False, lookup_samples=False)
            return {"action": action, "affected": affected}, db.get_data_rev()
        finally:
            db.close()

    try:
        res, rev = await asyncio.to_thread(_work)
        _hub(request).publish_threadsafe("workspace_changed", {"slug": slug, "data_rev": rev})
        return JSONResponse(res)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)
    except ValueError as exc:
        return _err(str(exc), status=400)
    except Exception as exc:
        return _err(f"Bulk speaker operation failed: {exc}", status=500)


async def api_analyze_speakers(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        body = await _json_body(request)
        mode = str(body.get("mode") if body.get("mode") is not None else "api").strip().lower()
        if mode not in _VALID_ANALYZE_MODES:
            return _err(
                f"Invalid mode '{mode}'. Expected one of: {', '.join(sorted(_VALID_ANALYZE_MODES))}.",
                status=400,
            )
        min_lines = _as_int(body.get("min_lines"), 1, name="min_lines", min_val=0)
        only_unanalyzed = _as_bool(body.get("only_unanalyzed"), True, name="only_unanalyzed")
        with_images = _as_bool(body.get("with_images"), True, name="with_images")
        pre_screen = _as_bool(body.get("pre_screen_minor"), True, name="pre_screen_minor")
    except (ValueError, _BadRequestError) as exc:
        return _err(str(exc), status=400)

    speaker_ids = body.get("speaker_ids") or None
    if speaker_ids is not None and not isinstance(speaker_ids, list):
        return _err("Parameter 'speaker_ids' must be a list.", status=400)

    if mode == "dossier":
        def _dossier() -> dict[str, Any]:
            ws, _, db = open_workspace(slug, _ws_root(request))
            try:
                pre = (
                    pre_screen_minor_speakers(db, min_lines=max(2, min_lines), only_unanalyzed=only_unanalyzed)
                    if pre_screen
                    else {"pre_screened": 0}
                )
                res = export_character_dossier(
                    db, ws, only_unanalyzed=only_unanalyzed, min_lines=min_lines, speaker_ids=speaker_ids
                )
                build_cast_file(db, ws / "cast" / "cast.json")
                return {
                    "mode": "dossier",
                    "dossier_path": res["dossier_path"],
                    "count": res["count"],
                    "pre_screened": pre["pre_screened"],
                }
            finally:
                db.close()

        try:
            return JSONResponse(await asyncio.to_thread(_dossier))
        except FileNotFoundError as exc:
            return _err(str(exc), status=404)

    if mode == "apply":
        raw_items = body.get("items")
        if raw_items is not None and not isinstance(raw_items, list):
            return _err("Parameter 'items' must be a list.", status=400)
        items = list(raw_items or [])

        def _apply() -> tuple[dict[str, Any], int]:
            ws, _, db = open_workspace(slug, _ws_root(request))
            try:
                res = apply_character_analyses(db, ws, items)
                return res, db.get_data_rev()
            finally:
                db.close()

        try:
            res, rev = await asyncio.to_thread(_apply)
            _hub(request).publish_threadsafe("workspace_changed", {"slug": slug, "data_rev": rev})
            return JSONResponse(res)
        except FileNotFoundError as exc:
            return _err(str(exc), status=404)

    # mode == "api"
    def _open_ws() -> Path:
        ws_p, _, db_p = open_workspace(slug, _ws_root(request))
        db_p.close()
        return ws_p

    try:
        ws = await asyncio.to_thread(_open_ws)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

    llm_cfg = await asyncio.to_thread(load_llm_config, env_path=_env_path(request))
    if not llm_cfg.api_key and "localhost" not in llm_cfg.base_url and "127.0.0.1" not in llm_cfg.base_url:
        return _err("未配置 LLM API Key，请先在右上角「AI 模型设置」填写，或使用 Agent/MCP 协作模式。", status=400)

    async def _runner(ctx: JobContext) -> dict[str, Any]:
        ctx.log(f"Starting AI character analysis via {llm_cfg.provider}/{llm_cfg.model} (vision={with_images and llm_cfg.vision})")
        with ProjectDB(ws / "project.db") as d:
            d.init_schema()
            async with LLMClient(llm_cfg) as client:
                return await analyze_speakers_with_llm(
                    d,
                    ws,
                    client,
                    speaker_ids=speaker_ids,
                    only_unanalyzed=only_unanalyzed,
                    min_lines=min_lines,
                    with_images=with_images,
                    pre_screen_minor=pre_screen,
                    cancel_event=ctx.cancel_event,
                    on_progress=lambda done, total, lbl, sp: (
                        ctx.progress(done, total, lbl),
                        ctx.log(
                            f"[{done}/{total}] {lbl}: {sp['role_tier']} | {sp['persona_summary']}"
                            if sp
                            else f"[{done}/{total}] {lbl}"
                        ),
                    ),
                )

    return _start_job(request, kind="analyze", slug=slug, runner=_runner)


# --- Stage 4: Cloud Colab Control & Voice Casting ---

async def api_cloud_status(request: Request) -> JSONResponse:
    st = await asyncio.to_thread(load_cloud_state)
    return JSONResponse({"active": st is not None, "state": _public_cloud_state(st)})


async def api_cloud_start(request: Request) -> JSONResponse:
    try:
        body = await _json_body(request)
        mode = str(body.get("mode") or "cast")
        if mode not in _VALID_CLOUD_MODES:
            return _err("mode must be cast, synth, or full.", status=400)
        max_batch = _as_int(body.get("max_batch"), 12, name="max_batch", min_val=1, max_val=128)
        reuse = _as_bool(body.get("reuse"), False, name="reuse")
        use_drive = _as_bool(body.get("use_drive"), False, name="use_drive")
    except _BadRequestError as exc:
        return _err(str(exc), status=400)

    gpu = str(body.get("gpu") or "L4")
    session = str(body.get("session") or "rpgvoice-gpu")

    async def _runner(ctx: JobContext) -> dict[str, Any]:
        if ctx.cancel_event.is_set():
            return {"cancelled": True}
        ctx.log(f"Starting Colab {gpu} server (mode={mode}, reuse={reuse}, max_batch={max_batch})...")
        st = await asyncio.to_thread(
            start_gpu_server,
            mode=mode,  # type: ignore[arg-type]
            gpu=gpu,
            session=session,
            max_batch_size=max_batch,
            reuse_session=reuse,
            use_drive=use_drive,
        )
        pub = _public_cloud_state(st)
        _hub(request).publish_threadsafe("cloud_status", {"active": True, "state": pub})
        ctx.log(f"Colab TTS ready: {st.url} ({st.checkpoint})")
        return pub or {}

    return _start_job(request, kind="cloud_start", slug="", runner=_runner)


async def api_cloud_stop(request: Request) -> JSONResponse:
    try:
        body = await _json_body(request)
    except _BadRequestError as exc:
        return _err(str(exc), status=400)
    session = str(body.get("session") or "").strip() or None

    async def _runner(ctx: JobContext) -> dict[str, Any]:
        if ctx.cancel_event.is_set():
            return {"cancelled": True}
        ctx.log("Stopping active TTS server (Colab / Local / External)...")
        await asyncio.to_thread(stop_gpu_server, session=session)
        _hub(request).publish_threadsafe("cloud_status", {"active": False, "state": None})
        ctx.log("TTS backend stopped.")
        return {"stopped": True}

    return _start_job(request, kind="cloud_stop", slug="", runner=_runner)


async def api_local_tts_detect(request: Request) -> JSONResponse:
    info = await asyncio.to_thread(detect_local_gpu)
    st = await asyncio.to_thread(load_cloud_state)
    return JSONResponse({"hardware": info, "active": st is not None, "state": _public_cloud_state(st)})


async def api_local_tts_install(request: Request) -> JSONResponse:
    try:
        body = await _json_body(request)
        update = _as_bool(body.get("update"), False, name="update")
    except _BadRequestError as exc:
        return _err(str(exc), status=400)

    async def _runner(ctx: JobContext) -> dict[str, Any]:
        if ctx.cancel_event.is_set():
            return {"cancelled": True}
        out = await asyncio.to_thread(install_local_tts_server, update=update, log_fn=ctx.log)
        return {"server_dir": str(out)}

    return _start_job(request, kind="local_tts_install", slug="", runner=_runner)


async def api_local_tts_start(request: Request) -> JSONResponse:
    try:
        body = await _json_body(request)
        mode = str(body.get("mode") or "synth")
        if mode not in _VALID_CLOUD_MODES:
            return _err("mode must be cast, synth, or full.", status=400)
        port = _as_int(body.get("port"), 8088, name="port", min_val=1, max_val=65535)
        max_batch = _as_int(body.get("max_batch"), 0, name="max_batch", min_val=0, max_val=128)
    except _BadRequestError as exc:
        return _err(str(exc), status=400)

    host = str(body.get("host") or "127.0.0.1").strip()
    precision = str(body.get("precision") or "bf16").strip()
    model_path = str(body.get("model_path") or "").strip()
    codec_path = str(body.get("codec_path") or "").strip()

    async def _runner(ctx: JobContext) -> dict[str, Any]:
        if ctx.cancel_event.is_set():
            return {"cancelled": True}
        st = await asyncio.to_thread(
            start_local_tts_server,
            mode=mode,  # type: ignore[arg-type]
            host=host,
            port=port,
            max_batch=max_batch,
            precision=precision,
            model_path=model_path,
            codec_path=codec_path,
            log_fn=ctx.log,
        )
        pub = _public_cloud_state(st)
        _hub(request).publish_threadsafe("cloud_status", {"active": True, "state": pub})
        return pub or {}

    return _start_job(request, kind="local_tts_start", slug="", runner=_runner)


async def api_local_tts_connect(request: Request) -> JSONResponse:
    try:
        body = await _json_body(request)
    except _BadRequestError as exc:
        return _err(str(exc), status=400)
    url = str(body.get("url") or "").strip()
    if not url:
        return _err("url is required.", status=400)
    api_key = str(body.get("api_key") or "").strip()
    mode = str(body.get("mode") or "synth")
    if mode not in _VALID_CLOUD_MODES:
        return _err("mode must be cast, synth, or full.", status=400)
    gpu_label = str(body.get("gpu_label") or "local/external").strip()
    try:
        st = await asyncio.to_thread(
            connect_external_tts,
            url,
            api_key=api_key,
            mode=mode,  # type: ignore[arg-type]
            gpu_label=gpu_label,
        )
        pub = _public_cloud_state(st)
        _hub(request).publish_threadsafe("cloud_status", {"active": True, "state": pub})
        return JSONResponse({"active": True, "state": pub})
    except Exception as exc:
        return _err(str(exc), status=400)


async def api_local_tts_stop(request: Request) -> JSONResponse:
    res = await asyncio.to_thread(stop_local_tts_server)
    _hub(request).publish_threadsafe("cloud_status", {"active": False, "state": None})
    return JSONResponse(res)


async def api_cast_generate(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        body = await _json_body(request)
        candidates = _as_int(body.get("candidates"), 2, name="candidates", min_val=1, max_val=6)
        speaker_filter = str(body.get("speaker_id") or "").strip() or None
        force = _as_bool(body.get("force"), bool(speaker_filter), name="force")
        auto_lock = _as_bool(body.get("auto_lock"), False, name="auto_lock")
        seed_override = _as_opt_int(body.get("seed"), name="seed")
    except (ValueError, _BadRequestError) as exc:
        return _err(str(exc), status=400)

    st = await asyncio.to_thread(load_cloud_state)
    if not st:
        return _err("当前未连接 TTS 服务，请先启动本地 GPU / 连接自建服务，或启动 Colab (Cast 模式)。", status=400)

    def _open() -> Path:
        ws_p, _, db_p = open_workspace(slug, _ws_root(request))
        db_p.close()
        return ws_p

    try:
        ws = await asyncio.to_thread(_open)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

    async def _runner(ctx: JobContext) -> dict[str, Any]:
        if ctx.cancel_event.is_set():
            return {"cancelled": True}
        with ProjectDB(ws / "project.db") as d:
            d.init_schema()
            cast_path = ws / "cast" / "cast.json"
            build_cast_file(d, cast_path)
            ctx.log(f"Generating {candidates} candidate(s) on {st.url} (speaker={speaker_filter or 'all enabled'})...")
            async with IrodoriTTSClient(st.url, st.api_key) as client:
                res = await run_cast_generation(
                    client,
                    cast_path,
                    ws,
                    candidates=candidates,
                    speaker_filter=speaker_filter,
                    auto_lock_first=auto_lock,
                    force=force,
                    seed_override=seed_override,
                    on_progress=lambda msg: ctx.log(msg),
                )
            sync_cast_file_to_db(d, cast_path)
            return res

    return _start_job(request, kind="cast_generate", slug=slug, runner=_runner)


async def api_cast_lock(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    sid = request.path_params["speaker_id"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        body = await _json_body(request)
        cand_idx = _as_int(body.get("candidate"), 1, name="candidate", min_val=1)
    except (ValueError, _BadRequestError) as exc:
        return _err(str(exc), status=400)

    def _work() -> tuple[dict[str, Any], int]:
        ws, _, db = open_workspace(slug, _ws_root(request))
        try:
            res = lock_speaker_candidate(ws, db, sid, cand_idx)
            return res, db.get_data_rev()
        finally:
            db.close()

    try:
        res, rev = await asyncio.to_thread(_work)
        _hub(request).publish_threadsafe("workspace_changed", {"slug": slug, "data_rev": rev})
        return JSONResponse(res)
    except (FileNotFoundError, ValueError) as exc:
        return _err(str(exc), status=404)


async def api_cast_upload_ref(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    sid = request.path_params["speaker_id"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
    except ValueError as exc:
        return _err(str(exc), status=400)

    # Pre-check Content-Length to reject oversized uploads before parsing body.
    cl_raw = (request.headers.get("content-length") or "").strip()
    if cl_raw:
        try:
            if int(cl_raw) > MAX_UPLOAD_BYTES:
                return _err(f"Upload exceeds maximum size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.", status=413)
        except ValueError:
            return _err("Invalid Content-Length header.", status=400)

    def _check_ws() -> Path:
        ws_p, _, db_p = open_workspace(slug, _ws_root(request))
        db_p.close()
        return ws_p

    try:
        ws = await asyncio.to_thread(_check_ws)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

    tmp_path: Path | None = None
    try:
        form = await request.form()
        upload = form.get("file")
        ref_text = str(form.get("ref_text") or "").strip() or None
        if upload is None or not hasattr(upload, "read"):
            return _err("Multipart 'file' field is required.", status=400)

        orig_name = str(getattr(upload, "filename", "") or "")
        ext = Path(orig_name).suffix.lower() or ".wav"
        if ext not in _ALLOWED_AUDIO_EXTS:
            return _err(
                f"Unsupported audio file extension '{ext}'. Allowed: {', '.join(sorted(_ALLOWED_AUDIO_EXTS))}.",
                status=400,
            )

        total_bytes = 0
        header = b""
        fd, tmp_name = tempfile.mkstemp(suffix=ext)
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as tf:
                while True:
                    chunk = await upload.read(_UPLOAD_CHUNK_BYTES)  # type: ignore[union-attr]
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > MAX_UPLOAD_BYTES:
                        return _err(
                            f"Upload exceeds maximum size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
                            status=413,
                        )
                    if len(header) < 16:
                        header += chunk[: 16 - len(header)]
                    tf.write(chunk)
        except Exception:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
                tmp_path = None
            raise

        if total_bytes == 0:
            return _err("Uploaded audio file is empty.", status=400)
        if not _is_valid_audio_magic(header, ext):
            return _err(f"Uploaded file content does not match a valid {ext} audio header.", status=400)

        def _lock() -> tuple[dict[str, Any], int]:
            with ProjectDB(ws / "project.db") as db:
                db.init_schema()
                res = lock_custom_ref_audio(ws, db, sid, tmp_path, ref_text=ref_text)  # type: ignore[arg-type]
                return res, db.get_data_rev()

        res, rev = await asyncio.to_thread(_lock)
        _hub(request).publish_threadsafe("workspace_changed", {"slug": slug, "data_rev": rev})
        return JSONResponse(res)
    except ValueError as exc:
        return _err(str(exc), status=404)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


# --- Stage 5: Lines, On-Demand Scripting, Synthesis & Inject ---

async def api_query_lines(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    qp = request.query_params
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        offset = _as_int(qp.get("offset"), 0, name="offset", min_val=0)
        limit = _as_int(qp.get("limit"), 50, name="limit", min_val=1, max_val=500)
    except (ValueError, _BadRequestError) as exc:
        return _err(str(exc), status=400)

    def _work() -> dict[str, Any]:
        _, _, db = open_workspace(slug, _ws_root(request))
        try:
            return db.query_lines(
                speaker_id=(qp.get("speaker_id") or "").strip() or None,
                status=(qp.get("status") or "").strip() or None,
                missing_jp=(qp.get("missing_jp") or "").lower() == "true",
                enabled_only=(qp.get("enabled_only") or "").lower() == "true",
                source_file=(qp.get("source_file") or "").strip() or None,
                search=(qp.get("search") or "").strip() or None,
                offset=offset,
                limit=limit,
                with_context=(qp.get("with_context") or "").lower() == "true",
            )
        finally:
            db.close()

    try:
        return JSONResponse(await asyncio.to_thread(_work))
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)


async def api_patch_line(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        line_id = _as_int(request.path_params["line_id"], 0, name="line_id", min_val=1)
        body = await _json_body(request)
    except (ValueError, _BadRequestError) as exc:
        return _err(str(exc), status=400)
    body["line_id"] = line_id

    def _work() -> tuple[int, dict[str, Any], int]:
        _, _, db = open_workspace(slug, _ws_root(request))
        try:
            res = db.patch_lines([body])
            if res["errors"] > 0:
                return 422, {"error": "; ".join(res["error_details"]), "details": res["error_details"]}, db.get_data_rev()
            row = db.conn.execute("SELECT * FROM lines WHERE line_id = ?", (line_id,)).fetchone()
            return 200, {"line": dict(row) if row else None}, db.get_data_rev()
        finally:
            db.close()

    try:
        status, payload, rev = await asyncio.to_thread(_work)
        if status == 200:
            _hub(request).publish_threadsafe("workspace_changed", {"slug": slug, "data_rev": rev})
        return JSONResponse(payload, status_code=status)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)


async def api_prepare_ready(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        body = await _json_body(request)
    except (ValueError, _BadRequestError) as exc:
        return _err(str(exc), status=400)
    speaker = str(body.get("speaker_id") or "").strip() or None

    def _work() -> tuple[dict[str, Any], int]:
        _, _, db = open_workspace(slug, _ws_root(request))
        try:
            res = prepare_ready_from_jp(db, speaker_filter=speaker)
            return res, db.get_data_rev()
        finally:
            db.close()

    try:
        res, rev = await asyncio.to_thread(_work)
        _hub(request).publish_threadsafe("workspace_changed", {"slug": slug, "data_rev": rev})
        return JSONResponse(res)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)


def _local_style_status_sync() -> dict[str, Any]:
    from rpgv.config import ROOT_DIR

    onnx_dir = ROOT_DIR / "models" / "universal_style_ja"
    onnx_model = onnx_dir / "model_int8.onnx"
    joblib_model = ROOT_DIR / "models" / "local_style_r18.joblib"
    try:
        import onnxruntime  # noqa: F401
        has_ort = True
    except Exception:
        has_ort = False
    return {
        "onnx_ready": bool(onnx_model.exists() and has_ort),
        "onnx_model_exists": onnx_model.exists(),
        "onnxruntime_installed": has_ort,
        "joblib_exists": joblib_model.exists(),
        "engine_label": (
            "ModernBERT-30m INT8 ONNX 小模型 + 韵律规则"
            if (onnx_model.exists() and has_ort)
            else ("蒸馏小模型 (joblib) + 韵律规则" if joblib_model.exists() else "内置日语韵律规则引擎")
        ),
    }


async def api_local_style_status(request: Request) -> JSONResponse:
    return JSONResponse(await asyncio.to_thread(_local_style_status_sync))


async def api_prepare_script(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        body = await _json_body(request)
        mode = str(body.get("mode") if body.get("mode") is not None else "translate_missing").strip()
        if mode not in _VALID_SCRIPT_MODES:
            return _err(
                "mode must be translate_missing, annotate_style, annotate_local, or annotate_hybrid.",
                status=400,
            )
        limit_val = _as_int(body.get("limit"), 0, name="limit", min_val=0)
        limit = limit_val or None
        overwrite = _as_bool(body.get("overwrite"), False, name="overwrite")
        scene_smoothing = _as_bool(body.get("scene_smoothing"), True, name="scene_smoothing")
        use_scene_beats = _as_bool(body.get("use_scene_beats"), True, name="use_scene_beats")
        context_overlap = _as_int(body.get("context_overlap"), 5, name="context_overlap", min_val=0)
    except (ValueError, _BadRequestError) as exc:
        return _err(str(exc), status=400)

    speaker = str(body.get("speaker_id") or "").strip() or None

    def _open() -> Path:
        ws_p, _, db_p = open_workspace(slug, _ws_root(request))
        db_p.close()
        return ws_p

    try:
        ws = await asyncio.to_thread(_open)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

    if mode == "annotate_local":
        from rpgv.config import ROOT_DIR

        async def _local_runner(ctx: JobContext) -> dict[str, Any]:
            if ctx.cancel_event.is_set():
                return {"cancelled": True}
            mpath = ROOT_DIR / "models" / "local_style_r18.joblib"
            opath = ROOT_DIR / "models" / "universal_style_ja"
            use_model = mpath if mpath.exists() else None
            use_onnx = opath if (opath / "model_int8.onnx").exists() else None
            ctx.log(
                f"Running 0-Token scene-aware local style annotation "
                f"(onnx={bool(use_onnx)}, joblib={bool(use_model)}, smoothing={scene_smoothing}, "
                f"beats={use_scene_beats}, overwrite={overwrite})..."
            )

            def _work() -> dict[str, Any]:
                with ProjectDB(ws / "project.db") as d:
                    d.init_schema()
                    res = annotate_lines_locally(
                        d,
                        speaker_filter=speaker,
                        overwrite=overwrite,
                        skip_done=True,
                        model_path=use_model,
                        onnx_model_dir=use_onnx,
                        scene_smoothing=scene_smoothing,
                        use_scene_beats=use_scene_beats,
                        limit=limit,
                        on_progress=lambda done, total: ctx.progress(done, total, f"本地场景平滑标注 {done}/{total}"),
                    )
                    return res

            res = await asyncio.to_thread(_work)
            _hub(request).publish_threadsafe("workspace_changed", {"slug": slug})
            ctx.log(f"Local style annotation finished: {json.dumps(res, ensure_ascii=False)}")
            return res

        return _start_job(request, kind="script", slug=slug, runner=_local_runner)

    llm_cfg = await asyncio.to_thread(load_llm_config, env_path=_env_path(request))
    if not llm_cfg.api_key and "localhost" not in llm_cfg.base_url and "127.0.0.1" not in llm_cfg.base_url:
        return _err("未配置 LLM API Key，请先在设置中填写（或改用「本地内置小模型加语气」免 Key 免费标注）。", status=400)

    if mode == "annotate_hybrid":
        from rpgv.config import ROOT_DIR

        async def _hybrid_runner(ctx: JobContext) -> dict[str, Any]:
            mpath = ROOT_DIR / "models" / "local_style_r18.joblib"
            opath = ROOT_DIR / "models" / "universal_style_ja"
            use_model = mpath if mpath.exists() else None
            use_onnx = opath if (opath / "model_int8.onnx").exists() else None
            ctx.log(f"Running Hybrid Scene Director + Local Fusion ({llm_cfg.provider}/{llm_cfg.model})...")
            with ProjectDB(ws / "project.db") as d:
                d.init_schema()
                async with LLMClient(llm_cfg) as client:
                    res = await run_hybrid_scene_annotation(
                        d,
                        client,
                        speaker_filter=speaker,
                        overwrite_lines=overwrite,
                        skip_done=True,
                        model_path=use_model,
                        onnx_model_dir=use_onnx,
                        limit_lines=limit,
                        cancel_event=ctx.cancel_event,
                        on_progress=lambda done, total, lbl: (
                            ctx.progress(done, total, lbl),
                            ctx.log(f"[{done}/{total}] {lbl}"),
                        ),
                    )
            _hub(request).publish_threadsafe("workspace_changed", {"slug": slug})
            return res

        return _start_job(request, kind="script", slug=slug, runner=_hybrid_runner)

    async def _runner(ctx: JobContext) -> dict[str, Any]:
        ctx.log(f"Running AI scene-aware line scripting ({mode}, overlap={context_overlap}) for enabled speakers...")
        with ProjectDB(ws / "project.db") as d:
            d.init_schema()
            async with LLMClient(llm_cfg) as client:
                return await script_lines_with_llm(
                    d,
                    client,
                    mode=mode,  # type: ignore[arg-type]
                    speaker_filter=speaker,
                    context_overlap=context_overlap,
                    limit=limit,
                    cancel_event=ctx.cancel_event,
                    on_progress=lambda done, total, lbl: (
                        ctx.progress(done, total, lbl),
                        ctx.log(f"[{done}/{total}] {lbl}"),
                    ),
                )

    return _start_job(request, kind="script", slug=slug, runner=_runner)


async def api_synth(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        body = await _json_body(request)
        dry_run = _as_bool(body.get("dry_run"), False, name="dry_run")
        concurrency = _as_int(body.get("concurrency"), 24, name="concurrency", min_val=1, max_val=64)
        limit_val = _as_int(body.get("limit"), 0, name="limit", min_val=0)
        limit = limit_val or None
        also_m4a = _as_bool(body.get("m4a"), False, name="m4a")
        auto_stop_cloud = _as_bool(body.get("auto_stop_cloud"), not dry_run, name="auto_stop_cloud")
    except (ValueError, _BadRequestError) as exc:
        return _err(str(exc), status=400)

    response_format = str(body.get("response_format") or "flac")
    speaker = str(body.get("speaker_id") or "").strip() or None
    file_filter = str(body.get("file_filter") or "").strip() or None

    st = None if dry_run else await asyncio.to_thread(load_cloud_state)
    if not dry_run and not st:
        return _err("当前未连接 TTS 服务，请先启动本地 GPU / 连接自建服务，或启动 Colab (Synth 模式)，或勾选 Dry-Run 演练。", status=400)

    def _open() -> Path:
        ws_p, _, db_p = open_workspace(slug, _ws_root(request))
        db_p.close()
        return ws_p

    try:
        ws = await asyncio.to_thread(_open)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

    async def _runner(ctx: JobContext) -> dict[str, Any]:
        ctx.log(f"Starting batch synthesis (dry_run={dry_run}, concurrency={concurrency}, limit={limit or 'ALL'})...")
        try:
            with ProjectDB(ws / "project.db") as d:
                d.init_schema()
                if (ws / "cast" / "cast.json").exists():
                    sync_cast_file_to_db(d, ws / "cast" / "cast.json")
                if dry_run:
                    return await run_batch_synthesis(
                        d,
                        ws,
                        client=None,
                        dry_run=True,
                        concurrency=concurrency,
                        limit=limit,
                        speaker_filter=speaker,
                        file_filter=file_filter,
                        also_m4a=also_m4a,
                        cancel_event=ctx.cancel_event,
                        on_item_done=ctx.push_item,
                        on_progress=lambda done, total, lbl: ctx.progress(done, total, lbl),
                    )
                assert st is not None
                async with IrodoriTTSClient(st.url, st.api_key) as client:
                    return await run_batch_synthesis(
                        d,
                        ws,
                        client=client,
                        dry_run=False,
                        concurrency=concurrency,
                        response_format=response_format,
                        limit=limit,
                        speaker_filter=speaker,
                        file_filter=file_filter,
                        also_m4a=also_m4a,
                        model_label=st.checkpoint or st.mode,
                        gpu_label=st.gpu,
                        cancel_event=ctx.cancel_event,
                        on_item_done=ctx.push_item,
                        on_progress=lambda done, total, lbl: ctx.progress(done, total, lbl),
                    )
        finally:
            if not dry_run and auto_stop_cloud and st is not None and st.backend == "colab":
                ctx.log("Auto-stop enabled: releasing Colab GPU session to stop billing...")
                try:
                    await asyncio.to_thread(stop_gpu_server)
                    _hub(request).publish_threadsafe("cloud_status", {"active": False, "state": None})
                    ctx.log("Colab GPU session stopped safely.")
                except Exception as exc:
                    ctx.log(f"[warn] Auto-stop encountered error: {exc}")

    return _start_job(request, kind="synth", slug=slug, runner=_runner)


async def api_kaggle_status(request: Request) -> JSONResponse:
    cli_info = await asyncio.to_thread(detect_kaggle_cli)
    raw_slug = (request.query_params.get("slug") or "").strip()
    job_info: dict[str, Any] | None = None
    if raw_slug:
        try:
            slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        except ValueError as exc:
            return _err(f"Invalid workspace slug: {exc}", status=400)
        ws_root = _ws_root(request)

        def _query_job() -> dict[str, Any] | None:
            try:
                ws, _, db = open_workspace(slug, ws_root)
            except FileNotFoundError:
                return None
            try:
                return get_kaggle_job_status(ws, db=db)
            finally:
                db.close()

        job_info = await asyncio.to_thread(_query_job)
    return JSONResponse({"cli": cli_info, "job": job_info})


async def api_kaggle_submit(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        body = await _json_body(request)
        shard_size = _as_int(body.get("shard_size"), 4000, name="shard_size", min_val=0)
        require_locked = _as_bool(body.get("require_locked_voice"), True, name="require_locked_voice")
    except (ValueError, _BadRequestError) as exc:
        return _err(str(exc), status=400)

    order = "asc" if str(body.get("order") or "desc").strip().lower() == "asc" else "desc"
    audio_quality = "high" if str(body.get("audio_quality") or "balanced").strip().lower() == "high" else "balanced"
    tier_filter = str(body.get("tier") or "all").strip().lower()
    scene_filter = str(body.get("scene_filter") or "all").strip().lower()
    if tier_filter not in _VALID_TIERS:
        return _err("Invalid tier filter.", status=400)
    if scene_filter not in _VALID_SCENE_FILTERS:
        return _err("Invalid scene_filter.", status=400)

    def _open() -> Path:
        ws_p, _, db_p = open_workspace(slug, _ws_root(request))
        db_p.close()
        return ws_p

    try:
        ws = await asyncio.to_thread(_open)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

    async def _runner(ctx: JobContext) -> dict[str, Any]:
        if ctx.cancel_event.is_set():
            return {"cancelled": True}
        ctx.log(f"Submitting Kaggle T4x2 shard (size={shard_size or 'ALL'}, order={order}, quality={audio_quality})...")

        def _work() -> dict[str, Any]:
            with ProjectDB(ws / "project.db") as d:
                d.init_schema()
                return submit_kaggle_shard(
                    d,
                    ws,
                    slug=slug,
                    shard_size=shard_size,
                    order=order,  # type: ignore[arg-type]
                    tier_filter=tier_filter,
                    scene_filter=scene_filter,
                    require_locked_voice=require_locked,
                    audio_quality=audio_quality,  # type: ignore[arg-type]
                    log_fn=ctx.log,
                )

        res = await asyncio.to_thread(_work)
        _hub(request).publish_threadsafe("workspace_changed", {"slug": slug})
        return res

    return _start_job(request, kind="kaggle_submit", slug=slug, runner=_runner)


async def api_kaggle_synth(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        body = await _json_body(request)
        shard_size = _as_int(body.get("shard_size"), 4000, name="shard_size", min_val=0)
        loop_all = _as_bool(body.get("loop_all"), False, name="loop_all")
        cleanup_remote = _as_bool(body.get("cleanup_remote"), False, name="cleanup_remote")
        require_locked = _as_bool(body.get("require_locked_voice"), True, name="require_locked_voice")
    except (ValueError, _BadRequestError) as exc:
        return _err(str(exc), status=400)

    order = "asc" if str(body.get("order") or "desc").strip().lower() == "asc" else "desc"
    audio_quality = "high" if str(body.get("audio_quality") or "balanced").strip().lower() == "high" else "balanced"

    def _open() -> Path:
        ws_p, _, db_p = open_workspace(slug, _ws_root(request))
        db_p.close()
        return ws_p

    try:
        ws = await asyncio.to_thread(_open)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

    async def _runner(ctx: JobContext) -> dict[str, Any]:
        ctx.log(f"Starting monitored Kaggle T4x2 synthesis (shard={shard_size or 'ALL'}, loop_all={loop_all})...")

        def _work() -> dict[str, Any]:
            with ProjectDB(ws / "project.db") as d:
                d.init_schema()
                return run_kaggle_synthesis(
                    d,
                    ws,
                    slug=slug,
                    shard_size=shard_size,
                    loop_all=loop_all,
                    order=order,  # type: ignore[arg-type]
                    require_locked_voice=require_locked,
                    audio_quality=audio_quality,  # type: ignore[arg-type]
                    cleanup_remote=cleanup_remote,
                    cancel_event=ctx.cancel_event,
                    on_progress=lambda done, total, lbl: ctx.progress(done, total, lbl),
                    log_fn=ctx.log,
                )

        res = await asyncio.to_thread(_work)
        _hub(request).publish_threadsafe("workspace_changed", {"slug": slug})
        return res

    return _start_job(request, kind="kaggle_synth", slug=slug, runner=_runner)


async def api_kaggle_pull(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        body = await _json_body(request)
        cleanup_remote = _as_bool(body.get("cleanup_remote"), False, name="cleanup_remote")
    except (ValueError, _BadRequestError) as exc:
        return _err(str(exc), status=400)

    def _open() -> Path:
        ws_p, _, db_p = open_workspace(slug, _ws_root(request))
        db_p.close()
        return ws_p

    try:
        ws = await asyncio.to_thread(_open)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

    async def _runner(ctx: JobContext) -> dict[str, Any]:
        if ctx.cancel_event.is_set():
            return {"cancelled": True}

        def _work() -> dict[str, Any]:
            with ProjectDB(ws / "project.db") as d:
                d.init_schema()
                return pull_kaggle_results(d, ws, cleanup_remote=cleanup_remote, log_fn=ctx.log)

        res = await asyncio.to_thread(_work)
        _hub(request).publish_threadsafe("workspace_changed", {"slug": slug})
        return res

    return _start_job(request, kind="kaggle_pull", slug=slug, runner=_runner)


async def api_kaggle_cleanup(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        body = await _json_body(request)
        delete_remote = _as_bool(body.get("delete_remote"), False, name="delete_remote")
    except (ValueError, _BadRequestError) as exc:
        return _err(str(exc), status=400)
    ws_root = _ws_root(request)

    def _clean() -> dict[str, Any]:
        ws, _, db = open_workspace(slug, ws_root)
        try:
            return cleanup_kaggle_resources(
                ws,
                db=db,
                delete_dataset=delete_remote,
                delete_kernel=delete_remote,
                release_leases=True,
            )
        finally:
            db.close()

    try:
        res = await asyncio.to_thread(_clean)
        _hub(request).publish_threadsafe("workspace_changed", {"slug": slug})
        return JSONResponse(res)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)


async def api_kaggle_director_status(request: Request) -> JSONResponse:
    raw_slug = (request.query_params.get("slug") or "").strip()
    slug = ""
    if raw_slug:
        try:
            slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        except ValueError as exc:
            return _err(f"Invalid workspace slug: {exc}", status=400)
    ws_root = _ws_root(request)

    def _query() -> dict[str, Any]:
        cli_info = detect_kaggle_cli()
        base_model, adapter_ref = resolve_default_director_model()
        job_info = None
        if slug:
            ws = safe_workspace_dir(slug, ws_root)
            if ws.exists():
                job_info = get_kaggle_director_status(ws)
        return {
            "cli": cli_info,
            "default_model": {"base_model": base_model, "adapter_ref": adapter_ref},
            "director": job_info,
        }

    return JSONResponse(await asyncio.to_thread(_query))


async def api_kaggle_director_submit(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        body = await _json_body(request)
        limit_scenes = _as_int(body.get("limit_scenes"), 0, name="limit_scenes", min_val=0) or None
        overwrite = _as_bool(body.get("overwrite"), False, name="overwrite")
        include_emotion = _as_bool(body.get("include_emotion_lines"), True, name="include_emotion_lines")
    except (ValueError, _BadRequestError) as exc:
        return _err(str(exc), status=400)

    scene_filter = str(body.get("scene_filter") or "all").strip().lower()
    if scene_filter not in _VALID_SCENE_FILTERS:
        return _err("Invalid scene_filter.", status=400)
    tier = str(body.get("tier") or "all").strip().lower()
    base_model = str(body.get("base_model") or "").strip()
    adapter_ref = str(body.get("adapter_ref") or "").strip()

    def _open() -> Path:
        ws_p, _, db_p = open_workspace(slug, _ws_root(request))
        db_p.close()
        return ws_p

    try:
        ws = await asyncio.to_thread(_open)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

    async def _runner(ctx: JobContext) -> dict[str, Any]:
        if ctx.cancel_event.is_set():
            return {"cancelled": True}
        ctx.log(f"Submitting Free Kaggle T4x2 Scene Director (filter={scene_filter}, emotion={include_emotion})...")

        def _work() -> dict[str, Any]:
            with ProjectDB(ws / "project.db") as d:
                d.init_schema()
                return submit_kaggle_director(
                    d,
                    ws,
                    slug=slug,
                    base_model=base_model,
                    adapter_ref=adapter_ref,
                    scene_filter=scene_filter,  # type: ignore[arg-type]
                    tier_filter=None if tier == "all" else tier,
                    overwrite=overwrite,
                    limit_scenes=limit_scenes,
                    include_emotion_lines=include_emotion,
                    log_fn=ctx.log,
                )

        res = await asyncio.to_thread(_work)
        _hub(request).publish_threadsafe("workspace_changed", {"slug": slug})
        return res

    return _start_job(request, kind="kaggle_direct_submit", slug=slug, runner=_runner)


async def api_kaggle_director_run(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        body = await _json_body(request)
        limit_scenes = _as_int(body.get("limit_scenes"), 0, name="limit_scenes", min_val=0) or None
        overwrite = _as_bool(body.get("overwrite"), False, name="overwrite")
        overwrite_lines = _as_bool(body.get("overwrite_lines"), False, name="overwrite_lines")
        include_emotion = _as_bool(body.get("include_emotion_lines"), True, name="include_emotion_lines")
        cleanup_remote = _as_bool(body.get("cleanup_remote"), True, name="cleanup_remote")
    except (ValueError, _BadRequestError) as exc:
        return _err(str(exc), status=400)

    scene_filter = str(body.get("scene_filter") or "all").strip().lower()
    if scene_filter not in _VALID_SCENE_FILTERS:
        return _err("Invalid scene_filter.", status=400)
    tier = str(body.get("tier") or "all").strip().lower()
    base_model = str(body.get("base_model") or "").strip()
    adapter_ref = str(body.get("adapter_ref") or "").strip()

    def _open() -> Path:
        ws_p, _, db_p = open_workspace(slug, _ws_root(request))
        db_p.close()
        return ws_p

    try:
        ws = await asyncio.to_thread(_open)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

    async def _runner(ctx: JobContext) -> dict[str, Any]:
        ctx.log("Starting one-click Free Kaggle T4x2 Scene Director + Local Fusion (0 API Token)...")

        def _work() -> dict[str, Any]:
            with ProjectDB(ws / "project.db") as d:
                d.init_schema()
                return run_kaggle_director(
                    d,
                    ws,
                    slug=slug,
                    base_model=base_model,
                    adapter_ref=adapter_ref,
                    scene_filter=scene_filter,  # type: ignore[arg-type]
                    tier_filter=None if tier == "all" else tier,
                    overwrite=overwrite,
                    overwrite_lines=overwrite_lines,
                    limit_scenes=limit_scenes,
                    include_emotion_lines=include_emotion,
                    cleanup_remote=cleanup_remote,
                    cancel_event=ctx.cancel_event,
                    on_progress=lambda done, total, lbl: ctx.progress(done, total, lbl),
                    log_fn=ctx.log,
                )

        res = await asyncio.to_thread(_work)
        _hub(request).publish_threadsafe("workspace_changed", {"slug": slug})
        return res

    return _start_job(request, kind="kaggle_direct", slug=slug, runner=_runner)


async def api_kaggle_director_pull(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        body = await _json_body(request)
        run_fusion = _as_bool(body.get("run_local_fusion"), True, name="run_local_fusion")
        overwrite_lines = _as_bool(body.get("overwrite_lines"), False, name="overwrite_lines")
        cleanup_remote = _as_bool(body.get("cleanup_remote"), False, name="cleanup_remote")
    except (ValueError, _BadRequestError) as exc:
        return _err(str(exc), status=400)

    def _open() -> Path:
        ws_p, _, db_p = open_workspace(slug, _ws_root(request))
        db_p.close()
        return ws_p

    try:
        ws = await asyncio.to_thread(_open)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

    async def _runner(ctx: JobContext) -> dict[str, Any]:
        if ctx.cancel_event.is_set():
            return {"cancelled": True}

        def _work() -> dict[str, Any]:
            with ProjectDB(ws / "project.db") as d:
                d.init_schema()
                return pull_kaggle_director_results(
                    d,
                    ws,
                    run_local_fusion=run_fusion,
                    overwrite_lines=overwrite_lines,
                    cleanup_remote=cleanup_remote,
                    log_fn=ctx.log,
                )

        res = await asyncio.to_thread(_work)
        _hub(request).publish_threadsafe("workspace_changed", {"slug": slug})
        return res

    return _start_job(request, kind="kaggle_direct_pull", slug=slug, runner=_runner)


async def api_kaggle_director_cleanup(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    try:
        slug, ws = _validate_ws_slug(raw_slug, _ws_root(request))
    except ValueError as exc:
        return _err(str(exc), status=400)
    if not ws.exists():
        return _err(f"Workspace '{slug}' not found.", status=404)
    res = await asyncio.to_thread(cleanup_kaggle_director, ws, delete_dataset=True, delete_kernel=True)
    _hub(request).publish_threadsafe("workspace_changed", {"slug": slug})
    return JSONResponse(res)


async def api_colab_web_cell(request: Request) -> JSONResponse:
    try:
        tunnels = _as_int(request.query_params.get("tunnels"), 3, name="tunnels", min_val=1, max_val=4)
        drive_offload = _as_bool(request.query_params.get("drive_offload"), False, name="drive_offload")
    except _BadRequestError as exc:
        return _err(str(exc), status=400)
    proto = str(request.query_params.get("protocol") or "http2").strip().lower()
    if proto not in ("http2", "quic"):
        return _err("Invalid protocol. Expected 'http2' or 'quic'.", status=400)
    drive_out_dir = str(request.query_params.get("drive_out_dir") or COLAB_WEB_DEFAULT_DRIVE_OUT_DIR).strip()
    cell = generate_colab_web_cell(
        tunnels=tunnels,
        protocol=proto,  # type: ignore[arg-type]
        drive_offload=drive_offload,
        drive_out_dir=drive_out_dir,
    )
    return JSONResponse(
        {
            "ok": True,
            "tunnels": tunnels,
            "protocol": proto,
            "drive_offload": drive_offload,
            "drive_out_dir": drive_out_dir,
            "cell": cell,
        }
    )


async def api_colab_web_status(request: Request) -> JSONResponse:
    raw_slug = (request.query_params.get("slug") or "").strip()
    job_info: dict[str, Any] | None = None
    if raw_slug:
        try:
            slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        except ValueError as exc:
            return _err(f"Invalid workspace slug: {exc}", status=400)
        ws_root = _ws_root(request)

        def _query() -> dict[str, Any] | None:
            try:
                ws, _, db = open_workspace(slug, ws_root)
            except FileNotFoundError:
                return None
            try:
                return get_colab_web_job_status(ws, db=db)
            finally:
                db.close()

        job_info = await asyncio.to_thread(_query)
    return JSONResponse({"ok": True, "job": job_info})


async def api_colab_web_probe(request: Request) -> JSONResponse:
    try:
        body = await _json_body(request)
    except _BadRequestError as exc:
        return _err(str(exc), status=400)
    urls = body.get("urls") or body.get("url") or ""
    token = str(body.get("token") or "").strip()
    try:
        res = await asyncio.to_thread(probe_colab_web, urls=urls, token=token)
        return JSONResponse(res, status_code=200 if res.get("ok") else 502)
    except Exception as exc:
        return _err(str(exc), status=400)


async def api_colab_web_synth(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        body = await _json_body(request)
        shard_size = _as_int(body.get("shard_size"), 0, name="shard_size", min_val=0)
        checkpoint_lines = _as_int(
            body.get("checkpoint_lines"),
            COLAB_WEB_DEFAULT_CHECKPOINT_LINES,
            name="checkpoint_lines",
            min_val=50,
        )
        chunk_mb = _as_int(body.get("chunk_mb"), 4, name="chunk_mb", min_val=1, max_val=16)
        require_locked_voice = _as_bool(body.get("require_locked_voice"), True, name="require_locked_voice")
    except (ValueError, _BadRequestError) as exc:
        return _err(str(exc), status=400)

    order = str(body.get("order") or "asc").strip().lower()
    if order not in _VALID_ORDERS:
        return _err("Invalid order. Expected 'asc' or 'desc'.", status=400)
    audio_quality = str(body.get("audio_quality") or "balanced").strip().lower()
    if audio_quality not in _VALID_AUDIO_QUALITY:
        return _err("Invalid audio_quality. Expected 'balanced' or 'high'.", status=400)
    upload_mode = str(body.get("upload_mode") or "tunnel").strip().lower()
    if upload_mode not in ("tunnel", "browser-drop"):
        return _err("Invalid upload_mode. Expected 'tunnel' or 'browser-drop'.", status=400)
    download_mode = str(body.get("download_mode") or "tunnel").strip().lower()
    if download_mode not in ("tunnel", "drive"):
        return _err("Invalid download_mode. Expected 'tunnel' or 'drive'.", status=400)
    drive_out_dir = str(body.get("drive_out_dir") or COLAB_WEB_DEFAULT_DRIVE_OUT_DIR).strip()
    tier_filter = str(body.get("tier_filter") or body.get("tier") or "all").strip().lower()
    if tier_filter not in _VALID_TIERS:
        return _err("Invalid tier_filter. Expected 'all', 'main', or 'supporting'.", status=400)
    scene_filter = str(body.get("scene_filter") or "all").strip().lower()
    if scene_filter not in _VALID_SCENE_FILTERS:
        return _err("Invalid scene_filter. Expected 'all', 'r18', or 'non_r18'.", status=400)

    urls = body.get("urls") or body.get("url") or ""
    token = str(body.get("token") or "").strip()
    speaker_filter = str(body.get("speaker_filter") or body.get("speaker") or "").strip() or None
    if not urls or not token:
        return _err("Both urls and token are required for Colab Web synthesis.", status=400)

    def _open() -> Path:
        ws_p, _, db_p = open_workspace(slug, _ws_root(request))
        db_p.close()
        return ws_p

    try:
        ws = await asyncio.to_thread(_open)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

    async def _runner(ctx: JobContext) -> dict[str, Any]:
        start_rev = await asyncio.to_thread(_bump_db_rev_safe, ws)
        _hub(request).publish_threadsafe(
            "workspace_changed",
            {"slug": slug, **({"data_rev": start_rev} if start_rev is not None else {})},
        )
        try:
            def _work() -> dict[str, Any]:
                with ProjectDB(ws / "project.db") as d:
                    d.init_schema()
                    return run_colab_web_synthesis(
                        d,
                        ws,
                        urls=urls,
                        token=token,
                        upload_mode=upload_mode,  # type: ignore[arg-type]
                        download_mode=download_mode,  # type: ignore[arg-type]
                        drive_out_dir=drive_out_dir,
                        shard_size=shard_size,
                        order=order,  # type: ignore[arg-type]
                        checkpoint_lines=checkpoint_lines,
                        chunk_bytes=chunk_mb * 1024 * 1024,
                        audio_quality=audio_quality,  # type: ignore[arg-type]
                        tier_filter=tier_filter,
                        scene_filter=scene_filter,
                        speaker_filter=speaker_filter,
                        require_locked_voice=require_locked_voice,
                        cancel_event=ctx.cancel_event,
                        on_progress=lambda done, total, lbl: (
                            ctx.progress(done, total, lbl),
                            _hub(request).publish_threadsafe("workspace_changed", {"slug": slug}),
                        ),
                        log_fn=ctx.log,
                    )

            return await asyncio.to_thread(_work)
        finally:
            end_rev = await asyncio.to_thread(_bump_db_rev_safe, ws)
            _hub(request).publish_threadsafe(
                "workspace_changed",
                {"slug": slug, **({"data_rev": end_rev} if end_rev is not None else {})},
            )

    return _start_job(request, kind="colab_web_synth", slug=slug, runner=_runner)


async def api_colab_web_stop(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        body = await _json_body(request)
    except (ValueError, _BadRequestError) as exc:
        return _err(str(exc), status=400)

    urls = body.get("urls") or body.get("url") or None
    token = str(body.get("token") or "").strip()

    # Cancel any active local colab_web_synth job for this slug first
    jm = _jobs(request)
    for j in jm.list_jobs(slug=slug):
        if j.get("kind") == "colab_web_synth" and j.get("status") in ("running", "cancelling"):
            jm.cancel_job(str(j["job_id"]))

    ws_root = _ws_root(request)

    def _stop() -> dict[str, Any]:
        ws, _, db = open_workspace(slug, ws_root)
        try:
            return stop_colab_web_worker(ws, db=db, urls=urls, token=token, release_leases=True)
        finally:
            db.close()

    try:
        res = await asyncio.to_thread(_stop)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

    _hub(request).publish_threadsafe("workspace_changed", {"slug": slug})
    status_code = 200 if res.get("ok") and res.get("remote_killed") else 400
    return JSONResponse(res, status_code=status_code)


async def api_colab_web_pack(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        body = await _json_body(request)
        shard_size = _as_int(body.get("shard_size"), 0, name="shard_size", min_val=0)
    except (ValueError, _BadRequestError) as exc:
        return _err(str(exc), status=400)

    order = str(body.get("order") or "asc").strip().lower()
    if order not in _VALID_ORDERS:
        return _err("Invalid order. Expected 'asc' or 'desc'.", status=400)
    audio_quality = str(body.get("audio_quality") or "balanced").strip().lower()
    if audio_quality not in _VALID_AUDIO_QUALITY:
        return _err("Invalid audio_quality. Expected 'balanced' or 'high'.", status=400)
    tier_filter = str(body.get("tier_filter") or body.get("tier") or "all").strip().lower()
    if tier_filter not in _VALID_TIERS:
        return _err("Invalid tier_filter.", status=400)
    scene_filter = str(body.get("scene_filter") or "all").strip().lower()
    if scene_filter not in _VALID_SCENE_FILTERS:
        return _err("Invalid scene_filter.", status=400)

    ws_root = _ws_root(request)

    def _pack() -> dict[str, Any]:
        ws, _, db = open_workspace(slug, ws_root)
        try:
            groups = db.get_pending_synth_groups(
                limit=None,
                require_locked_voice=True,
                tier_filter=None if tier_filter == "all" else tier_filter,
                scene_filter=scene_filter,
            )
            if order == "desc":
                groups.reverse()
            if shard_size > 0:
                groups = groups[:shard_size]
            if not groups:
                raise ValueError("No pending lines ready for packing.")
            speaker_ids = {str(g["speaker_id"]) for g in groups}
            req_voices = _cw_collect_voices(db, ws, speaker_ids)
            items = [
                {
                    "dedup_key": str(g["dedup_key"]),
                    "speaker_id": str(g["speaker_id"]),
                    "voice_cache_key": req_voices[str(g["speaker_id"])][0],
                    "tts_text": str(g["tts_text"] or g["jp_text"] or ""),
                    "style_caption": str(g["style_caption"] or ""),
                }
                for g in groups
            ]
            info = pack_browser_drop_bundle(
                db,
                ws,
                items=items,
                required_voices=req_voices,
                job_id=f"pack_{slug[:8]}",
                audio_quality=audio_quality,
            )
            return {"ok": True, **info}
        finally:
            db.close()

    try:
        res = await asyncio.to_thread(_pack)
        return JSONResponse(res)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)
    except Exception as exc:
        return _err(str(exc), status=400)


async def api_colab_web_export_drive(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        body = await _json_body(request)
        cleanup_parts = _as_bool(body.get("cleanup_parts"), False, name="cleanup_parts")
    except (ValueError, _BadRequestError) as exc:
        return _err(str(exc), status=400)

    urls = body.get("urls") or body.get("url") or None
    token = str(body.get("token") or "").strip()
    drive_out_dir = str(body.get("drive_out_dir") or COLAB_WEB_DEFAULT_DRIVE_OUT_DIR).strip()
    ws_root = _ws_root(request)

    def _export() -> dict[str, Any]:
        ws, _, db = open_workspace(slug, ws_root)
        db.close()
        return export_colab_web_drive(
            ws,
            urls=urls,
            token=token,
            drive_out_dir=drive_out_dir,
            cleanup_parts=cleanup_parts,
        )

    try:
        res = await asyncio.to_thread(_export)
        _hub(request).publish_threadsafe("workspace_changed", {"slug": slug})
        return JSONResponse(res)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)
    except Exception as exc:
        return _err(str(exc), status=400)


async def api_colab_web_import_bundle(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        body = await _json_body(request)
        release_leases = _as_bool(body.get("release_leases"), True, name="release_leases")
    except (ValueError, _BadRequestError) as exc:
        return _err(str(exc), status=400)

    bundle_path = str(body.get("bundle_path") or "").strip()
    expected_sha256 = str(body.get("expected_sha256") or body.get("sha256") or "").strip()
    if not bundle_path:
        return _err("bundle_path is required.", status=400)
    resolved = Path(bundle_path).expanduser().resolve()
    if not resolved.exists():
        return _err(f"Bundle path does not exist: {resolved}", status=404)

    def _open() -> Path:
        ws_p, _, db_p = open_workspace(slug, _ws_root(request))
        db_p.close()
        return ws_p

    try:
        ws = await asyncio.to_thread(_open)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

    async def _runner(ctx: JobContext) -> dict[str, Any]:
        ctx.log(f"Importing Colab Web / Drive bundle: {resolved.name}...")
        try:
            def _work() -> dict[str, Any]:
                with ProjectDB(ws / "project.db") as d:
                    d.init_schema()
                    return import_colab_web_bundle(
                        d,
                        ws,
                        resolved,
                        expected_sha256=expected_sha256,
                        release_leases=release_leases,
                        on_progress=lambda done, total, lbl: ctx.progress(done, total, lbl),
                        log_fn=ctx.log,
                    )

            return await asyncio.to_thread(_work)
        finally:
            end_rev = await asyncio.to_thread(_bump_db_rev_safe, ws)
            _hub(request).publish_threadsafe(
                "workspace_changed",
                {"slug": slug, **({"data_rev": end_rev} if end_rev is not None else {})},
            )

    return _start_job(request, kind="colab_web_import", slug=slug, runner=_runner)


async def api_autodl_status(request: Request) -> JSONResponse:
    ssh_info = await asyncio.to_thread(detect_ssh_backend)
    raw_slug = (request.query_params.get("slug") or "").strip()
    job_info: dict[str, Any] | None = None
    if raw_slug:
        try:
            slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        except ValueError as exc:
            return _err(f"Invalid workspace slug: {exc}", status=400)
        ws_root = _ws_root(request)

        def _query() -> dict[str, Any] | None:
            try:
                ws, _, db = open_workspace(slug, ws_root)
            except FileNotFoundError:
                return None
            try:
                return get_autodl_job_status(ws, db=db)
            finally:
                db.close()

        job_info = await asyncio.to_thread(_query)
    return JSONResponse({"ssh": ssh_info, "job": job_info})


async def api_autodl_probe(request: Request) -> JSONResponse:
    try:
        body = await _json_body(request)
        port = _as_int(body.get("port"), 22, name="port", min_val=1, max_val=65535)
    except _BadRequestError as exc:
        return _err(str(exc), status=400)
    ssh_cmd = str(body.get("ssh_command") or "").strip()
    host = str(body.get("host") or "").strip()
    user = str(body.get("user") or "root").strip() or "root"
    password = str(body.get("password") or "")
    remote_base = str(body.get("remote_base") or DEFAULT_REMOTE_BASE).strip() or DEFAULT_REMOTE_BASE
    try:
        res = await asyncio.to_thread(
            probe_autodl_host,
            ssh_command=ssh_cmd,
            host=host,
            port=port,
            user=user,
            password=password,
            remote_base=remote_base,
        )
        return JSONResponse(res)
    except Exception as exc:
        return _err(str(exc), status=400)


async def api_autodl_synth(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        body = await _json_body(request)
        port = _as_int(body.get("port"), 22, name="port", min_val=1, max_val=65535)
        shard_size = _as_int(body.get("shard_size"), 0, name="shard_size", min_val=0)
        checkpoint_lines = _as_int(body.get("checkpoint_lines"), 2000, name="checkpoint_lines", min_val=200)
        resume = _as_bool(body.get("resume"), False, name="resume")
        require_locked_voice = _as_bool(body.get("require_locked_voice"), True, name="require_locked_voice")
    except (ValueError, _BadRequestError) as exc:
        return _err(str(exc), status=400)

    order = str(body.get("order") or "asc").strip().lower()
    if order not in _VALID_ORDERS:
        return _err("Invalid order. Expected 'asc' or 'desc'.", status=400)
    audio_quality = str(body.get("audio_quality") or "balanced").strip().lower()
    if audio_quality not in _VALID_AUDIO_QUALITY:
        return _err("Invalid audio_quality. Expected 'balanced' or 'high'.", status=400)
    tier_filter = str(body.get("tier_filter") or body.get("tier") or "all").strip().lower()
    if tier_filter not in _VALID_TIERS:
        return _err("Invalid tier_filter. Expected 'all', 'main', or 'supporting'.", status=400)
    scene_filter = str(body.get("scene_filter") or "all").strip().lower()
    if scene_filter not in _VALID_SCENE_FILTERS:
        return _err("Invalid scene_filter. Expected 'all', 'r18', or 'non_r18'.", status=400)

    ssh_cmd = str(body.get("ssh_command") or "").strip()
    host = str(body.get("host") or "").strip()
    user = str(body.get("user") or "root").strip() or "root"
    password = str(body.get("password") or "")
    speaker_filter = str(body.get("speaker_filter") or body.get("speaker") or body.get("speaker_id") or "").strip() or None
    worker_id = str(body.get("worker_id") or "").strip()
    remote_base = str(body.get("remote_base") or DEFAULT_REMOTE_BASE).strip() or DEFAULT_REMOTE_BASE

    def _open() -> Path:
        ws_p, _, db_p = open_workspace(slug, _ws_root(request))
        db_p.close()
        return ws_p

    try:
        ws = await asyncio.to_thread(_open)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

    async def _runner(ctx: JobContext) -> dict[str, Any]:
        # Bump data_rev on job start (FE-06)
        start_rev = await asyncio.to_thread(_bump_db_rev_safe, ws)
        _hub(request).publish_threadsafe(
            "workspace_changed",
            {"slug": slug, **({"data_rev": start_rev} if start_rev is not None else {})},
        )
        try:
            def _work() -> dict[str, Any]:
                with ProjectDB(ws / "project.db") as d:
                    d.init_schema()
                    return run_autodl_synthesis(
                        d,
                        ws,
                        ssh_command=ssh_cmd,
                        host=host,
                        port=port,
                        user=user,
                        password=password,
                        shard_size=shard_size,
                        order=order,  # type: ignore[arg-type]
                        checkpoint_lines=checkpoint_lines,
                        audio_quality=audio_quality,  # type: ignore[arg-type]
                        tier_filter=tier_filter,
                        scene_filter=scene_filter,
                        speaker_filter=speaker_filter,
                        require_locked_voice=require_locked_voice,
                        worker_id=worker_id,
                        remote_base=remote_base,
                        resume=resume,
                        cancel_event=ctx.cancel_event,
                        on_progress=lambda done, total, lbl: (
                            ctx.progress(done, total, lbl),
                            _hub(request).publish_threadsafe("workspace_changed", {"slug": slug}),
                        ),
                        log_fn=ctx.log,
                    )

            return await asyncio.to_thread(_work)
        finally:
            # Bump data_rev on terminal transition (FE-06)
            end_rev = await asyncio.to_thread(_bump_db_rev_safe, ws)
            _hub(request).publish_threadsafe(
                "workspace_changed",
                {"slug": slug, **({"data_rev": end_rev} if end_rev is not None else {})},
            )

    return _start_job(request, kind="autodl_synth", slug=slug, runner=_runner)


async def api_autodl_stop(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        body = await _json_body(request)
        port = _as_int(body.get("port"), 22, name="port", min_val=1, max_val=65535)
    except (ValueError, _BadRequestError) as exc:
        return _err(str(exc), status=400)

    ssh_cmd = str(body.get("ssh_command") or "").strip()
    host = str(body.get("host") or "").strip()
    user = str(body.get("user") or "").strip()
    password = str(body.get("password") or "")

    def _open() -> Path:
        ws_p, _, db_p = open_workspace(slug, _ws_root(request))
        db_p.close()
        return ws_p

    try:
        ws = await asyncio.to_thread(_open)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

    # Cancel any active autodl_synth job for this slug FIRST (SCM-11)
    _jobs(request).cancel_active_for_slug(slug, kind="autodl_synth")

    def _stop() -> tuple[dict[str, Any], int | None]:
        with ProjectDB(ws / "project.db") as db:
            db.init_schema()
            try:
                raw_res = stop_autodl_worker(
                    ws,
                    db=db,
                    ssh_command=ssh_cmd,
                    host=host,
                    port=port,
                    user=user,
                    password=password,
                    release_leases=True,
                )
            except Exception as exc:
                rev = db.bump_rev()
                return {
                    "ok": False,
                    "remote_killed": False,
                    "leases_released": 0,
                    "worker_id": "",
                    "error": redact_text(str(exc)),
                }, rev
            rev = db.bump_rev()
            if isinstance(raw_res, dict):
                out = {
                    "ok": bool(raw_res.get("ok", raw_res.get("remote_killed", False))),
                    "remote_killed": bool(raw_res.get("remote_killed", False)),
                    "leases_released": int(raw_res.get("leases_released", 0) or 0),
                    "worker_id": str(raw_res.get("worker_id") or ""),
                    "error": redact_text(str(raw_res["error"])) if raw_res.get("error") else None,
                }
            else:
                out = {
                    "ok": False,
                    "remote_killed": False,
                    "leases_released": 0,
                    "worker_id": "",
                    "error": "Unexpected stop_autodl_worker return value.",
                }
            return out, rev

    res, rev = await asyncio.to_thread(_stop)
    _hub(request).publish_threadsafe(
        "workspace_changed",
        {"slug": slug, **({"data_rev": rev} if rev is not None else {})},
    )
    if res["ok"]:
        return JSONResponse(res, status_code=200)
    err_low = (res.get("error") or "").lower()
    is_client_err = any(
        k in err_low for k in ("missing", "required", "invalid", "no host", "credential", "ssh_command")
    )
    return JSONResponse(res, status_code=400 if is_client_err else 502)


async def api_inject(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        body = await _json_body(request)
    except (ValueError, _BadRequestError) as exc:
        return _err(str(exc), status=400)

    def _work() -> tuple[int, dict[str, Any], int | None]:
        ws, cfg, db = open_workspace(slug, _ws_root(request))
        try:
            cfg_changed = False
            if "protagonist_speakers" in body and isinstance(body["protagonist_speakers"], list):
                cfg.protagonist_speakers = [str(s).strip() for s in body["protagonist_speakers"] if str(s).strip()]
                cfg_changed = True
            if "mute_protagonist_default" in body and body["mute_protagonist_default"] is not None:
                cfg.mute_protagonist_default = _as_bool(body["mute_protagonist_default"], name="mute_protagonist_default")
                cfg_changed = True
            if cfg_changed:
                save_workspace_config(cfg, ws / "workspace.json")

            if cfg.engine in ("mv", "mz"):
                res = inject_mv_mz(cfg, db, ws, TEMPLATES_DIR)
            elif cfg.engine == "vxace":
                res = inject_vxace(cfg, db, ws, TEMPLATES_DIR)
            else:
                return 400, {"error": f"Injector not yet implemented for engine '{cfg.engine}'."}, None
            rev = db.bump_rev()
            return 200, res, rev
        finally:
            db.close()

    try:
        status, payload, rev = await asyncio.to_thread(_work)
        if status == 200:
            _hub(request).publish_threadsafe("workspace_changed", {"slug": slug, "data_rev": rev})
        return JSONResponse(payload, status_code=status)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)
    except _BadRequestError as exc:
        return _err(str(exc), status=400)
    except Exception as exc:
        return _err(f"Inject failed: {exc}", status=500)


async def api_uninstall(request: Request) -> JSONResponse:
    raw_slug = request.path_params["slug"]
    try:
        slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
    except ValueError as exc:
        return _err(str(exc), status=400)

    def _work() -> tuple[int, dict[str, Any], int | None]:
        _, cfg, db = open_workspace(slug, _ws_root(request))
        try:
            if cfg.engine in ("mv", "mz"):
                res = uninstall_mv_mz(cfg)
            elif cfg.engine == "vxace":
                res = uninstall_vxace(cfg)
            else:
                return 400, {"error": f"Uninstaller not implemented for engine '{cfg.engine}'."}, None
            rev = db.bump_rev()
            return 200, res, rev
        finally:
            db.close()

    try:
        status, payload, rev = await asyncio.to_thread(_work)
        if status == 200:
            _hub(request).publish_threadsafe("workspace_changed", {"slug": slug, "data_rev": rev})
        return JSONResponse(payload, status_code=status)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)
    except Exception as exc:
        return _err(f"Uninstall failed: {exc}", status=500)


# --- Jobs & Workspace-Jailed Media ---

async def api_list_jobs(request: Request) -> JSONResponse:
    raw_slug = (request.query_params.get("slug") or "").strip()
    slug: str | None = None
    if raw_slug:
        try:
            slug, _ = _validate_ws_slug(raw_slug, _ws_root(request))
        except ValueError as exc:
            return _err(f"Invalid workspace slug: {exc}", status=400)
    return JSONResponse({"jobs": _jobs(request).list_jobs(slug=slug)})


async def api_get_job(request: Request) -> JSONResponse:
    job = _jobs(request).get_job(request.path_params["job_id"])
    if not job:
        return _err("Job not found.", status=404)
    return JSONResponse({"job": job})


async def api_cancel_job(request: Request) -> JSONResponse:
    job = _jobs(request).cancel_job(request.path_params["job_id"])
    if not job:
        return _err("Job not found.", status=404)
    return JSONResponse({"job": job})


async def api_media(request: Request) -> FileResponse | JSONResponse:
    raw_slug = request.path_params["slug"]
    rel = request.path_params["relpath"]
    try:
        slug, ws_path = _validate_ws_slug(raw_slug, _ws_root(request))
    except ValueError as exc:
        return _err(f"Invalid workspace slug: {exc}", status=400)
    if (
        "\x00" in rel
        or rel.startswith(("/", "\\"))
        or _WIN_DRIVE_RE.match(rel)
        or ".." in rel.split("/")
        or ".." in rel.split("\\")
    ):
        return _err("Forbidden path.", status=403)
    ws = ws_path.resolve()
    target = (ws / rel).resolve()
    if not target.is_relative_to(ws):
        return _err("Forbidden path outside workspace.", status=403)
    if not target.exists() or not target.is_file():
        return _err("Media file not found.", status=404)
    # Only allow safe media subdirectories
    rel_posix = target.relative_to(ws).as_posix()
    if not rel_posix.startswith(("assets/", "cast/", "audio/")):
        return _err("Access restricted to assets/cast/audio files.", status=403)
    return FileResponse(str(target), headers={"Cache-Control": "private, max-age=3600"})


def build_api_routes() -> list[Route]:
    return [
        Route("/api/health", api_health, methods=["GET"]),
        Route("/api/events", api_events, methods=["GET"]),
        Route("/api/fs/browse", api_fs_browse, methods=["GET"]),
        Route("/api/settings/llm", api_get_llm_settings, methods=["GET"]),
        Route("/api/settings/llm", api_put_llm_settings, methods=["PUT"]),
        Route("/api/settings/llm/test", api_test_llm_settings, methods=["POST"]),
        Route("/api/workspaces", api_list_workspaces, methods=["GET"]),
        Route("/api/workspaces", api_create_workspace, methods=["POST"]),
        Route("/api/workspaces/{slug}", api_get_workspace, methods=["GET"]),
        Route("/api/workspaces/{slug}/extract", api_reextract_workspace, methods=["POST"]),
        Route("/api/workspaces/{slug}/assets", api_refresh_assets, methods=["POST"]),
        Route("/api/workspaces/{slug}/speakers", api_list_speakers, methods=["GET"]),
        Route("/api/workspaces/{slug}/speakers/bulk", api_bulk_speakers, methods=["POST"]),
        Route("/api/workspaces/{slug}/speakers/{speaker_id}", api_get_speaker, methods=["GET"]),
        Route("/api/workspaces/{slug}/speakers/{speaker_id}", api_patch_speaker, methods=["PATCH"]),
        Route("/api/workspaces/{slug}/speakers/{speaker_id}/merge-candidates", api_merge_candidates, methods=["GET"]),
        Route("/api/workspaces/{slug}/analyze", api_analyze_speakers, methods=["POST"]),
        Route("/api/cloud/status", api_cloud_status, methods=["GET"]),
        Route("/api/cloud/start", api_cloud_start, methods=["POST"]),
        Route("/api/cloud/stop", api_cloud_stop, methods=["POST"]),
        Route("/api/tts/local/detect", api_local_tts_detect, methods=["GET"]),
        Route("/api/tts/local/install", api_local_tts_install, methods=["POST"]),
        Route("/api/tts/local/start", api_local_tts_start, methods=["POST"]),
        Route("/api/tts/local/connect", api_local_tts_connect, methods=["POST"]),
        Route("/api/tts/local/stop", api_local_tts_stop, methods=["POST"]),
        Route("/api/kaggle/status", api_kaggle_status, methods=["GET"]),
        Route("/api/workspaces/{slug}/kaggle/submit", api_kaggle_submit, methods=["POST"]),
        Route("/api/workspaces/{slug}/kaggle/synth", api_kaggle_synth, methods=["POST"]),
        Route("/api/workspaces/{slug}/kaggle/pull", api_kaggle_pull, methods=["POST"]),
        Route("/api/workspaces/{slug}/kaggle/cleanup", api_kaggle_cleanup, methods=["POST"]),
        Route("/api/kaggle/director/status", api_kaggle_director_status, methods=["GET"]),
        Route("/api/workspaces/{slug}/kaggle/direct/submit", api_kaggle_director_submit, methods=["POST"]),
        Route("/api/workspaces/{slug}/kaggle/direct/run", api_kaggle_director_run, methods=["POST"]),
        Route("/api/workspaces/{slug}/kaggle/direct/pull", api_kaggle_director_pull, methods=["POST"]),
        Route("/api/workspaces/{slug}/kaggle/direct/cleanup", api_kaggle_director_cleanup, methods=["POST"]),
        Route("/api/autodl/status", api_autodl_status, methods=["GET"]),
        Route("/api/autodl/probe", api_autodl_probe, methods=["POST"]),
        Route("/api/workspaces/{slug}/autodl/synth", api_autodl_synth, methods=["POST"]),
        Route("/api/workspaces/{slug}/autodl/stop", api_autodl_stop, methods=["POST"]),
        Route("/api/colab-web/cell", api_colab_web_cell, methods=["GET"]),
        Route("/api/colab-web/status", api_colab_web_status, methods=["GET"]),
        Route("/api/colab-web/probe", api_colab_web_probe, methods=["POST"]),
        Route("/api/workspaces/{slug}/colab-web/pack", api_colab_web_pack, methods=["POST"]),
        Route("/api/workspaces/{slug}/colab-web/synth", api_colab_web_synth, methods=["POST"]),
        Route("/api/workspaces/{slug}/colab-web/export-drive", api_colab_web_export_drive, methods=["POST"]),
        Route("/api/workspaces/{slug}/colab-web/import-bundle", api_colab_web_import_bundle, methods=["POST"]),
        Route("/api/workspaces/{slug}/colab-web/stop", api_colab_web_stop, methods=["POST"]),
        Route("/api/style/local/status", api_local_style_status, methods=["GET"]),
        Route("/api/workspaces/{slug}/cast/generate", api_cast_generate, methods=["POST"]),
        Route("/api/workspaces/{slug}/cast/{speaker_id}/lock", api_cast_lock, methods=["POST"]),
        Route("/api/workspaces/{slug}/cast/{speaker_id}/upload-ref", api_cast_upload_ref, methods=["POST"]),
        Route("/api/workspaces/{slug}/lines", api_query_lines, methods=["GET"]),
        Route("/api/workspaces/{slug}/lines/{line_id:int}", api_patch_line, methods=["PATCH"]),
        Route("/api/workspaces/{slug}/prepare/ready", api_prepare_ready, methods=["POST"]),
        Route("/api/workspaces/{slug}/prepare/script", api_prepare_script, methods=["POST"]),
        Route("/api/workspaces/{slug}/synth", api_synth, methods=["POST"]),
        Route("/api/workspaces/{slug}/inject", api_inject, methods=["POST"]),
        Route("/api/workspaces/{slug}/uninstall", api_uninstall, methods=["POST"]),
        Route("/api/jobs", api_list_jobs, methods=["GET"]),
        Route("/api/jobs/{job_id}", api_get_job, methods=["GET"]),
        Route("/api/jobs/{job_id}/cancel", api_cancel_job, methods=["POST"]),
        Route("/api/media/{slug}/{relpath:path}", api_media, methods=["GET"]),
    ]
