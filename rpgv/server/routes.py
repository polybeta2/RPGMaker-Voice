"""Starlette REST, SSE, and workspace-jailed media routes for RPGMaker-Voice Web Studio."""

from __future__ import annotations

import asyncio
import json
import os
import string
import tempfile
from pathlib import Path
from typing import Any

from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.routing import Route

from rpgv.ai.analyzer import analyze_speakers_with_llm
from rpgv.ai.local_style import annotate_lines_locally
from rpgv.ai.dossier import (
    apply_character_analyses,
    export_character_dossier,
    pre_screen_minor_speakers,
    select_diverse_samples,
)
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
    WorkspaceConfig,
    save_workspace_config,
    slugify,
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
from rpgv.server.jobs import JobContext, JobManager


def _ws_root(request: Request) -> Path:
    return request.app.state.workspaces_root


def _env_path(request: Request) -> Path:
    return request.app.state.env_path


def _hub(request: Request) -> EventHub:
    return request.app.state.hub


def _jobs(request: Request) -> JobManager:
    return request.app.state.jobs


async def _json_body(request: Request) -> dict[str, Any]:
    try:
        raw = await request.json()
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _err(message: str, status: int = 400, details: Any = None) -> JSONResponse:
    body: dict[str, Any] = {"error": message}
    if details is not None:
        body["details"] = details
    return JSONResponse(body, status_code=status)


# --- Health & SSE ---

async def api_health(request: Request) -> JSONResponse:
    st = load_cloud_state()
    return JSONResponse({
        "ok": True,
        "cloud_active": st is not None,
        "cloud": st.model_dump() if st else None,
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

async def api_fs_browse(request: Request) -> JSONResponse:
    raw_path = (request.query_params.get("path") or "").strip()
    if not raw_path:
        # List available Windows drives (or '/' on POSIX)
        if os.name == "nt":
            drives = []
            for ch in string.ascii_uppercase:
                p = Path(f"{ch}:\\")
                if p.exists():
                    drives.append({"name": f"{ch}:\\", "path": str(p), "is_dir": True, "is_rpgmaker": False})
            return JSONResponse({"current": "", "parent": "", "entries": drives})
        raw_path = "/"

    target = Path(raw_path)
    if not target.exists() or not target.is_dir():
        return _err(f"Directory not found: {raw_path}", status=404)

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
    except PermissionError:
        return _err(f"Permission denied: {raw_path}", status=403)

    parent = str(target.parent) if target.parent != target else ""
    return JSONResponse({"current": str(target), "parent": parent, "entries": entries[:300]})


# --- LLM / VLM Settings ---

async def api_get_llm_settings(request: Request) -> JSONResponse:
    return JSONResponse(masked_llm_config(env_path=_env_path(request)))


async def api_put_llm_settings(request: Request) -> JSONResponse:
    body = await _json_body(request)
    cur = load_llm_config(env_path=_env_path(request))
    new_cfg = LLMConfig(
        provider="gemini" if str(body.get("provider", cur.provider)).lower() == "gemini" else "openai_compat",
        base_url=str(body.get("base_url", cur.base_url)),
        api_key=str(body.get("api_key", "")),
        model=str(body.get("model", cur.model)),
        vision=bool(body.get("vision", cur.vision)),
    )
    masked = save_llm_config(new_cfg, env_path=_env_path(request), preserve_existing_key_if_empty=True)
    return JSONResponse(masked)


async def api_test_llm_settings(request: Request) -> JSONResponse:
    cfg = load_llm_config(env_path=_env_path(request))
    if not cfg.api_key and "localhost" not in cfg.base_url and "127.0.0.1" not in cfg.base_url:
        return _err("未配置 LLM API Key，请先填写并保存。", status=400)
    try:
        async with LLMClient(cfg, timeout=25.0) as client:
            res = await client.test_connection()
        return JSONResponse(res)
    except Exception as exc:
        return _err(f"连通性测试失败: {type(exc).__name__}: {exc}", status=502)


# --- Workspaces & Stage 1 ---

async def api_list_workspaces(request: Request) -> JSONResponse:
    return JSONResponse({"workspaces": list_workspaces(_ws_root(request))})


def _run_extract_pipeline_sync(
    ws: Path,
    cfg: WorkspaceConfig,
    *,
    include_troops: bool = False,
    log_fn=None,
) -> dict[str, Any]:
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
        if log_fn:
            log_fn(f"Extracted {len(rows)} blocks ({len(actors)} actors). Assigning speakers...")
        spk_stats = assign_speakers_in_db(db, narrator_enabled=cfg.narrator_enabled)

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
    body = await _json_body(request)
    game_dir_s = str(body.get("game_dir") or "").strip()
    if not game_dir_s:
        return _err("game_dir is required.")
    game_dir = Path(game_dir_s)
    if not game_dir.exists() or not game_dir.is_dir():
        return _err(f"Game directory does not exist: {game_dir_s}", status=404)

    try:
        det = detect_game(game_dir)
    except Exception as exc:
        return _err(f"Unrecognized RPG Maker game directory: {exc}", status=400)

    ws_slug = str(body.get("slug") or "").strip() or slugify(game_dir.name)
    ws = _ws_root(request) / ws_slug
    ws.mkdir(parents=True, exist_ok=True)
    jp_source = str(body.get("jp_source_dir") or "").strip()
    mtool_json = str(body.get("mtool_json") or "").strip() or (str(det.mtool_json) if det.mtool_json else "")
    narrator = bool(body.get("narrator_enabled", False))
    include_troops = bool(body.get("include_troops", False))

    async def _runner(ctx: JobContext) -> dict[str, Any]:
        ctx.log(f"Detected {det.engine.upper()} at {det.root_dir}")
        decrypted_dir = ws / "decrypted"
        data_dir = await asyncio.to_thread(decrypt_if_needed, det, decrypted_dir, TOOLS_DIR)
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
        save_workspace_config(cfg, ws / "workspace.json")
        ctx.progress(1, 3, "unpack")
        res = await asyncio.to_thread(
            _run_extract_pipeline_sync,
            ws,
            cfg,
            include_troops=include_troops,
            log_fn=ctx.log,
        )
        ctx.progress(3, 3, "done")
        return {"slug": ws_slug, **res}

    job = _jobs(request).start(kind="unpack", slug=ws_slug, runner=_runner)
    return JSONResponse({"slug": ws_slug, "job": job}, status_code=202)


async def api_get_workspace(request: Request) -> JSONResponse:
    slug = request.path_params["slug"]
    try:
        return JSONResponse(get_workspace_overview(slug, _ws_root(request)))
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)


async def api_reextract_workspace(request: Request) -> JSONResponse:
    slug = request.path_params["slug"]
    body = await _json_body(request)
    include_troops = bool(body.get("include_troops", False))
    try:
        ws, cfg, db = open_workspace(slug, _ws_root(request))
        db.close()
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

    async def _runner(ctx: JobContext) -> dict[str, Any]:
        return await asyncio.to_thread(
            _run_extract_pipeline_sync, ws, cfg, include_troops=include_troops, log_fn=ctx.log
        )

    job = _jobs(request).start(kind="extract", slug=slug, runner=_runner)
    return JSONResponse({"job": job}, status_code=202)


async def api_refresh_assets(request: Request) -> JSONResponse:
    slug = request.path_params["slug"]
    try:
        ws, cfg, db = open_workspace(slug, _ws_root(request))
        db.close()
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

    async def _runner(ctx: JobContext) -> dict[str, Any]:
        ctx.log("Extracting cropped character faces and ranking Show Picture portraits...")
        def _do():
            with ProjectDB(ws / "project.db") as d:
                d.init_schema()
                return extract_workspace_assets(cfg, d, ws)
        res = await asyncio.to_thread(_do)
        ctx.log(f"Assets ready: {res}")
        return res

    job = _jobs(request).start(kind="assets", slug=slug, runner=_runner)
    return JSONResponse({"job": job}, status_code=202)


# --- Stage 2 & 3: Speakers & AI Character Analysis ---

async def api_list_speakers(request: Request) -> JSONResponse:
    slug = request.path_params["slug"]
    qp = request.query_params
    tier_filter = (qp.get("tier") or "").strip()
    enabled_filter = (qp.get("enabled") or "").strip().lower()
    analysis_filter = (qp.get("analysis_status") or "").strip().lower()
    search = (qp.get("search") or "").strip().lower()
    min_lines = int(qp.get("min_lines") or 0)

    try:
        ws, _, db = open_workspace(slug, _ws_root(request))
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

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
        return JSONResponse({"total": len(items), "speakers": items})
    finally:
        db.close()


async def api_get_speaker(request: Request) -> JSONResponse:
    slug = request.path_params["slug"]
    sid = request.path_params["speaker_id"]
    try:
        ws, _, db = open_workspace(slug, _ws_root(request))
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)
    try:
        row = db.get_speaker(sid)
        if not row:
            return _err(f"Speaker '{sid}' not found.", status=404)
        sp = parse_speaker_row(row, ws)
        samples = select_diverse_samples(db, sid, limit=15)
        return JSONResponse({"speaker": sp, "sample_lines": samples})
    finally:
        db.close()


async def api_merge_candidates(request: Request) -> JSONResponse:
    slug = request.path_params["slug"]
    sid = request.path_params["speaker_id"]
    qp = request.query_params
    q = (qp.get("q") or "").strip()
    limit = int(qp.get("limit") or 25)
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
    slug = request.path_params["slug"]
    sid = request.path_params["speaker_id"]
    body = await _json_body(request)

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
                kwargs["enabled"] = bool(body["enabled"])
            db.update_speaker_cast(sid, **kwargs)
            build_cast_file(db, ws / "cast" / "cast.json", refresh_counts=False, lookup_samples=False)
            updated = parse_speaker_row(db.get_speaker(sid), ws)  # type: ignore[arg-type]
            return updated, db.get_data_rev()
        finally:
            db.close()

    try:
        updated, rev = await asyncio.to_thread(_work)
        _hub(request).publish("workspace_changed", {"slug": slug, "data_rev": rev})
        return JSONResponse({"speaker": updated})
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)
    except KeyError as exc:
        return _err(str(exc), status=404)
    except Exception as exc:
        return _err(f"Update speaker failed: {exc}", status=500)


async def api_bulk_speakers(request: Request) -> JSONResponse:
    slug = request.path_params["slug"]
    body = await _json_body(request)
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
                    min_lines=int(body.get("min_lines", 5)),
                    only_unanalyzed=bool(body.get("only_unanalyzed", True)),
                )
                build_cast_file(db, ws / "cast" / "cast.json", refresh_counts=False, lookup_samples=False)
                return res, db.get_data_rev()
            affected = db.bulk_update_speakers(
                action,
                min_lines=int(body.get("min_lines", 5)),
                tiers=body.get("tiers"),
                speaker_ids=body.get("speaker_ids"),
            )
            build_cast_file(db, ws / "cast" / "cast.json", refresh_counts=False, lookup_samples=False)
            return {"action": action, "affected": affected}, db.get_data_rev()
        finally:
            db.close()

    try:
        res, rev = await asyncio.to_thread(_work)
        _hub(request).publish("workspace_changed", {"slug": slug, "data_rev": rev})
        return JSONResponse(res)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)
    except ValueError as exc:
        return _err(str(exc), status=400)
    except Exception as exc:
        return _err(f"Bulk speaker operation failed: {exc}", status=500)


async def api_analyze_speakers(request: Request) -> JSONResponse:
    slug = request.path_params["slug"]
    body = await _json_body(request)
    mode = str(body.get("mode") or "api").strip().lower()
    min_lines = int(body.get("min_lines", 1))
    only_unanalyzed = bool(body.get("only_unanalyzed", True))
    with_images = bool(body.get("with_images", True))
    pre_screen = bool(body.get("pre_screen_minor", True))
    speaker_ids = body.get("speaker_ids") or None

    try:
        ws, _, db = open_workspace(slug, _ws_root(request))
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

    if mode == "dossier":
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
            return JSONResponse({
                "mode": "dossier",
                "dossier_path": res["dossier_path"],
                "count": res["count"],
                "pre_screened": pre["pre_screened"],
            })
        finally:
            db.close()

    if mode == "apply":
        try:
            items = list(body.get("items") or [])
            res = apply_character_analyses(db, ws, items)
            _hub(request).publish("workspace_changed", {"slug": slug, "data_rev": db.get_data_rev()})
            return JSONResponse(res)
        finally:
            db.close()

    db.close()
    llm_cfg = load_llm_config(env_path=_env_path(request))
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

    job = _jobs(request).start(kind="analyze", slug=slug, runner=_runner)
    return JSONResponse({"job": job}, status_code=202)


# --- Stage 4: Cloud Colab Control & Voice Casting ---

async def api_cloud_status(request: Request) -> JSONResponse:
    st = load_cloud_state()
    return JSONResponse({"active": st is not None, "state": st.model_dump() if st else None})


async def api_cloud_start(request: Request) -> JSONResponse:
    body = await _json_body(request)
    mode = str(body.get("mode") or "cast")
    if mode not in ("cast", "synth", "full"):
        return _err("mode must be cast, synth, or full.")
    gpu = str(body.get("gpu") or "L4")
    session = str(body.get("session") or "rpgvoice-gpu")
    max_batch = int(body.get("max_batch") or 12)
    reuse = bool(body.get("reuse", False))
    use_drive = bool(body.get("use_drive", False))

    async def _runner(ctx: JobContext) -> dict[str, Any]:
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
        _hub(request).publish("cloud_status", {"active": True, "state": st.model_dump()})
        ctx.log(f"Colab TTS ready: {st.url} ({st.checkpoint})")
        return st.model_dump()

    job = _jobs(request).start(kind="cloud_start", slug="", runner=_runner)
    return JSONResponse({"job": job}, status_code=202)


async def api_cloud_stop(request: Request) -> JSONResponse:
    body = await _json_body(request)
    session = str(body.get("session") or "").strip() or None

    async def _runner(ctx: JobContext) -> dict[str, Any]:
        ctx.log("Stopping active TTS server (Colab / Local / External)...")
        await asyncio.to_thread(stop_gpu_server, session=session)
        _hub(request).publish("cloud_status", {"active": False, "state": None})
        ctx.log("TTS backend stopped.")
        return {"stopped": True}

    job = _jobs(request).start(kind="cloud_stop", slug="", runner=_runner)
    return JSONResponse({"job": job}, status_code=202)


async def api_local_tts_detect(request: Request) -> JSONResponse:
    info = await asyncio.to_thread(detect_local_gpu)
    st = load_cloud_state()
    return JSONResponse({"hardware": info, "active": st is not None, "state": st.model_dump() if st else None})


async def api_local_tts_install(request: Request) -> JSONResponse:
    body = await _json_body(request)
    update = bool(body.get("update", False))

    async def _runner(ctx: JobContext) -> dict[str, Any]:
        out = await asyncio.to_thread(install_local_tts_server, update=update, log_fn=ctx.log)
        return {"server_dir": str(out)}

    job = _jobs(request).start(kind="local_tts_install", slug="", runner=_runner)
    return JSONResponse({"job": job}, status_code=202)


async def api_local_tts_start(request: Request) -> JSONResponse:
    body = await _json_body(request)
    mode = str(body.get("mode") or "synth")
    if mode not in ("cast", "synth", "full"):
        return _err("mode must be cast, synth, or full.")
    host = str(body.get("host") or "127.0.0.1").strip()
    port = int(body.get("port") or 8088)
    max_batch = int(body.get("max_batch") or 0)
    precision = str(body.get("precision") or "bf16").strip()
    model_path = str(body.get("model_path") or "").strip()
    codec_path = str(body.get("codec_path") or "").strip()

    async def _runner(ctx: JobContext) -> dict[str, Any]:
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
        _hub(request).publish("cloud_status", {"active": True, "state": st.model_dump()})
        return st.model_dump()

    job = _jobs(request).start(kind="local_tts_start", slug="", runner=_runner)
    return JSONResponse({"job": job}, status_code=202)


async def api_local_tts_connect(request: Request) -> JSONResponse:
    body = await _json_body(request)
    url = str(body.get("url") or "").strip()
    if not url:
        return _err("url is required.")
    api_key = str(body.get("api_key") or "").strip()
    mode = str(body.get("mode") or "synth")
    if mode not in ("cast", "synth", "full"):
        return _err("mode must be cast, synth, or full.")
    gpu_label = str(body.get("gpu_label") or "local/external").strip()
    try:
        st = await asyncio.to_thread(
            connect_external_tts,
            url,
            api_key=api_key,
            mode=mode,  # type: ignore[arg-type]
            gpu_label=gpu_label,
        )
        _hub(request).publish("cloud_status", {"active": True, "state": st.model_dump()})
        return JSONResponse({"active": True, "state": st.model_dump()})
    except Exception as exc:
        return _err(str(exc), status=400)


async def api_local_tts_stop(request: Request) -> JSONResponse:
    res = await asyncio.to_thread(stop_local_tts_server)
    _hub(request).publish("cloud_status", {"active": False, "state": None})
    return JSONResponse(res)


async def api_cast_generate(request: Request) -> JSONResponse:
    slug = request.path_params["slug"]
    body = await _json_body(request)
    candidates = max(1, min(6, int(body.get("candidates") or 2)))
    speaker_filter = str(body.get("speaker_id") or "").strip() or None
    force = bool(body.get("force", bool(speaker_filter)))
    auto_lock = bool(body.get("auto_lock", False))
    seed_override = int(body["seed"]) if body.get("seed") is not None else None

    st = load_cloud_state()
    if not st:
        return _err("当前未连接 TTS 服务，请先启动本地 GPU / 连接自建服务，或启动 Colab (Cast 模式)。", status=400)
    try:
        ws, _, db = open_workspace(slug, _ws_root(request))
        db.close()
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

    async def _runner(ctx: JobContext) -> dict[str, Any]:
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

    job = _jobs(request).start(kind="cast_generate", slug=slug, runner=_runner)
    return JSONResponse({"job": job}, status_code=202)


async def api_cast_lock(request: Request) -> JSONResponse:
    slug = request.path_params["slug"]
    sid = request.path_params["speaker_id"]
    body = await _json_body(request)
    cand_idx = int(body.get("candidate") or 1)
    try:
        ws, _, db = open_workspace(slug, _ws_root(request))
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)
    try:
        res = lock_speaker_candidate(ws, db, sid, cand_idx)
        _hub(request).publish("workspace_changed", {"slug": slug, "data_rev": db.get_data_rev()})
        return JSONResponse(res)
    except (FileNotFoundError, ValueError) as exc:
        return _err(str(exc), status=404)
    finally:
        db.close()


async def api_cast_upload_ref(request: Request) -> JSONResponse:
    slug = request.path_params["slug"]
    sid = request.path_params["speaker_id"]
    try:
        ws, _, db = open_workspace(slug, _ws_root(request))
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)
    try:
        form = await request.form()
        upload = form.get("file")
        ref_text = str(form.get("ref_text") or "").strip() or None
        if upload is None or not hasattr(upload, "read"):
            return _err("Multipart 'file' field is required.", status=400)
        raw = await upload.read()  # type: ignore[union-attr]
        if not raw:
            return _err("Uploaded audio file is empty.", status=400)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tf.write(raw)
            tmp_path = Path(tf.name)
        try:
            res = lock_custom_ref_audio(ws, db, sid, tmp_path, ref_text=ref_text)
        finally:
            tmp_path.unlink(missing_ok=True)
        _hub(request).publish("workspace_changed", {"slug": slug, "data_rev": db.get_data_rev()})
        return JSONResponse(res)
    except ValueError as exc:
        return _err(str(exc), status=404)
    finally:
        db.close()


# --- Stage 5: Lines, On-Demand Scripting, Synthesis & Inject ---

async def api_query_lines(request: Request) -> JSONResponse:
    slug = request.path_params["slug"]
    qp = request.query_params
    try:
        _, _, db = open_workspace(slug, _ws_root(request))
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)
    try:
        res = db.query_lines(
            speaker_id=(qp.get("speaker_id") or "").strip() or None,
            status=(qp.get("status") or "").strip() or None,
            missing_jp=(qp.get("missing_jp") or "").lower() == "true",
            enabled_only=(qp.get("enabled_only") or "").lower() == "true",
            source_file=(qp.get("source_file") or "").strip() or None,
            search=(qp.get("search") or "").strip() or None,
            offset=int(qp.get("offset") or 0),
            limit=int(qp.get("limit") or 50),
            with_context=(qp.get("with_context") or "").lower() == "true",
        )
        return JSONResponse(res)
    finally:
        db.close()


async def api_patch_line(request: Request) -> JSONResponse:
    slug = request.path_params["slug"]
    line_id = int(request.path_params["line_id"])
    body = await _json_body(request)
    body["line_id"] = line_id
    try:
        _, _, db = open_workspace(slug, _ws_root(request))
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)
    try:
        res = db.patch_lines([body])
        if res["errors"] > 0:
            return _err("; ".join(res["error_details"]), status=422, details=res["error_details"])
        row = db.conn.execute("SELECT * FROM lines WHERE line_id = ?", (line_id,)).fetchone()
        _hub(request).publish("workspace_changed", {"slug": slug, "data_rev": db.get_data_rev()})
        return JSONResponse({"line": dict(row) if row else None})
    finally:
        db.close()


async def api_prepare_ready(request: Request) -> JSONResponse:
    slug = request.path_params["slug"]
    body = await _json_body(request)
    speaker = str(body.get("speaker_id") or "").strip() or None
    try:
        _, _, db = open_workspace(slug, _ws_root(request))
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)
    try:
        res = prepare_ready_from_jp(db, speaker_filter=speaker)
        _hub(request).publish("workspace_changed", {"slug": slug, "data_rev": db.get_data_rev()})
        return JSONResponse(res)
    finally:
        db.close()


async def api_local_style_status(request: Request) -> JSONResponse:
    from rpgv.config import ROOT_DIR

    onnx_dir = ROOT_DIR / "models" / "universal_style_ja"
    onnx_model = onnx_dir / "model_int8.onnx"
    joblib_model = ROOT_DIR / "models" / "local_style_r18.joblib"
    try:
        import onnxruntime  # noqa: F401
        has_ort = True
    except Exception:
        has_ort = False
    return JSONResponse({
        "onnx_ready": bool(onnx_model.exists() and has_ort),
        "onnx_model_exists": onnx_model.exists(),
        "onnxruntime_installed": has_ort,
        "joblib_exists": joblib_model.exists(),
        "engine_label": (
            "ModernBERT-30m INT8 ONNX 小模型 + 韵律规则"
            if (onnx_model.exists() and has_ort)
            else ("蒸馏小模型 (joblib) + 韵律规则" if joblib_model.exists() else "内置日语韵律规则引擎")
        ),
    })


async def api_prepare_script(request: Request) -> JSONResponse:
    slug = request.path_params["slug"]
    body = await _json_body(request)
    mode = str(body.get("mode") or "translate_missing")
    if mode not in ("translate_missing", "annotate_style", "annotate_local", "annotate_hybrid"):
        return _err("mode must be translate_missing, annotate_style, annotate_local, or annotate_hybrid.")
    speaker = str(body.get("speaker_id") or "").strip() or None
    limit = int(body.get("limit") or 0) or None
    overwrite = bool(body.get("overwrite", False))
    scene_smoothing = bool(body.get("scene_smoothing", True))
    use_scene_beats = bool(body.get("use_scene_beats", True))
    context_overlap = max(0, int(body.get("context_overlap", 5)))

    try:
        ws, _, db = open_workspace(slug, _ws_root(request))
        db.close()
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

    if mode == "annotate_local":
        from rpgv.config import ROOT_DIR

        async def _local_runner(ctx: JobContext) -> dict[str, Any]:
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
            _hub(request).publish("workspace_changed", {"slug": slug})
            ctx.log(f"Local style annotation finished: {json.dumps(res, ensure_ascii=False)}")
            return res

        job = _jobs(request).start(kind="script", slug=slug, runner=_local_runner)
        return JSONResponse({"job": job}, status_code=202)

    llm_cfg = load_llm_config(env_path=_env_path(request))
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
            _hub(request).publish("workspace_changed", {"slug": slug})
            return res

        job = _jobs(request).start(kind="script", slug=slug, runner=_hybrid_runner)
        return JSONResponse({"job": job}, status_code=202)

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

    job = _jobs(request).start(kind="script", slug=slug, runner=_runner)
    return JSONResponse({"job": job}, status_code=202)


async def api_synth(request: Request) -> JSONResponse:
    slug = request.path_params["slug"]
    body = await _json_body(request)
    dry_run = bool(body.get("dry_run", False))
    concurrency = max(1, min(64, int(body.get("concurrency") or 24)))
    response_format = str(body.get("response_format") or "flac")
    limit = int(body.get("limit") or 0) or None
    speaker = str(body.get("speaker_id") or "").strip() or None
    file_filter = str(body.get("file_filter") or "").strip() or None
    also_m4a = bool(body.get("m4a", False))
    auto_stop_cloud = bool(body.get("auto_stop_cloud", not dry_run))

    st = None if dry_run else load_cloud_state()
    if not dry_run and not st:
        return _err("当前未连接 TTS 服务，请先启动本地 GPU / 连接自建服务，或启动 Colab (Synth 模式)，或勾选 Dry-Run 演练。", status=400)

    try:
        ws, _, db = open_workspace(slug, _ws_root(request))
        db.close()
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
                    _hub(request).publish("cloud_status", {"active": False, "state": None})
                    ctx.log("Colab GPU session stopped safely.")
                except Exception as exc:
                    ctx.log(f"[warn] Auto-stop encountered error: {exc}")

    job = _jobs(request).start(kind="synth", slug=slug, runner=_runner)
    return JSONResponse({"job": job}, status_code=202)


async def api_kaggle_status(request: Request) -> JSONResponse:
    cli_info = await asyncio.to_thread(detect_kaggle_cli)
    slug = (request.query_params.get("slug") or "").strip()
    job_info: dict[str, Any] | None = None
    if slug:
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
    slug = request.path_params["slug"]
    body = await _json_body(request)
    shard_size = max(0, int(body.get("shard_size") if body.get("shard_size") is not None else 4000))
    order = "asc" if str(body.get("order") or "desc").strip().lower() == "asc" else "desc"
    audio_quality = "high" if str(body.get("audio_quality") or "balanced").strip().lower() == "high" else "balanced"
    tier_filter = str(body.get("tier") or "all").strip().lower()
    scene_filter = str(body.get("scene_filter") or "all").strip().lower()
    require_locked = bool(body.get("require_locked_voice", True))
    try:
        ws, _, db = open_workspace(slug, _ws_root(request))
        db.close()
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

    async def _runner(ctx: JobContext) -> dict[str, Any]:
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
        _hub(request).publish("workspace_changed", {"slug": slug})
        return res

    job = _jobs(request).start(kind="kaggle_submit", slug=slug, runner=_runner)
    return JSONResponse({"job": job}, status_code=202)


async def api_kaggle_synth(request: Request) -> JSONResponse:
    slug = request.path_params["slug"]
    body = await _json_body(request)
    shard_size = max(0, int(body.get("shard_size") if body.get("shard_size") is not None else 4000))
    loop_all = bool(body.get("loop_all", False))
    order = "asc" if str(body.get("order") or "desc").strip().lower() == "asc" else "desc"
    audio_quality = "high" if str(body.get("audio_quality") or "balanced").strip().lower() == "high" else "balanced"
    cleanup_remote = bool(body.get("cleanup_remote", False))
    require_locked = bool(body.get("require_locked_voice", True))
    try:
        ws, _, db = open_workspace(slug, _ws_root(request))
        db.close()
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
        _hub(request).publish("workspace_changed", {"slug": slug})
        return res

    job = _jobs(request).start(kind="kaggle_synth", slug=slug, runner=_runner)
    return JSONResponse({"job": job}, status_code=202)


async def api_kaggle_pull(request: Request) -> JSONResponse:
    slug = request.path_params["slug"]
    body = await _json_body(request)
    cleanup_remote = bool(body.get("cleanup_remote", False))
    try:
        ws, _, db = open_workspace(slug, _ws_root(request))
        db.close()
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

    async def _runner(ctx: JobContext) -> dict[str, Any]:
        def _work() -> dict[str, Any]:
            with ProjectDB(ws / "project.db") as d:
                d.init_schema()
                return pull_kaggle_results(d, ws, cleanup_remote=cleanup_remote, log_fn=ctx.log)

        res = await asyncio.to_thread(_work)
        _hub(request).publish("workspace_changed", {"slug": slug})
        return res

    job = _jobs(request).start(kind="kaggle_pull", slug=slug, runner=_runner)
    return JSONResponse({"job": job}, status_code=202)


async def api_kaggle_cleanup(request: Request) -> JSONResponse:
    slug = request.path_params["slug"]
    body = await _json_body(request)
    delete_remote = bool(body.get("delete_remote", False))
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
        _hub(request).publish("workspace_changed", {"slug": slug})
        return JSONResponse(res)
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)


async def api_kaggle_director_status(request: Request) -> JSONResponse:
    slug = (request.query_params.get("slug") or "").strip()
    ws_root = _ws_root(request)

    def _query() -> dict[str, Any]:
        cli_info = detect_kaggle_cli()
        base_model, adapter_ref = resolve_default_director_model()
        job_info = None
        if slug:
            ws = ws_root / slug
            if ws.exists():
                job_info = get_kaggle_director_status(ws)
        return {
            "cli": cli_info,
            "default_model": {"base_model": base_model, "adapter_ref": adapter_ref},
            "director": job_info,
        }

    return JSONResponse(await asyncio.to_thread(_query))


async def api_kaggle_director_submit(request: Request) -> JSONResponse:
    slug = request.path_params["slug"]
    body = await _json_body(request)
    scene_filter = str(body.get("scene_filter") or "all").strip().lower()
    if scene_filter not in ("all", "r18", "non_r18"):
        scene_filter = "all"
    tier = str(body.get("tier") or "all").strip().lower()
    overwrite = bool(body.get("overwrite", False))
    include_emotion = bool(body.get("include_emotion_lines", True))
    base_model = str(body.get("base_model") or "").strip()
    adapter_ref = str(body.get("adapter_ref") or "").strip()
    limit_scenes = int(body.get("limit_scenes") or 0) or None
    try:
        ws, _, db = open_workspace(slug, _ws_root(request))
        db.close()
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

    async def _runner(ctx: JobContext) -> dict[str, Any]:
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
        _hub(request).publish("workspace_changed", {"slug": slug})
        return res

    job = _jobs(request).start(kind="kaggle_direct_submit", slug=slug, runner=_runner)
    return JSONResponse({"job": job}, status_code=202)


async def api_kaggle_director_run(request: Request) -> JSONResponse:
    slug = request.path_params["slug"]
    body = await _json_body(request)
    scene_filter = str(body.get("scene_filter") or "all").strip().lower()
    if scene_filter not in ("all", "r18", "non_r18"):
        scene_filter = "all"
    tier = str(body.get("tier") or "all").strip().lower()
    overwrite = bool(body.get("overwrite", False))
    overwrite_lines = bool(body.get("overwrite_lines", False))
    include_emotion = bool(body.get("include_emotion_lines", True))
    cleanup_remote = bool(body.get("cleanup_remote", True))
    base_model = str(body.get("base_model") or "").strip()
    adapter_ref = str(body.get("adapter_ref") or "").strip()
    limit_scenes = int(body.get("limit_scenes") or 0) or None
    try:
        ws, _, db = open_workspace(slug, _ws_root(request))
        db.close()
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
        _hub(request).publish("workspace_changed", {"slug": slug})
        return res

    job = _jobs(request).start(kind="kaggle_direct", slug=slug, runner=_runner)
    return JSONResponse({"job": job}, status_code=202)


async def api_kaggle_director_pull(request: Request) -> JSONResponse:
    slug = request.path_params["slug"]
    body = await _json_body(request)
    run_fusion = bool(body.get("run_local_fusion", True))
    overwrite_lines = bool(body.get("overwrite_lines", False))
    cleanup_remote = bool(body.get("cleanup_remote", False))
    try:
        ws, _, db = open_workspace(slug, _ws_root(request))
        db.close()
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

    async def _runner(ctx: JobContext) -> dict[str, Any]:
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
        _hub(request).publish("workspace_changed", {"slug": slug})
        return res

    job = _jobs(request).start(kind="kaggle_direct_pull", slug=slug, runner=_runner)
    return JSONResponse({"job": job}, status_code=202)


async def api_kaggle_director_cleanup(request: Request) -> JSONResponse:
    slug = request.path_params["slug"]
    ws_root = _ws_root(request)
    ws = ws_root / slug
    if not ws.exists():
        return _err(f"Workspace '{slug}' not found.", status=404)
    res = await asyncio.to_thread(cleanup_kaggle_director, ws, delete_dataset=True, delete_kernel=True)
    _hub(request).publish("workspace_changed", {"slug": slug})
    return JSONResponse(res)


async def api_autodl_status(request: Request) -> JSONResponse:
    ssh_info = detect_ssh_backend()
    slug = (request.query_params.get("slug") or "").strip()
    job_info: dict[str, Any] | None = None
    if slug:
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
    body = await _json_body(request)
    ssh_cmd = str(body.get("ssh_command") or "").strip()
    host = str(body.get("host") or "").strip()
    port = int(body.get("port") or 22)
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
    slug = request.path_params["slug"]
    body = await _json_body(request)
    ssh_cmd = str(body.get("ssh_command") or "").strip()
    host = str(body.get("host") or "").strip()
    port = int(body.get("port") or 22)
    user = str(body.get("user") or "root").strip() or "root"
    password = str(body.get("password") or "")
    shard_size = max(0, int(body.get("shard_size") or 0))
    order = "desc" if str(body.get("order") or "asc").strip().lower() == "desc" else "asc"
    checkpoint_lines = max(200, int(body.get("checkpoint_lines") or 2000))
    audio_quality = "high" if str(body.get("audio_quality") or "balanced").strip().lower() == "high" else "balanced"
    resume = bool(body.get("resume", False))
    remote_base = str(body.get("remote_base") or DEFAULT_REMOTE_BASE).strip() or DEFAULT_REMOTE_BASE

    try:
        ws, _, db = open_workspace(slug, _ws_root(request))
        db.close()
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)

    async def _runner(ctx: JobContext) -> dict[str, Any]:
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
                    remote_base=remote_base,
                    resume=resume,
                    cancel_event=ctx.cancel_event,
                    on_progress=lambda done, total, lbl: (
                        ctx.progress(done, total, lbl),
                        _hub(request).publish("workspace_changed", {"slug": slug}),
                    ),
                    log_fn=ctx.log,
                )

        res = await asyncio.to_thread(_work)
        _hub(request).publish("workspace_changed", {"slug": slug})
        return res

    job = _jobs(request).start(kind="autodl_synth", slug=slug, runner=_runner)
    return JSONResponse({"job": job}, status_code=202)


async def api_autodl_stop(request: Request) -> JSONResponse:
    slug = request.path_params["slug"]
    body = await _json_body(request)
    ssh_cmd = str(body.get("ssh_command") or "").strip()
    host = str(body.get("host") or "").strip()
    port = int(body.get("port") or 22)
    user = str(body.get("user") or "root").strip() or "root"
    password = str(body.get("password") or "")
    try:
        ws, _, db = open_workspace(slug, _ws_root(request))
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)
    try:
        res = await asyncio.to_thread(
            stop_autodl_worker,
            ws,
            db=db,
            ssh_command=ssh_cmd,
            host=host,
            port=port,
            user=user,
            password=password,
            release_leases=True,
        )
        _hub(request).publish("workspace_changed", {"slug": slug})
        return JSONResponse(res)
    finally:
        db.close()


async def api_inject(request: Request) -> JSONResponse:
    slug = request.path_params["slug"]
    body = await _json_body(request)
    try:
        ws, cfg, db = open_workspace(slug, _ws_root(request))
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)
    try:
        cfg_changed = False
        if "protagonist_speakers" in body and isinstance(body["protagonist_speakers"], list):
            cfg.protagonist_speakers = [str(s).strip() for s in body["protagonist_speakers"] if str(s).strip()]
            cfg_changed = True
        if "mute_protagonist_default" in body and body["mute_protagonist_default"] is not None:
            cfg.mute_protagonist_default = bool(body["mute_protagonist_default"])
            cfg_changed = True
        if cfg_changed:
            save_workspace_config(cfg, ws / "workspace.json")

        if cfg.engine in ("mv", "mz"):
            res = inject_mv_mz(cfg, db, ws, TEMPLATES_DIR)
        elif cfg.engine == "vxace":
            res = inject_vxace(cfg, db, ws, TEMPLATES_DIR)
        else:
            return _err(f"Injector not yet implemented for engine '{cfg.engine}'.", status=400)
        db.bump_rev()
        _hub(request).publish("workspace_changed", {"slug": slug, "data_rev": db.get_data_rev()})
        return JSONResponse(res)
    except Exception as exc:
        return _err(f"Inject failed: {exc}", status=500)
    finally:
        db.close()


async def api_uninstall(request: Request) -> JSONResponse:
    slug = request.path_params["slug"]
    try:
        _, cfg, db = open_workspace(slug, _ws_root(request))
    except FileNotFoundError as exc:
        return _err(str(exc), status=404)
    try:
        if cfg.engine in ("mv", "mz"):
            res = uninstall_mv_mz(cfg)
        elif cfg.engine == "vxace":
            res = uninstall_vxace(cfg)
        else:
            return _err(f"Uninstaller not implemented for engine '{cfg.engine}'.", status=400)
        db.bump_rev()
        _hub(request).publish("workspace_changed", {"slug": slug, "data_rev": db.get_data_rev()})
        return JSONResponse(res)
    except Exception as exc:
        return _err(f"Uninstall failed: {exc}", status=500)
    finally:
        db.close()


# --- Jobs & Workspace-Jailed Media ---

async def api_list_jobs(request: Request) -> JSONResponse:
    slug = (request.query_params.get("slug") or "").strip() or None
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
    slug = request.path_params["slug"]
    rel = request.path_params["relpath"]
    if ".." in rel.split("/") or ".." in rel.split("\\"):
        return _err("Forbidden path.", status=403)
    ws = (_ws_root(request) / slug).resolve()
    target = (ws / rel).resolve()
    try:
        target.relative_to(ws)
    except ValueError:
        return _err("Forbidden path outside workspace.", status=403)
    if not target.exists() or not target.is_file():
        return _err("Media file not found.", status=404)
    # Only allow safe media subdirectories
    rel_posix = target.relative_to(ws).as_posix()
    if not rel_posix.startswith(("assets/", "cast/", "audio/")):
        return _err("Access restricted to assets/cast/audio files.", status=403)
    return FileResponse(str(target), headers={"Cache-Control": "public, max-age=3600"})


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
