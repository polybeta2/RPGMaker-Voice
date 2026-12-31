"""Lightweight full-capability stdio MCP server (`rpgv mcp`) for RPGMaker-Voice."""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path
from typing import Any, Callable, TypeVar

import anyio
from mcp.server.fastmcp import FastMCP

from rpgv.ai.analyzer import analyze_speakers_with_llm
from rpgv.ai.dossier import (
    export_character_dossier,
    pre_screen_minor_speakers,
    select_diverse_samples,
)
from rpgv.ai.provider import LLMClient, load_llm_config
from rpgv.assets.portraits import extract_workspace_assets
from rpgv.cloud.autodl_ctl import (
    detect_ssh_backend,
    get_autodl_job_status,
    stop_autodl_worker,
)
from rpgv.cloud.colab_ctl import load_cloud_state, start_gpu_server, stop_gpu_server
from rpgv.cloud.colab_web_ctl import (
    DEFAULT_DRIVE_OUT_DIR as COLAB_WEB_DEFAULT_DRIVE_OUT_DIR,
    _collect_required_voices as _cw_collect_voices,
    export_colab_web_drive,
    generate_colab_web_cell,
    get_colab_web_job_status,
    import_colab_web_bundle,
    pack_browser_drop_bundle,
    probe_colab_web,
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
    submit_kaggle_director,
    submit_kaggle_shard,
)
from rpgv.cloud.tts_client import IrodoriTTSClient, run_batch_synthesis, run_cast_generation
from rpgv.config import (
    TEMPLATES_DIR,
    TOOLS_DIR,
    WORKSPACES_DIR,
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
    get_speaker_candidates,
    get_workspace_overview,
    list_workspaces,
    lock_custom_ref_audio,
    lock_speaker_candidate,
    open_workspace,
    parse_speaker_row,
    prepare_ready_from_jp,
)
from rpgv.script.chunks import export_ai_chunks, import_ai_chunks
from rpgv.script.jp_resolver import resolve_japanese
from rpgv.script.speaker import assign_speakers_in_db, build_cast_file, sync_cast_file_to_db

_T = TypeVar("_T")

_MCP_INSTRUCTIONS = (
    "MANDATORY BEFORE FIRST USE: Read the project's GEMINI.md / operational SOP before calling any tool in this server. "
    "At the start of a voice-acting workflow, ALWAYS ask the user whether they want to launch the local "
    "visual Web Studio (`rpgv ui` at http://127.0.0.1:8765), which stays live-synced with all MCP edits "
    "for portrait inspection, character curation, and audio auditioning. "
    "Follow all hard invariants: zero R18 data on Google Drive, never mutate original game maps/events, "
    "validate all Irodori-TTS v5 tags, NEVER echo/store SSH passwords or API keys, and ALWAYS act as a "
    "billing watchdog — stop Colab GPU billing immediately when done and alert the user to click 关机 in "
    "AutoDL's web console the instant rented SSH GPU synthesis finishes."
)

mcp = FastMCP("rpgmaker-voice", instructions=_MCP_INSTRUCTIONS)


def _dump(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _public_cloud_state(st: CloudState | None) -> dict[str, Any] | None:
    if st is None:
        return None
    return st.public_dict()


def _run_with_stderr(fn: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
    """Defense-in-depth: redirect any accidental print() to stderr so MCP stdio JSON-RPC stays pure."""
    with contextlib.redirect_stdout(sys.stderr):
        return fn(*args, **kwargs)


async def _to_thread_safe(fn: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
    """Offload blocking work to a worker thread with stdout redirected to stderr."""
    return await anyio.to_thread.run_sync(lambda: _run_with_stderr(fn, *args, **kwargs))


def _require_slug(slug: str, context: str = "operation") -> str:
    s = (slug or "").strip()
    if not s:
        raise ValueError(f"slug is required for {context}")
    return validate_slug(s)


def _open(slug: str) -> tuple[Path, WorkspaceConfig, ProjectDB]:
    clean = validate_slug(slug)
    safe_workspace_dir(clean, WORKSPACES_DIR)
    return open_workspace(clean, WORKSPACES_DIR)


@mcp.tool()
async def workspace_manage(
    action: str,
    slug: str = "",
    game_dir: str = "",
    jp_source: str = "",
    mtool_json: str = "",
    include_troops: bool = False,
    narrator: bool = False,
) -> str:
    """Manage RPGMaker-Voice workspaces (Stage 1).

    IMPORTANT: Before first use in a session, read the `rpgmaker-voice` skill
    (SKILL.md) and ask the user whether to launch the visual Web Studio (`rpgv ui`).

    Actions:
      - list: List all workspaces with summary counts.
      - status: Return full overview, stage readiness, and L4 cost estimate for `slug`.
      - init: Detect RPG Maker engine at `game_dir`, decrypt if needed, and create workspace.
      - extract: Extract dialogue blocks + Show Picture 231 hints, assign speakers, resolve JP, and extract portraits.
      - refresh_assets: Re-crop 4x2 character faces and rank Show Picture portraits for `slug`.
    """
    act = action.strip().lower()
    if act == "list":
        res = await _to_thread_safe(list_workspaces, WORKSPACES_DIR)
        return _dump({"workspaces": res})

    if act == "status":
        clean_slug = _require_slug(slug, "status")
        overview = await _to_thread_safe(get_workspace_overview, clean_slug, WORKSPACES_DIR)
        return _dump(overview)

    if act == "init":
        if not game_dir or not game_dir.strip():
            raise ValueError("game_dir is required for init")
        raw_slug = slug.strip() or slugify(Path(game_dir).name)
        ws_slug = validate_slug(raw_slug)
        ws = safe_workspace_dir(ws_slug, WORKSPACES_DIR)

        def _init_sync() -> dict[str, Any]:
            det = detect_game(Path(game_dir))
            ws.mkdir(parents=True, exist_ok=True)
            decrypted_dir = ws / "decrypted"
            data_dir = decrypt_if_needed(det, decrypted_dir, TOOLS_DIR)
            resolved_mtool = mtool_json or (str(det.mtool_json) if det.mtool_json else "")
            cfg = WorkspaceConfig(
                slug=ws_slug,
                game_dir=str(det.root_dir),
                engine=det.engine,
                data_dir=str(data_dir),
                audio_dir=str(det.audio_dir or ""),
                decrypted_dir=str(decrypted_dir) if det.encrypted and det.data_dir is None else "",
                jp_source_dir=jp_source,
                mtool_json=resolved_mtool,
                narrator_enabled=narrator,
            )
            save_workspace_config(cfg, ws / "workspace.json")
            with ProjectDB(ws / "project.db") as db:
                db.init_schema()
            return {"ok": True, "slug": ws_slug, "config": cfg.model_dump()}

        return _dump(await _to_thread_safe(_init_sync))

    if act == "extract":
        clean_slug = _require_slug(slug, "extract")

        def _extract_sync() -> dict[str, Any]:
            ws, cfg, db = _open(clean_slug)
            try:
                data_dir = Path(cfg.data_dir)
                lines, actors = (
                    extract_mv_mz(
                        data_dir,
                        include_troops=include_troops,
                        actor_overrides=cfg.actor_name_overrides,
                        extra_skip_patterns=cfg.skip_patterns,
                    )
                    if cfg.engine in ("mv", "mz")
                    else extract_rgss(
                        data_dir,
                        include_troops=include_troops,
                        actor_overrides=cfg.actor_name_overrides,
                        extra_skip_patterns=cfg.skip_patterns,
                    )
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
                spk_stats = assign_speakers_in_db(db, narrator_enabled=cfg.narrator_enabled)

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
                asset_stats = extract_workspace_assets(cfg, db, ws)
                build_cast_file(db, ws / "cast" / "cast.json")
                return {
                    "ok": True,
                    "blocks": len(rows),
                    "actors": len(actors),
                    "speakers": spk_stats["speakers"],
                    "jp_resolution": jp_stats,
                    "assets": asset_stats,
                    "data_rev": db.get_data_rev(),
                }
            finally:
                db.close()

        return _dump(await _to_thread_safe(_extract_sync))

    if act == "refresh_assets":
        clean_slug = _require_slug(slug, "refresh_assets")

        def _assets_sync() -> dict[str, Any]:
            ws, cfg, db = _open(clean_slug)
            try:
                stats = extract_workspace_assets(cfg, db, ws)
                return {"ok": True, "assets": stats, "data_rev": db.get_data_rev()}
            finally:
                db.close()

        return _dump(await _to_thread_safe(_assets_sync))

    raise ValueError(f"Unknown action '{action}'. Expected list|status|init|extract|refresh_assets.")


@mcp.tool()
def speaker_inspect(
    slug: str,
    speaker_id: str = "",
    tier: str = "",
    enabled_only: bool = False,
    analysis_status: str = "",
    min_lines: int = 0,
    search: str = "",
    limit: int = 100,
) -> str:
    """Inspect speakers for a workspace (Stages 2-4).

    IMPORTANT: Follow the `rpgmaker-voice` skill workflow (read SKILL.md first; ask user if they want Web Studio open).

    When `speaker_id` is provided, returns the speaker's full profile, ABSOLUTE file paths
    of cropped face & candidate portraits (which multimodal Agents can view via read_file),
    up to 15 diverse sample dialogue lines, and generated candidate audio paths.
    Otherwise returns a filtered list of speakers.
    """
    ws, _, db = _open(slug)
    try:
        if speaker_id:
            row = db.get_speaker(speaker_id)
            if not row:
                raise ValueError(f"Speaker '{speaker_id}' not found")
            sp = parse_speaker_row(row, ws)
            abs_portraits = [str((ws / rel).resolve()) for rel in sp["portraits"] if (ws / rel).exists()]
            abs_candidates = [
                {**c, "abs_path": str((ws / c["relpath"]).resolve())} for c in sp["candidates"]
            ]
            samples = select_diverse_samples(db, speaker_id, limit=15)
            return _dump({
                "speaker": sp,
                "image_abs_paths": abs_portraits,
                "candidates_abs": abs_candidates,
                "sample_lines": samples,
            })

        rows = db.get_speakers(enabled_only=enabled_only)
        out: list[dict[str, Any]] = []
        q = search.strip().lower()
        for r in rows:
            sp = parse_speaker_row(r, ws)
            if tier and sp["role_tier"] != tier:
                continue
            if analysis_status and sp["analysis_status"] != analysis_status:
                continue
            if min_lines > 0 and sp["line_count"] < min_lines:
                continue
            if q:
                hay = f"{sp['speaker_id']} {sp['display_name']} {sp['persona_summary']} {' '.join(sp['aliases'])}".lower()
                if q not in hay:
                    continue
            out.append(sp)
            if len(out) >= max(1, min(limit, 500)):
                break
        return _dump({"total_returned": len(out), "speakers": out})
    finally:
        db.close()


@mcp.tool()
def speaker_update(
    slug: str,
    updates: list[dict[str, Any]] | None = None,
    bulk_action: dict[str, Any] | None = None,
    merge_from: list[str] | None = None,
    merge_into: str = "",
) -> str:
    """Batch-update speakers, apply bulk enable/disable rules, or merge duplicate speakers.

    Syncs immediately to project.db + cast/cast.json and bumps `data_rev` so Web Studio refreshes live.
    `updates`: list of dicts with `speaker_id` and any of: `enabled`, `display_name`, `role_tier`,
      `persona_summary`, `ai_reason`, `voice_caption`, `sample_text`, `portrait_path`, `analysis_status`.
    `bulk_action`: optional dict `{"action": "disable_below_lines"|"disable_by_tier"|"enable_tiers_only"|"enable_all"|"disable_all"|"pre_screen_minor", "min_lines": 5, "tiers": [...]}`.
    `merge_from` + `merge_into`: merge duplicate speaker IDs into `merge_into`.
    """
    ws, _, db = _open(slug)
    try:
        result: dict[str, Any] = {"ok": True, "updated": 0, "bulk_affected": 0, "merged": None, "errors": []}
        if merge_from and merge_into:
            result["merged"] = db.merge_speakers(merge_from, merge_into)

        if updates:
            for idx, item in enumerate(updates):
                sid = str(item.get("speaker_id") or "").strip()
                if not sid or not db.get_speaker(sid):
                    result["errors"].append(f"updates[{idx}]: unknown speaker_id '{sid}'")
                    continue
                if "recommended_enabled" in item and "enabled" not in item:
                    item = {**item, "enabled": bool(item["recommended_enabled"])}
                kwargs: dict[str, Any] = {}
                for f in (
                    "display_name",
                    "role_tier",
                    "persona_summary",
                    "ai_reason",
                    "portrait_path",
                    "analysis_status",
                    "voice_caption",
                    "sample_text",
                ):
                    if f in item and item[f] is not None:
                        val = str(item[f])
                        if f == "voice_caption":
                            val = val[:200]
                        kwargs[f] = val
                if "enabled" in item and item["enabled"] is not None:
                    kwargs["enabled"] = bool(item["enabled"])
                if "voice_caption" in kwargs or "persona_summary" in kwargs or "role_tier" in kwargs:
                    kwargs.setdefault("analysis_status", "done")
                db.update_speaker_cast(sid, **kwargs)
                result["updated"] += 1

        if bulk_action:
            act = str(bulk_action.get("action") or "").strip()
            if act == "pre_screen_minor":
                pre = pre_screen_minor_speakers(
                    db,
                    min_lines=int(bulk_action.get("min_lines", 5)),
                    only_unanalyzed=bool(bulk_action.get("only_unanalyzed", True)),
                )
                result["bulk_affected"] = pre["pre_screened"]
            elif act:
                result["bulk_affected"] = db.bulk_update_speakers(
                    act,
                    min_lines=int(bulk_action.get("min_lines", 5)),
                    tiers=bulk_action.get("tiers"),
                    speaker_ids=bulk_action.get("speaker_ids"),
                )

        build_cast_file(db, ws / "cast" / "cast.json")
        result["data_rev"] = db.get_data_rev()
        return _dump(result)
    finally:
        db.close()


@mcp.tool()
def dossier_export(
    slug: str,
    only_unanalyzed: bool = False,
    min_lines: int = 1,
    pre_screen_minor: bool = False,
) -> str:
    """Export structured character dossier (profiles/dossier.json) with portrait paths and diverse sample lines."""
    ws, _, db = _open(slug)
    try:
        pre = (
            pre_screen_minor_speakers(db, min_lines=max(2, min_lines), only_unanalyzed=only_unanalyzed)
            if pre_screen_minor
            else {"pre_screened": 0}
        )
        res = export_character_dossier(db, ws, only_unanalyzed=only_unanalyzed, min_lines=min_lines)
        return _dump({
            "ok": True,
            "dossier_path": res["dossier_path"],
            "speaker_count": res["count"],
            "pre_screened_minor": pre["pre_screened"],
            "data_rev": db.get_data_rev(),
        })
    finally:
        db.close()


@mcp.tool()
async def ai_analyze_speakers(
    slug: str,
    speaker_ids: list[str] | None = None,
    only_unanalyzed: bool = True,
    min_lines: int = 1,
    with_images: bool = True,
    pre_screen_minor: bool = True,
) -> str:
    """Run configured external LLM/VLM API to analyze characters' dialogue & portraits and write results to DB."""
    clean_slug = _require_slug(slug, "ai_analyze_speakers")
    llm_cfg = await _to_thread_safe(load_llm_config)
    if not llm_cfg.api_key and "localhost" not in llm_cfg.base_url and "127.0.0.1" not in llm_cfg.base_url:
        raise ValueError(
            "No LLM API key configured in .env. Use speaker_inspect + read_file + speaker_update directly, "
            "or configure API settings in Web Studio."
        )
    ws, _, db = _open(clean_slug)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            async with LLMClient(llm_cfg) as client:
                res = await analyze_speakers_with_llm(
                    db,
                    ws,
                    client,
                    speaker_ids=speaker_ids,
                    only_unanalyzed=only_unanalyzed,
                    min_lines=min_lines,
                    with_images=with_images,
                    pre_screen_minor=pre_screen_minor,
                )
        rev = db.get_data_rev()
        return _dump({"ok": True, **res, "data_rev": rev})
    finally:
        db.close()


@mcp.tool()
def lines_query(
    slug: str,
    speaker_id: str = "",
    status: str = "",
    missing_jp: bool = False,
    enabled_only: bool = False,
    source_file: str = "",
    search: str = "",
    offset: int = 0,
    limit: int = 50,
    with_context: bool = False,
) -> str:
    """Query dialogue lines with pagination, filtering, and optional 2-line surrounding context."""
    _, _, db = _open(slug)
    try:
        res = db.query_lines(
            speaker_id=speaker_id or None,
            status=status or None,
            missing_jp=missing_jp,
            enabled_only=enabled_only,
            source_file=source_file or None,
            search=search or None,
            offset=offset,
            limit=limit,
            with_context=with_context,
        )
        return _dump(res)
    finally:
        db.close()


@mcp.tool()
def lines_update(
    slug: str,
    action: str,
    updates: list[dict[str, Any]] | None = None,
    speaker: str = "",
    chunk_size: int = 60,
    only_missing_jp: bool = False,
) -> str:
    """Update or prepare dialogue lines (Stage 5).

    Actions:
      - patch: Batch-update `jp_text`, `style_caption`, `tts_text`, `speaker_id`, `status` (strictly validates Irodori v5 tags).
      - mark_ready_from_jp: Mark enabled speakers' existing Japanese lines as `prepared` (0 LLM cost).
      - export_chunks: Export JSONL chunks to workspaces/<slug>/chunks/in/.
      - import_chunks: Validate and import JSONL chunks from workspaces/<slug>/chunks/out/.
    """
    ws, _, db = _open(slug)
    try:
        act = action.strip().lower()
        if act == "patch":
            res = db.patch_lines(updates or [])
            return _dump({"ok": res["errors"] == 0, **res, "data_rev": db.get_data_rev()})
        if act == "mark_ready_from_jp":
            res = prepare_ready_from_jp(db, speaker_filter=speaker or None)
            return _dump({"ok": True, **res, "data_rev": db.get_data_rev()})
        if act == "export_chunks":
            out_dir = ws / "chunks" / "in"
            files = export_ai_chunks(
                db,
                out_dir,
                chunk_size=chunk_size,
                only_missing_jp=only_missing_jp,
                speaker_filter=speaker or None,
            )
            return _dump({"ok": True, "files": [str(p) for p in files]})
        if act == "import_chunks":
            res = import_ai_chunks(db, ws / "chunks" / "out")
            db.bump_rev()
            build_cast_file(db, ws / "cast" / "cast.json")
            return _dump({"ok": res["errors"] == 0, **res, "data_rev": db.get_data_rev()})
        raise ValueError(f"Unknown action '{action}'. Expected patch|mark_ready_from_jp|export_chunks|import_chunks.")
    finally:
        db.close()


@mcp.tool()
async def cloud_control(
    action: str,
    mode: str = "synth",
    gpu: str = "L4",
    max_batch: int = 12,
    reuse: bool = False,
    use_drive: bool = False,
    session: str = "rpgvoice-gpu",
    slug: str = "",
    shard_size: int = 4000,
    order: str = "desc",
    cleanup_remote: bool = False,
    urls: str = "",
    tunnels: int = 3,
    drive_offload: bool = False,
    drive_out_dir: str = "",
    bundle_path: str = "",
    expected_sha256: str = "",
) -> str:
    """Manage Google Colab GPU sessions, Plan E Colab Web Bridge (with Drive Offload), Kaggle Dual-T4 (T4x2), and AutoDL/SSH GPU workers.

    Colab CLI actions: `status` | `start` | `stop` (ALWAYS stop Colab GPU billing immediately when done).
    Plan E Colab Web Bridge actions (uses `COLAB_WEB_TOKEN` env var — never pass secrets in tool args):
      `colab_web_cell` (generates 1-cell launcher; pass `drive_offload=True` for GPU->Drive decoupling)
      `colab_web_probe` (requires `urls`; inspects GPU, BDec, tunnel latency, cached voices & Drive mount)
      `colab_web_pack` (requires `slug`; packs compact Opus+gzip browser-drop tar)
      `colab_web_status` (requires `slug`)
      `colab_web_export_drive` (requires `slug`; bundles remote finished parts onto Google Drive so GPU can stop immediately)
      `colab_web_import_bundle` (requires `slug` & `bundle_path`; imports downloaded Drive bundle/part tar into audio/ + DB)
      `colab_web_stop` (requires `slug`; confirmed remote kill + lease release)
    Kaggle T4x2 TTS actions: `kaggle_detect` | `kaggle_status` | `kaggle_submit` | `kaggle_pull` | `kaggle_cleanup`.
    Kaggle T4x2 Scene Director actions: `kaggle_direct_status` | `kaggle_direct_submit` | `kaggle_direct_pull` | `kaggle_direct_cleanup`.
    AutoDL / SSH GPU actions: `autodl_detect` | `autodl_status` | `autodl_stop` (use `rpgv autodl synth` CLI or Web UI for live streaming synthesis).
    """
    act = action.strip().lower()
    if act == "status":
        st = await _to_thread_safe(load_cloud_state)
        return _dump({"active": st is not None, "state": _public_cloud_state(st)})
    if act == "start":
        if mode not in ("cast", "synth", "full"):
            raise ValueError("mode must be cast, synth, or full")
        st = await _to_thread_safe(
            start_gpu_server,
            mode=mode,  # type: ignore[arg-type]
            gpu=gpu,
            session=session,
            max_batch_size=max_batch,
            reuse_session=reuse,
            use_drive=use_drive,
        )
        return _dump({"ok": True, "state": _public_cloud_state(st)})
    if act == "stop":
        await _to_thread_safe(stop_gpu_server, session=session or None)
        return _dump({"ok": True, "stopped": True})
    if act == "kaggle_detect":
        return _dump({"ok": True, "kaggle": await _to_thread_safe(detect_kaggle_cli)})
    if act in ("kaggle_status", "kaggle_submit", "kaggle_pull", "kaggle_cleanup"):
        clean_slug = _require_slug(slug, act)

        def _kaggle_op() -> dict[str, Any]:
            ws, _, db = _open(clean_slug)
            try:
                if act == "kaggle_status":
                    return {"ok": True, "cli": detect_kaggle_cli(), "job": get_kaggle_job_status(ws, db=db)}
                if act == "kaggle_submit":
                    res = submit_kaggle_shard(
                        db,
                        ws,
                        slug=clean_slug,
                        shard_size=shard_size,
                        order="asc" if order == "asc" else "desc",
                    )
                    return {"ok": True, **res}
                if act == "kaggle_pull":
                    res = pull_kaggle_results(db, ws, cleanup_remote=cleanup_remote)
                    return {"ok": True, **res, "data_rev": db.get_data_rev()}
                res = cleanup_kaggle_resources(ws, db=db, delete_dataset=True, delete_kernel=True, release_leases=True)
                return {"ok": True, **res}
            finally:
                db.close()

        return _dump(await _to_thread_safe(_kaggle_op))
    if act in ("kaggle_direct_status", "kaggle_direct_submit", "kaggle_direct_pull", "kaggle_direct_cleanup"):
        clean_slug = _require_slug(slug, act)

        def _kaggle_dir_op() -> dict[str, Any]:
            ws, _, db = _open(clean_slug)
            try:
                if act == "kaggle_direct_status":
                    return {"ok": True, "cli": detect_kaggle_cli(), "director": get_kaggle_director_status(ws)}
                if act == "kaggle_direct_submit":
                    res = submit_kaggle_director(db, ws, slug=clean_slug)
                    return {"ok": True, **res}
                if act == "kaggle_direct_pull":
                    res = pull_kaggle_director_results(db, ws, cleanup_remote=cleanup_remote)
                    return {"ok": True, **res, "data_rev": db.get_data_rev()}
                res = cleanup_kaggle_director(ws, delete_dataset=True, delete_kernel=True)
                return {"ok": True, **res}
            finally:
                db.close()

        return _dump(await _to_thread_safe(_kaggle_dir_op))
    if act == "autodl_detect":
        return _dump({"ok": True, "ssh": await _to_thread_safe(detect_ssh_backend)})
    if act in ("autodl_status", "autodl_stop"):
        clean_slug = _require_slug(slug, act)

        def _autodl_op() -> dict[str, Any]:
            ws, _, db = _open(clean_slug)
            try:
                if act == "autodl_status":
                    return {"ok": True, "ssh": detect_ssh_backend(), "job": get_autodl_job_status(ws, db=db)}
                res = stop_autodl_worker(ws, db=db, release_leases=True)
                return {**res}
            finally:
                db.close()

        return _dump(await _to_thread_safe(_autodl_op))
    if act == "colab_web_cell":
        n_tunnels = max(1, min(4, int(tunnels)))
        out_dir = (drive_out_dir or COLAB_WEB_DEFAULT_DRIVE_OUT_DIR).strip()
        return _dump(
            {
                "ok": True,
                "tunnels": n_tunnels,
                "protocol": "http2",
                "drive_offload": bool(drive_offload),
                "drive_out_dir": out_dir,
                "cell": generate_colab_web_cell(
                    tunnels=n_tunnels,
                    protocol="http2",
                    drive_offload=bool(drive_offload),
                    drive_out_dir=out_dir,
                ),
            }
        )
    if act == "colab_web_probe":
        if not urls.strip():
            raise ValueError("'urls' is required for action 'colab_web_probe'.")
        return _dump(await _to_thread_safe(probe_colab_web, urls=urls, token=""))
    if act in (
        "colab_web_status",
        "colab_web_pack",
        "colab_web_export_drive",
        "colab_web_import_bundle",
        "colab_web_stop",
    ):
        clean_slug = _require_slug(slug, act)

        def _cw_op() -> dict[str, Any]:
            ws, _, db = _open(clean_slug)
            try:
                if act == "colab_web_status":
                    return {"ok": True, "job": get_colab_web_job_status(ws, db=db)}
                if act == "colab_web_pack":
                    groups = db.get_pending_synth_groups(limit=None, require_locked_voice=True)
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
                    return {
                        "ok": True,
                        **pack_browser_drop_bundle(
                            db,
                            ws,
                            items=items,
                            required_voices=req_voices,
                            job_id=f"pack_{clean_slug[:8]}",
                        ),
                    }
                if act == "colab_web_export_drive":
                    return export_colab_web_drive(
                        ws,
                        urls=urls.strip() or None,
                        token="",
                        drive_out_dir=(drive_out_dir or COLAB_WEB_DEFAULT_DRIVE_OUT_DIR).strip(),
                        cleanup_parts=cleanup_remote,
                    )
                if act == "colab_web_import_bundle":
                    if not bundle_path.strip():
                        raise ValueError("'bundle_path' is required for action 'colab_web_import_bundle'.")
                    return import_colab_web_bundle(
                        db,
                        ws,
                        bundle_path.strip(),
                        expected_sha256=expected_sha256.strip(),
                        release_leases=True,
                    )
                return stop_colab_web_worker(ws, db=db, urls=urls.strip() or None, release_leases=True)
            finally:
                db.close()

        return _dump(await _to_thread_safe(_cw_op))
    raise ValueError(
        f"Unknown action '{action}'. Expected status|start|stop|kaggle_detect|"
        "kaggle_status|kaggle_submit|kaggle_pull|kaggle_cleanup|"
        "kaggle_direct_status|kaggle_direct_submit|kaggle_direct_pull|kaggle_direct_cleanup|"
        "autodl_detect|autodl_status|autodl_stop|"
        "colab_web_cell|colab_web_probe|colab_web_pack|colab_web_status|"
        "colab_web_export_drive|colab_web_import_bundle|colab_web_stop."
    )


@mcp.tool()
async def cast_manage(
    slug: str,
    action: str,
    speaker_id: str = "",
    candidates: int = 2,
    candidate_index: int = 1,
    ref_wav_path: str = "",
    force: bool = False,
    auto_lock: bool = False,
) -> str:
    """Generate, list, or lock character voice candidates (Stage 4).

    Actions:
      - list_candidates: Return generated candidate WAVs for `speaker_id` (or all enabled speakers).
      - generate: Generate candidates on active Colab cast server.
      - lock: Lock `candidate_index` (or custom `ref_wav_path`) as canonical cast/<speaker_id>.wav.
    """
    clean_slug = _require_slug(slug, "cast_manage")
    act = action.strip().lower()

    if act == "list_candidates":
        def _list_sync() -> dict[str, Any]:
            ws, _, db = _open(clean_slug)
            try:
                if speaker_id:
                    cands = get_speaker_candidates(ws, speaker_id)
                    return {"speaker_id": speaker_id, "candidates": cands}
                out = {
                    sp["speaker_id"]: get_speaker_candidates(ws, sp["speaker_id"])
                    for sp in db.get_speakers(enabled_only=True)
                }
                return {"candidates_by_speaker": out}
            finally:
                db.close()

        return _dump(await _to_thread_safe(_list_sync))

    if act == "lock":
        if not speaker_id:
            raise ValueError("speaker_id is required for lock")

        def _lock_sync() -> dict[str, Any]:
            ws, _, db = _open(clean_slug)
            try:
                if ref_wav_path:
                    res = lock_custom_ref_audio(ws, db, speaker_id, Path(ref_wav_path))
                else:
                    res = lock_speaker_candidate(ws, db, speaker_id, candidate_index)
                return {"ok": True, **res, "data_rev": db.get_data_rev()}
            finally:
                db.close()

        return _dump(await _to_thread_safe(_lock_sync))

    if act == "generate":
        st = await _to_thread_safe(load_cloud_state)
        if not st:
            raise ValueError("No active cloud TTS server. Call cloud_control(action='start', mode='cast') first.")

        def _prep_cast() -> tuple[Path, Path]:
            ws_p, _, db_p = _open(clean_slug)
            try:
                cp = ws_p / "cast" / "cast.json"
                build_cast_file(db_p, cp)
                return ws_p, cp
            finally:
                db_p.close()

        ws, cast_path = await _to_thread_safe(_prep_cast)
        with contextlib.redirect_stdout(sys.stderr):
            async with IrodoriTTSClient(st.url, st.api_key) as client:
                res = await run_cast_generation(
                    client,
                    cast_path,
                    ws,
                    candidates=candidates,
                    speaker_filter=speaker_id or None,
                    auto_lock_first=auto_lock,
                    force=force,
                )

        def _finish_cast() -> int:
            with ProjectDB(ws / "project.db") as db_p:
                db_p.init_schema()
                sync_cast_file_to_db(db_p, cast_path)
                return db_p.get_data_rev()

        rev = await _to_thread_safe(_finish_cast)
        return _dump({"ok": True, **res, "data_rev": rev})

    raise ValueError(f"Unknown action '{action}'. Expected list_candidates|generate|lock.")


@mcp.tool()
async def synth_run(
    slug: str,
    dry_run: bool = False,
    limit: int = 0,
    speaker: str = "",
    file_filter: str = "",
    concurrency: int = 24,
    response_format: str = "flac",
    m4a: bool = False,
    auto_stop_cloud: bool = True,
) -> str:
    """Run batch synthesis for prepared lines of enabled speakers (Stage 5) with try/finally Colab auto-stop.
    Read `rpgmaker-voice` skill first and confirm user approved cast/audition before full synthesis.
    """
    clean_slug = _require_slug(slug, "synth_run")
    st = None if dry_run else await _to_thread_safe(load_cloud_state)
    if not dry_run and not st:
        raise ValueError("No active cloud server. Call cloud_control(action='start', mode='synth') or set dry_run=True.")

    def _sync_cast_before_synth() -> Path:
        ws_p, _, db_p = _open(clean_slug)
        try:
            cast_path = ws_p / "cast" / "cast.json"
            if cast_path.exists():
                sync_cast_file_to_db(db_p, cast_path)
            return ws_p
        finally:
            db_p.close()

    ws = await _to_thread_safe(_sync_cast_before_synth)
    db = ProjectDB(ws / "project.db")
    db.init_schema()
    try:
        with contextlib.redirect_stdout(sys.stderr):
            if dry_run:
                res = await run_batch_synthesis(
                    db,
                    ws,
                    client=None,
                    dry_run=True,
                    concurrency=concurrency,
                    limit=limit if limit > 0 else None,
                    speaker_filter=speaker or None,
                    file_filter=file_filter or None,
                    also_m4a=m4a,
                )
            else:
                assert st is not None
                async with IrodoriTTSClient(st.url, st.api_key) as client:
                    res = await run_batch_synthesis(
                        db,
                        ws,
                        client=client,
                        dry_run=False,
                        concurrency=concurrency,
                        response_format=response_format,
                        limit=limit if limit > 0 else None,
                        speaker_filter=speaker or None,
                        file_filter=file_filter or None,
                        also_m4a=m4a,
                        model_label=st.checkpoint or st.mode,
                        gpu_label=st.gpu,
                    )
        rev = db.get_data_rev()
        return _dump({"ok": True, **res, "data_rev": rev})
    finally:
        db.close()
        if not dry_run and auto_stop_cloud:
            try:
                await _to_thread_safe(stop_gpu_server)
            except Exception:
                pass


@mcp.tool()
async def game_inject(slug: str, action: str = "inject") -> str:
    """Non-destructively inject voice pack + player plugin into game dir, or cleanly uninstall and restore backups."""
    clean_slug = _require_slug(slug, "game_inject")
    act = action.strip().lower()
    if act not in ("inject", "uninstall"):
        raise ValueError(f"Unknown action '{action}'. Expected inject|uninstall.")

    def _inject_sync() -> dict[str, Any]:
        ws, cfg, db = _open(clean_slug)
        try:
            if act == "inject":
                if cfg.engine in ("mv", "mz"):
                    res = inject_mv_mz(cfg, db, ws, TEMPLATES_DIR)
                elif cfg.engine == "vxace":
                    res = inject_vxace(cfg, db, ws, TEMPLATES_DIR)
                else:
                    raise ValueError(f"Injector not implemented for engine '{cfg.engine}'")
                db.bump_rev()
                return {"ok": True, **res, "data_rev": db.get_data_rev()}
            if cfg.engine in ("mv", "mz"):
                res = uninstall_mv_mz(cfg)
            elif cfg.engine == "vxace":
                res = uninstall_vxace(cfg)
            else:
                raise ValueError(f"Uninstaller not implemented for engine '{cfg.engine}'")
            db.bump_rev()
            return {"ok": True, **res, "data_rev": db.get_data_rev()}
        finally:
            db.close()

    return _dump(await _to_thread_safe(_inject_sync))


def run_mcp_server() -> None:
    """Start the FastMCP server over stdio transport."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    run_mcp_server()
