"""Unified 6-stage CLI for RPGMaker-Voice (`rpgv` / `python -m rpgv`)."""

from __future__ import annotations

import asyncio
import json
import shutil
import signal
import threading
from pathlib import Path

import click
from click.core import ParameterSource

from rpgv.ai.analyzer import analyze_speakers_with_llm
from rpgv.ai.dossier import export_character_dossier, pre_screen_minor_speakers
from rpgv.ai.local_style import annotate_lines_locally, train_local_style_model
from rpgv.ai.provider import LLMClient, load_extra_llm_configs, load_llm_config
from rpgv.ai.scene_director import (
    direct_scenes_with_llm,
    export_director_bundle,
    import_director_results,
    run_hybrid_scene_annotation,
)
from rpgv.ai.scripter import audit_annotated_lines, script_lines_with_llm
from rpgv.assets.portraits import extract_workspace_assets
from rpgv.cloud.autodl_ctl import (
    DEFAULT_REMOTE_BASE,
    detect_ssh_backend,
    get_autodl_job_status,
    probe_autodl_host,
    run_autodl_synthesis,
    stop_autodl_worker,
)
from rpgv.cloud.colab_ctl import (
    cache_models_on_cpu,
    get_gpu_profile,
    load_cloud_state,
    normalize_gpu_key,
    run_colab_director,
    session_state_path,
    start_gpu_pool,
    start_gpu_server,
    stop_gpu_pool,
    stop_gpu_server,
    stop_single_session,
)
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
from rpgv.cloud.gpu_sniper import parse_gpu_chain, run_gpu_sniper
from rpgv.cloud.kaggle_ctl import (
    cleanup_kaggle_director,
    cleanup_kaggle_resources,
    detect_kaggle_cli,
    download_director_lora,
    get_kaggle_director_status,
    get_kaggle_job_status,
    pull_kaggle_director_results,
    pull_kaggle_results,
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
from rpgv.cloud.remote_batch import run_remote_chunked_synthesis
from rpgv.cloud.tts_client import IrodoriTTSClient, run_batch_synthesis, run_cast_generation
from rpgv.config import (
    TEMPLATES_DIR,
    TOOLS_DIR,
    WorkspaceConfig,
    load_cast_entries,
    load_workspace_config,
    save_cast_entries,
    save_workspace_config,
    slugify,
    safe_workspace_dir,
    validate_slug,
    workspace_dir,
)
from rpgv.db import ProjectDB
from rpgv.detect import decrypt_if_needed, detect_game
from rpgv.extract.mv_mz import extract_mv_mz
from rpgv.extract.rgss import extract_rgss
from rpgv.inject.mv_mz_inject import inject_mv_mz, uninstall_mv_mz
from rpgv.inject.vxace_inject import inject_vxace, uninstall_vxace
from rpgv.pipeline import lock_speaker_candidate, prepare_ready_from_jp
from rpgv.script.chunks import export_ai_chunks, import_ai_chunks
from rpgv.script.jp_resolver import resolve_japanese
from rpgv.script.speaker import assign_speakers_in_db, build_cast_file, sync_cast_file_to_db


def _warn_secret_argv(param_name: str, env_var: str) -> None:
    ctx = click.get_current_context(silent=True)
    if ctx is not None and ctx.get_parameter_source(param_name) == ParameterSource.COMMANDLINE:
        click.echo(
            f"[warn] Passing secret via --{param_name.replace('_', '-')} exposes it in process lists/shell history. "
            f"Prefer setting {env_var} env var instead.",
            err=True,
        )


def _load_ws(slug: str) -> tuple[Path, WorkspaceConfig, ProjectDB]:
    try:
        clean_slug = validate_slug(slug)
        ws = safe_workspace_dir(clean_slug)
    except ValueError as exc:
        raise click.ClickException(f"Invalid workspace slug '{slug}': {exc}") from exc
    cfg_path = ws / "workspace.json"
    if not cfg_path.exists():
        raise click.ClickException(f"Workspace '{clean_slug}' not found at {cfg_path}. Run `rpgv init` first.")
    cfg = load_workspace_config(cfg_path)
    db = ProjectDB(ws / "project.db")
    db.init_schema()
    return ws, cfg, db


@click.group()
def main() -> None:
    """RPGMaker-Voice: Formulaic AI voice-acting pipeline for RPG Maker games."""


@main.command("init")
@click.argument("game_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--slug", default="", help="Workspace slug (defaults to sanitized game directory name).")
@click.option("--jp-source", default="", help="Optional path to original Japanese version of the game.")
@click.option("--mtool-json", default="", help="Optional path to MTool *_translated.json dictionary.")
@click.option("--narrator/--no-narrator", default=False, help="Enable voicing narrator/unattributed lines.")
@click.option("--force", is_flag=True, help="Overwrite existing workspace.json if slug already exists.")
def cmd_init(game_dir: Path, slug: str, jp_source: str, mtool_json: str, narrator: bool, force: bool) -> None:
    """Stage 1: Detect RPG Maker engine, decrypt if needed, and initialize isolated workspace."""
    det = detect_game(game_dir)
    raw_slug = slug or slugify(game_dir.name)
    try:
        ws_slug = validate_slug(raw_slug)
        ws = safe_workspace_dir(ws_slug)
    except ValueError as exc:
        raise click.ClickException(f"Invalid workspace slug '{raw_slug}': {exc}") from exc
    if (ws / "workspace.json").exists() and not force:
        raise click.ClickException(
            f"Workspace '{ws_slug}' already exists at {ws / 'workspace.json'}. Pass --force to overwrite."
        )
    ws.mkdir(parents=True, exist_ok=True)

    decrypted_dir = ws / "decrypted"
    data_dir = decrypt_if_needed(det, decrypted_dir, TOOLS_DIR)

    resolved_mtool = mtool_json or (str(det.mtool_json) if det.mtool_json else "")
    resolved_jp = jp_source or (str(det.jp_source_dir) if det.jp_source_dir else "")
    cfg = WorkspaceConfig(
        slug=ws_slug,
        game_dir=str(det.root_dir),
        engine=det.engine,
        data_dir=str(data_dir),
        audio_dir=str(det.audio_dir or ""),
        decrypted_dir=str(decrypted_dir) if det.encrypted and det.data_dir is None else "",
        jp_source_dir=resolved_jp,
        mtool_json=resolved_mtool,
        narrator_enabled=narrator,
    )
    save_workspace_config(cfg, ws / "workspace.json")
    with ProjectDB(ws / "project.db") as db:
        db.init_schema()

    click.echo(f"[ok] Initialized workspace '{ws_slug}' at {ws}")
    click.echo(f"     engine={det.engine} | data_dir={data_dir}")
    if resolved_mtool:
        click.echo(f"     mtool_json={resolved_mtool}")
    if resolved_jp:
        click.echo(f"     jp_source_dir={resolved_jp}")


@main.command("extract")
@click.argument("slug")
@click.option("--include-troops/--no-include-troops", default=False, show_default=True, help="Also extract battle troop dialogue.")
@click.option("--include-script-words", is_flag=True, help="Also extract Paradox-style Ruby word tables from Scripts.rvdata2 (DownWords/Present/SkillWords/Follower).")
@click.option("--script-words-filter", default="", help="Comma-separated script name substrings when --include-script-words is enabled (e.g. 'DownWords,Follower,Present').")
@click.option("--no-assets", is_flag=True, help="Skip cropping character faces and portraits.")
def cmd_extract(
    slug: str,
    include_troops: bool,
    include_script_words: bool,
    script_words_filter: str,
    no_assets: bool,
) -> None:
    """Stage 2: Read-only extract all Show Text dialogue blocks into project.db."""
    ws, cfg, db = _load_ws(slug)
    try:
        data_dir = Path(cfg.data_dir)
        sw_filter = [s.strip() for s in script_words_filter.split(",") if s.strip()] if script_words_filter else None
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
                include_script_words=include_script_words,
                script_words_filter=sw_filter,
                actor_overrides=cfg.actor_name_overrides,
                extra_skip_patterns=cfg.skip_patterns,
            )

        rows = []
        for ln in lines:
            rows.append({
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
            })
        db.insert_lines(rows)
        spk_stats = assign_speakers_in_db(db, narrator_enabled=cfg.narrator_enabled)
        asset_stats = None if no_assets else extract_workspace_assets(cfg, db, ws)
        cast_count = build_cast_file(db, ws / "cast" / "cast.json")
        summary = db.get_status_summary()

        click.echo(f"[ok] Extracted {len(rows)} dialogue blocks ({len(actors)} actors loaded)")
        click.echo(
            f"     speakers={spk_stats['speakers']} (cast.json={cast_count}) | "
            f"status={summary['by_status']}"
        )
        if asset_stats:
            click.echo(
                f"     assets: faces={asset_stats['faces_extracted']}, "
                f"portraits={asset_stats['portraits_extracted']}, "
                f"speakers_with_art={asset_stats['speakers_updated']}"
            )
    finally:
        db.close()


@main.group("prepare")
def grp_prepare() -> None:
    """Stage 3: Dual-track Japanese resolution, speaker cast, and AI scripting chunks."""


@grp_prepare.command("resolve")
@click.argument("slug")
def cmd_prepare_resolve(slug: str) -> None:
    """Resolve native JP, paired JP mirror, or MTool reverse-dict lines and refresh cast.json."""
    ws, cfg, db = _load_ws(slug)
    try:
        jp_mirror = None
        if cfg.jp_source_dir and Path(cfg.jp_source_dir).exists():
            jp_det = detect_game(Path(cfg.jp_source_dir))
            if jp_det.data_dir:
                if jp_det.engine in ("mv", "mz"):
                    jp_lines, _ = extract_mv_mz(jp_det.data_dir)
                else:
                    jp_lines, _ = extract_rgss(jp_det.data_dir)
                jp_mirror = {ln.loc_key: ln for ln in jp_lines}

        mtool_path = Path(cfg.mtool_json) if cfg.mtool_json else None
        stats = resolve_japanese(db, mtool_json=mtool_path, jp_mirror_lines=jp_mirror)
        build_cast_file(db, ws / "cast" / "cast.json")
        click.echo(f"[ok] Japanese resolution complete: {json.dumps(stats, ensure_ascii=False)}")
    finally:
        db.close()


@grp_prepare.command("export-chunks")
@click.argument("slug")
@click.option("--chunk-size", default=60, show_default=True)
@click.option("--only-missing-jp", is_flag=True, help="Export only lines without jp_text.")
@click.option("--speaker", default="", help="Filter by speaker_id.")
@click.option("--limit", default=0, help="Max lines to export (0 = unlimited).")
def cmd_prepare_export(slug: str, chunk_size: int, only_missing_jp: bool, speaker: str, limit: int) -> None:
    """Export JSONL chunks with context for AI translation & Irodori style/tag annotation."""
    ws, _, db = _load_ws(slug)
    try:
        out_dir = ws / "chunks" / "in"
        files = export_ai_chunks(
            db,
            out_dir,
            chunk_size=chunk_size,
            only_missing_jp=only_missing_jp,
            speaker_filter=speaker or None,
            limit=limit if limit > 0 else None,
        )
        click.echo(f"[ok] Exported {len(files)} chunk file(s) to {out_dir}")
    finally:
        db.close()


@grp_prepare.command("import-chunks")
@click.argument("slug")
@click.option("--in-dir", default="", help="Directory containing completed *.jsonl chunks (defaults to chunks/out).")
def cmd_prepare_import(slug: str, in_dir: str) -> None:
    """Validate and import completed AI JSONL chunks back into project.db."""
    ws, _, db = _load_ws(slug)
    try:
        target = Path(in_dir) if in_dir else (ws / "chunks" / "out")
        res = import_ai_chunks(db, target)
        build_cast_file(db, ws / "cast" / "cast.json")
        click.echo(f"[ok] Imported {res['imported']} line(s) from {res['files']} file(s) (errors={res['errors']})")
        for err in res["error_details"]:
            click.echo(f"     [ERR] {err}", err=True)
    finally:
        db.close()


@grp_prepare.command("ready")
@click.argument("slug")
@click.option("--speaker", default="", help="Optional speaker_id filter.")
def cmd_prepare_ready(slug: str, speaker: str) -> None:
    """Mark enabled speakers' existing Japanese lines ready for synthesis (0 LLM cost)."""
    _, _, db = _load_ws(slug)
    try:
        res = prepare_ready_from_jp(db, speaker_filter=speaker or None)
        click.echo(f"[ok] Ready from JP: {json.dumps(res, ensure_ascii=False)}")
    finally:
        db.close()


@grp_prepare.command("annotate")
@click.argument("slug")
@click.option("--mode", type=click.Choice(["annotate_style", "translate_missing"]), default="annotate_style", show_default=True)
@click.option("--scene-filter", type=click.Choice(["all", "r18"]), default="r18", show_default=True, help="Filter lines by scene type ('r18' selects events with ev_/cg_ CGs or heart cues).")
@click.option("--tier", type=click.Choice(["all", "main", "supporting"]), default="all", show_default=True, help="Optional speaker role_tier filter.")
@click.option("--speaker", default="", help="Optional speaker_id filter.")
@click.option("--batch-size", default=40, show_default=True, type=int)
@click.option("--context-overlap", default=5, show_default=True, type=int, help="Previously annotated lines carried across chunks within the same scene.")
@click.option("--concurrency", default=12, show_default=True, type=int, help="Primary endpoint max concurrency.")
@click.option("--fallback-concurrency", default=6, show_default=True, type=int, help="Fallback endpoint max concurrency.")
@click.option("--primary-timeout", default=75.0, show_default=True, type=float)
@click.option("--pool/--no-pool", default=True, show_default=True, help="Run all configured non-GLM channels concurrently as one shared worker pool.")
@click.option("--prefer-glm/--no-prefer-glm", default=False, show_default=True, help="Prefer GLM endpoint first and fail over refusals/timeouts to DeepSeek.")
@click.option("--limit", default=0, show_default=True, type=int, help="Max lines to process (0 = unlimited).")
def cmd_prepare_annotate(
    slug: str,
    mode: str,
    scene_filter: str,
    tier: str,
    speaker: str,
    batch_size: int,
    context_overlap: int,
    concurrency: int,
    fallback_concurrency: int,
    primary_timeout: float,
    pool: bool,
    prefer_glm: bool,
    limit: int,
) -> None:
    """Batch-annotate Irodori-TTS v5 style_caption & inline cues (or translate missing JP) with multi-channel pool & quality guard."""
    _, _, db = _load_ws(slug)
    try:
        base_cfg = load_llm_config()
        extra_pairs = load_extra_llm_configs()
        primary_cfg = base_cfg
        fallback_cfg = None
        pool_extras: list[tuple[Any, int]] = []

        if prefer_glm:
            glm_extra = next((c for c, _ in extra_pairs if "glm" in c.model.lower()), None)
            if glm_extra is not None and "glm" not in base_cfg.model.lower():
                primary_cfg = glm_extra
                fallback_cfg = base_cfg
            elif extra_pairs:
                fallback_cfg = extra_pairs[0][0]
        elif pool:
            pool_extras = [(c, cap) for c, cap in extra_pairs if "glm" not in c.model.lower()]

        pool_desc = ", ".join(f"{c.model}@{c.base_url}(c={cap})" for c, cap in pool_extras) or "none"
        click.echo(
            f"[info] annotate mode={mode} scene={scene_filter} tier={tier} "
            f"primary={primary_cfg.model}@{primary_cfg.base_url}(c={concurrency}) "
            f"pool_extras=[{pool_desc}] fallback={fallback_cfg.model if fallback_cfg else 'none'}"
        )

        async def _go():
            fb_client = LLMClient(fallback_cfg, timeout=75.0) if fallback_cfg is not None else None
            extra_clients = [(LLMClient(c, timeout=primary_timeout), cap) for c, cap in pool_extras]
            try:
                async with LLMClient(primary_cfg, timeout=primary_timeout) as cl:
                    return await script_lines_with_llm(
                        db,
                        cl,
                        mode=mode,  # type: ignore[arg-type]
                        scene_filter=scene_filter,  # type: ignore[arg-type]
                        tier_filter=None if tier == "all" else tier,
                        speaker_filter=speaker or None,
                        batch_size=max(1, batch_size),
                        context_overlap=max(0, context_overlap),
                        limit=limit if limit > 0 else None,
                        concurrency=max(1, concurrency),
                        extra_clients=extra_clients if extra_clients else None,
                        fallback_client=fb_client,
                        fallback_concurrency=max(1, fallback_concurrency),
                        on_progress=lambda d, t, msg: click.echo(f"  [{d}/{t}] {msg}"),
                    )
            finally:
                if fb_client is not None:
                    await fb_client.close()
                for ex_cl, _ in extra_clients:
                    await ex_cl.close()

        res = asyncio.run(_go())
        click.echo(f"[ok] Annotation complete: {json.dumps(res, ensure_ascii=False)}")
    finally:
        db.close()


@grp_prepare.command("audit")
@click.argument("slug")
@click.option("--reset-bad", is_flag=True, help="Reset invalid annotated lines back to clean jp_text so annotate can re-run them.")
def cmd_prepare_audit(slug: str, reset_bad: bool) -> None:
    """Dialogue-free quality audit for annotated style_caption & tts_text (catches non-thinking Flash glitches)."""
    _, _, db = _load_ws(slug)
    try:
        res = audit_annotated_lines(db, reset_bad=reset_bad)
        click.echo(f"[ok] Audit report: {json.dumps(res, ensure_ascii=False)}")
    finally:
        db.close()


@grp_prepare.command("train-style")
@click.argument("slug")
@click.option("--out", "out_path", default="", help="Output path for compact distilled .joblib model (default: models/local_style_r18.joblib).")
@click.option("--max-features", default=20000, show_default=True, type=int)
def cmd_prepare_train_style(slug: str, out_path: str, max_features: int) -> None:
    """Distill a compact (<10 MB) CPU-only scikit-learn char-ngram style classifier from existing DB annotations."""
    ws, _, db = _load_ws(slug)
    try:
        target = Path(out_path) if out_path else (ws.parent.parent / "models" / "local_style_r18.joblib")
        res = train_local_style_model(db, target, max_features=max_features)
        click.echo(f"[ok] Local style model trained: {json.dumps(res, ensure_ascii=False)}")
    finally:
        db.close()


@grp_prepare.command("auto-style")
@click.argument("slug")
@click.option("--scene-filter", type=click.Choice(["all", "r18", "non_r18"]), default="all", show_default=True)
@click.option("--tier", type=click.Choice(["all", "main", "supporting"]), default="all", show_default=True)
@click.option("--speaker", default="", help="Optional speaker_id filter.")
@click.option("--model", "model_path", default="", help="Optional path to distilled .joblib model (auto-detects models/local_style_r18.joblib if present).")
@click.option("--onnx-model", "onnx_model_dir", default="", help="Optional directory containing universal INT8 ONNX model (auto-detects models/universal_style_ja if present).")
@click.option("--no-neural", is_flag=True, help="Disable universal ONNX neural model and use pure rules (+ optional .joblib) only.")
@click.option("--scene-smoothing/--no-scene-smoothing", default=True, show_default=True, help="Enable scene-level temporal smoothing, narrator/BGM/cue priors, and expression anchoring.")
@click.option("--use-scene-beats/--no-use-scene-beats", default=True, show_default=True, help="Automatically fuse cached LLM Scene Beat Maps (scene_beats) when available.")
@click.option("--overwrite", is_flag=True, help="Overwrite existing style_caption (never touches already-synthesized status='done' lines).")
@click.option("--limit", default=0, show_default=True, type=int)
@click.option("--dry-run", is_flag=True, help="Compute stats without writing to project.db.")
def cmd_prepare_auto_style(
    slug: str,
    scene_filter: str,
    tier: str,
    speaker: str,
    model_path: str,
    onnx_model_dir: str,
    no_neural: bool,
    scene_smoothing: bool,
    use_scene_beats: bool,
    overwrite: bool,
    limit: int,
    dry_run: bool,
) -> None:
    """Zero-API-cost scene-aware local Python + universal CPU ONNX neural style_caption & Irodori-TTS v5 tag generator."""
    ws, _, db = _load_ws(slug)
    try:
        mpath = Path(model_path) if model_path else (ws.parent.parent / "models" / "local_style_r18.joblib")
        use_model = mpath if mpath.exists() else None
        if no_neural:
            use_onnx = None
        else:
            opath = Path(onnx_model_dir) if onnx_model_dir else (ws.parent.parent / "models" / "universal_style_ja")
            use_onnx = opath if (opath / "model_int8.onnx").exists() else None
        res = annotate_lines_locally(
            db,
            scene_filter=scene_filter,  # type: ignore[arg-type]
            tier_filter=None if tier == "all" else tier,
            speaker_filter=speaker or None,
            overwrite=overwrite,
            skip_done=True,
            model_path=use_model,
            onnx_model_dir=use_onnx,
            scene_smoothing=scene_smoothing,
            use_scene_beats=use_scene_beats,
            limit=limit if limit > 0 else None,
            dry_run=dry_run,
            on_progress=lambda d, t: click.echo(f"  [{d}/{t}] annotated locally..."),
        )
        click.echo(f"[ok] Local auto-style complete: {json.dumps(res, ensure_ascii=False)}")
    finally:
        db.close()


@grp_prepare.command("direct-scenes")
@click.argument("slug")
@click.option("--scene-filter", type=click.Choice(["all", "r18", "non_r18"]), default="all", show_default=True)
@click.option("--tier", type=click.Choice(["all", "main", "supporting"]), default="all", show_default=True)
@click.option("--min-lines", default=3, show_default=True, type=int, help="Minimum enabled lines in a scene to direct.")
@click.option("--max-scene-lines", default=160, show_default=True, type=int, help="Window size for ultra-long scenes.")
@click.option("--concurrency", default=8, show_default=True, type=int)
@click.option("--timeout", default=75.0, show_default=True, type=float)
@click.option("--pool/--no-pool", default=True, show_default=True)
@click.option("--overwrite", is_flag=True, help="Re-direct scenes that already have cached scene_beats.")
@click.option("--limit-scenes", default=0, show_default=True, type=int, help="Max scenes to direct (0 = unlimited).")
def cmd_prepare_direct_scenes(
    slug: str,
    scene_filter: str,
    tier: str,
    min_lines: int,
    max_scene_lines: int,
    concurrency: int,
    timeout: float,
    pool: bool,
    overwrite: bool,
    limit_scenes: int,
) -> None:
    """Stage 1 of Hybrid Golden Mode: generate low-token LLM Scene Beat Maps for whole scenes."""
    _, _, db = _load_ws(slug)
    try:
        base_cfg = load_llm_config()
        extra_pairs = load_extra_llm_configs()
        pool_extras = [(c, cap) for c, cap in extra_pairs if "glm" not in c.model.lower()] if pool else []

        async def _go():
            extra_clients = [(LLMClient(c, timeout=timeout), cap) for c, cap in pool_extras]
            try:
                async with LLMClient(base_cfg, timeout=timeout) as cl:
                    return await direct_scenes_with_llm(
                        db,
                        cl,
                        scene_filter=scene_filter,  # type: ignore[arg-type]
                        tier_filter=None if tier == "all" else tier,
                        min_scene_lines=max(1, min_lines),
                        max_scene_lines=max(20, max_scene_lines),
                        overwrite=overwrite,
                        limit_scenes=limit_scenes if limit_scenes > 0 else None,
                        concurrency=max(1, concurrency),
                        extra_clients=extra_clients if extra_clients else None,
                        on_progress=lambda d, t, msg: click.echo(f"  [{d}/{t}] {msg}"),
                    )
            finally:
                for ex_cl, _ in extra_clients:
                    await ex_cl.close()

        res = asyncio.run(_go())
        click.echo(f"[ok] Scene directing complete: {json.dumps(res, ensure_ascii=False)}")
    finally:
        db.close()


@grp_prepare.command("hybrid-style")
@click.argument("slug")
@click.option("--scene-filter", type=click.Choice(["all", "r18", "non_r18"]), default="all", show_default=True)
@click.option("--tier", type=click.Choice(["all", "main", "supporting"]), default="all", show_default=True)
@click.option("--speaker", default="", help="Optional speaker_id filter for local fusion.")
@click.option("--min-lines", default=3, show_default=True, type=int)
@click.option("--concurrency", default=8, show_default=True, type=int)
@click.option("--timeout", default=75.0, show_default=True, type=float)
@click.option("--pool/--no-pool", default=True, show_default=True)
@click.option("--overwrite-beats", is_flag=True, help="Re-direct scenes that already have cached scene_beats.")
@click.option("--overwrite", is_flag=True, help="Overwrite existing style_caption (never touches status='done').")
@click.option("--limit-scenes", default=0, show_default=True, type=int)
@click.option("--limit-lines", default=0, show_default=True, type=int)
def cmd_prepare_hybrid_style(
    slug: str,
    scene_filter: str,
    tier: str,
    speaker: str,
    min_lines: int,
    concurrency: int,
    timeout: float,
    pool: bool,
    overwrite_beats: bool,
    overwrite: bool,
    limit_scenes: int,
    limit_lines: int,
) -> None:
    """Hybrid Golden Mode: LLM Scene Beat Map Director (10-20x cheaper) + Local ONNX & prosody fusion."""
    ws, _, db = _load_ws(slug)
    try:
        base_cfg = load_llm_config()
        extra_pairs = load_extra_llm_configs()
        pool_extras = [(c, cap) for c, cap in extra_pairs if "glm" not in c.model.lower()] if pool else []
        mpath = ws.parent.parent / "models" / "local_style_r18.joblib"
        opath = ws.parent.parent / "models" / "universal_style_ja"
        use_model = mpath if mpath.exists() else None
        use_onnx = opath if (opath / "model_int8.onnx").exists() else None

        async def _go():
            extra_clients = [(LLMClient(c, timeout=timeout), cap) for c, cap in pool_extras]
            try:
                async with LLMClient(base_cfg, timeout=timeout) as cl:
                    return await run_hybrid_scene_annotation(
                        db,
                        cl,
                        scene_filter=scene_filter,  # type: ignore[arg-type]
                        tier_filter=None if tier == "all" else tier,
                        speaker_filter=speaker or None,
                        min_scene_lines=max(1, min_lines),
                        overwrite_beats=overwrite_beats,
                        overwrite_lines=overwrite,
                        skip_done=True,
                        model_path=use_model,
                        onnx_model_dir=use_onnx,
                        limit_scenes=limit_scenes if limit_scenes > 0 else None,
                        limit_lines=limit_lines if limit_lines > 0 else None,
                        concurrency=max(1, concurrency),
                        extra_clients=extra_clients if extra_clients else None,
                        on_progress=lambda d, t, msg: click.echo(f"  [{d}/{t}] {msg}"),
                    )
            finally:
                for ex_cl, _ in extra_clients:
                    await ex_cl.close()

        res = asyncio.run(_go())
        click.echo(f"[ok] Hybrid scene style complete: {json.dumps(res, ensure_ascii=False)}")
    finally:
        db.close()


@main.group("cast")
def grp_cast() -> None:
    """Stage 4: Character voice design and reference audio locking."""


@grp_cast.command("sync")
@click.argument("slug")
def cmd_cast_sync(slug: str) -> None:
    """Sync edited cast/cast.json back into project.db."""
    ws, _, db = _load_ws(slug)
    try:
        n = sync_cast_file_to_db(db, ws / "cast" / "cast.json")
        click.echo(f"[ok] Synced {n} speakers from cast/cast.json to project.db")
    finally:
        db.close()


@grp_cast.command("generate")
@click.argument("slug")
@click.option("--candidates", default=2, show_default=True, help="Candidate wavs per speaker.")
@click.option("--speaker", default="", help="Only generate for this speaker_id.")
@click.option("--tier", type=click.Choice(["all", "main", "supporting"]), default="all", show_default=True, help="Filter enabled speakers by role_tier.")
@click.option("--concurrency", default=8, show_default=True, type=int, help="Concurrent casting requests to TTS server.")
@click.option("--auto-lock", is_flag=True, help="Automatically lock cand_1.wav as reference voice.")
@click.option("--tts-url", default="", help="Direct Irodori-TTS-Server URL (e.g. http://127.0.0.1:8088), bypassing saved cloud state.")
@click.option("--tts-api-key", default="", envvar="RPGV_TTS_API_KEY", help="Optional Bearer API key for --tts-url (prefer RPGV_TTS_API_KEY env var).")
def cmd_cast_generate(
    slug: str,
    candidates: int,
    speaker: str,
    tier: str,
    concurrency: int,
    auto_lock: bool,
    tts_url: str,
    tts_api_key: str,
) -> None:
    """Generate character voice candidates via local GPU or Colab TTS server."""
    _warn_secret_argv("tts_api_key", "RPGV_TTS_API_KEY")
    if tts_url.strip():
        eff_url = tts_url.strip()
        eff_key = tts_api_key.strip()
    else:
        st = load_cloud_state()
        if not st:
            raise click.ClickException(
                "No active TTS server. Run `rpgv local start --mode cast`, `rpgv cloud start --mode cast`, "
                "or pass `--tts-url http://127.0.0.1:8088`."
            )
        eff_url = st.url
        eff_key = st.api_key
    ws, _, db = _load_ws(slug)
    try:
        cast_path = ws / "cast" / "cast.json"
        sync_cast_file_to_db(db, cast_path)
        tier_sids: set[str] | None = None
        if tier != "all" and not speaker:
            rows = db.conn.execute(
                "SELECT speaker_id FROM speakers WHERE enabled = 1 AND role_tier = ?",
                (tier,),
            ).fetchall()
            tier_sids = {r["speaker_id"] for r in rows}

        async def _go():
            async with IrodoriTTSClient(eff_url, eff_key) as client:
                return await run_cast_generation(
                    client,
                    cast_path,
                    ws,
                    candidates=candidates,
                    speaker_filter=speaker or None,
                    speaker_ids=tier_sids,
                    auto_lock_first=auto_lock,
                    concurrency=max(1, concurrency),
                    on_progress=lambda msg: click.echo(f"  -> {msg}"),
                )

        res = asyncio.run(_go())
        sync_cast_file_to_db(db, cast_path)
        click.echo(f"[ok] Cast generation complete: {res}")
    finally:
        db.close()


@grp_cast.command("lock")
@click.argument("slug")
@click.option("--speaker", required=True, help="Speaker ID to lock.")
@click.option("--candidate", default=1, show_default=True, help="Candidate index (1..N) to lock.")
def cmd_cast_lock(slug: str, speaker: str, candidate: int) -> None:
    """Lock a generated candidate WAV as the canonical reference audio for a speaker."""
    ws, _, db = _load_ws(slug)
    try:
        res = lock_speaker_candidate(ws, db, speaker, candidate)
        click.echo(f"[ok] Locked {res['abs_path']} for speaker '{speaker}'")
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    finally:
        db.close()


@grp_cast.command("merge")
@click.argument("slug")
@click.option("--from", "source_csv", required=True, help="Comma-separated source speaker_ids to merge.")
@click.option("--into", "target_id", required=True, help="Target canonical speaker_id.")
def cmd_cast_merge(slug: str, source_csv: str, target_id: str) -> None:
    """Merge duplicate speaker IDs into one canonical speaker."""
    ws, _, db = _load_ws(slug)
    try:
        sources = [s.strip() for s in source_csv.split(",") if s.strip()]
        res = db.merge_speakers(sources, target_id)
        build_cast_file(db, ws / "cast" / "cast.json")
        click.echo(f"[ok] Merged speakers: {json.dumps(res, ensure_ascii=False)}")
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    finally:
        db.close()


@main.group("local")
def grp_local() -> None:
    """Run Irodori-TTS-Server on a local NVIDIA GPU or connect to an external/LAN TTS server (no Colab needed)."""


@grp_local.command("status")
def cmd_local_status() -> None:
    """Detect local NVIDIA GPU hardware, recommended batch/concurrency, and active TTS backend."""
    hw = detect_local_gpu()
    st = load_cloud_state()
    payload = {
        "hardware": hw,
        "active_server": st.public_dict() if st else None,
    }
    click.echo(json.dumps(payload, ensure_ascii=False, indent=2))


@grp_local.command("install")
@click.option("--dir", "server_dir", default="", help="Custom install directory (default: tools/Irodori-TTS-Server).")
@click.option("--update", is_flag=True, help="Pull latest changes if already cloned.")
def cmd_local_install(server_dir: str, update: bool) -> None:
    """Clone and install Aratako/Irodori-TTS-Server locally via git + uv sync."""
    try:
        out = install_local_tts_server(
            Path(server_dir) if server_dir.strip() else None,
            update=update,
            log_fn=click.echo,
        )
        click.echo(f"[ok] Local Irodori-TTS-Server ready at: {out}")
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc


@grp_local.command("start")
@click.option("--mode", type=click.Choice(["cast", "synth", "full"]), default="synth", show_default=True)
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8088, show_default=True, type=int)
@click.option("--max-batch", default=0, show_default=True, type=int, help="0 = auto-tune from local GPU VRAM.")
@click.option("--precision", type=click.Choice(["bf16", "fp16", "fp32"]), default="bf16", show_default=True)
@click.option("--model-path", default="", help="Optional local .safetensors checkpoint path (offline mode).")
@click.option("--codec-path", default="", help="Optional local Semantic-DACVAE folder path (offline mode).")
@click.option("--dir", "server_dir", default="", help="Custom Irodori-TTS-Server directory.")
@click.option("--startup-timeout", default=240, show_default=True, type=int)
def cmd_local_start(
    mode: str,
    host: str,
    port: int,
    max_batch: int,
    precision: str,
    model_path: str,
    codec_path: str,
    server_dir: str,
    startup_timeout: int,
) -> None:
    """Start managed local GPU Irodori-TTS-Server (v5-Small for cast, v5-Small-MF for synth)."""
    try:
        st = start_local_tts_server(
            mode=mode,  # type: ignore[arg-type]
            host=host,
            port=port,
            max_batch=max_batch,
            precision=precision,
            model_path=model_path,
            codec_path=codec_path,
            server_dir=Path(server_dir) if server_dir.strip() else None,
            startup_timeout=startup_timeout,
            log_fn=click.echo,
        )
        click.echo(f"[ok] Local GPU TTS ready: {st.url} (gpu={st.gpu}, mode={st.mode}, checkpoint={st.checkpoint})")
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc


@grp_local.command("connect")
@click.option("--url", required=True, help="URL of an already-running Irodori-TTS-Server (e.g. http://127.0.0.1:8088).")
@click.option("--api-key", default="", envvar="RPGV_TTS_API_KEY", help="Optional Bearer API key (prefer RPGV_TTS_API_KEY env var).")
@click.option("--mode", type=click.Choice(["cast", "synth", "full"]), default="synth", show_default=True)
@click.option("--gpu-label", default="external-gpu", show_default=True)
def cmd_local_connect(url: str, api_key: str, mode: str, gpu_label: str) -> None:
    """Verify and attach an already-running local, Docker, LAN, or self-hosted Irodori-TTS-Server."""
    _warn_secret_argv("api_key", "RPGV_TTS_API_KEY")
    try:
        st = connect_external_tts(
            url,
            api_key=api_key,
            mode=mode,  # type: ignore[arg-type]
            gpu_label=gpu_label,
        )
        click.echo(f"[ok] Connected to external TTS server: {st.url} (mode={st.mode}, checkpoint={st.checkpoint})")
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc


@grp_local.command("stop")
def cmd_local_stop() -> None:
    """Stop the managed local GPU TTS server (or disconnect an external server)."""
    res = stop_local_tts_server()
    click.echo(f"[ok] Local TTS stopped: {json.dumps(res, ensure_ascii=False)}")


@main.group("cloud")
def grp_cloud() -> None:
    """Manage Google Colab CPU model cache and L4 Irodori-TTS-Server sessions."""


@grp_cloud.command("cache-models")
@click.option("--session", default="rpgvoice-cpu", show_default=True)
@click.option("--keep-session", is_flag=True)
def cmd_cloud_cache(session: str, keep_session: bool) -> None:
    """Use a FREE Colab CPU session (0 GPU CU) to cache Irodori-TTS v5 models to Google Drive."""
    try:
        cache_models_on_cpu(session=session, keep_session=keep_session)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo("[ok] Models cached to MyDrive/Irodori-TTS/hf_cache.")


@grp_cloud.command("start")
@click.option("--mode", type=click.Choice(["cast", "synth", "full"]), default="synth", show_default=True)
@click.option("--gpu", default="L4", show_default=True)
@click.option("--session", default="rpgvoice-gpu", show_default=True)
@click.option("--max-batch", default=12, show_default=True)
@click.option("--reuse", is_flag=True, help="Reuse existing GPU session (only switch mode/server).")
@click.option("--use-drive", is_flag=True, help="Mount Google Drive model cache (requires browser OAuth).")
def cmd_cloud_start(mode: str, gpu: str, session: str, max_batch: int, reuse: bool, use_drive: bool) -> None:
    """Start Colab GPU session + Irodori-TTS-Server + Cloudflare HTTP/2 tunnel."""
    try:
        st = start_gpu_server(
            mode=mode,  # type: ignore[arg-type]
            gpu=gpu,
            session=session,
            max_batch_size=max_batch,
            reuse_session=reuse,
            use_drive=use_drive,
        )
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"[ok] Cloud TTS ready: {st.url} (mode={st.mode}, checkpoint={st.checkpoint})")


@grp_cloud.command("stop")
@click.option("--session", default="", help="Override session name.")
def cmd_cloud_stop(session: str) -> None:
    """Stop remote TTS server, wipe /tmp/tts_work, and release Colab GPU to stop billing."""
    try:
        stop_gpu_server(session=session or None)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo("[ok] Colab GPU session stopped.")


@grp_cloud.command("status")
def cmd_cloud_status() -> None:
    """Show active cloud TTS server metadata."""
    st = load_cloud_state()
    if not st:
        click.echo("No active cloud TTS state recorded.")
        return
    click.echo(json.dumps(st.public_dict(), ensure_ascii=False, indent=2))


@grp_cloud.command("run-tier")
@click.argument("slug")
@click.option("--tier", type=click.Choice(["all", "main", "supporting"]), default="supporting", show_default=True)
@click.option("--scene-filter", type=click.Choice(["all", "r18", "non_r18"]), default="non_r18", show_default=True)
@click.option("--gpus", default=2, show_default=True, type=int, help="Number of concurrent Colab GPU instances.")
@click.option("--gpu", default="L4", show_default=True)
@click.option("--fallback-gpu", default="", show_default=True, help="Optional fallback GPU type (e.g. L4) if primary GPU allocation fails.")
@click.option("--gpu-chain", default="", show_default=True, help="Comma-separated priority GPU chain using tuned GPU_PROFILES (e.g. 'G4,A100,L4'). Overrides --gpu/--fallback-gpu.")
@click.option("--session-prefix", default="rpgvoice-gpu", show_default=True, help="Colab session name prefix.")
@click.option("--auto-cast/--no-auto-cast", default=True, show_default=True, help="Auto-generate & lock 1 reference WAV per unlocked speaker before synthesis.")
@click.option("--cast-concurrency", default=8, show_default=True, type=int, help="Per-GPU cast concurrency.")
@click.option("--synth-concurrency", default=24, show_default=True, type=int, help="Per-GPU synth concurrency.")
@click.option("--fallback-synth-concurrency", default=24, show_default=True, type=int, help="Per-GPU synth concurrency when falling back to fallback-gpu.")
@click.option("--max-batch", default=12, show_default=True, type=int)
@click.option("--fallback-max-batch", default=12, show_default=True, type=int)
@click.option("--ffmpeg-concurrency", default=8, show_default=True, type=int, help="Local ffmpeg post-processing concurrency.")
@click.option("--require-locked-voice/--allow-unlocked", default=True, show_default=True)
@click.option("--response-format", type=click.Choice(["flac", "wav", "opus"]), default="flac", show_default=True)
@click.option("--limit", default=0, show_default=True, type=int)
def cmd_cloud_run_tier(
    slug: str,
    tier: str,
    scene_filter: str,
    gpus: int,
    gpu: str,
    fallback_gpu: str,
    gpu_chain: str,
    session_prefix: str,
    auto_cast: bool,
    cast_concurrency: int,
    synth_concurrency: int,
    fallback_synth_concurrency: int,
    max_batch: int,
    fallback_max_batch: int,
    ffmpeg_concurrency: int,
    require_locked_voice: bool,
    response_format: str,
    limit: int,
) -> None:
    """End-to-end multi-GPU auto-cast + batch synthesis for a speaker tier, with automatic GPU-chain fallback and guaranteed shutdown."""
    import time

    ws, _, db = _load_ws(slug)
    started_sessions: list[str] = []

    # Build ordered list of (gpu_name, max_batch, synth_conc, cast_conc) candidates
    candidates_chain: list[tuple[str, int, int, int]] = []
    if gpu_chain.strip():
        for raw_g in gpu_chain.split(","):
            gname = raw_g.strip().upper()
            if not gname:
                continue
            prof = get_gpu_profile(gname)
            candidates_chain.append((gname, prof["max_batch"], prof["synth_concurrency"], prof["cast_concurrency"]))
    else:
        candidates_chain.append((gpu.strip().upper(), max_batch, synth_concurrency, cast_concurrency))
        if fallback_gpu.strip() and fallback_gpu.strip().upper() != gpu.strip().upper():
            fb_g = fallback_gpu.strip().upper()
            candidates_chain.append((fb_g, fallback_max_batch, fallback_synth_concurrency, cast_concurrency))

    active_gpu, active_max_batch, active_synth_conc, active_cast_conc = candidates_chain[0]

    def _boot_pool_with_fallback(mode: str) -> list[Any]:
        nonlocal active_gpu, active_max_batch, active_synth_conc, active_cast_conc
        last_exc: Exception | None = None
        for idx, (cand_gpu, cand_mb, cand_sc, cand_cc) in enumerate(candidates_chain):
            try:
                active_gpu = cand_gpu
                active_max_batch = cand_mb
                active_synth_conc = cand_sc
                active_cast_conc = cand_cc
                click.echo(
                    f"[info] Attempting GPU [{idx + 1}/{len(candidates_chain)}]: {gpus}x {cand_gpu} "
                    f"(max_batch={cand_mb}, synth_concurrency={cand_sc}, cast_concurrency={cand_cc})"
                )
                return start_gpu_pool(
                    count=gpus,
                    mode=mode,  # type: ignore[arg-type]
                    gpu=cand_gpu,
                    session_prefix=session_prefix,
                    max_batch_size=cand_mb,
                )
            except Exception as exc:
                last_exc = exc
                if idx + 1 < len(candidates_chain):
                    nxt = candidates_chain[idx + 1][0]
                    click.echo(f"[warn] GPU '{cand_gpu}' unavailable ({exc}); failing over to '{nxt}'...")
                else:
                    raise
        assert last_exc is not None
        raise last_exc

    try:
        cast_path = ws / "cast" / "cast.json"
        build_cast_file(db, cast_path, refresh_counts=False, lookup_samples=False)

        tier_sql = "SELECT speaker_id, voice_caption, ref_audio_path FROM speakers WHERE enabled = 1"
        tier_params: tuple[str, ...] = ()
        if tier != "all":
            tier_sql += " AND role_tier = ?"
            tier_params = (tier,)
        target_rows = db.conn.execute(tier_sql, tier_params).fetchall()
        target_sids = {r["speaker_id"] for r in target_rows}
        need_cast = [
            r["speaker_id"]
            for r in target_rows
            if (r["voice_caption"] or "").strip()
            and not (r["ref_audio_path"] and (ws / r["ref_audio_path"]).exists())
        ]
        chain_desc = "->".join(c[0] for c in candidates_chain)
        click.echo(
            f"[info] run-tier slug={slug} tier={tier} scene={scene_filter} gpus={gpus}x[{chain_desc}] "
            f"target_speakers={len(target_sids)} need_auto_cast={len(need_cast)}"
        )

        states = []
        if auto_cast and need_cast:
            click.echo(f"=== Phase 1: Booting {gpus}x {active_gpu} in CAST mode (v5-Small) ===", err=False)
            states = _boot_pool_with_fallback("cast")
            started_sessions = [s.session for s in states]
            click.echo(f"[ok] Active CAST pool: {len(states)}x {active_gpu} ({', '.join(started_sessions)})")

            t0 = time.monotonic()

            async def _wait_clients_ready(clients: list[IrodoriTTSClient]) -> None:
                for idx, cli in enumerate(clients, start=1):
                    for att in range(1, 16):
                        try:
                            await cli.health()
                            break
                        except Exception:
                            if att == 15:
                                raise
                            await asyncio.sleep(2.0)

            async def _run_cast():
                clients = [IrodoriTTSClient(s.url, s.api_key) for s in states]
                try:
                    await _wait_clients_ready(clients)
                    return await run_cast_generation(
                        clients[0],
                        cast_path,
                        ws,
                        extra_clients=clients[1:],
                        db=db,
                        candidates=1,
                        speaker_ids=target_sids,
                        auto_lock_first=True,
                        concurrency=max(1, active_cast_conc),
                        on_progress=lambda msg: click.echo(f"  {msg}"),
                    )
                finally:
                    for c in clients:
                        await c.close()

            cast_res = asyncio.run(_run_cast())
            click.echo(f"[ok] Phase 1 CAST complete in {time.monotonic() - t0:.1f}s: {json.dumps(cast_res)}")

            click.echo(f"=== Phase 2: Switching {len(states)}x {active_gpu} to SYNTH mode (v5-Small-MF, reuse VM) ===")
            states = start_gpu_pool(
                count=len(states),
                mode="synth",
                gpu=active_gpu,
                session_prefix=session_prefix,
                max_batch_size=active_max_batch,
                reuse_sessions=[s.session for s in states],
            )
            started_sessions = [s.session for s in states]
        else:
            click.echo(f"=== Phase 2: Booting {gpus}x {active_gpu} in SYNTH mode (v5-Small-MF, batch={active_max_batch}) ===")
            states = _boot_pool_with_fallback("synth")
            started_sessions = [s.session for s in states]

        click.echo(f"[ok] Active SYNTH pool: {len(states)}x {active_gpu} ({', '.join(started_sessions)})")
        t_synth = time.monotonic()

        def _prog(done: int, total: int, label: str) -> None:
            if done == total or done % 25 == 0 or total <= 50:
                elapsed = max(0.1, time.monotonic() - t_synth)
                rate = done / elapsed
                eta_min = (total - done) / max(rate, 0.01) / 60.0
                click.echo(f"  [{done}/{total}] ({done * 100.0 / total:.1f}%) {rate:.2f} lines/s ETA={eta_min:.1f}m | {label}")

        async def _run_synth():
            clients = [IrodoriTTSClient(s.url, s.api_key) for s in states]
            try:
                for cli in clients:
                    for att in range(1, 16):
                        try:
                            await cli.health()
                            break
                        except Exception:
                            if att == 15:
                                raise
                            await asyncio.sleep(2.0)
                return await run_batch_synthesis(
                    db,
                    ws,
                    client=clients[0],
                    extra_clients=clients[1:],
                    dry_run=False,
                    concurrency=max(1, active_synth_conc),
                    ffmpeg_concurrency=max(2, ffmpeg_concurrency),
                    response_format=response_format,
                    limit=limit if limit > 0 else None,
                    tier_filter=tier,
                    scene_filter=scene_filter,
                    require_locked_voice=require_locked_voice,
                    model_label=states[0].checkpoint or "v5-Small-MF",
                    gpu_label=active_gpu,
                    on_progress=_prog,
                )
            finally:
                for c in clients:
                    await c.close()

        synth_res = asyncio.run(_run_synth())
        click.echo(
            f"[ok] Phase 2 SYNTH finished in {(time.monotonic() - t_synth) / 60.0:.1f} min: "
            f"{json.dumps(synth_res, ensure_ascii=False)}"
        )
    finally:
        click.echo("=== Guaranteed GPU cleanup: stopping all Colab sessions ===")
        try:
            stop_gpu_pool(started_sessions)
        finally:
            db.close()


@grp_cloud.command("synth-remote")
@click.argument("slug")
@click.option("--session", default="", help="Attach to an already-running Colab session (reads api_key from state file). If empty, boots via --gpu-chain.")
@click.option("--gpu-chain", default="G4,A100-80GB,A100-40GB,L4", show_default=True, help="Priority GPU chain when booting a fresh VM.")
@click.option("--tier", type=click.Choice(["all", "main", "supporting"]), default="all", show_default=True)
@click.option("--scene-filter", type=click.Choice(["all", "r18", "non_r18"]), default="all", show_default=True)
@click.option("--order", type=click.Choice(["asc", "desc"]), default="asc", show_default=True, help="Queue traversal direction (use 'desc' for a parallel second GPU).")
@click.option("--chunk-size", default=0, show_default=True, type=int, help="Lines per loopback chunk (0 = auto from GPU profile).")
@click.option("--concurrency", default=0, show_default=True, type=int, help="Loopback concurrency on Colab VM (0 = auto from GPU profile).")
@click.option("--ffmpeg-workers", default=0, show_default=True, type=int, help="Parallel ffmpeg workers on Colab CPU (0 = auto from GPU profile).")
@click.option("--audio-quality", type=click.Choice(["balanced", "high"]), default="balanced", show_default=True, help="'balanced'=24kHz mono Vorbis q3 (~50% faster transfer & smaller pack); 'high'=44.1kHz q5.")
@click.option("--require-locked-voice/--allow-unlocked", default=True, show_default=True)
@click.option("--limit", default=0, show_default=True, type=int)
def cmd_cloud_synth_remote(
    slug: str,
    session: str,
    gpu_chain: str,
    tier: str,
    scene_filter: str,
    order: str,
    chunk_size: int,
    concurrency: int,
    ffmpeg_workers: int,
    audio_quality: str,
    require_locked_voice: bool,
    limit: int,
) -> None:
    """High-speed loopback chunked synthesis on Colab VM (zero tunnel overhead, guaranteed GPU shutdown)."""
    ws, _, db = _load_ws(slug)
    active_session = session.strip()
    active_state_path = session_state_path(active_session) if active_session else None
    try:
        if active_session:
            st = load_cloud_state(active_state_path) if active_state_path else None
            if not st or st.session != active_session:
                st = load_cloud_state()
            if not st or st.session != active_session:
                raise click.ClickException(
                    f"No matching cloud state file for active session '{active_session}'."
                )
            active_gpu = normalize_gpu_key(st.gpu)
            api_key = st.api_key
            model_label = st.checkpoint or "v5-Small-MF"
        else:
            chain = parse_gpu_chain(gpu_chain)
            st = None
            last_exc: Exception | None = None
            for idx, gname in enumerate(chain):
                prof = get_gpu_profile(gname)
                cand_sess = f"rpgvoice-remote-{gname.lower()}"
                cand_sp = session_state_path(cand_sess)
                try:
                    click.echo(f"[info] Attempting GPU [{idx + 1}/{len(chain)}]: {gname} (max_batch={prof['max_batch']})")
                    st = start_gpu_server(
                        mode="synth",
                        gpu=gname,
                        session=cand_sess,
                        max_batch_size=int(prof["max_batch"]),
                        high_mem=bool(prof["high_mem"]),
                        transport="loopback",
                        state_path=cand_sp,
                    )
                    active_state_path = cand_sp
                    break
                except Exception as exc:
                    last_exc = exc
                    stop_single_session(cand_sess, state_path=cand_sp)
                    if idx + 1 < len(chain):
                        click.echo(f"[warn] GPU '{gname}' unavailable ({exc}); failing over to '{chain[idx + 1]}'...")
                    else:
                        raise
            if st is None:
                assert last_exc is not None
                raise last_exc
            active_session = st.session
            active_gpu = normalize_gpu_key(st.gpu)
            api_key = st.api_key
            model_label = st.checkpoint or "v5-Small-MF"

        prof = get_gpu_profile(active_gpu)
        eff_chunk = chunk_size if chunk_size > 0 else int(prof["chunk_size"])
        eff_conc = concurrency if concurrency > 0 else int(prof["synth_concurrency"])
        eff_ff = ffmpeg_workers if ffmpeg_workers > 0 else int(prof["ffmpeg_workers"])
        eff_dl = int(prof.get("dl_workers", 6))
        eff_micro = int(prof.get("micro_part_lines", 120))
        eff_ports = list(st.ports or [8088])
        click.echo(
            f"[ok] Remote loopback chunked synth ready on '{active_session}' ({active_gpu}) "
            f"| tier={tier} scene={scene_filter} order={order} chunk={eff_chunk} conc={eff_conc} "
            f"ffmpeg={eff_ff} ports={eff_ports} dl={eff_dl} micro={eff_micro} audio={audio_quality}"
        )

        def _prog(done: int, total: int, msg: str) -> None:
            click.echo(f"  [{done}/{total}] ({done * 100.0 / total:.2f}%) {msg}")

        res = run_remote_chunked_synthesis(
            db,
            ws,
            session=active_session,
            api_key=api_key,
            tier_filter=tier,
            scene_filter=scene_filter,
            require_locked_voice=require_locked_voice,
            limit=limit if limit > 0 else None,
            chunk_size=eff_chunk,
            concurrency=eff_conc,
            ffmpeg_workers=eff_ff,
            tts_ports=eff_ports,
            audio_quality=audio_quality,  # type: ignore[arg-type]
            dl_workers=eff_dl,
            micro_part_lines=eff_micro,
            model_label=model_label,
            gpu_label=active_gpu,
            order=order,  # type: ignore[arg-type]
            live_refresh=True,
            on_progress=_prog,
        )
        click.echo(f"[ok] Remote chunked synthesis complete: {json.dumps(res, ensure_ascii=False)}")
    finally:
        click.echo("=== Guaranteed GPU cleanup: stopping Colab session ===")
        try:
            if active_session:
                stop_single_session(active_session, state_path=active_state_path)
        finally:
            db.close()


@grp_cloud.command("snipe")
@click.argument("slug")
@click.option("--gpu-chain", default="G4,A100-80GB,A100-40GB", show_default=True, help="Priority GPU loop order.")
@click.option("--mode", type=click.Choice(["parallel", "handoff"]), default="parallel", show_default=True, help="'parallel' runs alongside L4 from reverse end; 'handoff' stops legacy L4 after chunk 1 succeeds.")
@click.option("--session-prefix", default="rpgvoice-snipe", show_default=True, help="Colab session prefix for sniped GPUs.")
@click.option("--legacy-session", default="rpgvoice-full-1", show_default=True, help="Legacy L4 Colab session name to stop in handoff mode.")
@click.option("--legacy-task", default="RPGV_Detached_Synth", show_default=True, help="Legacy Windows Scheduled Task name to stop in handoff mode.")
@click.option("--tier", type=click.Choice(["all", "main", "supporting"]), default="all", show_default=True)
@click.option("--scene-filter", type=click.Choice(["all", "r18", "non_r18"]), default="all", show_default=True)
@click.option("--probe-timeout", default=90, show_default=True, type=int, help="Max wait seconds per GPU probe (503/412 still fast-fail immediately).")
@click.option("--retry-interval", default=600, show_default=True, type=int, help="Seconds to sleep between full probe cycles during normal hours (default 10 min).")
@click.option("--hot-interval", default=90, show_default=True, type=int, help="Seconds to sleep between probe cycles during off-peak hot windows (default 90s = 1.5 min).")
@click.option("--hot-windows", default="2-4,6-8", show_default=True, help="Local-time off-peak hour ranges for high-frequency sniping (e.g. '2-4,6-8' = 02:00-03:59 & 06:00-07:59).")
@click.option("--per-card-pause", default=5, show_default=True, type=int, help="Seconds to pause between cards within one cycle.")
@click.option("--order", type=click.Choice(["asc", "desc"]), default="desc", show_default=True, help="Queue traversal direction ('asc' for baseline L4, 'desc' for parallel sniper).")
@click.option("--chunk-size", default=0, show_default=True, type=int, help="Override chunk size (0 = auto per GPU profile).")
@click.option("--concurrency", default=0, show_default=True, type=int, help="Override loopback concurrency (0 = auto per GPU profile).")
@click.option("--ffmpeg-workers", default=0, show_default=True, type=int, help="Override Colab ffmpeg workers (0 = auto per GPU profile).")
@click.option("--audio-quality", type=click.Choice(["balanced", "high"]), default="balanced", show_default=True, help="'balanced'=24kHz mono Vorbis q3 (~50% faster transfer & smaller pack); 'high'=44.1kHz q5.")
@click.option("--max-cycles", default=0, show_default=True, type=int, help="Max snipe cycles (0 = unlimited until done).")
@click.option("--require-locked-voice/--allow-unlocked", default=True, show_default=True)
def cmd_cloud_snipe(
    slug: str,
    gpu_chain: str,
    mode: str,
    session_prefix: str,
    legacy_session: str,
    legacy_task: str,
    tier: str,
    scene_filter: str,
    probe_timeout: int,
    retry_interval: int,
    hot_interval: int,
    hot_windows: str,
    per_card_pause: int,
    order: str,
    chunk_size: int,
    concurrency: int,
    ffmpeg_workers: int,
    audio_quality: str,
    max_cycles: int,
    require_locked_voice: bool,
) -> None:
    """Auto-snipe G4 -> A100-80GB -> A100-40GB in a loop and run zero-downtime parallel/handoff synthesis."""
    ws, _, db = _load_ws(slug)
    try:
        res = run_gpu_sniper(
            db,
            ws,
            gpu_chain=parse_gpu_chain(gpu_chain),
            mode=mode,  # type: ignore[arg-type]
            session_prefix=session_prefix,
            legacy_session=legacy_session,
            legacy_task_name=legacy_task,
            tier_filter=tier,
            scene_filter=scene_filter,
            require_locked_voice=require_locked_voice,
            probe_timeout=probe_timeout,
            retry_interval=retry_interval,
            hot_interval=hot_interval,
            hot_windows=hot_windows,
            per_card_pause=per_card_pause,
            order=order,  # type: ignore[arg-type]
            chunk_size_override=chunk_size,
            concurrency_override=concurrency,
            ffmpeg_workers_override=ffmpeg_workers,
            audio_quality=audio_quality,  # type: ignore[arg-type]
            max_cycles=max_cycles,
        )
        click.echo(f"[ok] GPU sniper exited cleanly: {json.dumps(res, ensure_ascii=False)}")
    finally:
        db.close()


@main.command("synth")
@click.argument("slug")
@click.option("--concurrency", default=24, show_default=True, help="Async client concurrency (~2x server max_batch).")
@click.option("--response-format", type=click.Choice(["flac", "wav", "opus"]), default="flac", show_default=True, help="Wire audio format from Colab server.")
@click.option("--limit", default=0, help="Max unique lines to synthesize (0 = all).")
@click.option("--speaker", default="", help="Filter by speaker_id.")
@click.option("--file", "file_filter", default="", help="Filter by source_file substring.")
@click.option("--tier", type=click.Choice(["all", "main", "supporting"]), default="all", show_default=True, help="Filter enabled speakers by role_tier.")
@click.option("--scene-filter", type=click.Choice(["all", "r18", "non_r18"]), default="all", show_default=True, help="Filter lines by R18 vs non-R18 scenes.")
@click.option("--require-locked-voice", is_flag=True, help="Only synthesize speakers with a locked reference audio file.")
@click.option("--m4a", is_flag=True, help="Also generate .m4a alongside .ogg (MV compatibility).")
@click.option("--dry-run", is_flag=True, help="Generate local mock .ogg audio with 0 GPU usage.")
@click.option("--tts-url", default="", help="Direct Irodori-TTS-Server URL (e.g. http://127.0.0.1:8088), bypassing saved cloud state.")
@click.option("--tts-api-key", default="", envvar="RPGV_TTS_API_KEY", help="Optional Bearer API key for --tts-url (prefer RPGV_TTS_API_KEY env var).")
def cmd_synth(
    slug: str,
    concurrency: int,
    response_format: str,
    limit: int,
    speaker: str,
    file_filter: str,
    tier: str,
    scene_filter: str,
    require_locked_voice: bool,
    m4a: bool,
    dry_run: bool,
    tts_url: str,
    tts_api_key: str,
) -> None:
    """Stage 5: Batch synthesize prepared lines via local GPU or Colab TTS server with resume & quality gate."""
    _warn_secret_argv("tts_api_key", "RPGV_TTS_API_KEY")
    ws, _, db = _load_ws(slug)
    try:
        cast_path = ws / "cast" / "cast.json"
        if cast_path.exists():
            sync_cast_file_to_db(db, cast_path)

        st = None
        if not dry_run:
            if tts_url.strip():
                eff_url = tts_url.strip()
                eff_key = tts_api_key.strip()
                eff_model = "v5-Small-MF"
                eff_gpu = "local-gpu"
            else:
                st = load_cloud_state()
                if not st:
                    raise click.ClickException(
                        "No active TTS server. Run `rpgv local start --mode synth`, `rpgv cloud start --mode synth`, "
                        "pass `--tts-url http://127.0.0.1:8088`, or pass `--dry-run`."
                    )
                eff_url = st.url
                eff_key = st.api_key
                eff_model = st.checkpoint or st.mode
                eff_gpu = st.gpu

        def _prog(done: int, total: int, label: str) -> None:
            if done == total or done % 5 == 0 or total <= 30:
                click.echo(f"  [{done}/{total}] {label}")

        async def _go():
            if dry_run:
                return await run_batch_synthesis(
                    db,
                    ws,
                    client=None,
                    dry_run=True,
                    concurrency=concurrency,
                    limit=limit if limit > 0 else None,
                    speaker_filter=speaker or None,
                    file_filter=file_filter or None,
                    tier_filter=tier,
                    scene_filter=scene_filter,
                    require_locked_voice=require_locked_voice,
                    also_m4a=m4a,
                    on_progress=_prog,
                )
            async with IrodoriTTSClient(eff_url, eff_key) as client:
                return await run_batch_synthesis(
                    db,
                    ws,
                    client=client,
                    dry_run=False,
                    concurrency=concurrency,
                    response_format=response_format,
                    limit=limit if limit > 0 else None,
                    speaker_filter=speaker or None,
                    file_filter=file_filter or None,
                    tier_filter=tier,
                    scene_filter=scene_filter,
                    require_locked_voice=require_locked_voice,
                    also_m4a=m4a,
                    model_label=eff_model,
                    gpu_label=eff_gpu,
                    on_progress=_prog,
                )

        res = asyncio.run(_go())
        click.echo(f"[ok] Synthesis finished: {json.dumps(res, ensure_ascii=False)}")
    finally:
        db.close()


@main.command("inject")
@click.argument("slug")
@click.option(
    "--protagonist",
    "protagonists",
    multiple=True,
    help="Protagonist speaker_id or display_name (repeatable) for dedicated in-game mute toggle (F5 / Config menu).",
)
@click.option(
    "--mute-protagonist/--no-mute-protagonist",
    default=None,
    help="Whether protagonist voice starts muted by default.",
)
def cmd_inject(slug: str, protagonists: tuple[str, ...], mute_protagonist: bool | None) -> None:
    """Stage 6: Non-destructively inject voice pack, manifest, and player plugin into game directory."""
    ws, cfg, db = _load_ws(slug)
    try:
        cfg_changed = False
        if protagonists:
            resolved: list[str] = []
            speakers = db.get_speakers(enabled_only=False)
            by_id = {str(s["speaker_id"]): str(s["speaker_id"]) for s in speakers}
            by_name = {str(s["display_name"]): str(s["speaker_id"]) for s in speakers}
            for item in protagonists:
                key = item.strip()
                if not key:
                    continue
                sid = by_id.get(key) or by_name.get(key) or key
                if sid not in resolved:
                    resolved.append(sid)
            cfg.protagonist_speakers = resolved
            cfg_changed = True
        if mute_protagonist is not None:
            cfg.mute_protagonist_default = bool(mute_protagonist)
            cfg_changed = True
        if cfg_changed:
            save_workspace_config(cfg, ws / "workspace.json")

        if cfg.engine in ("mv", "mz"):
            res = inject_mv_mz(cfg, db, ws, TEMPLATES_DIR)
        elif cfg.engine == "vxace":
            res = inject_vxace(cfg, db, ws, TEMPLATES_DIR)
        else:
            raise click.ClickException(f"Injector not yet implemented for engine '{cfg.engine}'.")
        click.echo(f"[ok] Injected voice pack: {json.dumps(res, ensure_ascii=False)}")
    finally:
        db.close()


@main.command("uninstall")
@click.argument("slug")
def cmd_uninstall(slug: str) -> None:
    """Remove injected voice files/plugins and byte-identically restore backups."""
    _, cfg, db = _load_ws(slug)
    db.close()
    if cfg.engine in ("mv", "mz"):
        res = uninstall_mv_mz(cfg)
    elif cfg.engine == "vxace":
        res = uninstall_vxace(cfg)
    else:
        raise click.ClickException(f"Uninstaller not implemented for engine '{cfg.engine}'.")
    click.echo(f"[ok] Uninstalled cleanly: {json.dumps(res, ensure_ascii=False)}")


@main.command("status")
@click.argument("slug")
def cmd_status(slug: str) -> None:
    """Show extraction, Japanese resolution, dedup, synthesis progress, and L4 cost estimate."""
    _, cfg, db = _load_ws(slug)
    try:
        s = db.get_status_summary()
        pending_u = s["unique_pending_synth"]
        # Conservative L4 MF 4-step estimate: ~35-50 lines/min (~1.8 CU/hr)
        est_minutes = pending_u / 40.0
        est_cu = (est_minutes / 60.0) * 1.85
        click.echo(f"=== Workspace: {cfg.slug} ({cfg.engine.upper()}) ===")
        click.echo(f"Game Dir         : {cfg.game_dir}")
        click.echo(f"Total Lines      : {s['total_lines']}")
        click.echo(f"By Status        : {s['by_status']}")
        click.echo(f"By JP Source     : {s['by_jp_source']}")
        click.echo(f"Speakers         : {s['speaker_count']} total ({s['enabled_speakers']} enabled)")
        click.echo(f"Unique Synth Todo: {pending_u} | Unique Done: {s['unique_done']}")
        if pending_u > 0:
            click.echo(f"Est. L4 MF Time  : ~{est_minutes:.1f} min (~{est_cu:.2f} CU @ 40 lines/min)")
    finally:
        db.close()


@main.group("assets")
def grp_assets() -> None:
    """Visual asset helpers (face cropping & Show Picture 231 portrait extraction)."""


@grp_assets.command("extract")
@click.argument("slug")
@click.option("--refresh", is_flag=True, help="Recompute and clean all speaker portrait lists (e.g. after stem-filter or split).")
def cmd_assets_extract(slug: str, refresh: bool) -> None:
    """Extract or refresh cropped 4x2 character faces and heuristic portraits for a workspace."""
    ws, cfg, db = _load_ws(slug)
    try:
        stats = extract_workspace_assets(cfg, db, ws, force_refresh=refresh)
        click.echo(f"[ok] Extracted visual assets: {json.dumps(stats, ensure_ascii=False)}")
    finally:
        db.close()


@main.command("analyze")
@click.argument("slug")
@click.option("--mode", type=click.Choice(["api", "dossier"]), default="dossier", show_default=True)
@click.option("--min-lines", default=1, show_default=True, help="Minimum lines per speaker.")
@click.option("--concurrency", default=5, show_default=True, type=int, help="Max concurrent LLM/VLM requests in api mode.")
@click.option("--only-unanalyzed/--all-speakers", default=True, show_default=True)
@click.option("--with-images/--no-images", default=True, show_default=True)
@click.option("--pre-screen/--no-pre-screen", default=True, show_default=True)
def cmd_analyze(
    slug: str,
    mode: str,
    min_lines: int,
    concurrency: int,
    only_unanalyzed: bool,
    with_images: bool,
    pre_screen: bool,
) -> None:
    """Stage 2: Export character dossier for Agent/MCP or run VLM/LLM API character analysis."""
    ws, _, db = _load_ws(slug)
    try:
        if mode == "dossier":
            pre = pre_screen_minor_speakers(db, min_lines=max(2, min_lines)) if pre_screen else {"pre_screened": 0}
            res = export_character_dossier(db, ws, only_unanalyzed=only_unanalyzed, min_lines=min_lines)
            click.echo(
                f"[ok] Exported dossier for {res['count']} speakers to {res['dossier_path']} "
                f"(pre_screened_minor={pre['pre_screened']})"
            )
            return

        llm_cfg = load_llm_config()
        if not llm_cfg.api_key and "localhost" not in llm_cfg.base_url and "127.0.0.1" not in llm_cfg.base_url:
            raise click.ClickException(
                "LLM API key not configured. Set RPGV_LLM_API_KEY in .env or configure via `rpgv ui` Settings."
            )

        extra_cfgs = load_extra_llm_configs()

        async def _go():
            extra_clients: list[tuple[LLMClient, int]] = []
            try:
                for aux_cfg, aux_conc in extra_cfgs:
                    extra_clients.append((LLMClient(aux_cfg, timeout=65.0), aux_conc))
                async with LLMClient(llm_cfg, timeout=45.0) as client:
                    return await analyze_speakers_with_llm(
                        db,
                        ws,
                        client,
                        only_unanalyzed=only_unanalyzed,
                        min_lines=min_lines,
                        with_images=with_images,
                        pre_screen_minor=pre_screen,
                        concurrency=max(1, concurrency),
                        extra_clients=extra_clients,
                        on_progress=lambda d, t, lbl, _: click.echo(f"  [{d}/{t}] {lbl}"),
                    )
            finally:
                for aux_cl, _ in extra_clients:
                    await aux_cl.close()

        res = asyncio.run(_go())
        click.echo(f"[ok] AI character analysis complete: {json.dumps(res, ensure_ascii=False)}")
    finally:
        db.close()


@grp_cloud.command("direct")
@click.argument("slug")
@click.option("--gpu", default="L4", show_default=True, help="Colab GPU type (T4 / L4 / A100).")
@click.option("--session", default="rpgvoice-director", show_default=True)
@click.option("--reuse", is_flag=True, help="Reuse an already running Colab session.")
@click.option("--keep-alive", is_flag=True, help="Keep Colab session running after finishing.")
@click.option("--base-model", default="", help="Base SLM HF repo (default: auto-resolved trained director).")
@click.option("--adapter", default="", help="Local LoRA folder or HF adapter repo.")
@click.option("--scene-filter", type=click.Choice(["all", "r18", "non_r18"]), default="all", show_default=True)
@click.option("--tier", type=click.Choice(["all", "main", "supporting"]), default="all", show_default=True)
@click.option("--overwrite", is_flag=True)
@click.option("--overwrite-lines", is_flag=True)
@click.option("--limit", default=0, type=int)
@click.option("--batch-size", default=8, show_default=True, type=int)
@click.option("--with-emotion/--no-emotion", default=True, show_default=True)
def cmd_cloud_direct(
    slug: str,
    gpu: str,
    session: str,
    reuse: bool,
    keep_alive: bool,
    base_model: str,
    adapter: str,
    scene_filter: str,
    tier: str,
    overwrite: bool,
    overwrite_lines: bool,
    limit: int,
    batch_size: int,
    with_emotion: bool,
) -> None:
    """Run our distilled Scene Director SLM + emotion scoring on Colab GPU, download & fuse locally."""
    ws, _, db = _load_ws(slug)
    try:
        res = run_colab_director(
            db,
            ws,
            gpu=gpu,
            session=session,
            reuse_session=reuse,
            keep_alive=keep_alive,
            base_model=base_model,
            adapter_ref=adapter,
            scene_filter=scene_filter,  # type: ignore[arg-type]
            tier_filter=None if tier == "all" else tier,
            overwrite=overwrite,
            overwrite_lines=overwrite_lines,
            limit_scenes=limit or None,
            include_emotion_lines=with_emotion,
            batch_size=batch_size,
        )
        click.echo(f"[ok] Colab Scene Director complete: {json.dumps(res, ensure_ascii=False)}")
    finally:
        db.close()


@main.group("kaggle")
def grp_kaggle() -> None:
    """Free Kaggle Dual-T4 (T4x2, 30h/week) batch synthesis & multi-worker shard coordination."""


@grp_kaggle.command("status")
@click.argument("slug", default="", required=False)
@click.option("--kernel", default="", help="Optional explicit Kaggle kernel ref (<owner>/<slug>).")
def cmd_kaggle_status(slug: str, kernel: str) -> None:
    """Inspect local Kaggle CLI auth, remote T4x2 kernel status, and active SQLite shard leases."""
    cli_info = detect_kaggle_cli()
    out: dict[str, object] = {"cli": cli_info}
    if slug.strip():
        ws, _, db = _load_ws(slug.strip())
        try:
            out["job"] = get_kaggle_job_status(ws, kernel_ref=kernel, db=db)
        finally:
            db.close()
    click.echo(json.dumps(out, ensure_ascii=False, indent=2))


@grp_kaggle.command("submit")
@click.argument("slug")
@click.option("--shard-size", default=4000, show_default=True, type=int, help="Lines to lease for this Kaggle T4x2 shard (0 = all remaining).")
@click.option("--order", type=click.Choice(["asc", "desc"]), default="desc", show_default=True, help="Queue traversal direction ('desc' pairs cleanly with Colab 'asc').")
@click.option("--tier", type=click.Choice(["all", "main", "supporting"]), default="all", show_default=True)
@click.option("--scene-filter", type=click.Choice(["all", "r18", "non_r18"]), default="all", show_default=True)
@click.option("--speaker", default="", help="Optional speaker_id filter.")
@click.option("--audio-quality", type=click.Choice(["balanced", "high"]), default="balanced", show_default=True)
@click.option("--instances-per-gpu", default=0, show_default=True, type=int, help="Server instances per T4 GPU (0 = auto profile).")
@click.option("--max-batch", default=0, show_default=True, type=int, help="Dynamic batch size per server (0 = auto profile).")
@click.option("--concurrency", default=0, show_default=True, type=int, help="Total loopback concurrency across both T4s (0 = auto profile).")
@click.option("--ffmpeg-workers", default=0, show_default=True, type=int, help="Parallel ffmpeg workers on Kaggle CPU (0 = auto profile).")
@click.option("--require-locked-voice/--allow-unlocked", default=True, show_default=True)
def cmd_kaggle_submit(
    slug: str,
    shard_size: int,
    order: str,
    tier: str,
    scene_filter: str,
    speaker: str,
    audio_quality: str,
    instances_per_gpu: int,
    max_batch: int,
    concurrency: int,
    ffmpeg_workers: int,
    require_locked_voice: bool,
) -> None:
    """Async fire-and-forget: lease a shard in SQLite, upload private dataset, and launch Kaggle T4x2 kernel."""
    ws, _, db = _load_ws(slug)
    try:
        res = submit_kaggle_shard(
            db,
            ws,
            slug=slug,
            shard_size=shard_size,
            order=order,  # type: ignore[arg-type]
            tier_filter=tier,
            scene_filter=scene_filter,
            speaker_filter=speaker or None,
            require_locked_voice=require_locked_voice,
            audio_quality=audio_quality,  # type: ignore[arg-type]
            instances_per_gpu=instances_per_gpu,
            max_batch=max_batch,
            concurrency=concurrency,
            ffmpeg_workers=ffmpeg_workers,
            log_fn=click.echo,
        )
        click.echo(json.dumps(res, ensure_ascii=False, indent=2))
    finally:
        db.close()


@grp_kaggle.command("pull")
@click.argument("slug")
@click.option("--kernel", default="", help="Optional explicit Kaggle kernel ref (<owner>/<slug>).")
@click.option("--cleanup", is_flag=True, help="Delete temporary private Kaggle dataset & kernel after importing.")
def cmd_kaggle_pull(slug: str, kernel: str, cleanup: bool) -> None:
    """Download completed Ogg archives from Kaggle T4x2 kernel, import into workspace & SQLite, and release leases."""
    ws, _, db = _load_ws(slug)
    try:
        res = pull_kaggle_results(
            db,
            ws,
            kernel_ref=kernel,
            cleanup_remote=cleanup,
            log_fn=click.echo,
        )
        click.echo(json.dumps(res, ensure_ascii=False, indent=2))
    finally:
        db.close()


@grp_kaggle.command("synth")
@click.argument("slug")
@click.option("--shard-size", default=4000, show_default=True, type=int, help="Lines per Kaggle T4x2 kernel run.")
@click.option("--max-shards", default=1, show_default=True, type=int, help="Max shards to run sequentially (ignored if --loop-all).")
@click.option("--loop-all", is_flag=True, help="Keep submitting & importing shards until 0 unleased lines remain.")
@click.option("--order", type=click.Choice(["asc", "desc"]), default="desc", show_default=True)
@click.option("--tier", type=click.Choice(["all", "main", "supporting"]), default="all", show_default=True)
@click.option("--scene-filter", type=click.Choice(["all", "r18", "non_r18"]), default="all", show_default=True)
@click.option("--speaker", default="", help="Optional speaker_id filter.")
@click.option("--audio-quality", type=click.Choice(["balanced", "high"]), default="balanced", show_default=True)
@click.option("--instances-per-gpu", default=0, show_default=True, type=int)
@click.option("--max-batch", default=0, show_default=True, type=int)
@click.option("--concurrency", default=0, show_default=True, type=int)
@click.option("--ffmpeg-workers", default=0, show_default=True, type=int)
@click.option("--poll-interval", default=15, show_default=True, type=int, help="Seconds between Kaggle status polls.")
@click.option("--cleanup", is_flag=True, help="Delete temporary private Kaggle dataset & kernel after finishing.")
@click.option("--require-locked-voice/--allow-unlocked", default=True, show_default=True)
def cmd_kaggle_synth(
    slug: str,
    shard_size: int,
    max_shards: int,
    loop_all: bool,
    order: str,
    tier: str,
    scene_filter: str,
    speaker: str,
    audio_quality: str,
    instances_per_gpu: int,
    max_batch: int,
    concurrency: int,
    ffmpeg_workers: int,
    poll_interval: int,
    cleanup: bool,
    require_locked_voice: bool,
) -> None:
    """Automated end-to-end Kaggle T4x2 synthesis: lease shard -> push -> poll -> pull & import (Colab-parallel safe)."""
    ws, _, db = _load_ws(slug)
    try:
        res = run_kaggle_synthesis(
            db,
            ws,
            slug=slug,
            shard_size=shard_size,
            max_shards=max_shards,
            loop_all=loop_all,
            order=order,  # type: ignore[arg-type]
            tier_filter=tier,
            scene_filter=scene_filter,
            speaker_filter=speaker or None,
            require_locked_voice=require_locked_voice,
            audio_quality=audio_quality,  # type: ignore[arg-type]
            instances_per_gpu=instances_per_gpu,
            max_batch=max_batch,
            concurrency=concurrency,
            ffmpeg_workers=ffmpeg_workers,
            poll_interval=poll_interval,
            cleanup_remote=cleanup,
            log_fn=click.echo,
        )
        click.echo(f"[ok] Kaggle T4x2 synthesis complete: {json.dumps(res, ensure_ascii=False)}")
    finally:
        db.close()


@grp_kaggle.command("release")
@click.argument("slug")
@click.option("--worker-id", default="", help="Release only a specific worker_id (empty = release ALL active leases).")
def cmd_kaggle_release(slug: str, worker_id: str) -> None:
    """Release active SQLite synthesis shard leases so Colab/Local/Kaggle can re-claim them."""
    _, _, db = _load_ws(slug)
    try:
        n = db.release_synth_leases(worker_id=worker_id.strip() or None)
        click.echo(f"[ok] Released {n} active lease(s).")
    finally:
        db.close()


@grp_kaggle.command("cleanup")
@click.argument("slug")
@click.option("--keep-dataset", is_flag=True, help="Keep the private Kaggle dataset.")
@click.option("--keep-kernel", is_flag=True, help="Keep the private Kaggle kernel.")
def cmd_kaggle_cleanup(slug: str, keep_dataset: bool, keep_kernel: bool) -> None:
    """Delete temporary private Kaggle dataset & kernel and release local leases."""
    ws, _, db = _load_ws(slug)
    try:
        res = cleanup_kaggle_resources(
            ws,
            db=db,
            delete_dataset=not keep_dataset,
            delete_kernel=not keep_kernel,
            release_leases=True,
        )
        click.echo(f"[ok] Kaggle cleanup: {json.dumps(res, ensure_ascii=False)}")
    finally:
        db.close()


@grp_kaggle.command("direct-submit")
@click.argument("slug")
@click.option("--base-model", default="", help="Base SLM HF repo (default: auto-resolved trained director).")
@click.option("--adapter", default="", help="Local LoRA folder, HF repo, or GitHub Release .tar.gz URL.")
@click.option("--backend", type=click.Choice(["auto", "llama", "hf"]), default="auto", show_default=True)
@click.option("--quant", "gguf_quant", type=click.Choice(["Q6_K", "Q4_K_M", "Q8_0", "F16"]), default="Q6_K", show_default=True)
@click.option("--scene-filter", type=click.Choice(["all", "r18", "non_r18"]), default="all", show_default=True)
@click.option("--tier", type=click.Choice(["all", "main", "supporting"]), default="all", show_default=True)
@click.option("--overwrite", is_flag=True, help="Re-direct scenes even if cached in scene_beats.")
@click.option("--overwrite-lines", is_flag=True, help="Also re-score emotion for lines that already have style_caption.")
@click.option("--include-done", is_flag=True, help="Include already synthesized ('done') lines in emotion scoring.")
@click.option("--limit", default=0, show_default=True, type=int, help="Max scenes (0 = all).")
@click.option("--batch-size", default=4, show_default=True, type=int)
@click.option("--with-emotion/--no-emotion", default=True, show_default=True, help="Also score ModernBERT emotions on Kaggle.")
def cmd_kaggle_direct_submit(
    slug: str,
    base_model: str,
    adapter: str,
    backend: str,
    gguf_quant: str,
    scene_filter: str,
    tier: str,
    overwrite: bool,
    overwrite_lines: bool,
    include_done: bool,
    limit: int,
    batch_size: int,
    with_emotion: bool,
) -> None:
    """Export compact text bundle (~3-10 MB) and submit a Free Kaggle Dual-T4 Scene Director job (async)."""
    ws, _, db = _load_ws(slug)
    try:
        res = submit_kaggle_director(
            db,
            ws,
            slug=slug,
            base_model=base_model,
            adapter_ref=adapter,
            backend=backend,
            gguf_quant=gguf_quant,
            scene_filter=scene_filter,  # type: ignore[arg-type]
            tier_filter=None if tier == "all" else tier,
            overwrite=overwrite,
            overwrite_lines=overwrite_lines,
            skip_done=not include_done,
            limit_scenes=limit or None,
            include_emotion_lines=with_emotion,
            batch_size=batch_size,
            log_fn=click.echo,
        )
        click.echo(json.dumps(res, ensure_ascii=False, indent=2))
    finally:
        db.close()


@grp_kaggle.command("direct-status")
@click.argument("slug")
@click.option("--kernel", default="", help="Override Kaggle kernel ref.")
def cmd_kaggle_direct_status(slug: str, kernel: str) -> None:
    """Check remote Kaggle Dual-T4 Scene Director job status."""
    ws, _, db = _load_ws(slug)
    try:
        res = get_kaggle_director_status(ws, kernel_ref=kernel)
        click.echo(json.dumps(res, ensure_ascii=False, indent=2))
    finally:
        db.close()


@grp_kaggle.command("direct-pull")
@click.argument("slug")
@click.option("--kernel", default="", help="Override Kaggle kernel ref.")
@click.option("--fuse/--no-fuse", default=True, show_default=True, help="Run local beat+emotion fusion after import.")
@click.option("--overwrite-lines", is_flag=True, help="Overwrite existing style_caption/tts_text during local fusion.")
@click.option("--include-done", is_flag=True, help="Also update already synthesized ('done') lines during local fusion.")
@click.option("--cleanup", is_flag=True, help="Delete temporary private Kaggle dataset & kernel after import.")
def cmd_kaggle_direct_pull(slug: str, kernel: str, fuse: bool, overwrite_lines: bool, include_done: bool, cleanup: bool) -> None:
    """Download Kaggle Scene Director results, import scene_beats, and fuse local prosody."""
    ws, _, db = _load_ws(slug)
    try:
        res = pull_kaggle_director_results(
            db,
            ws,
            kernel_ref=kernel,
            run_local_fusion=fuse,
            overwrite_lines=overwrite_lines,
            skip_done=False if include_done else None,
            cleanup_remote=cleanup,
            log_fn=click.echo,
        )
        click.echo(json.dumps(res, ensure_ascii=False, indent=2))
    finally:
        db.close()


@grp_kaggle.command("direct")
@click.argument("slug")
@click.option("--base-model", default="", help="Base SLM HF repo (default: auto-resolved trained director).")
@click.option("--adapter", default="", help="Local LoRA folder, HF repo, or GitHub Release .tar.gz URL.")
@click.option("--backend", type=click.Choice(["auto", "llama", "hf"]), default="auto", show_default=True)
@click.option("--quant", "gguf_quant", type=click.Choice(["Q6_K", "Q4_K_M", "Q8_0", "F16"]), default="Q6_K", show_default=True)
@click.option("--scene-filter", type=click.Choice(["all", "r18", "non_r18"]), default="all", show_default=True)
@click.option("--tier", type=click.Choice(["all", "main", "supporting"]), default="all", show_default=True)
@click.option("--overwrite", is_flag=True, help="Re-direct scenes even if cached in scene_beats.")
@click.option("--overwrite-lines", is_flag=True, help="Overwrite existing style_caption/tts_text during local fusion.")
@click.option("--include-done", is_flag=True, help="Also re-annotate already synthesized ('done') lines.")
@click.option("--limit", default=0, show_default=True, type=int)
@click.option("--batch-size", default=4, show_default=True, type=int)
@click.option("--poll-interval", default=20, show_default=True, type=int)
@click.option("--with-emotion/--no-emotion", default=True, show_default=True)
@click.option("--cleanup/--keep-remote", default=True, show_default=True)
def cmd_kaggle_direct(
    slug: str,
    base_model: str,
    adapter: str,
    backend: str,
    gguf_quant: str,
    scene_filter: str,
    tier: str,
    overwrite: bool,
    overwrite_lines: bool,
    include_done: bool,
    limit: int,
    batch_size: int,
    poll_interval: int,
    with_emotion: bool,
    cleanup: bool,
) -> None:
    """One-click Free Kaggle Dual-T4 Scene Director + Emotion + Local Fusion (0 API Token)."""
    ws, _, db = _load_ws(slug)
    try:
        res = run_kaggle_director(
            db,
            ws,
            slug=slug,
            base_model=base_model,
            adapter_ref=adapter,
            backend=backend,
            gguf_quant=gguf_quant,
            scene_filter=scene_filter,  # type: ignore[arg-type]
            tier_filter=None if tier == "all" else tier,
            overwrite=overwrite,
            overwrite_lines=overwrite_lines,
            skip_done=not include_done,
            limit_scenes=limit or None,
            include_emotion_lines=with_emotion,
            batch_size=batch_size,
            poll_interval=poll_interval,
            cleanup_remote=cleanup,
            log_fn=click.echo,
        )
        click.echo(f"[ok] Kaggle Scene Director complete: {json.dumps(res, ensure_ascii=False)}")
    finally:
        db.close()


@grp_kaggle.command("direct-cleanup")
@click.argument("slug")
def cmd_kaggle_direct_cleanup(slug: str) -> None:
    """Delete temporary private Kaggle Scene Director dataset & kernel."""
    ws, _, db = _load_ws(slug)
    try:
        res = cleanup_kaggle_director(ws, delete_dataset=True, delete_kernel=True)
        click.echo(f"[ok] Kaggle director cleanup: {json.dumps(res, ensure_ascii=False)}")
    finally:
        db.close()


@grp_prepare.command("export-director")
@click.argument("slug")
@click.option("--out", "out_path", default="", help="Output .json.gz path (default: workspaces/<slug>/director_payload.json.gz).")
@click.option("--scene-filter", type=click.Choice(["all", "r18", "non_r18"]), default="all", show_default=True)
@click.option("--tier", type=click.Choice(["all", "main", "supporting"]), default="all", show_default=True)
@click.option("--overwrite", is_flag=True)
@click.option("--limit", default=0, type=int)
@click.option("--with-emotion/--no-emotion", default=True, show_default=True)
def cmd_prepare_export_director(
    slug: str,
    out_path: str,
    scene_filter: str,
    tier: str,
    overwrite: bool,
    limit: int,
    with_emotion: bool,
) -> None:
    """Export compact gzipped scene bundle for Cloud (Kaggle/Colab) or Local GPU Director worker."""
    ws, _, db = _load_ws(slug)
    try:
        target = Path(out_path) if out_path else (ws / "director_payload.json.gz")
        res = export_director_bundle(
            db,
            target,
            reuse_map_path=ws / ".director_reuse_map.json.gz",
            scene_filter=scene_filter,  # type: ignore[arg-type]
            tier_filter=None if tier == "all" else tier,
            overwrite=overwrite,
            limit_scenes=limit or None,
            include_emotion_lines=with_emotion,
        )
        click.echo(json.dumps(res, ensure_ascii=False, indent=2))
    finally:
        db.close()


@grp_prepare.command("download-director")
@click.option("--url", default="", help="Custom LoRA .tar.gz URL (defaults to official GitHub Release v2).")
@click.option("--force", is_flag=True, help="Re-download even if models/scene_director_lora already exists.")
def cmd_prepare_download_director(url: str, force: bool) -> None:
    """Download the pre-trained Qwen3.5-4B v2 Scene Director LoRA from GitHub Releases."""
    kwargs: dict[str, Any] = {"force": force, "log_fn": click.echo}
    if url.strip():
        kwargs["url"] = url.strip()
        kwargs["expected_sha256"] = ""
    res = download_director_lora(**kwargs)
    click.echo(json.dumps(res, ensure_ascii=False, indent=2))


@grp_prepare.command("import-director")
@click.argument("slug")
@click.argument("results_path", type=click.Path(exists=True, path_type=Path))
@click.option("--fuse/--no-fuse", default=True, show_default=True)
@click.option("--overwrite-lines", is_flag=True)
def cmd_prepare_import_director(slug: str, results_path: Path, fuse: bool, overwrite_lines: bool) -> None:
    """Import Cloud/Local SLM Director results (.json.gz or folder) and fuse local prosody."""
    from rpgv.config import MODELS_DIR

    ws, _, db = _load_ws(slug)
    try:
        reuse_p = ws / ".director_reuse_map.json.gz"
        onnx_dir = MODELS_DIR / "universal_style_ja"
        r18_model = MODELS_DIR / "local_style_r18.joblib"
        res = import_director_results(
            db,
            results_path,
            reuse_map_path=reuse_p if reuse_p.exists() else None,
            run_local_fusion=fuse,
            overwrite_lines=overwrite_lines,
            onnx_model_dir=onnx_dir if onnx_dir.exists() else None,
            model_path=r18_model if r18_model.exists() else None,
        )
        click.echo(json.dumps(res, ensure_ascii=False, indent=2))
    finally:
        db.close()


@main.group("autodl")
def grp_autodl() -> None:
    """Stream-synthesize on AutoDL or any rented/LAN SSH Linux NVIDIA GPU (RTX 4090/5090/3090/A100)."""


@grp_autodl.command("probe")
@click.option("--ssh", "ssh_cmd", default="", help="Paste AutoDL SSH command (e.g. 'ssh -p 12345 root@connect.xxx.seetacloud.com').")
@click.option("--host", default="", help="SSH host (if not using --ssh).")
@click.option("--port", default=22, show_default=True, type=int, help="SSH port.")
@click.option("--user", default="root", show_default=True)
@click.option("--password", default="", envvar="AUTODL_SSH_PASSWORD", help="SSH password (prefer AUTODL_SSH_PASSWORD env var).")
@click.option("--remote-base", default=DEFAULT_REMOTE_BASE, show_default=True)
def cmd_autodl_probe(ssh_cmd: str, host: str, port: int, user: str, password: str, remote_base: str) -> None:
    """Test SSH connection, inspect remote GPU/VRAM/cache, and show tuned multi-instance profile."""
    _warn_secret_argv("password", "AUTODL_SSH_PASSWORD")
    try:
        info = probe_autodl_host(
            ssh_command=ssh_cmd,
            host=host,
            port=port,
            user=user,
            password=password,
            remote_base=remote_base,
        )
        click.echo(json.dumps(info, ensure_ascii=False, indent=2))
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc


@grp_autodl.command("status")
@click.argument("slug")
def cmd_autodl_status(slug: str) -> None:
    """Show AutoDL SSH backend availability, last shard progress, and active SQLite leases."""
    ws, _, db = _load_ws(slug)
    try:
        payload = {
            "ssh_backend": detect_ssh_backend(),
            "job": get_autodl_job_status(ws, db=db),
        }
        click.echo(json.dumps(payload, ensure_ascii=False, indent=2))
    finally:
        db.close()


@grp_autodl.command("synth")
@click.argument("slug")
@click.option("--ssh", "ssh_cmd", default="", help="Paste AutoDL SSH command (e.g. 'ssh -p 12345 root@connect.xxx.seetacloud.com').")
@click.option("--host", default="", help="SSH host (if not using --ssh).")
@click.option("--port", default=22, show_default=True, type=int)
@click.option("--user", default="root", show_default=True)
@click.option("--password", default="", envvar="AUTODL_SSH_PASSWORD", help="SSH password (prefer AUTODL_SSH_PASSWORD env var).")
@click.option("--shard-size", default=0, show_default=True, type=int, help="Lines to claim (0 = 100% of remaining unleased lines).")
@click.option("--order", type=click.Choice(["asc", "desc"]), default="asc", show_default=True)
@click.option("--checkpoint-lines", default=2000, show_default=True, type=int, help="Lines per streamed .tar checkpoint.")
@click.option("--audio-quality", type=click.Choice(["balanced", "high"]), default="balanced", show_default=True)
@click.option("--tier", type=click.Choice(["all", "main", "supporting"]), default="all", show_default=True)
@click.option("--scene-filter", type=click.Choice(["all", "r18", "non_r18"]), default="all", show_default=True)
@click.option("--speaker", default="", help="Optional speaker_id filter.")
@click.option("--worker-id", default="", help="Optional SQLite lease worker_id override.")
@click.option("--remote-base", default=DEFAULT_REMOTE_BASE, show_default=True)
@click.option("--resume", is_flag=True, help="Re-attach to an already-running remote AutoDL worker without re-uploading.")
@click.option("--require-locked-voice/--allow-unlocked", default=True, show_default=True)
def cmd_autodl_synth(
    slug: str,
    ssh_cmd: str,
    host: str,
    port: int,
    user: str,
    password: str,
    shard_size: int,
    order: str,
    checkpoint_lines: int,
    audio_quality: str,
    tier: str,
    scene_filter: str,
    speaker: str,
    worker_id: str,
    remote_base: str,
    resume: bool,
    require_locked_voice: bool,
) -> None:
    """High-speed streaming synthesis on AutoDL / SSH GPU (4-stream Opus voice sync + live 2,000-line checkpoint pull)."""
    _warn_secret_argv("password", "AUTODL_SSH_PASSWORD")
    ws, _, db = _load_ws(slug)
    cancel_event = threading.Event()
    interrupted = {"flag": False}

    def _handle_sig(signum, frame) -> None:  # type: ignore[no-untyped-def]
        interrupted["flag"] = True
        cancel_event.set()
        click.echo(f"\n[warn] Received signal {signum}; stopping AutoDL worker and releasing leases...", err=True)

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None
    try:
        try:
            signal.signal(signal.SIGINT, _handle_sig)
            if hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, _handle_sig)
        except ValueError:
            # Running outside main thread (e.g. certain test runners).
            pass

        res = run_autodl_synthesis(
            db,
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
            tier_filter=tier,
            scene_filter=scene_filter,
            speaker_filter=speaker or None,
            require_locked_voice=require_locked_voice,
            worker_id=worker_id,
            remote_base=remote_base,
            resume=resume,
            cancel_event=cancel_event,
            log_fn=click.echo,
        )
        click.echo(json.dumps(res, ensure_ascii=False, indent=2))
        if interrupted["flag"]:
            raise SystemExit(130)
    except KeyboardInterrupt:
        cancel_event.set()
        click.echo("\n[warn] Interrupted! Stopping remote AutoDL worker and releasing leases...", err=True)
        try:
            stop_autodl_worker(
                ws,
                db=db,
                ssh_command=ssh_cmd,
                host=host,
                port=port,
                user=user,
                password=password,
                release_leases=True,
                log_fn=lambda msg: click.echo(msg, err=True),
            )
        except Exception as stop_exc:
            click.echo(f"[warn] Best-effort stop_autodl_worker failed: {stop_exc}", err=True)
        raise SystemExit(130)
    except click.ClickException:
        raise
    except SystemExit:
        raise
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    finally:
        try:
            signal.signal(signal.SIGINT, prev_sigint)
            if prev_sigterm is not None and hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, prev_sigterm)
        except ValueError:
            pass
        db.close()


@grp_autodl.command("stop")
@click.argument("slug")
@click.option("--ssh", "ssh_cmd", default="", help="Optional AutoDL SSH command (defaults to last host/port in state).")
@click.option("--host", default="")
@click.option("--port", default=22, show_default=True, type=int)
@click.option("--user", default="root", show_default=True)
@click.option("--password", default="", envvar="AUTODL_SSH_PASSWORD", help="SSH password (prefer AUTODL_SSH_PASSWORD env var).")
def cmd_autodl_stop(slug: str, ssh_cmd: str, host: str, port: int, user: str, password: str) -> None:
    """Stop remote AutoDL worker/TTS servers and release SQLite leases (still shut down in AutoDL console!)."""
    _warn_secret_argv("password", "AUTODL_SSH_PASSWORD")
    ws, _, db = _load_ws(slug)
    try:
        res = stop_autodl_worker(
            ws,
            db=db,
            ssh_command=ssh_cmd,
            host=host,
            port=port,
            user=user,
            password=password,
            release_leases=True,
            log_fn=click.echo,
        )
        click.echo(json.dumps(res, ensure_ascii=False, indent=2))
        if isinstance(res, dict) and res.get("ok") is False:
            raise click.ClickException(str(res.get("error") or "Failed to stop remote AutoDL worker."))
    except click.ClickException:
        raise
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    finally:
        db.close()


@main.group("colab-web")
def grp_colab_web() -> None:
    """High-Speed Google Colab Web Bridge (Multi-Tunnel HTTP/2 + Chunked Opus Upload + Browser-Drop)."""


@grp_colab_web.command("cell")
@click.option("--tunnels", default=3, show_default=True, type=click.IntRange(1, 4), help="Number of parallel cloudflared HTTP/2 tunnels.")
@click.option("--protocol", type=click.Choice(["http2", "quic"]), default="http2", show_default=True)
@click.option("--drive-offload", is_flag=True, help="Mount Google Drive in the cell for compute-egress decoupling (GPU -> Drive -> stop GPU -> local browser pull).")
@click.option("--drive-out-dir", default=COLAB_WEB_DEFAULT_DRIVE_OUT_DIR, show_default=True, help="Drive folder where exported audio bundles are written.")
@click.option("--output", "out_path", default="", help="Optional file path to save the cell script instead of printing.")
def cmd_colab_web_cell(tunnels: int, protocol: str, drive_offload: bool, drive_out_dir: str, out_path: str) -> None:
    """Print (or save) the 1-cell Python launcher to paste into Google Colab Web."""
    cell = generate_colab_web_cell(
        tunnels=tunnels,
        protocol=protocol,  # type: ignore[arg-type]
        drive_offload=drive_offload,
        drive_out_dir=drive_out_dir,
    )
    if out_path.strip():
        Path(out_path).write_text(cell, encoding="utf-8")
        click.echo(f"[ok] Saved Colab Web launcher cell to {out_path}")
    else:
        click.echo(cell)


@grp_colab_web.command("probe")
@click.option("--urls", required=True, help="Comma-separated COLAB_WEB_URLS printed by the Colab Web cell.")
@click.option("--token", default="", envvar="COLAB_WEB_TOKEN", help="Bridge token (prefer COLAB_WEB_TOKEN env var).")
def cmd_colab_web_probe(urls: str, token: str) -> None:
    """Probe Colab Web bridge GPU, cached voices, and per-tunnel latency."""
    _warn_secret_argv("token", "COLAB_WEB_TOKEN")
    if not token:
        token = click.prompt("COLAB_WEB_TOKEN", hide_input=True)
    try:
        res = probe_colab_web(urls=urls, token=token)
        click.echo(json.dumps(res, ensure_ascii=False, indent=2))
        if not res.get("ok"):
            raise click.ClickException("No healthy Colab Web tunnel responded.")
    except click.ClickException:
        raise
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc


@grp_colab_web.command("status")
@click.argument("slug")
def cmd_colab_web_status(slug: str) -> None:
    """Show Colab Web synthesis job state and active SQLite leases for SLUG."""
    ws, _, db = _load_ws(slug)
    try:
        res = get_colab_web_job_status(ws, db=db)
        click.echo(json.dumps(res, ensure_ascii=False, indent=2))
    finally:
        db.close()


@grp_colab_web.command("pack")
@click.argument("slug")
@click.option("--shard-size", default=0, show_default=True, type=int, help="Lines to include (0 = all pending).")
@click.option("--order", type=click.Choice(["asc", "desc"]), default="asc", show_default=True)
@click.option("--audio-quality", type=click.Choice(["balanced", "high"]), default="balanced", show_default=True)
@click.option("--tier", "tier_filter", type=click.Choice(["all", "main", "supporting"]), default="all", show_default=True)
@click.option("--scene-filter", type=click.Choice(["all", "r18", "non_r18"]), default="all", show_default=True)
@click.option("--output", "out_path", default="", help="Optional output .tar path.")
def cmd_colab_web_pack(
    slug: str,
    shard_size: int,
    order: str,
    audio_quality: str,
    tier_filter: str,
    scene_filter: str,
    out_path: str,
) -> None:
    """Pack a compact Opus+gzip browser-drop bundle to drag directly into Colab Web /content/rpgv_drop/."""
    ws, _, db = _load_ws(slug)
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
            raise click.ClickException("No pending lines ready for packing.")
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
            out_path=Path(out_path) if out_path.strip() else None,
            log_fn=lambda m: click.echo(m, err=True),
        )
        click.echo(json.dumps(info, ensure_ascii=False, indent=2))
    except click.ClickException:
        raise
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    finally:
        db.close()


@grp_colab_web.command("synth")
@click.argument("slug")
@click.option("--urls", required=True, help="Comma-separated COLAB_WEB_URLS from the Colab Web cell.")
@click.option("--token", default="", envvar="COLAB_WEB_TOKEN", help="Bridge token (prefer COLAB_WEB_TOKEN env var).")
@click.option("--upload-mode", type=click.Choice(["tunnel", "browser-drop"]), default="tunnel", show_default=True)
@click.option("--download-mode", type=click.Choice(["tunnel", "drive"]), default="tunnel", show_default=True, help="'drive' bundles output to Google Drive so you can disconnect GPU immediately and pull via browser.")
@click.option("--drive-out-dir", default=COLAB_WEB_DEFAULT_DRIVE_OUT_DIR, show_default=True, help="Drive folder used when --download-mode drive.")
@click.option("--shard-size", default=0, show_default=True, type=int, help="Lines to claim (0 = all unleased).")
@click.option("--order", type=click.Choice(["asc", "desc"]), default="asc", show_default=True)
@click.option("--checkpoint-lines", default=COLAB_WEB_DEFAULT_CHECKPOINT_LINES, show_default=True, type=int)
@click.option("--chunk-mb", default=4, show_default=True, type=click.IntRange(1, 16))
@click.option("--audio-quality", type=click.Choice(["balanced", "high"]), default="balanced", show_default=True)
@click.option("--tier", "tier_filter", type=click.Choice(["all", "main", "supporting"]), default="all", show_default=True)
@click.option("--scene-filter", type=click.Choice(["all", "r18", "non_r18"]), default="all", show_default=True)
@click.option("--speaker", default="", help="Optional speaker_id filter.")
def cmd_colab_web_synth(
    slug: str,
    urls: str,
    token: str,
    upload_mode: str,
    download_mode: str,
    drive_out_dir: str,
    shard_size: int,
    order: str,
    checkpoint_lines: int,
    chunk_mb: int,
    audio_quality: str,
    tier_filter: str,
    scene_filter: str,
    speaker: str,
) -> None:
    """Run high-speed streaming synthesis against a Colab Web GPU bridge (multi-tunnel HTTP/2, browser-drop, or Drive offload)."""
    _warn_secret_argv("token", "COLAB_WEB_TOKEN")
    if not token:
        token = click.prompt("COLAB_WEB_TOKEN", hide_input=True)
    ws, _, db = _load_ws(slug)
    cancel_ev = threading.Event()

    def _on_sig(_signum: int, _frame: object) -> None:
        cancel_ev.set()

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None
    try:
        try:
            signal.signal(signal.SIGINT, _on_sig)
            if hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, _on_sig)
        except ValueError:
            pass
        res = run_colab_web_synthesis(
            db,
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
            speaker_filter=speaker.strip() or None,
            cancel_event=cancel_ev,
            log_fn=lambda m: click.echo(m, err=True),
        )
        click.echo(json.dumps(res, ensure_ascii=False, indent=2))
    except KeyboardInterrupt:
        click.echo("[warn] Interrupted — stopping remote Colab Web worker & releasing leases...", err=True)
        try:
            stop_colab_web_worker(ws, db=db, urls=urls, token=token, release_leases=True)
        except Exception as stop_exc:
            click.echo(f"[warn] Best-effort stop_colab_web_worker failed: {stop_exc}", err=True)
        raise SystemExit(130)
    except click.ClickException:
        raise
    except SystemExit:
        raise
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    finally:
        try:
            signal.signal(signal.SIGINT, prev_sigint)
            if prev_sigterm is not None and hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, prev_sigterm)
        except ValueError:
            pass
        db.close()


@grp_colab_web.command("export-drive")
@click.argument("slug")
@click.option("--urls", default="", help="Optional COLAB_WEB_URLS (defaults to saved state).")
@click.option("--token", default="", envvar="COLAB_WEB_TOKEN", help="Bridge token (prefer COLAB_WEB_TOKEN env var).")
@click.option("--drive-out-dir", default=COLAB_WEB_DEFAULT_DRIVE_OUT_DIR, show_default=True)
@click.option("--cleanup-parts", is_flag=True, help="Delete remote part_*.tar after Drive export succeeds.")
def cmd_colab_web_export_drive(slug: str, urls: str, token: str, drive_out_dir: str, cleanup_parts: bool) -> None:
    """Bundle completed remote parts directly onto Google Drive so you can stop GPU billing immediately."""
    _warn_secret_argv("token", "COLAB_WEB_TOKEN")
    if not token:
        token = click.prompt("COLAB_WEB_TOKEN", hide_input=True)
    ws, _, db = _load_ws(slug)
    try:
        res = export_colab_web_drive(
            ws,
            urls=urls or None,
            token=token,
            drive_out_dir=drive_out_dir,
            cleanup_parts=cleanup_parts,
        )
        click.echo(json.dumps(res, ensure_ascii=False, indent=2))
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    finally:
        db.close()


@grp_colab_web.command("import-bundle")
@click.argument("slug")
@click.argument("bundle_path", type=click.Path(exists=True, path_type=Path))
@click.option("--sha256", "expected_sha256", default="", help="Optional SHA256 to verify before extracting.")
@click.option("--keep-leases", is_flag=True, help="Keep remaining colab_web leases instead of releasing after import.")
def cmd_colab_web_import_bundle(slug: str, bundle_path: Path, expected_sha256: str, keep_leases: bool) -> None:
    """Import a downloaded Colab Web / Drive bundle .tar (or directory of part tars) into workspace audio + DB."""
    ws, _, db = _load_ws(slug)
    try:
        res = import_colab_web_bundle(
            db,
            ws,
            bundle_path,
            expected_sha256=expected_sha256,
            release_leases=not keep_leases,
            log_fn=lambda m: click.echo(m, err=True),
        )
        click.echo(json.dumps(res, ensure_ascii=False, indent=2))
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    finally:
        db.close()


@grp_colab_web.command("stop")
@click.argument("slug")
@click.option("--urls", default="", help="Optional COLAB_WEB_URLS (defaults to saved state).")
@click.option("--token", default="", envvar="COLAB_WEB_TOKEN", help="Bridge token (prefer COLAB_WEB_TOKEN env var).")
def cmd_colab_web_stop(slug: str, urls: str, token: str) -> None:
    """Stop remote Colab Web synthesis worker and release SQLite leases after confirmed kill."""
    _warn_secret_argv("token", "COLAB_WEB_TOKEN")
    if not token:
        token = click.prompt("COLAB_WEB_TOKEN", hide_input=True)
    ws, _, db = _load_ws(slug)
    try:
        res = stop_colab_web_worker(ws, db=db, urls=urls or None, token=token, release_leases=True)
        click.echo(json.dumps(res, ensure_ascii=False, indent=2))
        if not res.get("ok"):
            raise click.ClickException(str(res.get("error") or "Failed to stop Colab Web worker."))
    except click.ClickException:
        raise
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    finally:
        db.close()


@main.command("ui")
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8765, show_default=True, type=int)
@click.option("--no-open", is_flag=True, help="Do not automatically open the browser.")
def cmd_ui(host: str, port: int, no_open: bool) -> None:
    """Launch the local RPGMaker-Voice Web Studio (Starlette/Uvicorn + React SPA)."""
    from rpgv.server.app import _is_loopback_host, run_studio_server

    if not _is_loopback_host(host):
        click.echo(
            f"[SECURITY WARNING] --host {host} exposes the Web Studio API beyond localhost!",
            err=True,
        )
    run_studio_server(host=host, port=port, open_browser=not no_open)


@main.command("mcp")
def cmd_mcp() -> None:
    """Run the lightweight full-capability stdio MCP server for AI Coding Agents."""
    from rpgv.mcp_server import run_mcp_server

    run_mcp_server()
