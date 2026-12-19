"""Automated Colab GPU sniper (`G4 -> A100-80GB -> A100-40GB`) with zero-downtime handoff or parallel turbo synthesis.

Designed for Colab Pro accounts where each GPU model can have at most 1 active instance:
- Keeps any existing L4 synthesis worker running with zero interruption while probing higher-tier GPUs.
- `parallel` mode: runs the sniped G4/A100 simultaneously with L4 from the reverse end (`order='desc'`)
  with live SQLite deduplication for maximum combined throughput.
- `handoff` mode: proves the sniped G4/A100 on chunk 1 first, then gracefully stops the old L4 task
  and releases the L4 Colab session so billing transfers cleanly with zero downtime.
- Self-healing: if a grabbed GPU disconnects before all lines are done, cleans it up and resumes sniping.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Literal

from rpgv.cloud.colab_ctl import (
    ColabFastFailError,
    ColabRateLimitError,
    _run_colab,
    get_gpu_profile,
    list_colab_sessions,
    load_cloud_state,
    normalize_gpu_key,
    session_state_path,
    start_gpu_server,
    stop_single_session,
)
from rpgv.cloud.remote_batch import _colab_ls_retry, run_remote_chunked_synthesis
from rpgv.db import ProjectDB


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _log(msg: str, log_fn: Callable[[str], None] | None = None) -> None:
    line = f"[{_ts()}] {msg}"
    if log_fn:
        log_fn(line)
    else:
        print(line, file=sys.stderr, flush=True)


def _count_pending_groups(
    db: ProjectDB,
    *,
    tier_filter: str,
    scene_filter: str,
    require_locked_voice: bool,
) -> int:
    groups = db.get_pending_synth_groups(
        tier_filter=tier_filter,
        scene_filter=scene_filter,
        require_locked_voice=require_locked_voice,
    )
    return len(groups)


def graceful_stop_legacy_worker(
    *,
    legacy_session: str = "rpgvoice-full-1",
    legacy_task_name: str = "RPGV_Detached_Synth",
    legacy_pid_file: Path | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> None:
    """Gracefully stop the legacy L4 background task & release its Colab VM without affecting the new GPU."""
    _log(
        f"[handoff] Verified new GPU healthy! Stopping legacy worker "
        f"(task={legacy_task_name}, session={legacy_session})...",
        log_fn,
    )

    # 1. Stop Windows Scheduled Task (if on Windows and task exists)
    if os.name == "nt" and legacy_task_name:
        try:
            env = os.environ.copy()
            env["RPGV_LEGACY_TASK_NAME"] = str(legacy_task_name)
            subprocess.run(
                [
                    "pwsh",
                    "-NoProfile",
                    "-Command",
                    "if (Get-ScheduledTask -TaskName $env:RPGV_LEGACY_TASK_NAME -ErrorAction SilentlyContinue) "
                    "{ Stop-ScheduledTask -TaskName $env:RPGV_LEGACY_TASK_NAME -ErrorAction SilentlyContinue }",
                ],
                env=env,
                capture_output=True,
                timeout=20,
                check=False,
            )
        except Exception as exc:
            _log(f"[handoff] warn stopping scheduled task '{legacy_task_name}': {exc}", log_fn)

    # 2. Terminate legacy runner PID tree if recorded
    if legacy_pid_file and legacy_pid_file.exists():
        try:
            pid_txt = legacy_pid_file.read_text(encoding="utf-8", errors="ignore").strip()
            if pid_txt.isdigit():
                pid = int(pid_txt)
                if pid > 0 and pid != os.getpid():
                    if os.name == "nt":
                        subprocess.run(
                            ["taskkill", "/PID", str(pid), "/T", "/F"],
                            capture_output=True,
                            timeout=15,
                            check=False,
                        )
                    else:
                        try:
                            os.kill(pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                    _log(f"[handoff] Terminated legacy runner PID={pid}.", log_fn)
        except Exception as exc:
            _log(f"[handoff] warn reading/killing legacy pid file: {exc}", log_fn)

    # 3. Release legacy Colab GPU session (strictly single-session stop so new GPU stays untouched!)
    if legacy_session:
        try:
            active = {s["session"] for s in list_colab_sessions()}
        except Exception:
            active = {legacy_session}
        if legacy_session in active:
            stop_single_session(legacy_session)
            _log(f"[handoff] Legacy Colab session '{legacy_session}' stopped & billing released.", log_fn)
        else:
            _log(f"[handoff] Legacy Colab session '{legacy_session}' was already stopped.", log_fn)

    # 4. Log current Colab usage for transparent CU billing visibility
    try:
        u = _run_colab(["usage"], capture=True, check=False, timeout=30)
        for ln in (u.stdout or "").splitlines():
            if any(k in ln for k in ("Current balance", "Usage rate", "Active assignments")):
                _log(f"[colab usage] {ln.strip()}", log_fn)
    except Exception:
        pass


def parse_gpu_chain(gpu_chain: str) -> list[str]:
    out: list[str] = []
    for raw in gpu_chain.split(","):
        tok = raw.strip()
        if not tok:
            continue
        key = normalize_gpu_key(tok)
        if key not in out:
            out.append(key)
    return out or ["G4", "A100-80GB", "A100-40GB"]


def parse_hot_windows(spec: str) -> list[tuple[int, int]]:
    """Parse comma-separated hour windows like '2-4,6-8' into [(start_hour, end_hour), ...].

    '2-4' means 02:00 <= local_time < 04:00 (hours 2 and 3).
    A single hour like '2' means 02:00 <= local_time < 03:00.
    """
    windows: list[tuple[int, int]] = []
    for raw in (spec or "").split(","):
        tok = raw.strip()
        if not tok:
            continue
        if "-" in tok:
            a_s, b_s = tok.split("-", 1)
            a, b = int(a_s.strip()) % 24, int(b_s.strip()) % 24
            if a == b:
                windows.append((a, (a + 1) % 24))
            else:
                windows.append((a, b))
        else:
            h = int(tok) % 24
            windows.append((h, (h + 1) % 24))
    return windows


def is_in_hot_window(hour: int, windows: list[tuple[int, int]]) -> bool:
    h = hour % 24
    for start_h, end_h in windows:
        if start_h < end_h:
            if start_h <= h < end_h:
                return True
        else:
            # Wrap past midnight (e.g., 23-1 => 23, 0)
            if h >= start_h or h < end_h:
                return True
    return False


def compute_retry_delay(
    now: datetime,
    *,
    normal_interval: int = 600,
    hot_interval: int = 90,
    hot_windows: list[tuple[int, int]] | None = None,
    rate_limited: bool = False,
) -> tuple[int, str]:
    """Return (sleep_seconds, reason_label) based on local time windows and HTTP 429 status."""
    wins = hot_windows if hot_windows is not None else [(2, 4), (6, 8)]
    in_hot = bool(wins) and is_in_hot_window(now.hour, wins)
    if in_hot:
        base = max(15, int(hot_interval))
        if rate_limited:
            return max(base * 2, 180), "hot_window+429_backoff"
        return base, "hot_window"

    base = max(15, int(normal_interval))
    if rate_limited:
        return max(base, 600), "normal+429_backoff"

    # If a hot window starts before `now + base`, wake right at the hot-window boundary
    if wins:
        target_end = now + timedelta(seconds=base)
        for start_h, _ in wins:
            cand = now.replace(hour=start_h, minute=0, second=0, microsecond=0)
            if cand <= now:
                cand += timedelta(days=1)
            if cand < target_end:
                delta_s = max(max(15, int(hot_interval)), int((cand - now).total_seconds()))
                if delta_s < base:
                    return delta_s, f"normal->hot_wakeup({start_h:02d}:00)"

    return base, "normal"


def run_gpu_sniper(
    db: ProjectDB,
    workspace_dir: Path,
    *,
    gpu_chain: list[str] | None = None,
    mode: Literal["parallel", "handoff"] = "parallel",
    session_prefix: str = "rpgvoice-snipe",
    legacy_session: str = "rpgvoice-full-1",
    legacy_task_name: str = "RPGV_Detached_Synth",
    tier_filter: str = "all",
    scene_filter: str = "all",
    require_locked_voice: bool = True,
    probe_timeout: int = 90,
    retry_interval: int = 600,
    hot_interval: int = 90,
    hot_windows: str = "2-4,6-8",
    per_card_pause: int = 5,
    order: Literal["asc", "desc"] = "desc",
    chunk_size_override: int = 0,
    concurrency_override: int = 0,
    ffmpeg_workers_override: int = 0,
    audio_quality: Literal["balanced", "high"] = "balanced",
    max_cycles: int = 0,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Continuously hunt GPUs in priority order (`G4 -> A100-80GB -> A100-40GB`) and run loopback synthesis.

    Guarantees single-session GPU cleanup on exit/failure without disturbing any sibling GPU worker.
    """
    chain = [normalize_gpu_key(g) for g in (gpu_chain or ["G4", "A100-80GB", "A100-40GB"])]
    parsed_hot_windows = parse_hot_windows(hot_windows)
    stop_flag = workspace_dir / (
        "stop_sniper.flag" if session_prefix == "rpgvoice-snipe" else f"stop_{session_prefix}.flag"
    )
    handoff_flag = workspace_dir / "handoff_stop_l4.flag"
    legacy_pid_file = workspace_dir / "detached_synth.pid"

    stop_requested = False

    def _on_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        _log(f"[signal] Received signal {signum}; will stop gracefully & release sniped GPU.", log_fn)

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None
    try:
        signal.signal(signal.SIGINT, _on_signal)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, _on_signal)
    except ValueError:
        # Not main thread (e.g. unit test)
        pass

    def _should_stop() -> bool:
        return stop_requested or stop_flag.exists()

    cycle = 0
    total_succeeded = 0
    total_failed = 0
    sessions_grabbed = 0
    legacy_stopped = False

    _log(
        f"=== GPU Sniper started | chain={' -> '.join(chain)} | mode={mode} | "
        f"probe_timeout={probe_timeout}s | normal_retry={retry_interval}s | "
        f"hot_retry={hot_interval}s (windows={hot_windows or 'none'}) ===",
        log_fn,
    )
    _log(
        f"Live controls: create '{handoff_flag.name}' to stop legacy L4 after handoff, "
        f"or '{stop_flag.name}' to stop sniper cleanly.",
        log_fn,
    )

    try:
        while not _should_stop():
            pending_cnt = _count_pending_groups(
                db,
                tier_filter=tier_filter,
                scene_filter=scene_filter,
                require_locked_voice=require_locked_voice,
            )
            if pending_cnt == 0:
                _log("[done] 0 pending synthesis groups remain! Sniper exiting cleanly.", log_fn)
                break

            cycle += 1
            if max_cycles > 0 and cycle > max_cycles:
                _log(f"[stop] Reached max_cycles={max_cycles}; exiting.", log_fn)
                break

            # Inspect currently active Colab sessions (Pro allows 1 per GPU model)
            active_sessions = []
            try:
                active_sessions = list_colab_sessions()
            except Exception as exc:
                _log(f"[warn] Could not list colab sessions: {exc}", log_fn)

            active_by_name = {s["session"]: s for s in active_sessions}
            active_hw = {s["hardware"] for s in active_sessions}
            active_summary = ", ".join(f"{s['session']}({s['hardware']}/{s['shape']})" for s in active_sessions) or "none"
            _log(
                f"--- Snipe cycle #{cycle} | pending_groups={pending_cnt} | active_sessions=[{active_summary}] ---",
                log_fn,
            )

            grabbed_state = None
            grabbed_gpu = ""
            grabbed_session = ""
            grabbed_state_path: Path | None = None
            rate_limited = False

            # Prioritize adopting any already-live session belonging to this sniper before probing new GPUs
            ordered_chain = sorted(
                chain,
                key=lambda gk: (
                    0
                    if (
                        f"{session_prefix}-{gk.lower().replace('_', '-')}" in active_by_name
                        and active_by_name[f"{session_prefix}-{gk.lower().replace('_', '-')}"]["hardware"]
                        == str(get_gpu_profile(gk)["colab_gpu"]).upper()
                    )
                    else 1
                ),
            )

            for idx, gpu_key in enumerate(ordered_chain):
                if _should_stop():
                    break
                prof = get_gpu_profile(gpu_key)
                colab_hw = str(prof["colab_gpu"]).upper()
                sess_name = f"{session_prefix}-{gpu_key.lower().replace('_', '-')}"
                adopt_existing = sess_name in active_by_name and active_by_name[sess_name]["hardware"] == colab_hw

                # Pro tier: max 1 instance per hardware model (unless adopting our own live session)
                if colab_hw in active_hw and not adopt_existing:
                    _log(
                        f"  [skip] {gpu_key}: hardware '{colab_hw}' already has an active Colab session.",
                        log_fn,
                    )
                    continue

                st_path = session_state_path(sess_name)
                eff_probe_to = min(int(prof["new_timeout"]), max(30, int(probe_timeout)))
                hm_tag = " --high-mem" if prof["high_mem"] else ""

                if adopt_existing:
                    # Fast zero-reload warm adopt: if server.log exists on VM and we already have a saved api_key,
                    # skip both install_server.py AND start_tts_server.py (0s model reload!).
                    warm_st = load_cloud_state(st_path)
                    if warm_st and warm_st.session == sess_name and warm_st.api_key:
                        try:
                            entries = _colab_ls_retry(sess_name, "/tmp/tts_work", retries=2)
                            if "server.log" in entries:
                                grabbed_state = warm_st
                                grabbed_gpu = gpu_key
                                grabbed_session = sess_name
                                grabbed_state_path = st_path
                                sessions_grabbed += 1
                                _log(
                                    f"  [warm-adopt] Reusing live {gpu_key} session '{sess_name}' & warm VRAM model "
                                    f"(0s reload, batch={prof['max_batch']})!",
                                    log_fn,
                                )
                                break
                        except Exception:
                            pass
                    _log(
                        f"  [adopt] Reusing already-live {gpu_key} session '{sess_name}' (batch={prof['max_batch']})...",
                        log_fn,
                    )
                else:
                    _log(
                        f"  [probe {idx + 1}/{len(chain)}] Trying {gpu_key} (`--gpu {colab_hw}{hm_tag}`, "
                        f"session={sess_name}, timeout={eff_probe_to}s, batch={prof['max_batch']})...",
                        log_fn,
                    )
                try:
                    st = start_gpu_server(
                        mode="synth",
                        gpu=gpu_key,
                        session=sess_name,
                        max_batch_size=int(prof["max_batch"]),
                        new_timeout=eff_probe_to,
                        high_mem=bool(prof["high_mem"]),
                        reuse_session=adopt_existing,
                        transport="loopback",
                        state_path=st_path,
                    )
                    grabbed_state = st
                    grabbed_gpu = gpu_key
                    grabbed_session = sess_name
                    grabbed_state_path = st_path
                    sessions_grabbed += 1
                    _log(
                        f"  [SUCCESS] Grabbed {gpu_key} on session '{sess_name}'! "
                        f"Irodori-TTS-Server (v5-Small-MF, batch={prof['max_batch']}) ready on 127.0.0.1:8088.",
                        log_fn,
                    )
                    break
                except ColabRateLimitError as exc:
                    rate_limited = True
                    _log(f"  [429] {gpu_key} rate-limited: {exc}", log_fn)
                    break
                except ColabFastFailError as exc:
                    _log(f"  [miss] {gpu_key} fast-failed (no VM created, instant fallback): {exc}", log_fn)
                except subprocess.TimeoutExpired:
                    _log(f"  [miss] {gpu_key} timed out after {eff_probe_to}s; releasing partial slot.", log_fn)
                    _run_colab(["stop", "-s", sess_name], check=False, timeout=30)
                except Exception as exc:
                    _log(f"  [miss] {gpu_key} failed ({type(exc).__name__}: {exc}); cleaning up slot.", log_fn)
                    stop_single_session(sess_name, state_path=st_path)

                if idx + 1 < len(chain) and not _should_stop():
                    time.sleep(max(1, per_card_pause))

            if grabbed_state is None:
                if _should_stop():
                    break
                sleep_s, sleep_reason = compute_retry_delay(
                    datetime.now(),
                    normal_interval=retry_interval,
                    hot_interval=hot_interval,
                    hot_windows=parsed_hot_windows,
                    rate_limited=rate_limited,
                )
                _log(
                    f"[wait] No GPU grabbed in cycle #{cycle} ({sleep_reason}); "
                    f"retrying in {sleep_s}s ({sleep_s / 60.0:.1f}m)...",
                    log_fn,
                )
                for _ in range(sleep_s):
                    if _should_stop():
                        break
                    time.sleep(1.0)
                continue

            # Grabbed a high-tier GPU! Run loopback chunked synthesis in reverse order (`desc`)
            prof = get_gpu_profile(grabbed_gpu)
            eff_chunk = chunk_size_override if chunk_size_override > 0 else int(prof["chunk_size"])
            eff_conc = concurrency_override if concurrency_override > 0 else int(prof["synth_concurrency"])
            eff_ff = ffmpeg_workers_override if ffmpeg_workers_override > 0 else int(prof["ffmpeg_workers"])
            eff_dl = int(prof.get("dl_workers", 6))
            eff_micro = int(prof.get("micro_part_lines", 120))
            eff_ports = list(grabbed_state.ports or [8088])

            _log(
                f"=== Launching loopback synthesis on '{grabbed_session}' ({grabbed_gpu}) | "
                f"mode={mode} order={order} chunk={eff_chunk} conc={eff_conc} ffmpeg={eff_ff} "
                f"ports={eff_ports} dl={eff_dl} micro={eff_micro} audio={audio_quality} ===",
                log_fn,
            )

            def _do_handoff_if_needed(chunk_meta: dict[str, Any]) -> None:
                nonlocal legacy_stopped
                if legacy_stopped:
                    return
                if mode == "handoff" or handoff_flag.exists():
                    legacy_stopped = True
                    _log(
                        f"[handoff] First healthy chunk confirmed on {grabbed_gpu} "
                        f"(ok={chunk_meta.get('ok')}, gpu={chunk_meta.get('gpu_rate')}/s, "
                        f"wall={chunk_meta.get('wall_rate')}/s). Releasing legacy L4...",
                        log_fn,
                    )
                    graceful_stop_legacy_worker(
                        legacy_session=legacy_session,
                        legacy_task_name=legacy_task_name,
                        legacy_pid_file=legacy_pid_file,
                        log_fn=log_fn,
                    )
                    if handoff_flag.exists():
                        handoff_flag.unlink(missing_ok=True)

            def _on_chunk(_idx: int, chunk_meta: dict[str, Any]) -> None:
                # Allow live switch from parallel -> handoff anytime by touching handoff_stop_l4.flag
                if not legacy_stopped and handoff_flag.exists() and int(chunk_meta.get("ok") or 0) > 0:
                    _do_handoff_if_needed(chunk_meta)

            def _prog(done: int, total: int, msg: str) -> None:
                pct = (done * 100.0 / total) if total > 0 else 100.0
                _log(f"  [{done}/{total}] ({pct:.2f}%) {msg}", log_fn)

            try:
                res = run_remote_chunked_synthesis(
                    db,
                    workspace_dir,
                    session=grabbed_session,
                    api_key=grabbed_state.api_key,
                    tier_filter=tier_filter,
                    scene_filter=scene_filter,
                    require_locked_voice=require_locked_voice,
                    chunk_size=eff_chunk,
                    concurrency=eff_conc,
                    ffmpeg_workers=eff_ff,
                    tts_ports=eff_ports,
                    audio_quality=audio_quality,
                    dl_workers=eff_dl,
                    micro_part_lines=eff_micro,
                    model_label=grabbed_state.checkpoint or "v5-Small-MF",
                    gpu_label=grabbed_gpu,
                    order=order,
                    live_refresh=True,
                    on_progress=_prog,
                    on_first_chunk_done=_do_handoff_if_needed,
                    on_chunk_done=_on_chunk,
                    stop_check=_should_stop,
                )
                total_succeeded += int(res.get("succeeded") or 0)
                total_failed += int(res.get("failed") or 0)
                _log(
                    f"[ok] Synthesis session on '{grabbed_session}' ({grabbed_gpu}) finished: "
                    f"{json.dumps(res, ensure_ascii=False)}",
                    log_fn,
                )
            except Exception as exc:
                _log(
                    f"[warn] Session '{grabbed_session}' ({grabbed_gpu}) interrupted ({type(exc).__name__}: {exc}). "
                    f"Will release VM and re-enter snipe loop if work remains.",
                    log_fn,
                )
            finally:
                _log(f"=== Guaranteed cleanup for sniped GPU '{grabbed_session}' ({grabbed_gpu}) ===", log_fn)
                stop_single_session(grabbed_session, state_path=grabbed_state_path)
                try:
                    u = _run_colab(["usage"], capture=True, check=False, timeout=30)
                    for ln in (u.stdout or "").splitlines():
                        if any(k in ln for k in ("Current balance", "Usage rate", "Active assignments")):
                            _log(f"[colab usage] {ln.strip()}", log_fn)
                except Exception:
                    pass

            if not _should_stop():
                rem = _count_pending_groups(
                    db,
                    tier_filter=tier_filter,
                    scene_filter=scene_filter,
                    require_locked_voice=require_locked_voice,
                )
                if rem == 0:
                    _log("[done] All pending groups are now completed! Exiting sniper.", log_fn)
                    break
                _log(f"[resume] {rem} pending groups remain; re-entering snipe loop in 20s...", log_fn)
                for _ in range(20):
                    if _should_stop():
                        break
                    time.sleep(1.0)
    finally:
        if stop_flag.exists():
            stop_flag.unlink(missing_ok=True)
        try:
            signal.signal(signal.SIGINT, prev_sigint)
            if prev_sigterm is not None and hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, prev_sigterm)
        except ValueError:
            pass

    return {
        "cycles": cycle,
        "sessions_grabbed": sessions_grabbed,
        "succeeded": total_succeeded,
        "failed": total_failed,
        "legacy_stopped": legacy_stopped,
        "stopped_by_user": stop_requested,
    }
