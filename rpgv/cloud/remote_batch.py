"""Chunked remote-loopback batch synthesis over Colab (`colab upload` + `colab exec` + `colab download`).

Eliminates per-line HTTP tunnel overhead (Cloudflare 429s & single-threaded SSH proxy-mode bottlenecks)
by driving Irodori-TTS-Server over 127.0.0.1 loopback inside the Colab GPU VM at full dynamic batch_size,
running ffmpeg Ogg post-processing on Colab's multi-core CPU, and transferring compressed `.tar` chunks.
"""

from __future__ import annotations

import json
import secrets
import sqlite3
import sys
import tarfile
import tempfile
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Literal

import httpx

from rpgv.cloud.colab_ctl import _exec_with_retry, _run_colab
from rpgv.config import COLAB_DIR
from rpgv.db import ProjectDB


def _parse_chunk_result(stdout: str, stderr: str = "") -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("RPGV_CHUNK_RESULT="):
            return json.loads(line.split("=", 1)[1])
    err_tail = ("\n--- STDERR ---\n" + "\n".join(stderr.splitlines()[-20:])) if stderr.strip() else ""
    raise RuntimeError(
        "Failed to find RPGV_CHUNK_RESULT in Colab chunk output. Tail:\n"
        + "\n".join(stdout.splitlines()[-25:])
        + err_tail
    )


def _colab_xfer_retry(args: list[str], *, timeout: int = 180, retries: int = 5) -> None:
    last_exc: Exception | None = None
    for att in range(1, retries + 1):
        try:
            _run_colab(args, check=True, timeout=timeout)
            return
        except Exception as exc:
            last_exc = exc
            if att < retries:
                time.sleep(min(15.0, 2.5 * att))
    assert last_exc is not None
    raise last_exc


def _colab_ls_retry(session: str, remote_dir: str = "/tmp/tts_work", *, retries: int = 5) -> set[str]:
    """Stateless HTTPS-REST directory listing on Colab VM (immune to Jupyter WebSocket drops)."""
    last_exc: Exception | None = None
    for att in range(1, retries + 1):
        try:
            res = _run_colab(["ls", "-s", session, remote_dir], capture=True, check=True, timeout=30)
            names: set[str] = set()
            for raw in (res.stdout or "").splitlines():
                ln = raw.strip()
                if not ln or ln.startswith("[colab]"):
                    continue
                names.add(ln.rstrip("/"))
            return names
        except Exception as exc:
            last_exc = exc
            if att < retries:
                time.sleep(min(12.0, 2.0 * att))
    assert last_exc is not None
    raise last_exc


def _ensure_remote_chunk_daemon(session: str, td: Path) -> None:
    """Upload remote_synth_chunk.py and launch it once as a background daemon on Colab.

    After this 1-second spawn, all chunks run over 100% stateless HTTPS REST (upload/ls/download)
    with ZERO `colab exec` / Jupyter WebSocket calls per chunk.
    """
    chunk_script = COLAB_DIR / "remote_synth_chunk.py"
    _colab_xfer_retry(["upload", "-s", session, str(chunk_script), "/tmp/tts_work/remote_synth_chunk.py"], timeout=60)

    launcher = td / "spawn_chunk_daemon.py"
    launcher.write_text(
        "import subprocess, sys, time\n"
        "from pathlib import Path\n"
        "w = Path('/tmp/tts_work')\n"
        "w.mkdir(parents=True, exist_ok=True)\n"
        "subprocess.run(['pkill', '-f', 'remote_synth_chunk.py'], check=False)\n"
        "time.sleep(0.5)\n"
        "(w / 'worker_alive.json').unlink(missing_ok=True)\n"
        "(w / 'chunk_go.json').unlink(missing_ok=True)\n"
        "logf = (w / 'worker.log').open('wb')\n"
        "subprocess.Popen([sys.executable, '/tmp/tts_work/remote_synth_chunk.py', '--daemon'], stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)\n"
        "for _ in range(30):\n"
        "    if (w / 'worker_alive.json').exists():\n"
        "        print('RPGV_DAEMON_OK', flush=True)\n"
        "        break\n"
        "    time.sleep(0.3)\n"
        "else:\n"
        "    raise RuntimeError('remote_synth_chunk daemon failed to write worker_alive.json')\n",
        encoding="utf-8",
    )
    _exec_with_retry(session, launcher, exec_timeout=35, wall_timeout=60, capture=True, max_retries=2)
    launcher.unlink(missing_ok=True)


def _fire_kernel_keepalive(session: str) -> None:
    """Fire-and-forget 1-second Jupyter kernel touch so Colab's ~60-90m idle reaper never terminates
    an active L4/A100/G4 whose work runs outside the kernel via our stateless REST daemon."""
    def _ping() -> None:
        try:
            _run_colab(
                ["exec", "-s", session, "--timeout", "15"],
                input_text="_rpgv_keepalive = 1\n",
                capture=True,
                check=False,
                timeout=25,
            )
        except Exception:
            pass

    threading.Thread(target=_ping, daemon=True).start()


def _wait_remote_chunk_done(
    session: str,
    job_id: str,
    td: Path,
    *,
    timeout_sec: int = 900,
    poll_sec: float = 3.5,
    progress_label: str = "",
    on_live_progress: Callable[[str], None] | None = None,
    on_micro_part_ready: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Poll /tmp/tts_work via stateless HTTPS REST until chunk_done_<job_id>.json appears.

    Dispatches any newly completed `stream_<job_id>_m*.tar` micro-parts to `on_micro_part_ready`
    immediately while Colab GPU is still synthesizing, eliminating post-chunk download stalls.
    """
    done_name = f"chunk_done_{job_id}.json"
    err_name = f"chunk_err_{job_id}.json"
    micro_prefix = f"stream_{job_id}_m"
    dispatched_micros: set[str] = set()
    deadline = time.monotonic() + max(120, int(timeout_sec))
    consecutive_ls_err = 0
    last_prog_fetch = 0.0
    last_prog_key: tuple[int, int] | None = None

    while time.monotonic() < deadline:
        try:
            entries = _colab_ls_retry(session, "/tmp/tts_work", retries=3)
            consecutive_ls_err = 0
        except Exception as exc:
            consecutive_ls_err += 1
            if consecutive_ls_err >= 5:
                raise RuntimeError(f"Colab REST ls failed 5 consecutive times on '{session}': {exc}") from exc
            time.sleep(poll_sec)
            continue

        # Immediately stream-download any completed micro-part tars while GPU keeps working!
        if on_micro_part_ready is not None:
            new_micros = sorted(
                name for name in entries
                if name.startswith(micro_prefix) and name.endswith(".tar") and name not in dispatched_micros
            )
            for mname in new_micros:
                dispatched_micros.add(mname)
                on_micro_part_ready(mname)

        if done_name in entries:
            local_done = td / done_name
            local_done.unlink(missing_ok=True)
            _colab_xfer_retry(["download", "-s", session, f"/tmp/tts_work/{done_name}", str(local_done)], timeout=60)
            data = json.loads(local_done.read_text(encoding="utf-8"))
            local_done.unlink(missing_ok=True)
            return data

        if err_name in entries:
            local_err = td / err_name
            local_err.unlink(missing_ok=True)
            _colab_xfer_retry(["download", "-s", session, f"/tmp/tts_work/{err_name}", str(local_err)], timeout=60)
            err_data = json.loads(local_err.read_text(encoding="utf-8"))
            local_err.unlink(missing_ok=True)
            raise RuntimeError(f"Remote chunk daemon error on '{session}': {err_data.get('error', err_data)}")

        # Pull tiny ~150B worker_progress.json every ~15s so local log always shows live synthesis progress!
        now_m = time.monotonic()
        if "worker_progress.json" in entries and (now_m - last_prog_fetch) >= 15.0:
            last_prog_fetch = now_m
            prog_local = td / "worker_progress.json"
            try:
                _run_colab(
                    ["download", "-s", session, "/tmp/tts_work/worker_progress.json", str(prog_local)],
                    capture=True,
                    check=True,
                    timeout=20,
                )
                p = json.loads(prog_local.read_text(encoding="utf-8"))
                prog_local.unlink(missing_ok=True)
                if str(p.get("job_id") or "") == job_id:
                    done_n = int(p.get("done") or 0)
                    tot_n = max(1, int(p.get("total") or 1))
                    key = (done_n, int(p.get("elapsed_s") or 0))
                    if key != last_prog_key:
                        last_prog_key = key
                        micros_tag = f" streamed={len(dispatched_micros)}" if dispatched_micros else ""
                        msg = (
                            f"    [live {progress_label}] {done_n}/{tot_n} ({done_n * 100.0 / tot_n:.1f}%) "
                            f"ok={p.get('ok', 0)} fail={p.get('fail', 0)} "
                            f"rate={p.get('rate', 0)}/s{micros_tag} elapsed={p.get('elapsed_s', 0)}s"
                        )
                        if on_live_progress:
                            on_live_progress(msg)
                        else:
                            print(msg, file=sys.stderr, flush=True)
            except Exception:
                pass

        time.sleep(poll_sec)

    raise TimeoutError(f"Timed out after {timeout_sec}s waiting for '{done_name}' on Colab session '{session}'.")


_SESSION_CACHE_LOCK = threading.Lock()


def _load_colab_session_endpoint(session: str) -> tuple[str, str] | None:
    """Read Colab runtime proxy (url, token) from ~/.config/colab-cli/sessions.json for raw binary /files/ streaming."""
    sess_file = Path.home() / ".config" / "colab-cli" / "sessions.json"
    if not sess_file.exists():
        return None
    try:
        data = json.loads(sess_file.read_text(encoding="utf-8"))
        ent = data.get(session)
        if isinstance(ent, dict) and ent.get("url") and ent.get("token"):
            return str(ent["url"]).rstrip("/"), str(ent["token"])
    except Exception:
        pass
    return None


def _make_persistent_dl_client(max_workers: int = 8) -> httpx.Client:
    """Create a persistent TLS-reusing httpx.Client pool shared across all part downloads."""
    kwargs: dict[str, Any] = {
        "limits": httpx.Limits(
            max_connections=max(16, max_workers * 2),
            max_keepalive_connections=max(12, max_workers),
            keepalive_expiry=120.0,
        ),
        "timeout": httpx.Timeout(connect=15.0, read=45.0, write=15.0, pool=25.0),
        "follow_redirects": True,
    }
    try:
        return httpx.Client(**kwargs)
    except httpx.InvalidURL as exc:
        print(
            f"[warn] httpx download client failed parsing proxy env ({exc}); falling back to trust_env=False",
            file=sys.stderr,
            flush=True,
        )
        return httpx.Client(trust_env=False, **kwargs)


def _download_part_direct_or_cli(
    session: str,
    remote_name: str,
    dst: Path,
    *,
    http_client: httpx.Client | None = None,
) -> Path:
    """Stream a binary part directly from Jupyter `/files/` using a persistent TLS connection pool
    (zero Base64 +33% bloat, zero per-part TLS handshake), falling back to `colab download` if unavailable."""
    remote_rel = f"tmp/tts_work/{remote_name}"
    refreshed_once = False
    owned_client = http_client is None
    cli = http_client or _make_persistent_dl_client(4)

    try:
        for att in range(1, 5):
            ep = _load_colab_session_endpoint(session)
            if ep is None:
                break
            base_url, token = ep
            url = f"{base_url}/files/{remote_rel}"
            tmp_dst = dst.with_suffix(dst.suffix + ".dl")
            try:
                with cli.stream("GET", url, params={"authuser": "0", "colab-runtime-proxy-token": token}) as resp:
                    if resp.status_code in (401, 403) and not refreshed_once:
                        refreshed_once = True
                        with _SESSION_CACHE_LOCK:
                            _run_colab(["status", "-s", session], capture=True, check=False, timeout=20)
                        continue
                    if resp.status_code != 200:
                        raise RuntimeError(f"HTTP {resp.status_code}")
                    expected_len: int | None = None
                    cl_raw = resp.headers.get("Content-Length") or resp.headers.get("content-length")
                    if cl_raw and cl_raw.strip().isdigit():
                        expected_len = int(cl_raw.strip())
                    written = 0
                    with tmp_dst.open("wb") as out_f:
                        for chunk in resp.iter_bytes(chunk_size=131072):
                            if chunk:
                                out_f.write(chunk)
                                written += len(chunk)
                    if expected_len is not None and written != expected_len:
                        raise RuntimeError(f"Truncated download for {remote_name}: got {written}/{expected_len} bytes")
                if tmp_dst.exists() and tmp_dst.stat().st_size > 0:
                    tmp_dst.replace(dst)
                    return dst
                raise RuntimeError("empty body")
            except Exception:
                tmp_dst.unlink(missing_ok=True)
                if att < 4:
                    time.sleep(min(8.0, 1.5 * att))
    finally:
        if owned_client:
            cli.close()

    # Fallback to standard colab CLI download
    if dst.exists():
        dst.unlink(missing_ok=True)
    _colab_xfer_retry(
        ["download", "-s", session, f"/tmp/tts_work/{remote_name}", str(dst)],
        timeout=90,
        retries=5,
    )
    return dst


def _norm_resolved_path(p: Path) -> Path:
    s = str(p.resolve())
    if s.startswith("\\\\?\\UNC\\") or s.startswith("//?/UNC/"):
        s = "\\\\" + s[8:]
    elif s.startswith("\\\\?\\") or s.startswith("//?/"):
        s = s[4:]
    return Path(s)


def _extract_tar_to_audio_root(
    local_tar: Path,
    audio_root: Path,
    session: str,
    *,
    require_results: bool = True,
) -> list[dict[str, Any]]:
    audio_root_resolved = _norm_resolved_path(audio_root)
    chunk_results: list[dict[str, Any]] = []
    with tarfile.open(local_tar, "r") as tf:
        try:
            res_info = tf.getmember("results.json")
        except KeyError as exc:
            if require_results:
                raise RuntimeError(f"Downloaded archive {local_tar.name} is missing results.json") from exc
            res_info = None
        if res_info is not None:
            res_member = tf.extractfile(res_info)
            if res_member is None:
                raise RuntimeError(f"Downloaded archive {local_tar.name} has unreadable results.json")
            chunk_results = json.loads(res_member.read().decode("utf-8"))
            if not isinstance(chunk_results, list):
                raise RuntimeError(f"Downloaded archive {local_tar.name} results.json is not a list")
        for m in tf.getmembers():
            if m.name == "results.json" or m.isdir():
                continue
            if not m.isfile() or m.issym() or m.islnk():
                raise ValueError(f"Unsafe tar member type in {local_tar.name}: {m.name!r}")
            rel = Path(m.name)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Unsafe tar member path in {local_tar.name}: {m.name!r}")
            dst = _norm_resolved_path(audio_root_resolved / rel)
            if not dst.is_relative_to(audio_root_resolved):
                raise ValueError(f"Tar member escapes audio_root in {local_tar.name}: {m.name!r}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            src_f = tf.extractfile(m)
            if src_f is not None:
                tmp_dst = dst.with_name(f"{dst.stem}.{session}.ogg.tmp")
                try:
                    tmp_dst.write_bytes(src_f.read())
                    tmp_dst.replace(dst)
                finally:
                    tmp_dst.unlink(missing_ok=True)
    return chunk_results


def _download_and_extract_micro_tar(
    session: str,
    remote_name: str,
    td: Path,
    audio_root: Path,
    http_client: httpx.Client | None = None,
) -> tuple[list[dict[str, Any]], float, int]:
    """Download and atomically extract a single streaming micro-part tar (`stream_<job>_mNNN.tar`)."""
    t0 = time.monotonic()
    local_tar = td / remote_name
    if local_tar.exists():
        local_tar.unlink(missing_ok=True)
    _download_part_direct_or_cli(session, remote_name, local_tar, http_client=http_client)
    sz_bytes = local_tar.stat().st_size if local_tar.exists() else 0
    res_list = _extract_tar_to_audio_root(local_tar, audio_root, session)
    local_tar.unlink(missing_ok=True)
    return res_list, max(0.05, time.monotonic() - t0), sz_bytes


def _download_chunk_tar(
    session: str,
    summary: dict[str, Any],
    td: Path,
    local_tar: Path,
    *,
    dl_workers: int = 8,
    http_client: httpx.Client | None = None,
) -> float:
    """Download chunk_out.tar via parallel raw binary `/files/` parts using persistent TLS pool."""
    if local_tar.exists():
        local_tar.unlink(missing_ok=True)
    t_dl = time.monotonic()
    parts = [str(p) for p in (summary.get("parts") or []) if str(p)]
    if not parts:
        _colab_xfer_retry(["download", "-s", session, "/tmp/tts_work/chunk_out.tar", str(local_tar)], timeout=300)
        return max(0.1, time.monotonic() - t_dl)

    def _dl_part(pname: str) -> Path:
        dst = td / pname
        if dst.exists():
            dst.unlink(missing_ok=True)
        return _download_part_direct_or_cli(session, pname, dst, http_client=http_client)

    with ThreadPoolExecutor(max_workers=max(1, min(dl_workers, len(parts)))) as ex:
        part_files = list(ex.map(_dl_part, parts))

    with local_tar.open("wb") as out_f:
        for pf in part_files:
            out_f.write(pf.read_bytes())
            pf.unlink(missing_ok=True)

    dl_s = max(0.1, time.monotonic() - t_dl)
    kb = local_tar.stat().st_size // 1024
    print(f"    [download] {len(parts)} parts ({kb} KB) via raw /files/ in {dl_s:.1f}s ({kb / dl_s:.0f} KB/s)", file=sys.stderr, flush=True)
    return dl_s


def _download_and_extract_chunk(
    session: str,
    summary: dict[str, Any],
    td: Path,
    audio_root: Path,
    job_id: str,
    *,
    dl_workers: int = 8,
    http_client: httpx.Client | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Download & atomically extract a completed non-streaming chunk's Oggs."""
    local_tar = td / f"chunk_out_{job_id}.tar"
    dl_s = _download_chunk_tar(session, summary, td, local_tar, dl_workers=dl_workers, http_client=http_client)
    chunk_results = _extract_tar_to_audio_root(local_tar, audio_root, session)
    local_tar.unlink(missing_ok=True)
    return chunk_results, dl_s


def _filter_still_pending(
    db: ProjectDB,
    candidates: list[dict[str, Any]],
    *,
    exclude_worker_id: str | None = None,
) -> list[dict[str, Any]]:
    """Drop any dedup_key already marked 'done' or actively leased by another concurrent GPU worker."""
    if not candidates:
        return []
    keys = [str(g["dedup_key"]) for g in candidates]
    skip_keys: set[str] = set()
    # SQLite variable limit safety (batches of 500)
    for i in range(0, len(keys), 500):
        batch = keys[i : i + 500]
        ph = ",".join("?" for _ in batch)
        rows = db.conn.execute(
            f"SELECT DISTINCT dedup_key FROM lines WHERE dedup_key IN ({ph}) AND status = 'done'",
            batch,
        ).fetchall()
        for r in rows:
            skip_keys.add(str(r[0]))
        try:
            if exclude_worker_id:
                lease_rows = db.conn.execute(
                    f"SELECT dedup_key FROM synth_leases WHERE dedup_key IN ({ph}) "
                    "AND worker_id != ? AND expires_at > datetime('now')",
                    [*batch, exclude_worker_id],
                ).fetchall()
            else:
                lease_rows = db.conn.execute(
                    f"SELECT dedup_key FROM synth_leases WHERE dedup_key IN ({ph}) AND expires_at > datetime('now')",
                    batch,
                ).fetchall()
            for r in lease_rows:
                skip_keys.add(str(r[0]))
        except sqlite3.OperationalError:
            pass
    if not skip_keys:
        return candidates
    return [g for g in candidates if str(g["dedup_key"]) not in skip_keys]


def run_remote_chunked_synthesis(
    db: ProjectDB,
    workspace_dir: Path,
    *,
    session: str,
    api_key: str,
    tier_filter: str = "all",
    scene_filter: str = "all",
    require_locked_voice: bool = True,
    limit: int | None = None,
    chunk_size: int = 500,
    concurrency: int = 24,
    ffmpeg_workers: int = 8,
    tts_ports: list[int] | None = None,
    audio_quality: Literal["balanced", "high"] = "balanced",
    dl_workers: int = 6,
    micro_part_lines: int = 120,
    model_label: str = "v5-Small-MF",
    gpu_label: str = "L4",
    order: Literal["asc", "desc"] = "asc",
    live_refresh: bool = True,
    on_progress: Callable[[int, int, str], None] | None = None,
    on_first_chunk_done: Callable[[dict[str, Any]], None] | None = None,
    on_chunk_done: Callable[[int, dict[str, Any]], None] | None = None,
    stop_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Synthesize all pending groups in chunks directly on the Colab VM loopback, committing each chunk to SQLite.

    Supports multi-GPU concurrency: a secondary GPU uses `order='desc'` to chew from the opposite end
    of the queue while `live_refresh=True` filters out any `dedup_key` already finished by another worker.
    """
    worker_id = f"colab:{session}:{secrets.token_hex(4)}"
    groups = db.get_pending_synth_groups(
        limit=limit,
        tier_filter=tier_filter,
        scene_filter=scene_filter,
        require_locked_voice=require_locked_voice,
        exclude_leased_for=worker_id,
    )
    total = len(groups)
    if total == 0:
        return {"total": 0, "succeeded": 0, "failed": 0, "skipped_already_done": 0, "total_audio_ms": 0, "cancelled": False}

    # Sort by (speaker_id, length_bucket) so each chunk touches minimal new speakers AND packs similar lengths into dynamic batches
    groups.sort(
        key=lambda g: (
            str(g.get("speaker_id") or ""),
            len(str(g.get("tts_text") or "")) // 16,
            int(g.get("first_line_id") or 0),
        ),
        reverse=(order == "desc"),
    )

    speakers_map = {s["speaker_id"]: s for s in db.get_speakers(enabled_only=False)}
    audio_root = workspace_dir / "audio"
    audio_root.mkdir(parents=True, exist_ok=True)

    run_id = db.start_run(phase="synth", model_name=model_label, gpu_type=f"{gpu_label}-loopback")
    uploaded_speakers: set[str] = set()

    succeeded = 0
    failed = 0
    completed = 0
    skipped_done = 0
    total_audio_ms = 0
    cancelled = False
    first_chunk_hook_fired = False
    run_error: str | None = None
    t_all = time.monotonic()

    eff_chunk_size = max(1, int(chunk_size))
    chunk_wait_timeout = max(720, eff_chunk_size * 2)

    try:
        with tempfile.TemporaryDirectory(prefix="rpgv_rchunk_") as td_s:
            td = Path(td_s)

            # 0. Start stateless chunk worker daemon ONCE on the Colab VM (eliminates all per-chunk `colab exec` WebSockets!)
            _ensure_remote_chunk_daemon(session, td)

            # Shared persistent TLS connection pool + concurrent streaming micro-part download pool.
            # Downloads micro-parts WHILE the GPU is still computing, AND allows up to 2 chunks in-flight.
            eff_dl_workers = max(2, int(dl_workers))
            dl_http_client = _make_persistent_dl_client(eff_dl_workers)
            micro_dl_pool = ThreadPoolExecutor(max_workers=eff_dl_workers)
            bg_dl_pool = ThreadPoolExecutor(max_workers=2)
            pending_dls: list[tuple[Future[tuple[list[dict[str, Any]], float]], dict[str, Any]]] = []
            last_keepalive = time.monotonic()

            def _commit_completed_dl(
                fut: Future[tuple[list[dict[str, Any]], float]],
                meta: dict[str, Any],
            ) -> None:
                nonlocal succeeded, failed, completed, total_audio_ms, first_chunk_hook_fired
                chunk_results, dl_s = fut.result()
                expected_keys = set(meta.get("expected_keys") or [])
                seen_keys: set[str] = set()
                ch_ok = 0
                ch_fail = 0
                ch_ms = 0
                audio_root_resolved = _norm_resolved_path(audio_root)
                for r in chunk_results:
                    if not isinstance(r, dict) or not r.get("dedup_key"):
                        continue
                    dk = str(r["dedup_key"])
                    seen_keys.add(dk)
                    if r.get("ok"):
                        relpath = str(r.get("relpath") or "")
                        rel_p = Path(relpath)
                        if not relpath or rel_p.is_absolute() or ".." in rel_p.parts:
                            db.mark_dedup_failed(dk, f"invalid_relpath:{relpath}", worker_id=worker_id)
                            ch_fail += 1
                            continue
                        if not _norm_resolved_path(audio_root_resolved / rel_p).is_relative_to(audio_root_resolved):
                            db.mark_dedup_failed(dk, f"relpath_escape:{relpath}", worker_id=worker_id)
                            ch_fail += 1
                            continue
                        dur_ms = int(r.get("duration_ms") or 0)
                        changed = db.mark_dedup_done(dk, relpath, dur_ms, model_label, worker_id=worker_id)
                        if changed > 0:
                            ch_ok += 1
                            ch_ms += dur_ms
                    else:
                        changed = db.mark_dedup_failed(
                            dk,
                            str(r.get("error") or "remote_failed")[:500],
                            worker_id=worker_id,
                        )
                        if changed > 0:
                            ch_fail += 1

                missing_keys = sorted(expected_keys - seen_keys)
                if missing_keys:
                    print(
                        f"[warn] [{gpu_label}/{order}] chunk {meta['chunk_idx']} missing "
                        f"{len(missing_keys)}/{len(expected_keys)} expected results; releasing leases for retry",
                        file=sys.stderr,
                        flush=True,
                    )
                    db.release_synth_leases(worker_id=worker_id, dedup_keys=missing_keys)

                succeeded += ch_ok
                failed += ch_fail
                completed += len(chunk_results)
                total_audio_ms += ch_ms

                summary = meta["summary"]
                gpu_s = max(0.1, float(summary.get("elapsed_s") or meta["gpu_wall"]))
                overall_elapsed = max(0.1, time.monotonic() - t_all)
                overall_rate = completed / overall_elapsed
                remaining_est = max(0, total - completed - skipped_done)
                eta_hr = remaining_est / max(overall_rate, 0.01) / 3600.0
                skip_note = f" skip_done={skipped_done}" if skipped_done else ""
                msg = (
                    f"[{gpu_label}/{order}] chunk {meta['chunk_idx']}/{total_chunks_est} | ok={ch_ok} fail={ch_fail} "
                    f"voices+={meta['voices_sent']}{skip_note} | gpu={summary.get('rate', 0)}/s "
                    f"dl={dl_s:.1f}s(pipe) overall={overall_rate:.2f}/s "
                    f"ETA={eta_hr:.2f}h ({summary.get('tar_kb', 0)} KB)"
                )
                if on_progress:
                    on_progress(completed + skipped_done, total, msg)

                chunk_meta = {
                    "chunk_idx": meta["chunk_idx"],
                    "ok": ch_ok,
                    "fail": ch_fail,
                    "gpu_rate": summary.get("rate", 0),
                    "wall_rate": round(len(chunk_results) / gpu_s, 2),
                    "session": session,
                    "gpu": gpu_label,
                }
                if not first_chunk_hook_fired and ch_ok > 0 and on_first_chunk_done:
                    first_chunk_hook_fired = True
                    on_first_chunk_done(chunk_meta)
                if on_chunk_done:
                    on_chunk_done(meta["chunk_idx"], chunk_meta)

            cursor = 0
            chunk_idx = 0
            total_chunks_est = (total + eff_chunk_size - 1) // eff_chunk_size

            try:
                while cursor < total:
                    if stop_check and stop_check():
                        cancelled = True
                        break

                    # Commit any already-finished background downloads right away so SQLite stays fresh
                    while pending_dls and pending_dls[0][0].done():
                        fut_done, meta_done = pending_dls.pop(0)
                        _commit_completed_dl(fut_done, meta_done)

                    # Fill up to `eff_chunk_size` live pending items (skipping anything another GPU already completed)
                    chunk: list[dict[str, Any]] = []
                    while cursor < total and len(chunk) < eff_chunk_size:
                        need = eff_chunk_size - len(chunk)
                        batch_raw = groups[cursor : cursor + need]
                        cursor += len(batch_raw)
                        if live_refresh:
                            batch_live = _filter_still_pending(db, batch_raw, exclude_worker_id=worker_id)
                            skipped_done += len(batch_raw) - len(batch_live)
                            chunk.extend(batch_live)
                        else:
                            chunk.extend(batch_raw)

                    if not chunk:
                        break

                    # Claim per-chunk leases so concurrent Colab/AutoDL/Kaggle workers never duplicate these keys
                    chunk_keys = [str(g["dedup_key"]) for g in chunk]
                    claimed_set = set(db.claim_synth_leases(chunk_keys, worker_id, ttl_minutes=180))
                    if len(claimed_set) < len(chunk_keys):
                        skipped_done += len(chunk_keys) - len(claimed_set)
                        chunk = [g for g in chunk if str(g["dedup_key"]) in claimed_set]
                    if not chunk:
                        continue

                    chunk_idx += 1

                    # 1. Pack & upload only newly needed reference WAVs for this chunk
                    new_sids = sorted({
                        str(g["speaker_id"])
                        for g in chunk
                        if g.get("speaker_id") and str(g["speaker_id"]) not in uploaded_speakers
                    })
                    wavs_to_send: list[tuple[str, Path]] = []
                    for sid in new_sids:
                        sp = speakers_map.get(sid)
                        if sp and sp.get("ref_audio_path"):
                            rf = workspace_dir / sp["ref_audio_path"]
                            if rf.exists():
                                wavs_to_send.append((sid, rf))

                    if wavs_to_send:
                        vtar = td / "voices_delta.tar"
                        with tarfile.open(vtar, "w") as tf:
                            for sid, rf in wavs_to_send:
                                tf.add(rf, arcname=f"{sid}.wav")
                        _colab_xfer_retry(["upload", "-s", session, str(vtar), "/tmp/tts_work/voices_delta.tar"], timeout=180)
                        vtar.unlink(missing_ok=True)
                        for sid, _ in wavs_to_send:
                            uploaded_speakers.add(sid)

                    # 2. Build & upload chunk_in.json
                    items_payload: list[dict[str, Any]] = []
                    for g in chunk:
                        sid = str(g.get("speaker_id") or "narrator")
                        sp = speakers_map.get(sid) or {}
                        has_voice = sid in uploaded_speakers
                        items_payload.append(
                            {
                                "dedup_key": g["dedup_key"],
                                "speaker_id": sid,
                                "tts_text": g["tts_text"],
                                "style_caption": g.get("style_caption") or "",
                                "voice": sid if has_voice else "none",
                                "voice_caption": "" if has_voice else (sp.get("voice_caption") or ""),
                            }
                        )
                    cin = td / "chunk_in.json"
                    cin_payload: dict[str, Any] = {
                        "api_key": api_key,
                        "concurrency": concurrency,
                        "ffmpeg_workers": ffmpeg_workers,
                        "max_retries": 2,
                        "audio_quality": audio_quality,
                        "micro_part_lines": max(0, int(micro_part_lines)),
                        "items": items_payload,
                    }
                    if tts_ports:
                        cin_payload["tts_ports"] = [int(p) for p in tts_ports if int(p) > 0]
                    cin.write_text(json.dumps(cin_payload, ensure_ascii=False), encoding="utf-8")
                    _colab_xfer_retry(["upload", "-s", session, str(cin), "/tmp/tts_work/chunk_in.json"], timeout=120)

                    # 3. Trigger stateless background daemon via chunk_go.json (GPU starts immediately!)
                    t_ch = time.monotonic()
                    if (t_ch - last_keepalive) >= 720.0:
                        last_keepalive = t_ch
                        _fire_kernel_keepalive(session)
                    job_id = f"c{chunk_idx}_{secrets.token_hex(4)}"
                    cgo = td / "chunk_go.json"
                    cgo.write_text(json.dumps({"job_id": job_id}), encoding="utf-8")
                    _colab_xfer_retry(["upload", "-s", session, str(cgo), "/tmp/tts_work/chunk_go.json"], timeout=60)

                    # 4. While GPU synthesizes THIS chunk on Colab, drain oldest in-flight download if queue >= 2
                    #    (Colab daemon retains 4 recent jobs, so 2 in-flight chunks safely absorb network jitter!)
                    while len(pending_dls) >= 2:
                        fut_old, meta_old = pending_dls.pop(0)
                        _commit_completed_dl(fut_old, meta_old)

                    # 5. Wait for THIS chunk to finish on Colab while streaming completed micro-parts live!
                    micro_futs: dict[str, Future[tuple[list[dict[str, Any]], float, int]]] = {}
                    t_stream_start = time.monotonic()

                    def _on_micro_ready(mname: str) -> None:
                        if mname not in micro_futs:
                            micro_futs[mname] = micro_dl_pool.submit(
                                _download_and_extract_micro_tar,
                                session,
                                mname,
                                td,
                                audio_root,
                                dl_http_client,
                            )

                    summary = _wait_remote_chunk_done(
                        session,
                        job_id,
                        td,
                        timeout_sec=chunk_wait_timeout,
                        poll_sec=3.5,
                        progress_label=f"{gpu_label}/{order} chunk {chunk_idx}/{total_chunks_est}",
                        on_micro_part_ready=_on_micro_ready,
                    )
                    gpu_wall = max(0.1, time.monotonic() - t_ch)

                    # 6. Collect streaming micro-parts (or fall back to legacy tar download) in background thread
                    stream_parts = [str(p) for p in (summary.get("stream_parts") or []) if str(p)]
                    if stream_parts:
                        for mp in stream_parts:
                            _on_micro_ready(mp)

                        def _collect_streamed_chunk(
                            ordered_names: list[str],
                            fmap: dict[str, Future[tuple[list[dict[str, Any]], float, int]]],
                            t_tail_start: float,
                            t_s_start: float,
                        ) -> tuple[list[dict[str, Any]], float]:
                            merged: list[dict[str, Any]] = []
                            tot_bytes = 0
                            for name in ordered_names:
                                res_part, _part_s, sz_b = fmap[name].result()
                                merged.extend(res_part)
                                tot_bytes += sz_b
                            tail_s = max(0.05, time.monotonic() - t_tail_start)
                            kb = tot_bytes // 1024
                            print(
                                f"    [stream] {len(ordered_names)} micro-parts ({kb} KB) drained "
                                f"(tail_wait={tail_s:.1f}s, total_pipe={time.monotonic() - t_s_start:.1f}s)",
                                file=sys.stderr,
                                flush=True,
                            )
                            return merged, tail_s

                        dl_fut = bg_dl_pool.submit(
                            _collect_streamed_chunk,
                            stream_parts,
                            dict(micro_futs),
                            time.monotonic(),
                            t_stream_start,
                        )
                    else:
                        dl_fut = bg_dl_pool.submit(
                            _download_and_extract_chunk,
                            session,
                            summary,
                            td,
                            audio_root,
                            job_id,
                            dl_workers=eff_dl_workers,
                            http_client=dl_http_client,
                        )

                    pending_dls.append(
                        (
                            dl_fut,
                            {
                                "chunk_idx": chunk_idx,
                                "summary": summary,
                                "voices_sent": len(wavs_to_send),
                                "gpu_wall": gpu_wall,
                                "expected_keys": [str(g["dedup_key"]) for g in chunk],
                            },
                        )
                    )
            finally:
                # Always drain & commit all remaining in-flight downloads before returning
                while pending_dls:
                    fut_rem, meta_rem = pending_dls.pop(0)
                    try:
                        _commit_completed_dl(fut_rem, meta_rem)
                    except Exception as dl_exc:
                        print(
                            f"[warn] Pending download commit failed for chunk {meta_rem.get('chunk_idx')}: "
                            f"{type(dl_exc).__name__}: {dl_exc}",
                            file=sys.stderr,
                            flush=True,
                        )
                bg_dl_pool.shutdown(wait=True)
                micro_dl_pool.shutdown(wait=True)
                dl_http_client.close()
    except BaseException as exc:
        run_error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        try:
            db.release_synth_leases(worker_id=worker_id)
        except Exception as rel_exc:
            print(
                f"[warn] Failed releasing leases for {worker_id}: {type(rel_exc).__name__}: {rel_exc}",
                file=sys.stderr,
                flush=True,
            )
        notes = (
            f"remote_chunked, worker={worker_id}, tier={tier_filter}, scene={scene_filter}, "
            f"order={order}, chunk_size={eff_chunk_size}, gpu={gpu_label}, cancelled={cancelled}"
        )
        if run_error:
            notes += f", error={run_error[:240]}"
        try:
            db.finish_run(
                run_id,
                succeeded=succeeded,
                failed=failed,
                total_audio_ms=total_audio_ms,
                notes=notes,
            )
        except Exception as fin_exc:
            print(
                f"[warn] Failed finishing run {run_id}: {type(fin_exc).__name__}: {fin_exc}",
                file=sys.stderr,
                flush=True,
            )

    return {
        "total": total,
        "succeeded": succeeded,
        "failed": failed,
        "skipped_already_done": skipped_done,
        "total_audio_ms": total_audio_ms,
        "cancelled": cancelled,
    }
