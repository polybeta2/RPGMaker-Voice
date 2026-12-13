from __future__ import annotations

import json
import tarfile
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from rpgv.cloud.colab_ctl import (
    ColabFastFailError,
    ColabRateLimitError,
    _create_colab_session,
    _exec_with_retry,
    get_gpu_profile,
    list_colab_sessions,
    normalize_gpu_key,
)
from rpgv.cloud.gpu_sniper import compute_retry_delay, parse_gpu_chain, parse_hot_windows, run_gpu_sniper
from rpgv.cloud.remote_batch import run_remote_chunked_synthesis
from rpgv.config import CloudState
from rpgv.db import ProjectDB


def test_gpu_profiles_and_normalization():
    assert normalize_gpu_key("a100 80gb") == "A100-80GB"
    assert normalize_gpu_key("A100_80G") == "A100-80GB"
    assert normalize_gpu_key("A100-40GB") == "A100-40GB"
    assert normalize_gpu_key("g4") == "G4"

    p80 = get_gpu_profile("A100-80GB")
    assert p80["colab_gpu"] == "A100"
    assert p80["high_mem"] is True
    assert p80["max_batch"] == 40
    assert p80["synth_concurrency"] == 80
    assert p80["chunk_size"] == 1000

    p40 = get_gpu_profile("A100-40GB")
    assert p40["colab_gpu"] == "A100"
    assert p40["high_mem"] is False
    assert p40["max_batch"] == 28

    pg4 = get_gpu_profile("G4")
    assert pg4["colab_gpu"] == "G4"
    assert pg4["high_mem"] is False
    assert pg4["max_batch"] == 36

    assert parse_gpu_chain("G4, a100 80gb, a100-40gb") == ["G4", "A100-80GB", "A100-40GB"]


def test_list_colab_sessions_parser():
    sample = (
        "[colab] A new version is available\n"
        "[rpgvoice-full-1] gpu-l4-s-ase1b0-abc | Hardware: L4 | Shape: Standard | Variant: GPU\n"
        "[rpgvoice-snipe-a100-80gb] gpu-a100-h-us1-xyz | Hardware: A100 | Shape: High-RAM | Variant: GPU\n"
    )
    fake_cp = SimpleNamespace(stdout=sample, stderr="", returncode=0)
    with patch("rpgv.cloud.colab_ctl._run_colab", return_value=fake_cp):
        sessions = list_colab_sessions()
    assert len(sessions) == 2
    assert sessions[0]["session"] == "rpgvoice-full-1"
    assert sessions[0]["hardware"] == "L4"
    assert sessions[1]["session"] == "rpgvoice-snipe-a100-80gb"
    assert sessions[1]["hardware"] == "A100"
    assert sessions[1]["shape"] == "High-RAM"


def test_create_colab_session_high_mem_and_fast_fail():
    launched_cmds: list[list[str]] = []
    launched_envs: list[dict[str, str]] = []

    class FakeProc:
        def __init__(self, lines: list[str], rc: int = 0) -> None:
            self.stdout = iter(lines)
            self._rc = rc
            self._terminated = False

        def poll(self):
            return self._rc if self._terminated else None

        def terminate(self):
            self._terminated = True

        def kill(self):
            self._terminated = True

        def wait(self, timeout=None):
            return self._rc

    def fake_popen(cmd, **kwargs):
        launched_cmds.append(list(cmd))
        launched_envs.append(dict(kwargs.get("env") or {}))
        if "--high-mem" in cmd:
            return FakeProc(["WARNING - Response: 503 Service Unavailable\n"], rc=1)
        return FakeProc(["WARNING - Response: 429 Too Many Requests\n"], rc=1)

    with (
        patch("rpgv.cloud.colab_ctl._require_colab", return_value="colab"),
        patch("rpgv.cloud.colab_ctl.subprocess.Popen", side_effect=fake_popen),
    ):
        with pytest.raises(ColabFastFailError):
            _create_colab_session("s-80", "A100-80GB", timeout=15)
        with pytest.raises(ColabRateLimitError):
            _create_colab_session("s-40", "A100-40GB", timeout=15)

    assert "--gpu" in launched_cmds[0] and "A100" in launched_cmds[0]
    assert "--high-mem" in launched_cmds[0]
    assert "--high-mem" not in launched_cmds[1]
    assert launched_envs[0]["COLAB_CLI_ASSIGN_RETRIES"] == "0"
    assert launched_envs[0]["COLAB_CLI_RETRY_BACKOFF"] == "0"


def _make_db_with_lines(tmp_path: Path, count: int = 4) -> ProjectDB:
    db = ProjectDB(tmp_path / "project.db")
    db.init_schema()
    ref_wav = tmp_path / "cast" / "spk_a.wav"
    ref_wav.parent.mkdir(parents=True, exist_ok=True)
    ref_wav.write_bytes(b"RIFF....WAVE")
    db.conn.execute(
        """
        INSERT INTO speakers (speaker_id, display_name, role_tier, ref_audio_path, line_count, enabled)
        VALUES ('spk_a', 'Alice', 'main', 'cast/spk_a.wav', ?, 1)
        """,
        (count,),
    )
    for i in range(1, count + 1):
        db.conn.execute(
            """
            INSERT INTO lines (loc_key, source_file, cmd_index, raw_text, clean_text, text_hash,
                               speaker_id, jp_text, tts_text, dedup_key, status)
            VALUES (?, 'Map001.json', ?, ?, ?, ?, 'spk_a', ?, ?, ?, 'prepared')
            """,
            (f"Map001:1:0:{i}", i, f"line{i}", f"line{i}", f"h{i}", f"テスト{i}", f"テスト{i}", f"dk_{i}"),
        )
    db.conn.commit()
    return db


def test_remote_batch_desc_order_and_live_refresh_skips_done(tmp_path: Path):
    db = _make_db_with_lines(tmp_path, count=4)
    seen_chunks: list[list[str]] = []
    first_chunk_calls: list[dict] = []

    def fake_xfer(args: list[str], **_kwargs):
        if args[0] == "upload" and args[4] == "/tmp/tts_work/chunk_in.json":
            payload = json.loads(Path(args[3]).read_text(encoding="utf-8"))
            seen_chunks.append([it["dedup_key"] for it in payload["items"]])
        elif args[0] == "download":
            out_tar = Path(args[4])
            last_keys = seen_chunks[-1]
            res_list = [
                {"dedup_key": dk, "ok": True, "relpath": f"spk_a/{dk}.ogg", "duration_ms": 1200, "error": ""}
                for dk in last_keys
            ]
            with tarfile.open(out_tar, "w") as tf:
                rj = tmp_path / "results.json"
                rj.write_text(json.dumps(res_list), encoding="utf-8")
                tf.add(rj, arcname="results.json")
                for dk in last_keys:
                    f = tmp_path / f"{dk}.ogg"
                    f.write_bytes(b"OggS-fake")
                    tf.add(f, arcname=f"spk_a/{dk}.ogg")

    def fake_wait_done(_sess, _job_id, _td, **_kwargs):
        # Simulate another GPU finishing dk_1 right after chunk 1 runs!
        if len(seen_chunks) == 1:
            db.conn.execute("UPDATE lines SET status = 'done' WHERE dedup_key = 'dk_1'")
            db.conn.commit()
        return {"rate": 7.5, "tar_kb": 12}

    with (
        patch("rpgv.cloud.remote_batch._ensure_remote_chunk_daemon", return_value=None),
        patch("rpgv.cloud.remote_batch._colab_xfer_retry", side_effect=fake_xfer),
        patch("rpgv.cloud.remote_batch._wait_remote_chunk_done", side_effect=fake_wait_done),
    ):
        res = run_remote_chunked_synthesis(
            db,
            tmp_path,
            session="rpgvoice-snipe-a100-80gb",
            api_key="tok",
            chunk_size=2,
            order="desc",
            live_refresh=True,
            gpu_label="A100-80GB",
            on_first_chunk_done=lambda m: first_chunk_calls.append(m),
        )

    assert seen_chunks[0] == ["dk_4", "dk_3"]
    assert seen_chunks[1] == ["dk_2"]  # dk_1 was skipped because concurrent worker already finished it!
    assert res["succeeded"] == 3
    assert res["skipped_already_done"] == 1
    assert len(first_chunk_calls) == 1
    assert first_chunk_calls[0]["gpu"] == "A100-80GB"
    db.close()


def test_gpu_sniper_order_handoff_and_cleanup(tmp_path: Path):
    db = _make_db_with_lines(tmp_path, count=2)
    probed: list[tuple[str, bool]] = []
    stopped_legacy: list[str] = []
    stopped_sniped: list[str] = []

    def fake_start_gpu_server(*, gpu, session, high_mem=None, transport="auto", **_kwargs):
        probed.append((gpu, bool(high_mem)))
        assert transport == "loopback"
        if gpu == "G4":
            raise ColabFastFailError("G4 503")
        return CloudState(
            session=session,
            gpu=gpu,
            mode="synth",
            url="http://127.0.0.1:8088",
            api_key="key-80",
            checkpoint="v5-Small-MF",
        )

    def fake_run_remote(db_arg, _ws, *, session, gpu_label, order, on_first_chunk_done=None, **_kwargs):
        assert order == "desc"
        assert gpu_label == "A100-80GB"
        db_arg.conn.execute("UPDATE lines SET status = 'done'")
        db_arg.conn.commit()
        if on_first_chunk_done:
            on_first_chunk_done({"ok": 2, "gpu_rate": 8.0, "wall_rate": 7.5, "session": session, "gpu": gpu_label})
        return {"total": 2, "succeeded": 2, "failed": 0, "skipped_already_done": 0, "total_audio_ms": 2000, "cancelled": False}

    with (
        patch(
            "rpgv.cloud.gpu_sniper.list_colab_sessions",
            return_value=[{"session": "rpgvoice-full-1", "hardware": "L4", "shape": "Standard", "variant": "GPU"}],
        ),
        patch("rpgv.cloud.gpu_sniper.start_gpu_server", side_effect=fake_start_gpu_server),
        patch("rpgv.cloud.gpu_sniper.run_remote_chunked_synthesis", side_effect=fake_run_remote),
        patch("rpgv.cloud.gpu_sniper.graceful_stop_legacy_worker", side_effect=lambda **kw: stopped_legacy.append(kw["legacy_session"])),
        patch("rpgv.cloud.gpu_sniper.stop_single_session", side_effect=lambda sess, **_kw: stopped_sniped.append(sess)),
        patch("rpgv.cloud.gpu_sniper._run_colab", return_value=SimpleNamespace(stdout="", stderr="", returncode=0)),
        patch("rpgv.cloud.gpu_sniper.time.sleep", return_value=None),
    ):
        res = run_gpu_sniper(
            db,
            tmp_path,
            gpu_chain=["G4", "A100-80GB", "A100-40GB"],
            mode="handoff",
            legacy_session="rpgvoice-full-1",
            per_card_pause=1,
            retry_interval=1,
        )

    assert probed == [("G4", False), ("A100-80GB", True)]
    assert stopped_legacy == ["rpgvoice-full-1"]
    assert stopped_sniped == ["rpgvoice-snipe-a100-80gb"]
    assert res["sessions_grabbed"] == 1
    assert res["succeeded"] == 2
    assert res["legacy_stopped"] is True
    db.close()


def test_adaptive_hot_window_retry_delay():
    wins = parse_hot_windows("2-4,6-8")
    assert wins == [(2, 4), (6, 8)]

    # Normal daytime/evening -> 600s (10 min)
    d, reason = compute_retry_delay(datetime(2026, 12, 12, 22, 30, 0), normal_interval=600, hot_interval=90, hot_windows=wins)
    assert d == 600 and reason == "normal"

    # CN sleep hot window (02:00 - 03:59) -> 90s
    d, reason = compute_retry_delay(datetime(2026, 12, 13, 2, 15, 0), normal_interval=600, hot_interval=90, hot_windows=wins)
    assert d == 90 and reason == "hot_window"
    d, reason = compute_retry_delay(datetime(2026, 12, 13, 3, 55, 0), normal_interval=600, hot_interval=90, hot_windows=wins)
    assert d == 90 and reason == "hot_window"

    # US sleep hot window (06:00 - 07:59) -> 90s
    d, reason = compute_retry_delay(datetime(2026, 12, 13, 6, 40, 0), normal_interval=600, hot_interval=90, hot_windows=wins)
    assert d == 90 and reason == "hot_window"

    # 4 min before hot window starts (01:56) -> wakes right at 02:00 (240s instead of sleeping 600s!)
    d, reason = compute_retry_delay(datetime(2026, 12, 13, 1, 56, 0), normal_interval=600, hot_interval=90, hot_windows=wins)
    assert d == 240 and "hot_wakeup(02:00)" in reason

    # 429 backoff in hot window -> 180s
    d, reason = compute_retry_delay(datetime(2026, 12, 13, 2, 30, 0), normal_interval=600, hot_interval=90, hot_windows=wins, rate_limited=True)
    assert d == 180 and "429" in reason


def test_exec_with_retry_recovers_from_iopub_timeout(tmp_path: Path):
    script = tmp_path / "dummy.py"
    script.write_text("print('ok')\n", encoding="utf-8")
    calls: list[list[str]] = []

    def fake_run_colab(args, **_kwargs):
        calls.append(list(args))
        if args[0] == "restart-kernel":
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if sum(1 for c in calls if c[0] == "exec") == 1:
            return SimpleNamespace(
                returncode=1,
                stdout="",
                stderr="TimeoutError: Timeout waiting for output: no message from the kernel for 900s.",
            )
        return SimpleNamespace(returncode=0, stdout='RPGV_CHUNK_RESULT={"rate": 2.5}\n', stderr="")

    with (
        patch("rpgv.cloud.colab_ctl._run_colab", side_effect=fake_run_colab),
        patch("rpgv.cloud.colab_ctl.time.sleep", return_value=None),
    ):
        res = _exec_with_retry("rpgvoice-full-l4", script, capture=True)

    assert res.returncode == 0
    assert any(c[0] == "restart-kernel" for c in calls)
    assert sum(1 for c in calls if c[0] == "exec") == 2


def test_remote_synth_chunk_main_end_to_end(tmp_path: Path, capsys):
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "colab" / "remote_synth_chunk.py"
    spec = importlib.util.spec_from_file_location("remote_synth_chunk", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    work = tmp_path / "tts_work"
    work.mkdir()
    mod.WORK_DIR = work
    mod.CHUNK_IN = work / "chunk_in.json"
    mod.WORKER_PROGRESS = work / "worker_progress.json"
    mod.CHUNK_OUT_TAR = work / "chunk_out.tar"
    mod.VOICES_TAR = work / "voices_delta.tar"
    mod.VOICES_STAGING = work / "voices_staging"
    mod.REGISTERED_JSON = work / ".registered_voices.json"
    mod.OUT_OGG_DIR = work / "chunk_ogg"

    mod.CHUNK_IN.write_text(
        json.dumps(
            {
                "api_key": "k",
                "concurrency": 2,
                "ffmpeg_workers": 2,
                "max_retries": 0,
                "items": [
                    {"dedup_key": "dk1", "speaker_id": "s1", "tts_text": "こんにちは", "voice": "none"},
                    {"dedup_key": "dk2", "speaker_id": "s1", "tts_text": "ありがとう", "voice": "none"},
                ],
            }
        ),
        encoding="utf-8",
    )

    class FakeResp:
        status = 200
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def read(self):
            return b"RIFF" + b"\x00" * 512

    def fake_wav_to_ogg(_in_wav: Path, out_ogg: Path):
        out_ogg.parent.mkdir(parents=True, exist_ok=True)
        out_ogg.write_bytes(b"OggS-test")
        return 1200, -16.0

    with (
        patch.object(mod.urllib.request, "urlopen", return_value=FakeResp()),
        patch.object(mod, "_wav_to_ogg", side_effect=fake_wav_to_ogg),
    ):
        mod.main()

    out = capsys.readouterr().out
    assert "RPGV_CHUNK_RESULT=" in out
    summary = json.loads([ln for ln in out.splitlines() if ln.startswith("RPGV_CHUNK_RESULT=")][-1].split("=", 1)[1])
    assert summary["ok"] == 2
    assert summary["fail"] == 0
    assert mod.CHUNK_OUT_TAR.exists()
