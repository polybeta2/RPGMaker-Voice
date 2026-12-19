"""Regression tests for train/eval/bakeoff/keepalive audit findings (TS-01..TS-15, V27, V28)."""

from __future__ import annotations

import base64
import concurrent.futures
import gzip
import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import (
    distill_scene_director as distill_mod,
    eval_scene_director as eval_mod,
    keepalive_l4 as ka_mod,
    prepare_sft_dataset as prep_mod,
    run_autodl_director_bakeoff as autodl_mod,
    run_colab_director_bakeoff as colab_mod,
    run_director_bakeoff as kaggle_mod,
)


def _load_train_director(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DIRECTOR_OUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("DIRECTOR_TMP_DIR", str(tmp_path / "tmp"))
    spec = importlib.util.spec_from_file_location(
        "train_director_test_mod",
        ROOT / "kaggle" / "train_scene_director" / "train_director.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_sample_scene(uid: str, lines: list[tuple[int, str, str]], *, is_r18: int = 0) -> dict[str, Any]:
    rows = [
        {
            "line_id": lid,
            "source_file": "Map001.rvdata2",
            "event_id": 1,
            "page_index": 0,
            "cmd_index": i,
            "speaker_id": spk,
            "display_name": spk,
            "jp_text": txt,
            "clean_text": txt,
        }
        for i, (lid, spk, txt) in enumerate(lines)
    ]
    return {
        "scene_uid": uid,
        "game_slug": "test_game",
        "source_file": "Map001.rvdata2",
        "event_id": 1,
        "page_index": 0,
        "is_r18": is_r18,
        "n_lines": len(rows),
        "n_speakers": len({spk for _, spk, _ in lines if spk != "narrator"}),
        "has_archaic": 0,
        "rows": rows,
    }


def _write_eval_fixture(tmp_path: Path, scenes: list[dict[str, Any]], gold_ok_uids: set[str], preds: list[dict[str, Any]]):
    man_p = tmp_path / "manifest.json"
    gold_p = tmp_path / "gold.jsonl"
    pred_p = tmp_path / "pred.jsonl"
    man_p.write_text(json.dumps(scenes, ensure_ascii=False), encoding="utf-8")

    gold_lines = []
    for sc in scenes:
        lids = [r["line_id"] for r in sc["rows"]]
        gold_lines.append(
            json.dumps(
                {
                    "scene_uid": sc["scene_uid"],
                    "ok": sc["scene_uid"] in gold_ok_uids,
                    "windows": [
                        {
                            "window_idx": 0,
                            "n_lines": len(lids),
                            "alias_to_spk": {"S1": "hero"},
                            "assistant_json": {
                                "scene_mood": "やさしい空気",
                                "beats": [
                                    {
                                        "start_line_id": min(lids),
                                        "end_line_id": max(lids),
                                        "mood_tag": "gentle",
                                        "mood_ja": "優しい",
                                        "speaker_moods": {"S1": "穏やかに話す"},
                                    }
                                ],
                            },
                        }
                    ],
                },
                ensure_ascii=False,
            )
        )
    gold_p.write_text("\n".join(gold_lines) + "\n", encoding="utf-8")
    pred_p.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in preds) + "\n", encoding="utf-8")
    return man_p, gold_p, pred_p


# ---------------------------------------------------------------------------
# TS-01: Strict JSON extraction vs salvage + preserved per-record flags
# ---------------------------------------------------------------------------
def test_ts01_strict_vs_salvaged_json_and_merge_preserves_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    td = _load_train_director(tmp_path, monkeypatch)

    strict_raw = (
        '{"scene_mood":"穏やかな空気","beats":['
        '{"start_line_id":1,"end_line_id":3,"mood_tag":"gentle","mood_ja":"優しい","speaker_moods":{"S1":"静か"}}'
        "]}"
    )
    truncated_raw = (
        '{"scene_mood":"甘くからかう空気","beats":['
        '{"start_line_id":1,"end_line_id":5,"mood_ja":"甘くからかう","mood_tag":"playful","speaker_moods":{"S1":"優しく笑う"}},'
        '{"start_line_id":6,"end_line_id":12,"mood_ja":"甘い'
    )

    # Strict default rejects truncated JSON
    parsed_s, ok_s, salv_s = td._extract_json_obj_with_meta(strict_raw)
    assert parsed_s is not None and ok_s is True and salv_s is False

    parsed_t, ok_t, salv_t = td._extract_json_obj_with_meta(truncated_raw)
    assert parsed_t is not None and ok_t is False and salv_t is True

    with pytest.raises(ValueError):
        td._extract_json_obj(truncated_raw)
    assert td._extract_json_obj(truncated_raw, allow_salvage=True)["beats"][0]["mood_tag"] == "playful"

    # Merge shards and verify flags + gen_tokens + strict primary rate
    shard0 = {
        "gpu_idx": 0,
        "windows": 1,
        "parse_ok": 1,
        "parse_ok_strict": 1,
        "salvaged": 0,
        "gen_tokens": 120,
        "elapsed_sec": 2.0,
        "rows": [
            {
                "scene_uid": "s1",
                "window_idx": 0,
                "is_r18": 0,
                "n_lines": 3,
                "alias_to_spk": {"S1": "hero"},
                "parse_ok": True,
                "parse_ok_strict": True,
                "salvaged": False,
                "assistant_json": parsed_s,
                "gen_tokens": 120,
            }
        ],
    }
    shard1 = {
        "gpu_idx": 1,
        "windows": 1,
        "parse_ok": 0,
        "parse_ok_strict": 0,
        "salvaged": 1,
        "gen_tokens": 2048,
        "elapsed_sec": 10.0,
        "rows": [
            {
                "scene_uid": "s2",
                "window_idx": 0,
                "is_r18": 1,
                "n_lines": 12,
                "alias_to_spk": {"S1": "hero"},
                "parse_ok": False,
                "parse_ok_strict": False,
                "salvaged": True,
                "assistant_json": {},
                "salvaged_json": parsed_t,
                "gen_tokens": 2048,
            }
        ],
    }
    (td.TMP_DIR / "eval_shard_0.json").write_text(json.dumps(shard0), encoding="utf-8")
    (td.TMP_DIR / "eval_shard_1.json").write_text(json.dumps(shard1), encoding="utf-8")

    bench = td._merge_eval_shards(2, out_prefix="eval", expected_windows=2, expected_scenes=2)
    assert bench["parse_ok_strict_windows"] == 1
    assert bench["salvaged_windows"] == 1
    assert bench["json_valid_rate"] == 0.5
    assert bench["parse_ok_rate"] == 0.5

    merged_rows = [
        json.loads(ln) for ln in (td.OUT_DIR / "eval_pred.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    by_uid = {r["scene_uid"]: r for r in merged_rows}
    assert by_uid["s1"]["ok"] is True
    assert by_uid["s1"]["windows"][0]["gen_tokens"] == 120
    assert by_uid["s1"]["windows"][0]["parse_ok_strict"] is True
    assert by_uid["s1"]["windows"][0]["salvaged"] is False

    assert by_uid["s2"]["ok"] is False
    assert by_uid["s2"]["salvaged_any"] is True
    assert by_uid["s2"]["windows"][0]["gen_tokens"] == 2048
    assert by_uid["s2"]["windows"][0]["parse_ok_strict"] is False
    assert by_uid["s2"]["windows"][0]["salvaged"] is True
    assert by_uid["s2"]["windows"][0]["assistant_json"] == {}


# ---------------------------------------------------------------------------
# TS-02: Prevent train/eval_v2 contamination
# ---------------------------------------------------------------------------
def test_ts02_eval_refuses_bundle_mismatch_for_eval_v2(tmp_path: Path):
    sc = _make_sample_scene("ev2_sc1", [(1, "hero", "おはよう"), (2, "hero", "いい天気だね")], is_r18=1)
    pred = {
        "scene_uid": "ev2_sc1",
        "ok": True,
        "windows": [
            {
                "window_idx": 0,
                "n_lines": 2,
                "alias_to_spk": {"S1": "hero"},
                "assistant_json": {
                    "scene_mood": "やさしい空気",
                    "beats": [
                        {
                            "start_line_id": 1,
                            "end_line_id": 2,
                            "mood_tag": "gentle",
                            "mood_ja": "優しい",
                            "speaker_moods": {"S1": "穏やかに話す"},
                        }
                    ],
                },
            }
        ],
    }
    man_p, gold_p, pred_p = _write_eval_fixture(tmp_path, [sc], {"ev2_sc1"}, [pred])

    # v1 adapter on eval_v2_r18 must be refused
    with pytest.raises(ValueError, match="mismatch"):
        eval_mod.evaluate_predictions(
            man_p, gold_p, pred_p, eval_split="eval_v2_r18", adapter_train_bundle="v1"
        )

    # Explicit override warns and marks contaminated_eval=True
    with pytest.warns(UserWarning, match="mismatch"):
        res_bad = eval_mod.evaluate_predictions(
            man_p,
            gold_p,
            pred_p,
            eval_split="eval_v2_r18",
            adapter_train_bundle="v1",
            allow_bundle_mismatch=True,
        )
    assert res_bad["contaminated_eval"] is True

    # v2 adapter passes cleanly
    res_ok = eval_mod.evaluate_predictions(
        man_p,
        gold_p,
        pred_p,
        eval_split="eval_v2_r18",
        adapter_train_bundle="v2_p1_mood_first_balanced",
    )
    assert res_ok["contaminated_eval"] is False
    assert res_ok["adapter_train_bundle"] == "v2_p1_mood_first_balanced"


# ---------------------------------------------------------------------------
# TS-03: Bidirectional cross-split dedup & post-build leakage check
# ---------------------------------------------------------------------------
def test_ts03_bidirectional_dedup_and_leakage_guard():
    # Shorter golden eval scene embedded inside a longer train scene
    shared = [(i, "hero", f"共通の台詞その{i}だよ") for i in range(1, 6)]
    extra = [(i, "hero", f"追加の台詞その{i}だよ") for i in range(6, 14)]
    eval_sc = _make_sample_scene("eval_short", shared)
    train_long = _make_sample_scene("train_long", shared + extra)

    deduped = distill_mod._dedup_scenes([train_long, eval_sc], forced_keep_uids={"eval_short"})
    kept_uids = {s["scene_uid"] for s in deduped}
    assert "eval_short" in kept_uids
    assert "train_long" not in kept_uids

    # Direct leakage checker catches embedded eval scene
    violations = distill_mod.check_cross_split_leakage([train_long], [eval_sc], max_overlap_ratio=0.78)
    assert len(violations) == 1
    assert violations[0]["type"] == "shingle_containment"
    assert violations[0]["ratio"] == 1.0


# ---------------------------------------------------------------------------
# TS-04: Explicit eval_scenes_expected / scored / skipped reporting
# ---------------------------------------------------------------------------
def test_ts04_eval_reports_skipped_gold_scenes_and_strict_mode(tmp_path: Path):
    sc1 = _make_sample_scene("sc1", [(1, "hero", "こんにちは"), (2, "hero", "元気？")])
    sc2 = _make_sample_scene("sc2", [(10, "hero", "おやすみ"), (11, "hero", "また明日")])
    pred1 = {
        "scene_uid": "sc1",
        "ok": True,
        "windows": [
            {
                "window_idx": 0,
                "n_lines": 2,
                "alias_to_spk": {"S1": "hero"},
                "assistant_json": {
                    "scene_mood": "やさしい空気",
                    "beats": [
                        {
                            "start_line_id": 1,
                            "end_line_id": 2,
                            "mood_tag": "gentle",
                            "mood_ja": "優しい",
                            "speaker_moods": {"S1": "穏やかに話す"},
                        }
                    ],
                },
            }
        ],
    }
    man_p, gold_p, pred_p = _write_eval_fixture(tmp_path, [sc1, sc2], {"sc1"}, [pred1])

    with pytest.warns(UserWarning, match="incomplete"):
        res = eval_mod.evaluate_predictions(man_p, gold_p, pred_p)
    assert res["eval_scenes_expected"] == 2
    assert res["eval_scenes_scored"] == 1
    assert res["eval_scenes_skipped"] == 1

    with pytest.raises(ValueError, match="incomplete"):
        eval_mod.evaluate_predictions(man_p, gold_p, pred_p, strict_coverage=True)


# ---------------------------------------------------------------------------
# TS-05: Missing eval shard & count mismatch raise explicit errors
# ---------------------------------------------------------------------------
def test_ts05_merge_eval_shards_raises_on_missing_or_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    td = _load_train_director(tmp_path, monkeypatch)
    shard0 = {
        "gpu_idx": 0,
        "windows": 1,
        "parse_ok": 1,
        "parse_ok_strict": 1,
        "salvaged": 0,
        "gen_tokens": 50,
        "elapsed_sec": 1.0,
        "rows": [
            {
                "scene_uid": "s1",
                "window_idx": 0,
                "is_r18": 0,
                "n_lines": 2,
                "alias_to_spk": {},
                "parse_ok": True,
                "parse_ok_strict": True,
                "salvaged": False,
                "assistant_json": {"scene_mood": "x", "beats": [{"start_line_id": 1, "end_line_id": 2, "mood_tag": "gentle"}]},
                "gen_tokens": 50,
            }
        ],
    }
    (td.TMP_DIR / "eval_shard_0.json").write_text(json.dumps(shard0), encoding="utf-8")

    # Missing shard 1 must fail
    with pytest.raises(FileNotFoundError, match="Missing expected eval shard"):
        td._merge_eval_shards(2, out_prefix="eval")

    # Window count mismatch must fail
    with pytest.raises(ValueError, match="window count mismatch"):
        td._merge_eval_shards(1, out_prefix="eval", expected_windows=2)


# ---------------------------------------------------------------------------
# TS-06 & V28: Unified scoreboard schema v2 + file-locked concurrent updates
# ---------------------------------------------------------------------------
def test_ts06_unified_scoreboard_schema_and_file_lock(tmp_path: Path):
    sb = tmp_path / "bakeoff_scoreboard.json"

    assert kaggle_mod.CONTENDERS["qwen3_5_4b"]["eval_max_new_tokens"] == 2048
    assert colab_mod._build_remote_cfg(colab_mod.CONTENDERS["qwen3_5_4b"], 40.0)["eval_max_new_tokens"] == 2048
    assert autodl_mod._build_cfg(autodl_mod.CONTENDERS["qwen3_5_4b"], 48.0)["eval_max_new_tokens"] == 2048

    def _write_one(i: int):
        entry = prep_mod.build_scoreboard_entry(
            runner=("kaggle", "colab", "autodl")[i % 3],
            model_id=f"org/model-{i}",
            trained_on="gpu",
            train_bundle="v2_p1_mood_first_balanced",
            epochs=3,
            lr=1e-4,
            eval_max_new_tokens=2048,
            eval_metrics={"json_valid_rate": 1.0},
        )
        prep_mod.update_scoreboard_locked(sb, f"m{i}", entry)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_write_one, range(24)))

    board = json.loads(sb.read_text(encoding="utf-8"))
    assert len(board) == 24
    for i in range(24):
        e = board[f"m{i}"]
        assert e["schema_version"] == 2
        assert "eval_metrics" in e and "metrics" not in e
        assert e["eval_max_new_tokens"] == 2048
        assert e["train_bundle"] == "v2_p1_mood_first_balanced"
        assert e["runner"] in ("kaggle", "colab", "autodl")


# ---------------------------------------------------------------------------
# TS-07: Do not truncate over-long training samples mid-JSON without EOS
# ---------------------------------------------------------------------------
def test_ts07_skip_overlong_training_samples_preserve_eos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    td = _load_train_director(tmp_path, monkeypatch)

    class _FakeTok:
        eos_token_id = 99

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, **kwargs):
            return "|".join(m["content"] for m in msgs)

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": list(range(len(text)))}

    gz_p = tmp_path / "sft_train.jsonl.gz"
    rows = [
        {"system": "SYS", "user": "SHORT", "assistant": "OK"},
        {"system": "SYS", "user": "L" * 60, "assistant": "A" * 60},
    ]
    with gzip.open(gz_p, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    stats: dict[str, int] = {}
    items = td._build_tokenized_samples(gz_p, _FakeTok(), max_seq_len=32, stats_out=stats)
    assert len(items) == 1
    assert items[0]["input_ids"][-1] == 99
    assert stats["truncated"] == 0
    assert stats["skipped_overlong"] == 1
    assert stats["truncated_or_skipped_count"] == 1


# ---------------------------------------------------------------------------
# TS-08: validate_run_tag rejects shell injection characters
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_tag", ["", ".", "..", "a;rm -rf /", "a/b", "a b", "$(id)", "tag`x`"])
def test_ts08_validate_run_tag_rejects_unsafe(bad_tag: str):
    with pytest.raises(ValueError):
        autodl_mod.validate_run_tag(bad_tag)


def test_ts08_validate_run_tag_accepts_safe():
    assert autodl_mod.validate_run_tag("qwen3_5_4b-v2.1_r1") == "qwen3_5_4b-v2.1_r1"


# ---------------------------------------------------------------------------
# TS-09: SSH host-key pinning & RejectPolicy default
# ---------------------------------------------------------------------------
def test_ts09_host_key_policy_and_fingerprint_pinning():
    import paramiko

    key = paramiko.RSAKey.generate(2048)
    fp_b64 = "SHA256:" + base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode("ascii").rstrip("=")
    other_key = paramiko.RSAKey.generate(2048)

    client_default = paramiko.SSHClient()
    autodl_mod._configure_ssh_host_key_policy(client_default, known_hosts=None)
    assert isinstance(client_default._policy, paramiko.RejectPolicy)

    client_pin = paramiko.SSHClient()
    autodl_mod._configure_ssh_host_key_policy(client_pin, host_key_fingerprint=fp_b64)
    assert isinstance(client_pin._policy, autodl_mod._PinnedFingerprintPolicy)
    # Matching key accepted
    client_pin._policy.missing_host_key(client_pin, "example.com", key)
    # Mismatched key rejected
    with pytest.raises(paramiko.SSHException, match="mismatch"):
        client_pin._policy.missing_host_key(client_pin, "example.com", other_key)


# ---------------------------------------------------------------------------
# TS-10: --eval-only requires --resume-adapter locally + adapter checksum
# ---------------------------------------------------------------------------
def test_ts10_eval_only_requires_adapter_and_checksum(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    td = _load_train_director(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="eval_only=True requires"):
        td._resolve_eval_adapter_dir({"eval_only": True, "resume_adapter_dir": ""})

    ad = tmp_path / "adapter"
    ad.mkdir()
    (ad / "adapter_config.json").write_text('{"r": 32}', encoding="utf-8")
    (ad / "weights.bin").write_bytes(b"\x01\x02\x03")
    d1 = autodl_mod.compute_adapter_sha256(ad)
    d2 = td._compute_adapter_sha256(ad)
    assert len(d1) == 64 and d1 == d2


# ---------------------------------------------------------------------------
# TS-11: Optional `why` policy aligned cleanly
# ---------------------------------------------------------------------------
def test_ts11_why_optional_in_distill_and_omitted_by_default_in_bundle():
    win_rows = [{"line_id": 1, "speaker_id": "hero", "display_name": "Hero"}]
    raw_obj = {
        "scene_mood": "やさしい空気",
        "beats": [
            {
                "start_line_id": 1,
                "end_line_id": 1,
                "mood_tag": "gentle",
                "mood_ja": "優しい声",
                "speaker_moods": {"S1": "穏やかに話す"},
            }
        ],
    }
    canon, issues = distill_mod.validate_and_canonicalize_teacher_json(raw_obj, win_rows, {"S1": "hero"})
    assert issues == []
    assert "why" not in canon["beats"][0]

    rec = {"scene_uid": "s1", "is_r18": 0, "has_archaic": 0}
    w = {
        "window_idx": 0,
        "n_lines": 1,
        "alias_to_spk": {"S1": "hero"},
        "user_prompt": "SPEAKERS: S1=Hero\n1: hi",
        "assistant_json": {
            "scene_mood": "やさしい空気",
            "beats": [
                {
                    "start_line_id": 1,
                    "end_line_id": 1,
                    "why": "テスト理由",
                    "mood_tag": "gentle",
                    "mood_ja": "優しい声",
                    "speaker_moods": {"S1": "穏やか"},
                }
            ],
        },
    }
    samp_default = prep_mod._window_to_sample(rec, w, drop_persona=False, mood_first=True)
    assert samp_default is not None
    assert "why" not in json.loads(samp_default["assistant"])["beats"][0]
    samp_with_why = prep_mod._window_to_sample(rec, w, drop_persona=False, mood_first=True, include_why=True)
    assert samp_with_why is not None
    assert json.loads(samp_with_why["assistant"])["beats"][0]["why"] == "テスト理由"


# ---------------------------------------------------------------------------
# TS-12: keepalive_l4 stricter process signature + probe failure limit
# ---------------------------------------------------------------------------
def test_ts12_keepalive_signature_and_failure_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert ka_mod.is_synth_remote_cmdline("python -m rpgv synth-remote --slug demo") is True
    assert ka_mod.is_synth_remote_cmdline("C:\\py\\python.exe -u -m rpgv synth-remote") is True
    assert ka_mod.is_synth_remote_cmdline("rpgv synth-remote --slug demo") is True
    # False-positive shell commands mentioning the substring must NOT suppress heartbeats
    assert ka_mod.is_synth_remote_cmdline("powershell -Command \"grep synth-remote log.txt\"") is False
    assert ka_mod.is_synth_remote_cmdline("notepad synth-remote.md") is False

    monkeypatch.setattr(ka_mod, "LOG_FILE", tmp_path / "ka.log")
    monkeypatch.setattr(ka_mod, "PID_FILE", tmp_path / "ka.pid")
    monkeypatch.setattr(ka_mod, "STOP_FILE", tmp_path / "ka.stop")
    monkeypatch.setattr(ka_mod, "ensure_webui", lambda: None)
    monkeypatch.setattr(ka_mod, "MAX_CONSECUTIVE_PROBE_FAILURES", 3)
    calls = {"n": 0}

    def _always_fail(*, remaining_ttl_sec=None):
        calls["n"] += 1
        assert remaining_ttl_sec is not None and remaining_ttl_sec > 0
        return "probe_error"

    monkeypatch.setattr(ka_mod, "check_and_heartbeat_colab", _always_fail)
    monkeypatch.setattr(ka_mod.time, "sleep", lambda _s: None)

    with pytest.raises(SystemExit) as exc:
        ka_mod.main()
    assert exc.value.code == 1
    assert calls["n"] == 3
    log_txt = (tmp_path / "ka.log").read_text(encoding="utf-8")
    assert "ttl_rem=" in log_txt


# ---------------------------------------------------------------------------
# TS-13: kernel-metadata.json no longer uses bare placeholder silently
# ---------------------------------------------------------------------------
def test_ts13_universal_style_kernel_metadata_documented():
    meta = json.loads((ROOT / "kaggle" / "train_universal_style" / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert "your-kaggle-username" not in meta["id"]
    assert "_note" in meta and "KAGGLE_USERNAME" in meta["_note"]


# ---------------------------------------------------------------------------
# TS-14: Colab ML packages pinned & version parser works
# ---------------------------------------------------------------------------
def test_ts14_colab_packages_pinned_and_parsed():
    assert len(colab_mod.PINNED_ML_PACKAGES) >= 5
    for spec in colab_mod.PINNED_ML_PACKAGES:
        assert "==" in spec, f"Unpinned package in PINNED_ML_PACKAGES: {spec}"
    vers = colab_mod._parse_installed_versions(
        'noise\nINSTALLED_VERSIONS_JSON: {"torch": "2.8.0", "transformers": "4.57.3"}\n'
    )
    assert vers == {"torch": "2.8.0", "transformers": "4.57.3"}


# ---------------------------------------------------------------------------
# TS-15 & V27: cleanup_contender accepts exact nonce refs + poll deadline
# ---------------------------------------------------------------------------
def test_ts15_and_v27_cleanup_uses_exact_refs_and_runs_in_finally(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    deleted: list[list[str]] = []

    def _fake_run_kaggle(args, timeout=60, check=False):
        if args[:2] in (["kernels", "delete"], ["datasets", "delete"]):
            deleted.append(list(args))
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")
        if args[:2] == ["datasets", "version"]:
            return types.SimpleNamespace(returncode=0, stdout="ok", stderr="")
        if args[:2] == ["kernels", "push"]:
            return types.SimpleNamespace(returncode=0, stdout="pushed", stderr="")
        if args[:2] == ["kernels", "status"]:
            return types.SimpleNamespace(returncode=0, stdout="running", stderr="")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(kaggle_mod, "_run_kaggle", _fake_run_kaggle)
    monkeypatch.setattr(kaggle_mod, "_wait_dataset_ready", lambda *a, **kw: None)

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    for name in ("sft_train.jsonl.gz", "sft_eval.jsonl.gz"):
        with gzip.open(bundle / name, "wt", encoding="utf-8") as f:
            f.write("{}\n")

    # Force immediate deadline expiration with cleanup=True
    with pytest.raises(TimeoutError):
        kaggle_mod.run_one_contender(
            "lfm3_1_7b",
            username="tester",
            distill_dir=tmp_path,
            bundle_dir=bundle,
            poll_interval=1,
            max_poll_sec=0,
            cleanup=True,
        )

    assert len(deleted) == 2
    kn_ref = deleted[0][2]
    ds_ref = deleted[1][2]
    assert kn_ref.startswith("tester/rpgv-dir-train-lfm3-1-7b-") and len(kn_ref.split("-")[-1]) == 4
    assert ds_ref.startswith("tester/rpgv-dir-sft-lfm3-1-7b-") and len(ds_ref.split("-")[-1]) == 4


def test_ai01_distill_load_workspace_scenes_uses_literal_r18_cte(tmp_path: Path):
    import sqlite3

    db_p = tmp_path / "project.db"
    conn = sqlite3.connect(db_p)
    conn.execute(
        "CREATE TABLE speakers (speaker_id TEXT PRIMARY KEY, display_name TEXT, persona_summary TEXT, enabled INTEGER)"
    )
    conn.execute(
        "CREATE TABLE lines (line_id INTEGER PRIMARY KEY, source_file TEXT, event_id INTEGER, page_index INTEGER, "
        "cmd_index INTEGER, face_name TEXT, face_index INTEGER, picture_name TEXT, speaker_id TEXT, "
        "jp_text TEXT, clean_text TEXT, status TEXT)"
    )
    conn.execute("INSERT INTO speakers VALUES ('shion', 'Shion', '', 1)")
    for i in range(1, 4):
        # 80_shion_st01 contains 'sh' -> must NOT trigger LIKE '%_h%' false positive
        conn.execute(
            "INSERT INTO lines VALUES (?, 'Map001.rvdata2', 1, 0, ?, '', 0, '80_shion_st01', 'shion', ?, ?, 'prepared')",
            (i, i, f"台詞{i}", f"台詞{i}"),
        )
        # Literal '_h' in picture_name -> MUST be classified as R18
        conn.execute(
            "INSERT INTO lines VALUES (?, 'Map001.rvdata2', 2, 0, ?, '', 0, '80_shion_h01', 'shion', ?, ?, 'prepared')",
            (10 + i, i, f"台詞H{i}", f"台詞H{i}"),
        )
    conn.commit()
    conn.close()

    scenes = distill_mod._load_workspace_scenes(db_p, "test_slug")
    by_ev = {s["event_id"]: s["is_r18"] for s in scenes}
    assert by_ev[1] == 0
    assert by_ev[2] == 1
