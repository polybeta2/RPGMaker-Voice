"""Package distilled Teacher JSONL into compact private SFT train/eval bundles for Kaggle T4x2.

- Applies deterministic 15% persona-dropout augmentation on training windows so the student
  model generalizes to RPG Maker games even when VLM character summaries are missing/sparse.
- Strictly zero raw dialogue text printed to stdout.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import json
import os
import random
import re
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rpgv.ai.scene_director import _SCENE_DIRECTOR_SYSTEM

_RE_SPK_PERSONA = re.compile(r"(S\d+=[^|()]+)\([^()]*\)")

SCOREBOARD_SCHEMA_VERSION = 2
CANONICAL_EVAL_MAX_NEW_TOKENS = 2048


def is_v2_bundle_name(train_bundle: str | None) -> bool:
    """Return True if `train_bundle` explicitly denotes a v2-only bundle (disjoint from eval_v2_r18)."""
    s = (train_bundle or "").strip().lower()
    if not s:
        return False
    return s.startswith("v2") or "bundle_v2" in s or "v2_p1" in s


def detect_bundle_version(bundle_dir: Path) -> str:
    """Detect canonical `train_bundle` identifier from `bundle_stats.json` or directory name."""
    stats_p = bundle_dir / "bundle_stats.json"
    if stats_p.exists():
        try:
            st = json.loads(stats_p.read_text(encoding="utf-8"))
            ver = str(st.get("bundle_version") or st.get("version") or "").strip()
            if ver:
                return ver
        except Exception:
            pass
    name = bundle_dir.name.lower()
    if "v2" in name:
        return "v2_p1_mood_first_balanced"
    return "v1"


def build_scoreboard_entry(
    *,
    runner: str,
    model_id: str,
    trained_on: str,
    train_bundle: str,
    epochs: float | int | None,
    lr: float | None,
    eval_max_new_tokens: int,
    eval_metrics: dict[str, Any],
    train_summary: dict[str, Any] | None = None,
    eval_throughput: dict[str, Any] | None = None,
    eval_v2_r18_metrics: dict[str, Any] | None = None,
    adapter_sha256: str = "",
    installed_versions: dict[str, str] | None = None,
    updated_at: str = "",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a schema-v2 unified scoreboard entry shared across Kaggle/Colab/AutoDL runners."""
    entry: dict[str, Any] = {
        "schema_version": SCOREBOARD_SCHEMA_VERSION,
        "runner": str(runner),
        "model_id": str(model_id),
        "trained_on": str(trained_on),
        "train_bundle": str(train_bundle),
        "epochs": epochs,
        "lr": lr,
        "eval_max_new_tokens": int(eval_max_new_tokens),
        "eval_metrics": eval_metrics,
        "train_summary": train_summary or {},
        "eval_throughput": eval_throughput or {},
        "updated_at": updated_at or time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if adapter_sha256:
        entry["adapter_sha256"] = adapter_sha256
    if installed_versions:
        entry["installed_versions"] = dict(installed_versions)
    if eval_v2_r18_metrics is not None:
        entry["eval_v2_r18_metrics"] = eval_v2_r18_metrics
    if extra:
        for k, v in extra.items():
            if k not in entry:
                entry[k] = v
    return entry


@contextlib.contextmanager
def _scoreboard_file_lock(lock_path: Path, timeout_sec: float = 30.0) -> Iterator[None]:
    """Cross-platform exclusive file lock protecting concurrent scoreboard read-modify-write."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_sec
    fh = lock_path.open("a+b")
    locked = False
    try:
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out acquiring scoreboard lock: {lock_path}")
                time.sleep(0.05)
        yield
    finally:
        if locked:
            try:
                if os.name == "nt":
                    import msvcrt

                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        fh.close()


def update_scoreboard_locked(sb_path: Path, tag: str, entry: dict[str, Any]) -> None:
    """Atomically read-modify-write a single contender entry in `bakeoff_scoreboard.json` under a file lock."""
    lock_path = sb_path.with_suffix(sb_path.suffix + ".lock")
    with _scoreboard_file_lock(lock_path):
        board: dict[str, Any] = {}
        if sb_path.exists():
            try:
                loaded = json.loads(sb_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    board = loaded
            except Exception:
                board = {}
        board[tag] = entry
        payload = json.dumps(board, indent=2, ensure_ascii=False)
        fd, tmp_name = tempfile.mkstemp(prefix=sb_path.name + ".", suffix=".tmp", dir=str(sb_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_f:
                tmp_f.write(payload)
                tmp_f.flush()
                os.fsync(tmp_f.fileno())
            os.replace(tmp_name, sb_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise


def _strip_personas(user_prompt: str) -> str:
    """Drop parenthesized `(persona_summary)` on the `SPEAKERS:` header line."""
    lines = user_prompt.splitlines()
    for i, ln in enumerate(lines[:5]):
        if ln.startswith("SPEAKERS: "):
            lines[i] = _RE_SPK_PERSONA.sub(r"\1", ln)
            break
    return "\n".join(lines)


def _reorder_beat_mood_first(a_obj: dict[str, Any]) -> dict[str, Any]:
    """Causal Mood-First Micro-CoT ordering: place `why` & `mood_ja` BEFORE `mood_tag`."""
    beats_out: list[dict[str, Any]] = []
    for b in a_obj.get("beats") or []:
        if not isinstance(b, dict):
            continue
        nb: dict[str, Any] = {}
        for k in ("start_line_id", "end_line_id", "why", "mood_ja", "mood_tag", "speaker_moods"):
            if k in b:
                nb[k] = b[k]
        for k, v in b.items():
            if k not in nb:
                nb[k] = v
        beats_out.append(nb)
    out: dict[str, Any] = {}
    if "scene_mood" in a_obj:
        out["scene_mood"] = a_obj["scene_mood"]
    out["beats"] = beats_out
    for k, v in a_obj.items():
        if k not in out:
            out[k] = v
    return out


def _strip_why_from_beats(a_obj: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of `a_obj` with the dead `why` field removed from beats (runtime discards `why`)."""
    out = dict(a_obj)
    beats_out: list[dict[str, Any]] = []
    for b in a_obj.get("beats") or []:
        if not isinstance(b, dict):
            continue
        nb = {k: v for k, v in b.items() if k != "why"}
        beats_out.append(nb)
    out["beats"] = beats_out
    return out


def _window_to_sample(
    rec: dict[str, Any],
    w: dict[str, Any],
    *,
    drop_persona: bool,
    mood_first: bool,
    include_why: bool = False,
) -> dict[str, Any] | None:
    u_prompt = str(w.get("user_prompt") or "")
    a_obj = w.get("assistant_json")
    if not u_prompt or not isinstance(a_obj, dict) or not a_obj.get("beats"):
        return None
    if drop_persona:
        u_prompt = _strip_personas(u_prompt)
    if not include_why:
        a_obj = _strip_why_from_beats(a_obj)
    if mood_first:
        a_obj = _reorder_beat_mood_first(a_obj)
    assistant_str = json.dumps(a_obj, ensure_ascii=False, separators=(",", ":"))
    return {
        "scene_uid": str(rec.get("scene_uid") or ""),
        "window_idx": int(w.get("window_idx") or 0),
        "is_r18": int(rec.get("is_r18") or 0),
        "n_lines": int(w.get("n_lines") or 0),
        "has_archaic": int(rec.get("has_archaic") or 0),
        "alias_to_spk": w.get("alias_to_spk") or {},
        "persona_dropped": int(drop_persona),
        "system": _SCENE_DIRECTOR_SYSTEM,
        "user": u_prompt,
        "assistant": assistant_str,
    }


def _extract_windows(
    jsonl_path: Path,
    *,
    drop_persona_prob: float,
    seed: int,
    mood_first: bool = False,
    include_why: bool = False,
    exclude_uids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    samples: list[dict[str, Any]] = []
    seen_uids: set[str] = set()
    skip = exclude_uids or set()
    stats = Counter()

    for raw in jsonl_path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        rec = json.loads(raw)
        uid = str(rec.get("scene_uid") or "")
        if not uid or not rec.get("ok") or uid in seen_uids or uid in skip:
            continue
        seen_uids.add(uid)
        stats["scenes_ok"] += 1
        stats["sfw_scenes" if not rec.get("is_r18") else "nsfw_scenes"] += 1

        for w in rec.get("windows") or []:
            drop_p = drop_persona_prob > 0 and rng.random() < drop_persona_prob
            samp = _window_to_sample(
                rec, w, drop_persona=drop_p, mood_first=mood_first, include_why=include_why
            )
            if samp is None:
                continue
            if drop_p:
                stats["persona_dropped"] += 1
            samples.append(samp)
            stats["windows"] += 1
            for b in (w.get("assistant_json") or {}).get("beats") or []:
                stats[f"tag_{b.get('mood_tag', 'unknown')}"] += 1

    return samples, dict(stats)


def _select_balanced_r18_eval_v2(
    train_records: list[dict[str, Any]],
    manifest_by_uid: dict[str, dict[str, Any]],
    *,
    target_n: int = 40,
    seed: int = 20261219,
) -> list[dict[str, Any]]:
    """Carve a stratified, zero-leakage R18 held-out eval set covering intimate/affectionate/gentle/angry."""
    rng = random.Random(seed)
    cands = [
        r
        for r in train_records
        if r.get("ok") and r.get("is_r18") and str(r.get("scene_uid") or "") in manifest_by_uid
    ]
    rng.shuffle(cands)

    def _rec_tags(r: dict[str, Any]) -> set[str]:
        out: set[str] = set()
        for w in r.get("windows") or []:
            for b in (w.get("assistant_json") or {}).get("beats") or []:
                out.add(str(b.get("mood_tag") or "").lower())
        return out

    selected: list[dict[str, Any]] = []
    used: set[str] = set()
    quotas = [
        ("affectionate", 8),
        ("angry", 5),
        ("gentle", 9),
        ("intimate", 12),
        ("sad", 6),
    ]
    for tag, q in quotas:
        # Prefer multi-mood scenes containing the target tag
        pool = [r for r in cands if r["scene_uid"] not in used and tag in _rec_tags(r)]
        pool.sort(key=lambda r: (len(_rec_tags(r)) >= 2, len(_rec_tags(r))), reverse=True)
        for r in pool[:q]:
            if len(selected) >= target_n:
                break
            selected.append(r)
            used.add(r["scene_uid"])
    # Fill any remainder with diverse multi-mood R18 scenes
    if len(selected) < target_n:
        rem = [r for r in cands if r["scene_uid"] not in used]
        rem.sort(key=lambda r: len(_rec_tags(r)), reverse=True)
        for r in rem[: target_n - len(selected)]:
            selected.append(r)
            used.add(r["scene_uid"])
    return selected


def _write_gz(path: Path, items: list[dict[str, Any]]) -> float:
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    return round(path.stat().st_size / (1024 * 1024), 3)


def build_sft_bundle(
    distill_dir: Path,
    out_dir: Path,
    *,
    seed: int = 20261218,
    include_why: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_samples, tr_stats = _extract_windows(
        distill_dir / "train_teacher.jsonl", drop_persona_prob=0.15, seed=seed, include_why=include_why
    )
    eval_samples, ev_stats = _extract_windows(
        distill_dir / "eval_teacher.jsonl", drop_persona_prob=0.0, seed=seed + 1, include_why=include_why
    )

    rng = random.Random(seed)
    rng.shuffle(train_samples)

    tr_mb = _write_gz(out_dir / "sft_train.jsonl.gz", train_samples)
    ev_mb = _write_gz(out_dir / "sft_eval.jsonl.gz", eval_samples)

    # Also copy compressed eval manifest + gold teacher jsonl for on-Kaggle numeric evaluation
    for name in ("eval_manifest.json", "eval_teacher.jsonl"):
        src = distill_dir / name
        if src.exists():
            with gzip.open(out_dir / f"{name}.gz", "wb", compresslevel=6) as dst:
                dst.write(src.read_bytes())

    summary = {
        "version": "v1",
        "bundle_version": "v1",
        "eval_splits": ["eval_v1"],
        "include_why": bool(include_why),
        "train_windows": len(train_samples),
        "eval_windows": len(eval_samples),
        "train_gz_mb": tr_mb,
        "eval_gz_mb": ev_mb,
        "train_stats": tr_stats,
        "eval_stats": ev_stats,
    }
    (out_dir / "bundle_stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def build_sft_bundle_v2(
    distill_dir: Path,
    out_dir: Path,
    *,
    seed: int = 20261219,
    r18_eval_n: int = 40,
    include_why: bool = False,
) -> dict[str, Any]:
    """P1 Bundle v2: Causal Mood-First Micro-CoT + R18/SFW Class-Balanced Oversampling + Stratified R18 Eval v2."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # Load existing eval_v1 uids (never leaked into train)
    eval_v1_samples, ev1_stats = _extract_windows(
        distill_dir / "eval_teacher.jsonl",
        drop_persona_prob=0.0,
        seed=seed + 1,
        mood_first=True,
        include_why=include_why,
    )
    eval_v1_uids = {s["scene_uid"] for s in eval_v1_samples}

    # Load train_manifest & train_teacher
    tr_manifest = json.loads((distill_dir / "train_manifest.json").read_text(encoding="utf-8"))
    manifest_by_uid = {str(s["scene_uid"]): s for s in tr_manifest}
    train_records: list[dict[str, Any]] = []
    seen_tr: set[str] = set()
    for raw in (distill_dir / "train_teacher.jsonl").read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        rec = json.loads(raw)
        uid = str(rec.get("scene_uid") or "")
        if not uid or not rec.get("ok") or uid in seen_tr or uid in eval_v1_uids:
            continue
        seen_tr.add(uid)
        train_records.append(rec)

    # 1. Carve stratified 40-scene R18 Eval v2 (strictly excluded from sft_train v2!)
    r18_eval_recs = _select_balanced_r18_eval_v2(
        train_records, manifest_by_uid, target_n=r18_eval_n, seed=seed
    )
    eval_v2_uids = {str(r["scene_uid"]) for r in r18_eval_recs}
    assert not (eval_v1_uids & eval_v2_uids), "eval_v1 and eval_v2 overlap!"

    # Save eval_v2_r18_manifest.json & eval_v2_r18_teacher.jsonl for eval_scene_director.py
    ev2_manifest = [manifest_by_uid[str(r["scene_uid"])] for r in r18_eval_recs]
    (distill_dir / "eval_v2_r18_manifest.json").write_text(
        json.dumps(ev2_manifest, ensure_ascii=False), encoding="utf-8"
    )
    (distill_dir / "eval_v2_r18_teacher.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in r18_eval_recs) + "\n", encoding="utf-8"
    )
    eval_v2_samples: list[dict[str, Any]] = []
    ev2_tag_counts = Counter()
    for r in r18_eval_recs:
        for w in r.get("windows") or []:
            samp = _window_to_sample(r, w, drop_persona=False, mood_first=True, include_why=include_why)
            if samp is not None:
                eval_v2_samples.append(samp)
                for b in (w.get("assistant_json") or {}).get("beats") or []:
                    ev2_tag_counts[str(b.get("mood_tag") or "").lower()] += 1

    # 2. Build class-balanced training windows (Causal Mood-First + targeted oversampling)
    train_v2_samples: list[dict[str, Any]] = []
    raw_tag_counts = {"sfw": Counter(), "nsfw": Counter()}
    bal_tag_counts = {"sfw": Counter(), "nsfw": Counter()}
    oversample_hist = Counter()
    trimmed_mono = 0
    unique_train_uids: set[str] = set()

    for rec in train_records:
        uid = str(rec["scene_uid"])
        if uid in eval_v2_uids:
            continue
        is_r18 = bool(rec.get("is_r18"))
        tier = "nsfw" if is_r18 else "sfw"

        for w in rec.get("windows") or []:
            a_obj = w.get("assistant_json")
            if not isinstance(a_obj, dict) or not a_obj.get("beats"):
                continue
            tags = [str(b.get("mood_tag") or "").lower() for b in a_obj["beats"]]
            tag_set = set(tags)
            for t in tags:
                raw_tag_counts[tier][t] += 1

            # Mild trim: drop 50% of pure {tense, serious} mono-mood NSFW windows to counter 2.4x serious bias
            if is_r18 and tag_set <= {"tense", "serious"} and rng.random() < 0.50:
                trimmed_mono += 1
                continue

            # Determine oversampling factor
            mult = 1
            if is_r18:
                if "affectionate" in tag_set or "angry" in tag_set:
                    mult = 3
                elif "gentle" in tag_set:
                    mult = 2
                elif "intimate" in tag_set and len(tag_set) >= 2 and not (tag_set <= {"intimate", "tense", "serious"}):
                    mult = 2
            else:
                if "affectionate" in tag_set or "angry" in tag_set or "sad" in tag_set:
                    mult = 2

            oversample_hist[f"{tier}_{mult}x"] += 1
            unique_train_uids.add(uid)
            for copy_idx in range(mult):
                # Independent persona-dropout: 15% on primary copy, 25% on oversampled copies
                drop_prob = 0.15 if copy_idx == 0 else 0.25
                samp = _window_to_sample(
                    rec,
                    w,
                    drop_persona=(rng.random() < drop_prob),
                    mood_first=True,
                    include_why=include_why,
                )
                if samp is not None:
                    train_v2_samples.append(samp)
                    for t in tags:
                        bal_tag_counts[tier][t] += 1

    assert not (unique_train_uids & eval_v1_uids), "LEAKAGE: train_v2 vs eval_v1!"
    assert not (unique_train_uids & eval_v2_uids), "LEAKAGE: train_v2 vs eval_v2!"

    rng.shuffle(train_v2_samples)
    tr_mb = _write_gz(out_dir / "sft_train.jsonl.gz", train_v2_samples)
    ev1_mb = _write_gz(out_dir / "sft_eval.jsonl.gz", eval_v1_samples)
    ev2_mb = _write_gz(out_dir / "sft_eval_v2.jsonl.gz", eval_v2_samples)

    summary = {
        "version": "v2_p1_mood_first_balanced",
        "bundle_version": "v2_p1_mood_first_balanced",
        "eval_splits": ["eval_v1", "eval_v2_r18"],
        "include_why": bool(include_why),
        "unique_train_scenes": len(unique_train_uids),
        "train_windows": len(train_v2_samples),
        "eval_v1_windows": len(eval_v1_samples),
        "eval_v2_r18_windows": len(eval_v2_samples),
        "trimmed_mono_tense_serious_nsfw": trimmed_mono,
        "oversample_hist": dict(sorted(oversample_hist.items())),
        "train_gz_mb": tr_mb,
        "eval_v1_gz_mb": ev1_mb,
        "eval_v2_gz_mb": ev2_mb,
        "raw_nsfw_beats": dict(raw_tag_counts["nsfw"].most_common()),
        "balanced_nsfw_beats": dict(bal_tag_counts["nsfw"].most_common()),
        "raw_sfw_beats": dict(raw_tag_counts["sfw"].most_common()),
        "balanced_sfw_beats": dict(bal_tag_counts["sfw"].most_common()),
        "eval_v2_r18_beats": dict(ev2_tag_counts.most_common()),
        "eval_v1_stats": ev1_stats,
    }
    (out_dir / "bundle_stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Package distilled Scene Director dataset for QLoRA/BF16 LoRA.")
    ap.add_argument("--distill-dir", type=Path, default=ROOT / "workspaces" / "director_distill")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--v2", action="store_true", help="Build P1 v2 Mood-First + Class-Balanced + R18 Eval v2 bundle")
    ap.add_argument("--r18-eval-n", type=int, default=40)
    ap.add_argument("--include-why", action="store_true", help="Keep optional `why` field in SFT targets (omitted by default since runtime drops it)")
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args()
    if args.v2:
        out_dir = args.out_dir or (args.distill_dir / "kaggle_bundle_v2")
        res = build_sft_bundle_v2(
            args.distill_dir, out_dir, seed=args.seed, r18_eval_n=args.r18_eval_n, include_why=args.include_why
        )
    else:
        out_dir = args.out_dir or (args.distill_dir / "kaggle_bundle")
        res = build_sft_bundle(args.distill_dir, out_dir, seed=args.seed, include_why=args.include_why)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
