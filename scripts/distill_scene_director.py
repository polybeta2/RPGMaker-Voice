"""Stratified Scene Director Distillation Pipeline (Thinking Teacher -> Direct-JSON Student).

Builds a strictly deduplicated, stratified 2,500-scene training set (50% SFW + 50% NSFW)
plus a 100-scene held-out evaluation set (50 SFW + 50 NSFW, including the 15 golden
l4_bench SFW scenes) from local RPGMaker-Voice workspaces, and distills high-quality
Scene Beat Maps using an OpenAI-compatible Thinking Teacher LLM.

STRICT PRIVACY & SAFETY INVARIANTS:
- Read-only SQLite access (`mode=ro`) — never mutates workspace `project.db`.
- NEVER prints raw dialogue text, speaker quotes, or R18 text to stdout/stderr/logs.
- Only emits numeric progress, token usage, latency, and structural validation metrics.
- Never stores API keys on disk (reads `--api-key` or `DISTILL_API_KEY` env var).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rpgv.ai.r18 import r18_events_cte_sql
from rpgv.ai.scene_director import (
    VALID_MOOD_TAGS,
    _SCENE_DIRECTOR_SYSTEM,
    _clean_jp_phrase,
    _format_scene_transcript,
    _norm_line_sig,
)

# Strictly Simplified-Chinese-only chars or multi-char Chinese words (NEVER single shared JP kanji like 的/着/柔!)
_RE_CN_LEAK = re.compile(
    r"[了这那们么为把很吗呀嘛吧哦]|(?:说道|语气|娇嗔|撒娇|傲娇|温柔|愤怒|紧张|害怕|害羞|惊慌|严肃|欢快|调皮|低沉|轻柔|女僕|魯卡|女仆|鲁卡|爱丽丝|伊莉娅丝|但是|因为|所以|然后|应该|觉得|我们|你们|他们|这个|那个|什么|怎么)"
)
_RE_HAS_KANA = re.compile(r"[\u3041-\u3096\u30a1-\u30fa]")
_RE_JSON_FENCE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def _extract_json_obj(raw: str) -> dict[str, Any]:
    s = (raw or "").strip()
    if not s:
        raise ValueError("Empty assistant content")
    m = _RE_JSON_FENCE.search(s)
    if m:
        s = m.group(1).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    i = s.find("{")
    j = s.rfind("}")
    if i >= 0 and j > i:
        obj = json.loads(s[i : j + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError("Could not parse JSON object")


def _has_cn_leak(text: str) -> bool:
    if not text:
        return False
    # If text contains obvious Simplified/Chinese-only particles or lacks kana entirely (when len >= 4)
    if _RE_CN_LEAK.search(text):
        return True
    if len(text) >= 12 and not _RE_HAS_KANA.search(text):
        return True
    return False


def validate_and_canonicalize_teacher_json(
    raw_obj: dict[str, Any],
    window_rows: list[dict[str, Any]],
    alias_to_spk: dict[str, str],
) -> tuple[dict[str, Any], list[str]]:
    """Validate teacher JSON strictly while preserving canonical `S1..Sk` aliases & `why`.

    Returns `(canonical_obj, issues)`. Empty `issues` means clean gold training sample.
    """
    issues: list[str] = []
    lids = [int(r["line_id"]) for r in window_rows]
    min_lid, max_lid = min(lids), max(lids)
    valid_aliases = set(alias_to_spk.keys())

    # Reverse map in case model wrote display_name or speaker_id instead of S1
    rev_alias: dict[str, str] = {}
    for al, sid in alias_to_spk.items():
        rev_alias[al] = al
        rev_alias[al.lower()] = al
        rev_alias[sid] = al
        rev_alias[sid.lower()] = al
    for r in window_rows:
        sid = str(r.get("speaker_id") or "")
        dn = str(r.get("display_name") or "")
        if sid in rev_alias and dn:
            al = rev_alias[sid]
            rev_alias.setdefault(dn, al)
            rev_alias.setdefault(dn.lower(), al)

    scene_mood = _clean_jp_phrase(raw_obj.get("scene_mood"), max_len=38)
    if not scene_mood:
        issues.append("missing_scene_mood")
    elif _has_cn_leak(scene_mood):
        issues.append("cn_leak_scene_mood")

    raw_beats = raw_obj.get("beats")
    if not isinstance(raw_beats, list) or not raw_beats:
        issues.append("empty_beats")
        return {}, issues
    if len(raw_beats) > 10:
        issues.append("too_many_beats")

    clean_beats: list[dict[str, Any]] = []
    for b in raw_beats:
        if not isinstance(b, dict):
            continue
        try:
            s_id = int(b.get("start_line_id"))
            e_id = int(b.get("end_line_id"))
        except (TypeError, ValueError):
            issues.append("bad_line_ids")
            continue
        if e_id < s_id:
            s_id, e_id = e_id, s_id
        s_id = max(min_lid, min(max_lid, s_id))
        e_id = max(s_id, min(max_lid, e_id))

        mtag = str(b.get("mood_tag") or "").strip().lower()
        if mtag not in VALID_MOOD_TAGS:
            issues.append(f"bad_mood_tag:{mtag}")
            continue

        why = _clean_jp_phrase(b.get("why"), max_len=28)
        # TS-11: `why` is optional because runtime sanitizer discards it; still check CN leak when present.
        if why and _has_cn_leak(why):
            issues.append("cn_leak_why")

        mood_ja = _clean_jp_phrase(b.get("mood_ja"), max_len=34)
        if not mood_ja:
            issues.append("missing_mood_ja")
        elif _has_cn_leak(mood_ja):
            issues.append("cn_leak_mood_ja")

        raw_sm = b.get("speaker_moods")
        sm_clean: dict[str, str] = {}
        beat_has_speaker = any(
            s_id <= int(r["line_id"]) <= e_id and str(r.get("speaker_id") or "narrator") != "narrator"
            for r in window_rows
        )
        if isinstance(raw_sm, dict):
            for k, v in raw_sm.items():
                rk = str(k or "").strip()
                # Ignore narrator keys cleanly without penalizing/retrying the whole scene!
                if rk.lower() in ("n", "narrator", "narration", "旁白", "ナレーション"):
                    continue
                al = rev_alias.get(rk) or rev_alias.get(rk.lower())
                if not al and "_" in rk:
                    al = rev_alias.get(rk.split("_", 1)[0])
                if not al or al not in valid_aliases:
                    if valid_aliases:
                        issues.append("bad_speaker_alias")
                    continue
                val = _clean_jp_phrase(v, max_len=44)
                if not val:
                    continue
                if _has_cn_leak(val):
                    issues.append("cn_leak_speaker_mood")
                sm_clean[al] = val
        if beat_has_speaker and valid_aliases and not sm_clean:
            issues.append("empty_speaker_moods")

        beat_obj: dict[str, Any] = {
            "start_line_id": s_id,
            "end_line_id": e_id,
            "mood_tag": mtag,
            "mood_ja": mood_ja,
            "speaker_moods": sm_clean,
        }
        if why:
            beat_obj["why"] = why
        clean_beats.append(beat_obj)

    if not clean_beats:
        issues.append("no_valid_beats")
        return {}, issues

    clean_beats.sort(key=lambda x: (x["start_line_id"], x["end_line_id"]))
    # Normalize boundary snap to exact min_lid/max_lid if within 2 window positions
    sorted_lids = sorted(lids)
    if len(sorted_lids) >= 3:
        if clean_beats[0]["start_line_id"] <= sorted_lids[min(2, len(sorted_lids) - 1)]:
            clean_beats[0]["start_line_id"] = min_lid
        if clean_beats[-1]["end_line_id"] >= sorted_lids[max(0, len(sorted_lids) - 3)]:
            clean_beats[-1]["end_line_id"] = max_lid

    if clean_beats[0]["start_line_id"] > min_lid or clean_beats[-1]["end_line_id"] < max_lid:
        issues.append("incomplete_coverage")

    # Check actual uncovered lines in this window (raw line_ids can have gaps from skipped lines!)
    uncovered_cnt = sum(
        1 for lid in sorted_lids
        if not any(b["start_line_id"] <= lid <= b["end_line_id"] for b in clean_beats)
    )
    if uncovered_cnt > max(2, int(len(sorted_lids) * 0.06)):
        issues.append("beat_gap")

    canonical = {
        "scene_mood": scene_mood,
        "beats": clean_beats,
    }
    return canonical, sorted(set(issues))


def _open_ro(db_path: Path) -> sqlite3.Connection:
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=30.0)
    conn.row_factory = sqlite3.Row
    return conn


def _load_workspace_scenes(db_path: Path, game_slug: str) -> list[dict[str, Any]]:
    """Load all candidate scenes (>=3 enabled jp lines) from a workspace DB read-only."""
    conn = _open_ro(db_path)
    try:
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(lines)").fetchall()}
        bgm_expr = "COALESCE(l.bgm_name, '')" if "bgm_name" in cols else "''"
        cue_expr = "COALESCE(l.scene_cues, '')" if "scene_cues" in cols else "''"

        r18_cte = r18_events_cte_sql()
        cand = conn.execute(
            f"""
            {r18_cte}
            SELECT l.source_file, l.event_id, l.page_index,
                   COUNT(*) AS enabled_cnt,
                   MAX(CASE WHEN re.event_id IS NOT NULL THEN 1 ELSE 0 END) AS is_r18
            FROM lines l
            LEFT JOIN speakers s ON s.speaker_id = l.speaker_id
            LEFT JOIN r18_events re ON re.source_file = l.source_file AND re.event_id = l.event_id
            WHERE l.status != 'skipped'
              AND (s.enabled IS NULL OR s.enabled = 1)
              AND l.jp_text IS NOT NULL AND l.jp_text != ''
              AND l.source_file NOT LIKE 'Scripts.%'
            GROUP BY l.source_file, l.event_id, l.page_index
            HAVING COUNT(*) >= 3
            ORDER BY l.source_file ASC, l.event_id ASC, l.page_index ASC
            """
        ).fetchall()

        target_meta: dict[tuple[str, Any, int], dict[str, Any]] = {}
        for r in cand:
            sk = (str(r["source_file"]), r["event_id"], int(r["page_index"] or 0))
            target_meta[sk] = {"enabled_cnt": int(r["enabled_cnt"]), "is_r18": int(r["is_r18"])}

        if not target_meta:
            return []

        rows_by_scene: dict[tuple[str, Any, int], list[dict[str, Any]]] = defaultdict(list)
        all_rows = conn.execute(
            f"""
            SELECT l.line_id, l.source_file, l.event_id, l.page_index, l.cmd_index,
                   l.face_name, l.face_index, l.picture_name,
                   {bgm_expr} AS bgm_name,
                   {cue_expr} AS scene_cues,
                   l.speaker_id, l.jp_text, l.clean_text,
                   COALESCE(s.display_name, l.speaker_id, 'Narrator') AS display_name,
                   COALESCE(s.persona_summary, '') AS persona_summary
            FROM lines l
            LEFT JOIN speakers s ON s.speaker_id = l.speaker_id
            WHERE l.status != 'skipped'
              AND l.source_file NOT LIKE 'Scripts.%'
            ORDER BY l.source_file ASC, l.event_id ASC, l.page_index ASC, l.cmd_index ASC, l.line_id ASC
            """
        ).fetchall()
        for r in all_rows:
            sk = (str(r["source_file"]), r["event_id"], int(r["page_index"] or 0))
            if sk in target_meta:
                rows_by_scene[sk].append(dict(r))

        scenes: list[dict[str, Any]] = []
        for sk, meta in target_meta.items():
            s_rows = rows_by_scene.get(sk) or []
            if len(s_rows) < 3:
                continue
            voiced_sigs = [_norm_line_sig(x) for x in s_rows if str(x.get("jp_text") or "").strip()]
            if len(voiced_sigs) < 3:
                continue
            # Transcript fingerprint for exact/near-exact dedup
            fp = hashlib.sha1("\n".join(voiced_sigs).encode("utf-8")).hexdigest()[:16]
            # Prefix+suffix shingle set for subset dedup
            shingles = set(voiced_sigs)
            spk_ids = {str(x.get("speaker_id") or "") for x in s_rows if str(x.get("speaker_id") or "") not in ("", "narrator")}
            # Detect archaic/proud markers (valuable hard-case stratum)
            archaic_hits = sum(
                1 for sig in voiced_sigs
                if any(k in sig for k in ("余は", "余の", "余に", "貴様", "のじゃ", "わらわ", "妾", "ふふん", "くくっ"))
            )
            scenes.append({
                "scene_uid": f"{game_slug}::{sk[0]}::ev{sk[1]}::pg{sk[2]}",
                "game_slug": game_slug,
                "source_file": sk[0],
                "event_id": sk[1],
                "page_index": sk[2],
                "is_r18": meta["is_r18"],
                "n_lines": len(s_rows),
                "n_speakers": len(spk_ids),
                "has_archaic": int(archaic_hits >= 2),
                "fp": fp,
                "shingles": shingles,
                "rows": s_rows,
            })
        return scenes
    finally:
        conn.close()


def _scene_shingles(sc: dict[str, Any]) -> set[str]:
    sh = sc.get("shingles")
    if isinstance(sh, set):
        return sh
    rows = sc.get("rows") or []
    return {_norm_line_sig(x) for x in rows if str(x.get("jp_text") or "").strip()}


def _scene_fp(sc: dict[str, Any]) -> str:
    fp = sc.get("fp")
    if isinstance(fp, str) and fp:
        return fp
    rows = sc.get("rows") or []
    voiced_sigs = [_norm_line_sig(x) for x in rows if str(x.get("jp_text") or "").strip()]
    return hashlib.sha1("\n".join(voiced_sigs).encode("utf-8")).hexdigest()[:16]


def _dedup_scenes(
    scenes: list[dict[str, Any]],
    forced_keep_uids: set[str],
    *,
    overlap_threshold: float = 0.78,
) -> list[dict[str, Any]]:
    """Deduplicate identical and >=78% subset scenes bidirectionally (keeping forced eval scenes intact).

    Containment is checked in BOTH directions relative to the smaller shingle set:
    `cnt / min(len(candidate_shingles), len(kept_shingles)) >= overlap_threshold`.
    """
    # Sort forced first, then longest first
    ordered = sorted(
        scenes,
        key=lambda sc: (0 if sc["scene_uid"] in forced_keep_uids else 1, -sc["n_lines"], sc["scene_uid"]),
    )
    kept: list[dict[str, Any]] = []
    kept_shingles: list[set[str]] = []
    seen_fp: set[str] = set()
    sig_to_idx: dict[str, list[int]] = defaultdict(list)

    for sc in ordered:
        is_forced = sc["scene_uid"] in forced_keep_uids
        fp = _scene_fp(sc)
        if not is_forced and fp in seen_fp:
            continue
        sh = _scene_shingles(sc)
        is_dup = False
        if not is_forced and len(sh) >= 3:
            hits: Counter[int] = Counter()
            for s in sh:
                for ki in sig_to_idx.get(s, ()):
                    hits[ki] += 1
            for ki, cnt in hits.items():
                if cnt < 2:
                    continue
                k_sh = kept_shingles[ki]
                min_len = min(len(sh), len(k_sh))
                if min_len <= 0:
                    continue
                cand_in_kept = cnt / len(sh)
                kept_in_cand = cnt / len(k_sh)
                if max(cand_in_kept, kept_in_cand) >= overlap_threshold and cnt >= max(2, int(min_len * overlap_threshold)):
                    is_dup = True
                    break
        if is_dup:
            continue
        idx = len(kept)
        kept.append(sc)
        kept_shingles.append(sh)
        seen_fp.add(fp)
        for s in sh:
            sig_to_idx[s].append(idx)
    return kept


def check_cross_split_leakage(
    train_scenes: list[dict[str, Any]],
    eval_scenes: list[dict[str, Any]],
    *,
    max_overlap_ratio: float = 0.78,
) -> list[dict[str, Any]]:
    """Verify zero UID, exact fingerprint, or bidirectional shingle leakage between train and eval splits."""
    violations: list[dict[str, Any]] = []
    train_uids = {str(s["scene_uid"]) for s in train_scenes}
    train_fp_map: dict[str, list[str]] = defaultdict(list)
    sig_to_train: dict[str, list[int]] = defaultdict(list)
    train_sh_list: list[set[str]] = []

    for ti, ts in enumerate(train_scenes):
        t_uid = str(ts["scene_uid"])
        train_fp_map[_scene_fp(ts)].append(t_uid)
        t_sh = _scene_shingles(ts)
        train_sh_list.append(t_sh)
        for s in t_sh:
            sig_to_train[s].append(ti)

    for es in eval_scenes:
        e_uid = str(es["scene_uid"])
        if e_uid in train_uids:
            violations.append({"type": "uid_overlap", "eval_uid": e_uid, "train_uid": e_uid, "ratio": 1.0})
            continue
        e_fp = _scene_fp(es)
        if e_fp in train_fp_map:
            violations.append({
                "type": "exact_fp_overlap",
                "eval_uid": e_uid,
                "train_uid": train_fp_map[e_fp][0],
                "ratio": 1.0,
            })
            continue
        e_sh = _scene_shingles(es)
        if len(e_sh) < 3:
            continue
        hits: Counter[int] = Counter()
        for s in e_sh:
            for ti in sig_to_train.get(s, ()):
                hits[ti] += 1
        for ti, cnt in hits.items():
            if cnt < 2:
                continue
            t_sh = train_sh_list[ti]
            min_len = min(len(e_sh), len(t_sh))
            if min_len <= 0:
                continue
            ratio = cnt / min_len
            if ratio >= max_overlap_ratio:
                violations.append({
                    "type": "shingle_containment",
                    "eval_uid": e_uid,
                    "train_uid": str(train_scenes[ti]["scene_uid"]),
                    "shared_lines": cnt,
                    "min_len": min_len,
                    "ratio": round(ratio, 4),
                })
                break
    return violations


def _length_bucket(n_lines: int) -> str:
    if n_lines <= 10:
        return "short_3_10"
    if n_lines <= 35:
        return "med_11_35"
    if n_lines <= 90:
        return "long_36_90"
    if n_lines <= 160:
        return "vlong_91_160"
    return "multiwin_161p"


def _stratified_pick(
    pool: list[dict[str, Any]],
    target_n: int,
    rng: random.Random,
    *,
    prefer_cross_game: bool = True,
) -> list[dict[str, Any]]:
    """Pick `target_n` scenes balanced across length buckets, map spread, multi-speaker & archaic cases."""
    if len(pool) <= target_n:
        return list(pool)

    # Always include non-mq_rpg_306 games first for cross-game generalization
    picked: list[dict[str, Any]] = []
    picked_uids: set[str] = set()
    if prefer_cross_game:
        other = [s for s in pool if s["game_slug"] != "mq_rpg_306"]
        rng.shuffle(other)
        for s in other[: min(len(other), target_n // 5)]:
            picked.append(s)
            picked_uids.add(s["scene_uid"])

    rem_need = target_n - len(picked)
    rem_pool = [s for s in pool if s["scene_uid"] not in picked_uids]

    # Target bucket proportions tailored to real RPG distributions while upweighting rich medium/long scenes
    bucket_weights = {
        "short_3_10": 0.24,
        "med_11_35": 0.42,
        "long_36_90": 0.24,
        "vlong_91_160": 0.07,
        "multiwin_161p": 0.03,
    }
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in rem_pool:
        by_bucket[_length_bucket(s["n_lines"])].append(s)

    # Within each bucket, sort with slight priority for archaic & multi-speaker diversity across distinct source_files
    for bname, items in by_bucket.items():
        rng.shuffle(items)
        # Round-robin by source_file so we cover maximum unique maps/events
        by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_file[it["source_file"]].append(it)
        # Prioritize archaic/multi-speaker within each file
        for flist in by_file.values():
            flist.sort(key=lambda x: (-(x["has_archaic"] * 2 + (1 if x["n_speakers"] >= 3 else 0)), rng.random()))
        fkeys = list(by_file.keys())
        rng.shuffle(fkeys)
        interleaved: list[dict[str, Any]] = []
        while fkeys:
            nxt_keys = []
            for fk in fkeys:
                flist = by_file[fk]
                if flist:
                    interleaved.append(flist.pop(0))
                if flist:
                    nxt_keys.append(fk)
            fkeys = nxt_keys
        by_bucket[bname] = interleaved

    leftovers: list[dict[str, Any]] = []
    for bname, w in bucket_weights.items():
        quota = max(1, int(round(rem_need * w)))
        items = by_bucket.get(bname, [])
        take = items[:quota]
        picked.extend(take)
        picked_uids.update(x["scene_uid"] for x in take)
        leftovers.extend(items[quota:])

    if len(picked) < target_n:
        rng.shuffle(leftovers)
        for s in leftovers:
            if len(picked) >= target_n:
                break
            if s["scene_uid"] not in picked_uids:
                picked.append(s)
                picked_uids.add(s["scene_uid"])
    elif len(picked) > target_n:
        picked = picked[:target_n]

    return picked


def build_manifests(
    out_dir: Path,
    *,
    train_total: int = 2500,
    eval_total: int = 100,
    r18_ratio: float = 0.50,
    seed: int = 20261218,
) -> dict[str, Any]:
    """Create strictly disjoint train & held-out eval manifests (zero raw text printed)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # Identify golden l4_bench SFW scenes to anchor the held-out eval set
    bench_db = ROOT / "workspaces" / "mq_rpg_306" / "bench" / "l4_bench_dataset.db"
    golden_uids: set[str] = set()
    if bench_db.exists():
        c = _open_ro(bench_db)
        try:
            for r in c.execute("SELECT source_file, event_id, page_index FROM scene_beats").fetchall():
                golden_uids.add(f"mq_rpg_306::{r['source_file']}::ev{r['event_id']}::pg{int(r['page_index'] or 0)}")
        finally:
            c.close()

    all_scenes: list[dict[str, Any]] = []
    for slug in ("mq_rpg_306", "yongzhan_2022"):
        db_p = ROOT / "workspaces" / slug / "project.db"
        if db_p.exists():
            all_scenes.extend(_load_workspace_scenes(db_p, slug))

    deduped = _dedup_scenes(all_scenes, forced_keep_uids=golden_uids)
    sfw_all = [s for s in deduped if not s["is_r18"]]
    r18_all = [s for s in deduped if s["is_r18"]]

    eval_r18_n = int(round(eval_total * r18_ratio))
    eval_sfw_n = eval_total - eval_r18_n

    # 1. Held-out eval set: golden SFW scenes + stratified SFW + stratified R18
    golden_sfw = [s for s in sfw_all if s["scene_uid"] in golden_uids]
    golden_uid_set = {s["scene_uid"] for s in golden_sfw}
    sfw_non_golden = [s for s in sfw_all if s["scene_uid"] not in golden_uid_set]

    eval_sfw = list(golden_sfw) + _stratified_pick(
        sfw_non_golden, max(0, eval_sfw_n - len(golden_sfw)), rng, prefer_cross_game=True
    )
    eval_r18 = _stratified_pick(r18_all, eval_r18_n, rng, prefer_cross_game=True)
    eval_set = eval_sfw + eval_r18
    eval_uids = {s["scene_uid"] for s in eval_set}

    # 2. Training set: strictly disjoint from eval_set
    train_r18_n = int(round(train_total * r18_ratio))
    train_sfw_n = train_total - train_r18_n
    sfw_train_pool = [s for s in sfw_all if s["scene_uid"] not in eval_uids]
    r18_train_pool = [s for s in r18_all if s["scene_uid"] not in eval_uids]

    train_sfw = _stratified_pick(sfw_train_pool, train_sfw_n, rng, prefer_cross_game=True)
    train_r18 = _stratified_pick(r18_train_pool, train_r18_n, rng, prefer_cross_game=True)
    train_set = train_sfw + train_r18
    rng.shuffle(train_set)

    # TS-03: Final post-build cross-split leakage guard (fail build if any eval scene is covered by train)
    leak_violations = check_cross_split_leakage(train_set, eval_set, max_overlap_ratio=0.78)
    if leak_violations:
        sample = leak_violations[:5]
        raise RuntimeError(
            f"Cross-split train/eval leakage detected ({len(leak_violations)} violations): {sample}"
        )

    def _serialize(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for s in items:
            out.append({
                "scene_uid": s["scene_uid"],
                "game_slug": s["game_slug"],
                "source_file": s["source_file"],
                "event_id": s["event_id"],
                "page_index": s["page_index"],
                "is_r18": s["is_r18"],
                "n_lines": s["n_lines"],
                "n_speakers": s["n_speakers"],
                "has_archaic": s["has_archaic"],
                "bucket": _length_bucket(s["n_lines"]),
                "is_golden_bench": int(s["scene_uid"] in golden_uid_set),
                "rows": s["rows"],
            })
        return out

    (out_dir / "train_manifest.json").write_text(
        json.dumps(_serialize(train_set), ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "eval_manifest.json").write_text(
        json.dumps(_serialize(eval_set), ensure_ascii=False), encoding="utf-8"
    )

    stats = {
        "raw_scenes_loaded": len(all_scenes),
        "deduped_canonical": len(deduped),
        "deduped_sfw": len(sfw_all),
        "deduped_r18": len(r18_all),
        "train_total": len(train_set),
        "train_sfw": sum(1 for x in train_set if not x["is_r18"]),
        "train_r18": sum(1 for x in train_set if x["is_r18"]),
        "train_games": dict(Counter(x["game_slug"] for x in train_set)),
        "train_buckets": dict(Counter(_length_bucket(x["n_lines"]) for x in train_set)),
        "train_archaic": sum(x["has_archaic"] for x in train_set),
        "eval_total": len(eval_set),
        "eval_sfw": sum(1 for x in eval_set if not x["is_r18"]),
        "eval_r18": sum(1 for x in eval_set if x["is_r18"]),
        "eval_golden_bench": len(golden_sfw),
        "eval_buckets": dict(Counter(_length_bucket(x["n_lines"]) for x in eval_set)),
    }
    (out_dir / "manifest_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return stats


async def run_distillation(
    manifest_path: Path,
    out_jsonl: Path,
    *,
    base_url: str,
    api_key: str,
    model: str,
    concurrency: int = 10,
    disable_thinking: bool = False,
    max_scene_lines: int = 160,
    limit: int = 0,
    slice_start: int = 0,
    slice_end: int = 0,
    only_sfw: bool = False,
    only_r18: bool = False,
    trust_env: bool = True,
    timeout_sec: float = 180.0,
) -> dict[str, Any]:
    """Run resumable async Teacher distillation with strict validation & zero text logging."""
    t0 = time.monotonic()
    scenes: list[dict[str, Any]] = json.loads(manifest_path.read_text(encoding="utf-8"))
    if only_sfw:
        scenes = [s for s in scenes if not s["is_r18"]]
    elif only_r18:
        scenes = [s for s in scenes if s["is_r18"]]
    if slice_start > 0 or slice_end > 0:
        scenes = scenes[slice_start : (slice_end if slice_end > 0 else None)]
    if limit and limit > 0:
        scenes = scenes[:limit]

    # Resume support: skip already-completed scenes (and permanent content-filter rejects)
    done_uids: set[str] = set()
    if out_jsonl.exists():
        with out_jsonl.open("r", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    rec = json.loads(ln)
                    if rec.get("scene_uid") and (
                        rec.get("ok") or "upstream_content_filter" in (rec.get("issues") or [])
                    ):
                        done_uids.add(str(rec["scene_uid"]))
                except Exception:
                    pass

    todo = [s for s in scenes if s["scene_uid"] not in done_uids]
    print(
        f"[distill] target={len(scenes)} already_done={len(done_uids)} todo={len(todo)} "
        f"model={model} thinking={'OFF' if disable_thinking else 'ON'} conc={concurrency}",
        flush=True,
    )
    if not todo:
        return {"target": len(scenes), "already_done": len(done_uids), "new_ok": 0, "new_fail": 0}

    url = base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    sem = asyncio.Semaphore(max(1, concurrency))
    write_lock = asyncio.Lock()
    rl_until = 0.0

    stats = {
        "new_ok": 0,
        "new_fail": 0,
        "windows_ok": 0,
        "windows_retried": 0,
        "prompt_tokens": 0,
        "cached_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "issue_counts": Counter(),
    }

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(timeout_sec, connect=20.0, write=30.0, pool=30.0),
        limits=httpx.Limits(
            max_connections=max(32, concurrency * 4),
            max_keepalive_connections=concurrency,
            keepalive_expiry=20.0,
        ),
        trust_env=trust_env,
    ) as client:

        async def _call_one_window(
            user_prompt: str,
            win_rows: list[dict[str, Any]],
            alias_to_spk: dict[str, str],
        ) -> tuple[dict[str, Any] | None, dict[str, int], list[str]]:
            nonlocal rl_until
            last_issues: list[str] = []
            acc_usage = {"prompt": 0, "cached": 0, "completion": 0, "reasoning": 0}

            for attempt in range(4):
                now = time.monotonic()
                if rl_until > now:
                    await asyncio.sleep(rl_until - now)

                extra_hint = ""
                if attempt > 0 and last_issues:
                    extra_hint = (
                        "\n[STRICT REMINDER: Output pure JSON only. Every Japanese field must be natural Japanese "
                        "with zero Chinese characters. Use exact S1..Sk aliases and cover all line IDs.]"
                    )

                body: dict[str, Any] = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": _SCENE_DIRECTOR_SYSTEM},
                        {"role": "user", "content": user_prompt + extra_hint},
                    ],
                    "temperature": 0.2 if attempt == 0 else 0.1,
                    "max_tokens": 12288 if not disable_thinking else 2048,
                }
                if disable_thinking:
                    body["reasoning_effort"] = "none"

                try:
                    resp = await client.post(url, headers=headers, json=body)
                    if resp.status_code in (400, 403, 422, 502):
                        body_low = (resp.text or "")[:300].lower()
                        if any(
                            kw in body_low
                            for kw in ("access forbidden", "content_filter", "inappropriate", "safety", "policy", "sensitive")
                        ):
                            return None, acc_usage, ["upstream_content_filter"]
                    if resp.status_code == 429:
                        wait_s = min(15.0, 2.0 * (2 ** attempt))
                        rl_until = max(rl_until, time.monotonic() + min(5.0, wait_s))
                        stats["windows_retried"] += 1
                        last_issues = ["http_429"]
                        await asyncio.sleep(wait_s)
                        continue
                    if resp.status_code in (502, 503, 504, 529):
                        # Never freeze all other workers globally on per-request 502/503!
                        wait_s = min(12.0, 2.0 * (attempt + 1))
                        stats["windows_retried"] += 1
                        last_issues = [f"http_{resp.status_code}"]
                        await asyncio.sleep(wait_s)
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                except Exception as exc:
                    last_issues = [f"http_{type(exc).__name__}"]
                    if attempt < 3:
                        stats["windows_retried"] += 1
                        await asyncio.sleep(min(20.0, 2.0 * (2 ** attempt)))
                        continue
                    return None, acc_usage, last_issues

                usage = data.get("usage") or {}
                acc_usage["prompt"] += int(usage.get("prompt_tokens") or 0)
                acc_usage["cached"] += int(
                    usage.get("prompt_cache_hit_tokens")
                    or (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                    or 0
                )
                acc_usage["completion"] += int(usage.get("completion_tokens") or 0)
                acc_usage["reasoning"] += int(
                    (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
                )

                choices = data.get("choices") or []
                msg = (choices[0].get("message") or {}) if choices else {}
                content = str(msg.get("content") or "")
                try:
                    parsed = _extract_json_obj(content)
                    canon, issues = validate_and_canonicalize_teacher_json(parsed, win_rows, alias_to_spk)
                except Exception as exc:
                    canon, issues = {}, [f"parse_{type(exc).__name__}"]

                if canon and not issues:
                    return canon, acc_usage, []

                # Allow minor non-critical issue on final attempt if structurally valid & zero Chinese leak
                minor_only = bool(canon) and all(
                    iss in ("missing_why", "beat_gap", "incomplete_coverage", "empty_speaker_moods", "bad_speaker_alias") for iss in issues
                )
                last_issues = issues
                # Track retry reasons for visibility (strictly issue code strings, zero text!)
                for iss in issues:
                    stats["issue_counts"][f"retry:{iss}"] += 1
                if attempt < 2:
                    stats["windows_retried"] += 1
                    await asyncio.sleep(0.5)
                    continue
                if minor_only:
                    return canon, acc_usage, issues
                return None, acc_usage, issues

            return None, acc_usage, last_issues

        async def _process_scene(sc: dict[str, Any]) -> None:
            async with sem:
                sk = (sc["source_file"], sc["event_id"], int(sc["page_index"] or 0))
                rows = sc["rows"]
                win_sz = max(20, int(max_scene_lines))
                windows = [rows[i : i + win_sz] for i in range(0, len(rows), win_sz)]

                rolling_mood = ""
                window_samples: list[dict[str, Any]] = []
                scene_ok = True
                scene_issues: list[str] = []
                sc_usage = {"prompt": 0, "cached": 0, "completion": 0, "reasoning": 0}

                for wi, win_rows in enumerate(windows):
                    user_prompt, alias_to_spk = _format_scene_transcript(
                        sk, win_rows, prev_beat_summary=rolling_mood
                    )
                    canon, u, issues = await _call_one_window(user_prompt, win_rows, alias_to_spk)
                    for k in sc_usage:
                        sc_usage[k] += u[k]
                    if canon is None:
                        scene_ok = False
                        scene_issues.extend(issues)
                        break

                    stats["windows_ok"] += 1
                    window_samples.append({
                        "window_idx": wi,
                        "n_lines": len(win_rows),
                        "alias_to_spk": alias_to_spk,
                        "user_prompt": user_prompt,
                        "assistant_json": canon,
                        "issues": issues,
                    })
                    last_b = canon["beats"][-1] if canon.get("beats") else {}
                    rolling_mood = f"{canon.get('scene_mood', '')} ({last_b.get('mood_tag', '')}: {last_b.get('mood_ja', '')})".strip()

                record = {
                    "scene_uid": sc["scene_uid"],
                    "game_slug": sc["game_slug"],
                    "is_r18": sc["is_r18"],
                    "n_lines": sc["n_lines"],
                    "n_speakers": sc["n_speakers"],
                    "has_archaic": sc["has_archaic"],
                    "bucket": sc["bucket"],
                    "is_golden_bench": sc.get("is_golden_bench", 0),
                    "model": model,
                    "thinking": not disable_thinking,
                    "ok": scene_ok,
                    "issues": sorted(set(scene_issues)),
                    "usage": sc_usage,
                    "windows": window_samples,
                }

                async with write_lock:
                    with out_jsonl.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    if scene_ok:
                        stats["new_ok"] += 1
                    else:
                        stats["new_fail"] += 1
                    for iss in scene_issues:
                        stats["issue_counts"][iss] += 1
                    stats["prompt_tokens"] += sc_usage["prompt"]
                    stats["cached_tokens"] += sc_usage["cached"]
                    stats["completion_tokens"] += sc_usage["completion"]
                    stats["reasoning_tokens"] += sc_usage["reasoning"]

                    done_now = stats["new_ok"] + stats["new_fail"]
                    if done_now <= 5 or done_now % 10 == 0 or done_now == len(todo):
                        dt = max(0.1, time.monotonic() - t0)
                        rate = done_now / dt
                        eta_m = (len(todo) - done_now) / max(0.01, rate) / 60.0
                        hit_pct = 100.0 * stats["cached_tokens"] / max(1, stats["prompt_tokens"])
                        print(
                            f"[distill] {done_now}/{len(todo)} ok={stats['new_ok']} fail={stats['new_fail']} "
                            f"rate={rate:.2f} sc/s ETA={eta_m:.1f}m | "
                            f"in={stats['prompt_tokens']/1e6:.2f}M (cache={hit_pct:.1f}%) "
                            f"out={stats['completion_tokens']/1e6:.2f}M (think={stats['reasoning_tokens']/1e6:.2f}M)",
                            flush=True,
                        )

        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        for sc in todo:
            queue.put_nowait(sc)

        async def _worker(wid: int) -> None:
            if wid > 0:
                await asyncio.sleep(wid * 0.35)
            while True:
                try:
                    sc = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                try:
                    await _process_scene(sc)
                finally:
                    queue.task_done()

        await asyncio.gather(*(_worker(wi) for wi in range(max(1, concurrency))))

    elapsed = round(time.monotonic() - t0, 2)
    summary = {
        "target": len(scenes),
        "already_done": len(done_uids),
        "new_ok": stats["new_ok"],
        "new_fail": stats["new_fail"],
        "windows_ok": stats["windows_ok"],
        "windows_retried": stats["windows_retried"],
        "prompt_tokens": stats["prompt_tokens"],
        "cached_tokens": stats["cached_tokens"],
        "completion_tokens": stats["completion_tokens"],
        "reasoning_tokens": stats["reasoning_tokens"],
        "issue_counts": dict(stats["issue_counts"]),
        "elapsed_sec": elapsed,
    }
    print(f"[distill] DONE: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Stratified Scene Director Distillation Pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_man = sub.add_parser("build-manifest")
    p_man.add_argument("--out-dir", type=Path, default=ROOT / "workspaces" / "director_distill")
    p_man.add_argument("--train-total", type=int, default=2500)
    p_man.add_argument("--eval-total", type=int, default=100)
    p_man.add_argument("--r18-ratio", type=float, default=0.50)
    p_man.add_argument("--seed", type=int, default=20261218)

    p_run = sub.add_parser("run")
    p_run.add_argument("--manifest", type=Path, required=True)
    p_run.add_argument("--out-jsonl", type=Path, required=True)
    p_run.add_argument("--base-url", type=str, required=True)
    p_run.add_argument("--api-key", type=str, default="")
    p_run.add_argument("--model", type=str, default="deepseek-v4.1-flash")
    p_run.add_argument("--concurrency", type=int, default=10)
    p_run.add_argument("--disable-thinking", action="store_true")
    p_run.add_argument("--limit", type=int, default=0)
    p_run.add_argument("--slice-start", type=int, default=0)
    p_run.add_argument("--slice-end", type=int, default=0)
    p_run.add_argument("--only-sfw", action="store_true")
    p_run.add_argument("--only-r18", action="store_true")
    p_run.add_argument("--no-proxy", action="store_true")
    p_run.add_argument("--timeout", type=float, default=180.0)

    args = ap.parse_args()
    if args.cmd == "build-manifest":
        stats = build_manifests(
            args.out_dir,
            train_total=args.train_total,
            eval_total=args.eval_total,
            r18_ratio=args.r18_ratio,
            seed=args.seed,
        )
        print(json.dumps(stats, indent=2, ensure_ascii=False))
    elif args.cmd == "run":
        key = (args.api_key or os.environ.get("DISTILL_API_KEY") or "").strip()
        if not key:
            raise SystemExit("Missing --api-key or DISTILL_API_KEY")
        asyncio.run(
            run_distillation(
                args.manifest,
                args.out_jsonl,
                base_url=args.base_url,
                api_key=key,
                model=args.model,
                concurrency=args.concurrency,
                disable_thinking=args.disable_thinking,
                limit=args.limit,
                slice_start=args.slice_start,
                slice_end=args.slice_end,
                only_sfw=args.only_sfw,
                only_r18=args.only_r18,
                trust_env=not args.no_proxy,
                timeout_sec=args.timeout,
            )
        )


if __name__ == "__main__":
    main()
