"""Quantitative Evaluation Suite for Scene Director Models (zero raw dialogue output).

Compares any candidate prediction JSONL (DeepSeek no-think baseline, zero-shot SLM,
fine-tuned Qwen3.5-4B / LFM3-1.7B / Qwen3-4B-Instruct-2507 LoRA) against the Thinking
Teacher gold reference on the 100-scene held-out evaluation set (50 SFW + 50 NSFW).

Metrics computed (strictly numeric, zero dialogue text logged):
  1. json_valid_rate        : % of scenes returning structurally valid Beat Maps
  2. zero_cn_leak_rate      : % of valid scenes with zero Chinese character leaks
  3. alias_compliance_rate  : % of beats using strictly valid S1..Sk speaker aliases
  4. line_coverage_rate     : mean fraction of scene lines covered by beats
  5. mood_tag_macro_f1      : line-level 10-class mood_tag Macro-F1 vs Thinking Teacher
  6. mood_tag_accuracy      : line-level mood_tag exact match vs Thinking Teacher
  7. beat_boundary_f1       : boundary shift alignment F1 (tolerance ±2 lines)
  8. archaic_non_harsh_rate : on archaic SFW scenes where Teacher chose playful/affectionate/
                              comedic/gentle, % NOT misclassified as angry/serious
  9. multi_perspective_rate : on beats where Teacher gave distinct speaker moods across >=2
                              speakers, % where candidate also differentiates speakers
 10. sf_vs_nsfw_breakdown   : separate pass rates & Macro-F1 for SFW vs NSFW slices
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rpgv.ai.scene_director import VALID_MOOD_TAGS
from scripts.distill_scene_director import _has_cn_leak

_WARM_TAGS = frozenset({"affectionate", "playful", "gentle", "comedic"})
_HARSH_TAGS = frozenset({"angry", "serious"})


def _load_records(jsonl_path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not jsonl_path.exists():
        return out
    for raw in jsonl_path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        rec = json.loads(raw)
        uid = str(rec.get("scene_uid") or "")
        if uid:
            out[uid] = rec
    return out


def _expand_line_tags(
    beats: list[dict[str, Any]], line_ids: list[int]
) -> tuple[dict[int, str], set[int], float]:
    """Map each line_id -> mood_tag, extract beat start boundaries, and compute coverage."""
    by_lid: dict[int, str] = {}
    boundaries: set[int] = set()
    sorted_beats = sorted(beats, key=lambda b: (int(b.get("start_line_id") or 0), int(b.get("end_line_id") or 0)))
    for bi, b in enumerate(sorted_beats):
        s_id = int(b.get("start_line_id") or 0)
        e_id = int(b.get("end_line_id") or 0)
        mtag = str(b.get("mood_tag") or "neutral").strip().lower()
        if mtag not in VALID_MOOD_TAGS:
            mtag = "neutral"
        if bi > 0:
            boundaries.add(s_id)
        for lid in line_ids:
            if s_id <= lid <= e_id and lid not in by_lid:
                by_lid[lid] = mtag
    cov = len(by_lid) / max(1, len(line_ids))
    # Fill any uncovered line with nearest beat for tag comparison
    if sorted_beats and len(by_lid) < len(line_ids):
        for lid in line_ids:
            if lid not in by_lid:
                nearest = min(
                    sorted_beats,
                    key=lambda b: min(abs(lid - int(b.get("start_line_id") or 0)), abs(lid - int(b.get("end_line_id") or 0))),
                )
                mt = str(nearest.get("mood_tag") or "neutral").strip().lower()
                by_lid[lid] = mt if mt in VALID_MOOD_TAGS else "neutral"
    return by_lid, boundaries, cov


def _macro_f1(y_true: list[str], y_pred: list[str]) -> tuple[float, float]:
    if not y_true:
        return 0.0, 0.0
    labels = sorted(set(y_true) | set(y_pred))
    f1s: list[float] = []
    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    for lbl in labels:
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == lbl and b == lbl)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != lbl and b == lbl)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == lbl and b != lbl)
        if tp + fp + fn == 0:
            continue
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
    return (sum(f1s) / max(1, len(f1s))), (correct / max(1, len(y_true)))


def _scene_has_cn_leak(windows: list[dict[str, Any]]) -> bool:
    for w in windows:
        obj = w.get("assistant_json") or {}
        if _has_cn_leak(str(obj.get("scene_mood") or "")):
            return True
        for b in obj.get("beats") or []:
            if _has_cn_leak(str(b.get("why") or "")) or _has_cn_leak(str(b.get("mood_ja") or "")):
                return True
            for v in (b.get("speaker_moods") or {}).values():
                if _has_cn_leak(str(v or "")):
                    return True
    return False


def _alias_ok(windows: list[dict[str, Any]]) -> bool:
    for w in windows:
        valid = set((w.get("alias_to_spk") or {}).keys())
        if not valid:
            continue
        for b in (w.get("assistant_json") or {}).get("beats") or []:
            sm = b.get("speaker_moods") or {}
            if not isinstance(sm, dict) or not sm:
                return False
            for k in sm.keys():
                if k not in valid:
                    return False
    return True


def evaluate_predictions(
    manifest_path: Path,
    gold_jsonl: Path,
    pred_jsonl: Path,
) -> dict[str, Any]:
    manifest = {s["scene_uid"]: s for s in json.loads(manifest_path.read_text(encoding="utf-8"))}
    gold_map = _load_records(gold_jsonl)
    pred_map = _load_records(pred_jsonl)

    common_uids = [uid for uid in manifest.keys() if uid in gold_map and gold_map[uid].get("ok")]
    total = len(common_uids)
    if total == 0:
        raise ValueError("No valid gold scenes found to evaluate against.")

    valid_cnt = 0
    cn_clean_cnt = 0
    alias_ok_cnt = 0
    coverages: list[float] = []
    y_true_all: list[str] = []
    y_pred_all: list[str] = []
    y_true_sfw: list[str] = []
    y_pred_sfw: list[str] = []
    y_true_r18: list[str] = []
    y_pred_r18: list[str] = []

    bnd_tp = 0
    bnd_fp = 0
    bnd_fn = 0

    archaic_warm_total = 0
    archaic_warm_kept = 0
    multi_spk_total = 0
    multi_spk_diff = 0

    sfw_total = 0
    sfw_valid = 0
    r18_total = 0
    r18_valid = 0

    for uid in common_uids:
        sc = manifest[uid]
        g_rec = gold_map[uid]
        p_rec = pred_map.get(uid)
        is_r18 = bool(sc["is_r18"])
        if is_r18:
            r18_total += 1
        else:
            sfw_total += 1

        if not p_rec or not p_rec.get("ok") or not p_rec.get("windows"):
            continue
        valid_cnt += 1
        if is_r18:
            r18_valid += 1
        else:
            sfw_valid += 1

        p_wins = p_rec["windows"]
        g_wins = g_rec["windows"]
        if not _scene_has_cn_leak(p_wins):
            cn_clean_cnt += 1
        if _alias_ok(p_wins):
            alias_ok_cnt += 1

        all_lids = [int(r["line_id"]) for r in sc["rows"]]
        g_beats = [b for w in g_wins for b in ((w.get("assistant_json") or {}).get("beats") or [])]
        p_beats = [b for w in p_wins for b in ((w.get("assistant_json") or {}).get("beats") or [])]

        g_tags, g_bnds, _ = _expand_line_tags(g_beats, all_lids)
        p_tags, p_bnds, p_cov = _expand_line_tags(p_beats, all_lids)
        coverages.append(p_cov)

        for lid in all_lids:
            gt = g_tags[lid]
            pt = p_tags[lid]
            y_true_all.append(gt)
            y_pred_all.append(pt)
            if is_r18:
                y_true_r18.append(gt)
                y_pred_r18.append(pt)
            else:
                y_true_sfw.append(gt)
                y_pred_sfw.append(pt)

            # Archaic speaker anti-harshness check on SFW scenes
            if not is_r18 and sc.get("has_archaic") and gt in _WARM_TAGS:
                archaic_warm_total += 1
                if pt not in _HARSH_TAGS:
                    archaic_warm_kept += 1

        # Beat boundary F1 with ±2 line tolerance
        matched_g: set[int] = set()
        for pb in p_bnds:
            hit = next((gb for gb in g_bnds if gb not in matched_g and abs(pb - gb) <= 2), None)
            if hit is not None:
                matched_g.add(hit)
                bnd_tp += 1
            else:
                bnd_fp += 1
        bnd_fn += len(g_bnds) - len(matched_g)

        # Multi-speaker perspective differentiation check
        if sc.get("n_speakers", 0) >= 2:
            g_has_multi = any(
                len(set((b.get("speaker_moods") or {}).values())) >= 2 for b in g_beats
            )
            if g_has_multi:
                multi_spk_total += 1
                p_has_multi = any(
                    len(set((b.get("speaker_moods") or {}).values())) >= 2 for b in p_beats
                )
                if p_has_multi:
                    multi_spk_diff += 1

    f1_all, acc_all = _macro_f1(y_true_all, y_pred_all)
    f1_sfw, acc_sfw = _macro_f1(y_true_sfw, y_pred_sfw)
    f1_r18, acc_r18 = _macro_f1(y_true_r18, y_pred_r18)
    bnd_p = bnd_tp / max(1, bnd_tp + bnd_fp)
    bnd_r = bnd_tp / max(1, bnd_tp + bnd_fn)
    bnd_f1 = (2 * bnd_p * bnd_r / (bnd_p + bnd_r)) if (bnd_p + bnd_r) > 0 else 0.0

    return {
        "eval_scenes": total,
        "valid_scenes": valid_cnt,
        "json_valid_rate": round(valid_cnt / max(1, total), 4),
        "zero_cn_leak_rate": round(cn_clean_cnt / max(1, valid_cnt), 4),
        "alias_compliance_rate": round(alias_ok_cnt / max(1, valid_cnt), 4),
        "mean_line_coverage": round(sum(coverages) / max(1, len(coverages)), 4),
        "mood_tag_macro_f1": round(f1_all, 4),
        "mood_tag_accuracy": round(acc_all, 4),
        "beat_boundary_f1": round(bnd_f1, 4),
        "archaic_non_harsh_rate": round(archaic_warm_kept / max(1, archaic_warm_total), 4),
        "multi_perspective_rate": round(multi_spk_diff / max(1, multi_spk_total), 4),
        "sfw": {
            "valid_rate": round(sfw_valid / max(1, sfw_total), 4),
            "mood_macro_f1": round(f1_sfw, 4),
            "mood_accuracy": round(acc_sfw, 4),
        },
        "nsfw": {
            "valid_rate": round(r18_valid / max(1, r18_total), 4),
            "mood_macro_f1": round(f1_r18, 4),
            "mood_accuracy": round(acc_r18, 4),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Scene Director candidate against Thinking Teacher gold.")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    res = evaluate_predictions(args.manifest, args.gold, args.pred)
    txt = json.dumps(res, indent=2, ensure_ascii=False)
    print(txt)
    if args.out:
        args.out.write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
