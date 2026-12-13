"""Read-only RPG Maker face cropping, MV/MZ XOR image decryption, and Show Picture 231 portrait ranking."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

from rpgv.config import WorkspaceConfig
from rpgv.db import ProjectDB
from rpgv.script.speaker import build_cast_file

logger = logging.getLogger(__name__)

_ENCRYPTED_EXTS = {".rpgmvp", ".png_"}
_PLAIN_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
_ALL_IMAGE_EXTS = _PLAIN_IMAGE_EXTS | _ENCRYPTED_EXTS

_RE_EXCLUDED_PIC = re.compile(
    r"(?:^|[_\-\s/\\])("
    r"bg|back|background|black|white|frame|window|ui|menu|effect|fx|shadow|flash|fade|"
    r"title|map|screen|cg_bg|msg|message|dialog|balloon|hud|bar|gauge|cursor|icon|"
    r"light|fog|rain|snow|cloud|sky|filter|overlay|mask|vignette|cutin_bg|blackout"
    r")(?:[_\-\s\d]|$)",
    re.IGNORECASE,
)


_RE_FACE_SUFFIX = re.compile(r"(?:_?fc\d+[a-z]*|_?face\d*)$", re.IGNORECASE)
_RE_GENERIC_SHEET = re.compile(
    r"^(?:actor|people|monster|nature|evil|vehicle|character|hero|party|sf_actor|sf_people|sf_monster)\d*$",
    re.IGNORECASE,
)


def extract_face_stem(face_name: str) -> str:
    """Extract normalized character-specific stem from an RPG Maker face sheet name (empty for generic sheets like Actor1)."""
    raw = Path((face_name or "").strip()).stem.strip().lower()
    if not raw:
        return ""
    stem = _RE_FACE_SUFFIX.sub("", raw).strip("_- ") or raw
    if _RE_GENERIC_SHEET.match(stem):
        return ""
    return stem


def _picture_matches_speaker_stems(pic_name: str, speaker_stems: set[str], other_stems: set[str]) -> bool:
    """Ensure a Show Picture filename plausibly belongs to this speaker rather than another on-screen character."""
    if not speaker_stems:
        return True
    p = Path((pic_name or "").strip()).stem.lower()
    if not p:
        return False
    # Tokenize by underscores/hyphens/spaces/digits for accurate boundary matching
    tokens = [t for t in re.split(r"[^a-z0-9]+", p) if t]
    joined = "_" + "_".join(tokens) + "_"
    for st in speaker_stems:
        if len(st) < 3:
            continue
        if f"_{st}_" in joined or p.startswith(st) or f"_{st}" in p:
            return True
        # Also allow stripping trailing digit for numbered actor sheets (e.g. 'alice0' matching 'alice0' or 'alice')
        base_alpha = re.sub(r"\d+$", "", st)
        if len(base_alpha) >= 4 and (f"_{base_alpha}_" in joined or f"_{base_alpha}" in p):
            # Only match base_alpha if no MORE specific other stem matches (e.g. 'alice8th' vs 'alice')
            if not any(
                ost != st and len(ost) > len(base_alpha) and ost.startswith(base_alpha) and f"_{ost}" in joined
                for ost in other_stems
            ):
                return True
    return False


def is_excluded_picture_name(name: str) -> bool:
    """Return True if a Show Picture filename strongly indicates a background, UI frame, or effect."""
    s = (name or "").strip()
    if not s:
        return True
    return bool(_RE_EXCLUDED_PIC.search(s))


def _read_mv_mz_encryption_key(cfg: WorkspaceConfig) -> str:
    """Read 32-hex encryptionKey from System.json if present."""
    candidates = [
        Path(cfg.data_dir) / "System.json",
        Path(cfg.game_dir) / "www" / "data" / "System.json",
        Path(cfg.game_dir) / "data" / "System.json",
    ]
    for p in candidates:
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8-sig"))
                key = str(data.get("encryptionKey") or "").strip()
                if len(key) >= 32:
                    return key[:32]
            except Exception:
                continue
    return ""


def decrypt_mv_mz_image_bytes(raw: bytes, hex_key: str) -> bytes:
    """Pure-Python read-only XOR decoder for RPG Maker MV (.rpgmvp) and MZ (.png_) images."""
    if len(raw) < 32:
        raise ValueError("Encrypted image payload too short.")
    key = bytes.fromhex(hex_key.strip()[:32])
    if len(key) != 16:
        raise ValueError("Invalid MV/MZ encryption key length.")
    # RPG Maker header is 16 bytes (starts with b'RPGMV' or similar fake header); next 16 bytes are XORed
    body = raw[16:]
    header_plain = bytes(body[i] ^ key[i] for i in range(16))
    return header_plain + body[16:]


def _load_image_readonly(path: Path, hex_key: str = "") -> Image.Image | None:
    """Open plain or MV/MZ encrypted image file into RGBA Pillow Image without touching game files."""
    try:
        raw = path.read_bytes()
        if path.suffix.lower() in _ENCRYPTED_EXTS:
            if not hex_key:
                return None
            raw = decrypt_mv_mz_image_bytes(raw, hex_key)
        img = Image.open(io.BytesIO(raw))
        img.load()
        return img.convert("RGBA")
    except Exception as exc:
        logger.warning("Failed to load image %s: %s", path, exc)
        return None


def crop_face_image(sheet: Image.Image, face_index: int) -> Image.Image:
    """Crop one cell from a standard 4x2 RPG Maker face sheet (handles MV/MZ 144x144, VX Ace 96x96, HD)."""
    w, h = sheet.size
    if w < 4 or h < 2:
        return sheet.copy()
    # Some games store single-character face images (square or 1-row)
    if abs(w - h) <= 4 and face_index == 0:
        return sheet.copy()
    idx = max(0, int(face_index)) % 8
    col = idx % 4
    row = idx // 4
    cell_w = w // 4
    cell_h = h // 2
    box = (col * cell_w, row * cell_h, (col + 1) * cell_w, (row + 1) * cell_h)
    return sheet.crop(box)


def _safe_stem(name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_\-]+", "_", name.strip()).strip("_").lower()
    if clean and len(clean) <= 40 and re.fullmatch(r"[a-zA-Z0-9_\-]+", name.strip()):
        return clean
    h = hashlib.sha1(name.strip().encode("utf-8")).hexdigest()[:10]
    prefix = clean[:20] if clean else "img"
    return f"{prefix}_{h}"


def _build_image_index(dirs: list[Path]) -> dict[str, Path]:
    """Build case-insensitive lookup mapping normalized relative stem (and filename stem) -> Path."""
    index: dict[str, Path] = {}
    for base in dirs:
        if not base.exists() or not base.is_dir():
            continue
        for p in base.rglob("*"):
            if not p.is_file():
                continue
            ext = p.suffix.lower()
            if ext not in _ALL_IMAGE_EXTS:
                continue
            rel = str(p.relative_to(base)).replace("\\", "/")
            stem_rel = rel[: -len(p.suffix)].lower()
            stem_flat = p.stem.lower()
            # Prefer plain images over encrypted ones if both exist
            for key in (stem_rel, stem_flat):
                existing = index.get(key)
                if existing is None or (
                    existing.suffix.lower() in _ENCRYPTED_EXTS and ext in _PLAIN_IMAGE_EXTS
                ):
                    index[key] = p
    return index


def _locate_asset_dirs(cfg: WorkspaceConfig) -> tuple[list[Path], list[Path]]:
    """Return candidate (face_dirs, picture_dirs) for the configured game and optional decrypted folder."""
    roots: list[Path] = [Path(cfg.game_dir)]
    if cfg.decrypted_dir:
        roots.append(Path(cfg.decrypted_dir))
    face_dirs: list[Path] = []
    pic_dirs: list[Path] = []
    for r in roots:
        if cfg.engine in ("mv", "mz"):
            for sub in (r / "www" / "img", r / "img"):
                face_dirs.append(sub / "faces")
                pic_dirs.append(sub / "pictures")
        else:
            for sub in (r / "Graphics", r / "graphics"):
                face_dirs.append(sub / "Faces")
                pic_dirs.append(sub / "Pictures")
    return face_dirs, pic_dirs


def _image_portrait_score(img: Image.Image) -> tuple[bool, float]:
    """Check whether image looks like a character portrait rather than a full-screen background/UI strip."""
    w, h = img.size
    if w < 32 or h < 32:
        return False, 0.0
    ratio = w / float(h)
    if ratio < 0.2 or ratio > 2.6:
        return False, 0.0
    # Sample alpha channel quickly on a 64x64 thumbnail
    small = img.resize((64, 64))
    alpha = small.getchannel("A")
    hist = alpha.histogram()
    transparent_px = sum(hist[:25])
    alpha_ratio = transparent_px / float(64 * 64)
    # Full-screen opaque backgrounds (~816x624 / 640x480 / 1280x720) with almost zero transparency
    if alpha_ratio < 0.02 and w >= 600 and h >= 440:
        return False, 0.0
    bonus = 1.5 if alpha_ratio >= 0.05 else 0.7
    return True, bonus


def _save_thumbnail(img: Image.Image, out_path: Path, max_edge: int = 512) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    copy = img.copy()
    if max(copy.size) > max_edge:
        copy.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    copy.save(out_path, format="PNG", compress_level=1)


def extract_workspace_assets(
    cfg: WorkspaceConfig,
    db: ProjectDB,
    ws: Path,
    *,
    max_portraits_per_speaker: int = 3,
    force_refresh: bool = False,
) -> dict[str, int]:
    """Extract cropped 4x2 faces and top-ranked heuristic Show Picture (231) portraits for all speakers."""
    face_dirs, pic_dirs = _locate_asset_dirs(cfg)
    face_index = _build_image_index(face_dirs)
    pic_index = _build_image_index(pic_dirs)
    hex_key = _read_mv_mz_encryption_key(cfg) if cfg.engine in ("mv", "mz") else ""

    faces_out = ws / "assets" / "faces"
    portraits_out = ws / "assets" / "portraits"

    speakers = db.get_speakers(enabled_only=False)
    speaker_ids = {s["speaker_id"] for s in speakers}

    # Gather face + picture usage counts per speaker from active lines
    rows = db.conn.execute(
        """
        SELECT speaker_id, face_name, face_index, picture_name
        FROM lines
        WHERE status != 'skipped' AND speaker_id IS NOT NULL
        """
    ).fetchall()

    spk_faces: dict[str, Counter[tuple[str, int]]] = defaultdict(Counter)
    spk_pics: dict[str, Counter[str]] = defaultdict(Counter)
    pic_speaker_spread: dict[str, set[str]] = defaultdict(set)

    for r in rows:
        sid = r["speaker_id"]
        if sid not in speaker_ids:
            continue
        fn = (r["face_name"] or "").strip()
        if fn:
            spk_faces[sid][(fn, int(r["face_index"] or 0))] += 1
        pn = (r["picture_name"] or "").strip()
        if pn and not is_excluded_picture_name(pn):
            spk_pics[sid][pn] += 1
            pic_speaker_spread[pn].add(sid)

    # Also include speakers.face_key if lines lacked face_name
    for sp in speakers:
        sid = sp["speaker_id"]
        fk = (sp.get("face_key") or "").strip()
        if fk and ":" in fk and not spk_faces[sid]:
            fn, idx_s = fk.rsplit(":", 1)
            if fn.strip() and idx_s.isdigit():
                spk_faces[sid][(fn.strip(), int(idx_s))] += 1

    # Build per-speaker normalized face stems to eliminate cross-character Show Picture (231) pollution
    spk_stems: dict[str, set[str]] = {}
    all_stems: set[str] = set()
    for sp in speakers:
        sid = sp["speaker_id"]
        stems = {extract_face_stem(fname) for (fname, _), _ in spk_faces[sid].items() if extract_face_stem(fname)}
        spk_stems[sid] = stems
        all_stems.update(stems)

    active_speaker_count = max(1, len([s for s in speakers if s["speaker_id"] != "narrator"]))
    sheet_cache: dict[Path, Image.Image | None] = {}
    pic_eval_cache: dict[str, tuple[bool, float, Path | None]] = {}

    faces_extracted = 0
    portraits_extracted = 0
    speakers_updated = 0
    pending_updates: list[tuple[str, str, str]] = []
    max_pic_candidates = max(6, max_portraits_per_speaker * 3)

    for sp in speakers:
        sid = sp["speaker_id"]
        collected: list[str] = []

        # 1. Extract primary cropped face (and up to 1 alternate expression face)
        for (fname, fidx), _ in spk_faces[sid].most_common(2):
            lookup = fname.replace("\\", "/").lower()
            src = face_index.get(lookup) or face_index.get(Path(fname).stem.lower())
            if src is None:
                continue
            rel = f"assets/faces/{_safe_stem(fname)}_{fidx}.png"
            out_file = ws / rel
            if not out_file.exists():
                if src not in sheet_cache:
                    if len(sheet_cache) >= 64:
                        sheet_cache.clear()
                    sheet_cache[src] = _load_image_readonly(src, hex_key)
                sheet = sheet_cache[src]
                if sheet is None:
                    continue
                cropped = crop_face_image(sheet, fidx)
                _save_thumbnail(cropped, out_file, max_edge=256)
                faces_extracted += 1
            if rel not in collected:
                collected.append(rel)

        # 2. Pre-rank Show Picture (231) candidates by frequency * exclusivity before decoding images
        my_stems = spk_stems.get(sid, set())
        other_stems = all_stems - my_stems if my_stems else set()
        pre_candidates: list[tuple[float, int, int, str]] = []
        for pic_name, freq in spk_pics[sid].items():
            if my_stems and not _picture_matches_speaker_stems(pic_name, my_stems, other_stems):
                continue
            spread = len(pic_speaker_spread[pic_name])
            if active_speaker_count >= 4 and (spread / float(active_speaker_count)) > 0.40:
                continue
            pre_candidates.append((freq / float(spread), freq, spread, pic_name))
        pre_candidates.sort(key=lambda t: t[0], reverse=True)

        ranked_pics: list[tuple[float, str, Path, Image.Image | None]] = []
        for _, freq, spread, pic_name in pre_candidates[:max_pic_candidates]:
            loaded_img: Image.Image | None = None
            if pic_name not in pic_eval_cache:
                lookup = pic_name.replace("\\", "/").lower()
                src = pic_index.get(lookup) or pic_index.get(Path(pic_name).stem.lower())
                if src is None:
                    pic_eval_cache[pic_name] = (False, 0.0, None)
                else:
                    out_probe = ws / f"assets/portraits/{_safe_stem(pic_name)}.png"
                    if out_probe.exists():
                        # Already validated & extracted earlier in this workspace
                        pic_eval_cache[pic_name] = (True, 1.0, src)
                    else:
                        img = _load_image_readonly(src, hex_key)
                        if img is None:
                            pic_eval_cache[pic_name] = (False, 0.0, None)
                        else:
                            ok, bonus = _image_portrait_score(img)
                            pic_eval_cache[pic_name] = (ok, bonus, src)
                            if ok:
                                loaded_img = img
            ok, bonus, src = pic_eval_cache[pic_name]
            if not ok or src is None:
                continue
            exclusivity = 1.0 / float(spread)
            score = freq * exclusivity * bonus
            ranked_pics.append((score, pic_name, src, loaded_img))

        ranked_pics.sort(key=lambda t: t[0], reverse=True)
        for _, pic_name, src, cached_img in ranked_pics[:max_portraits_per_speaker]:
            rel = f"assets/portraits/{_safe_stem(pic_name)}.png"
            out_file = ws / rel
            if not out_file.exists():
                img = cached_img if cached_img is not None else _load_image_readonly(src, hex_key)
                if img is None:
                    continue
                _save_thumbnail(img, out_file, max_edge=512)
                portraits_extracted += 1
            if rel not in collected:
                collected.append(rel)

        if collected:
            existing_primary = sp.get("portrait_path") or ""
            if (
                not force_refresh
                and existing_primary
                and existing_primary in collected
                and (ws / existing_primary).exists()
            ):
                primary = existing_primary
            else:
                primary = collected[0]
            pending_updates.append((primary, json.dumps(collected, ensure_ascii=False), sid))
            speakers_updated += 1
        elif force_refresh and (sp.get("portrait_path") or (sp.get("portraits_json") or "[]") != "[]"):
            pending_updates.append(("", "[]", sid))
            speakers_updated += 1

    if pending_updates:
        with db.conn:
            db.conn.executemany(
                "UPDATE speakers SET portrait_path = ?, portraits_json = ? WHERE speaker_id = ?",
                pending_updates,
            )
            db.bump_rev(commit=False)

    cast_path = ws / "cast" / "cast.json"
    if speakers_updated > 0 or cast_path.exists():
        build_cast_file(db, cast_path)

    return {
        "faces_extracted": faces_extracted,
        "portraits_extracted": portraits_extracted,
        "speakers_updated": speakers_updated,
        "face_files_indexed": len(face_index),
        "picture_files_indexed": len(pic_index),
    }


# --- Lazy Visual + Name Similarity Recommender for Smart Speaker Merging ---

_IMAGE_FEAT_CACHE: dict[str, tuple[float, list[float], list[float]]] = {}
_RE_NAME_NOISE = re.compile(r"['’′`＇\s？?！!・･\.\-—―（）()【】\[\]]+")


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _normalize_vec(v: list[float]) -> list[float]:
    norm = sum(x * x for x in v) ** 0.5
    if norm <= 1e-9:
        return v
    return [x / norm for x in v]


def _get_image_features(path: Path) -> tuple[list[float], list[float]] | None:
    """Compute & cache lightweight pixel-distribution features (64-bin RGB color histogram + 8x8 spatial RGB)."""
    if not path.exists() or not path.is_file():
        return None
    key = str(path)
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    cached = _IMAGE_FEAT_CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1], cached[2]

    try:
        with Image.open(path) as im:
            rgba = im.convert("RGBA")
            # 1. 32x32 sample for 4x4x4 = 64-bin RGB color histogram (ignoring transparent background)
            small32 = rgba.resize((32, 32), Image.Resampling.BILINEAR)
            hist = [0.0] * 64
            for r, g, b, a in small32.getdata():
                if a < 40:
                    continue
                idx = ((r >> 6) << 4) | ((g >> 6) << 2) | (b >> 6)
                hist[idx] += 1.0
            hist_vec = _normalize_vec(hist)

            # 2. 8x8 spatial RGB layout vector (192 floats)
            small8 = rgba.resize((8, 8), Image.Resampling.BILINEAR)
            spatial: list[float] = []
            for r, g, b, a in small8.getdata():
                w = a / 255.0
                spatial.extend(((r / 255.0) * w, (g / 255.0) * w, (b / 255.0) * w))
            spatial_vec = _normalize_vec(spatial)

            _IMAGE_FEAT_CACHE[key] = (mtime, hist_vec, spatial_vec)
            return hist_vec, spatial_vec
    except Exception:
        return None


def _name_similarity(src_name: str, cand_name: str, cand_aliases: list[str] | None = None) -> float:
    from difflib import SequenceMatcher

    a = _RE_NAME_NOISE.sub("", (src_name or "").strip().lower())
    if not a:
        return 0.0
    names_to_check = [cand_name or ""] + list(cand_aliases or [])
    best = 0.0
    for raw_b in names_to_check:
        b = _RE_NAME_NOISE.sub("", raw_b.strip().lower())
        if not b:
            continue
        if a == b:
            return 1.0
        if len(a) >= 2 and len(b) >= 2 and (a in b or b in a):
            ratio = min(len(a), len(b)) / float(max(len(a), len(b)))
            score = 0.78 + 0.20 * ratio
        else:
            seq = SequenceMatcher(None, a, b).ratio()
            set_a, set_b = set(a), set(b)
            jac = len(set_a & set_b) / float(max(1, len(set_a | set_b)))
            score = 0.65 * seq + 0.35 * jac
        if score > best:
            best = score
    return round(min(1.0, best), 4)


def recommend_merge_candidates(
    db: ProjectDB,
    ws: Path,
    source_speaker_id: str,
    *,
    query: str = "",
    limit: int = 25,
    include_visual: bool = True,
) -> list[dict[str, Any]]:
    """Lazily rank merge target candidates by (1) name similarity and (2) cached portrait pixel-distribution similarity."""
    src = db.get_speaker(source_speaker_id)
    if src is None:
        return []

    all_sp = db.get_speakers(enabled_only=False)
    q = (query or "").strip().lower()
    src_name = (src.get("display_name") or "").strip()
    src_rel = (src.get("portrait_path") or "").strip()
    src_feat = _get_image_features(ws / src_rel) if (include_visual and src_rel) else None

    scored: list[dict[str, Any]] = []
    for sp in all_sp:
        sid = sp["speaker_id"]
        if sid == source_speaker_id or sid == "narrator":
            continue
        dname = (sp.get("display_name") or "").strip()
        aliases = json.loads(sp.get("aliases_json") or "[]")
        if q:
            hay = f"{sid} {dname} {' '.join(aliases)} {sp.get('persona_summary') or ''}".lower()
            if q not in hay:
                continue

        name_sim = _name_similarity(src_name, dname, aliases)
        vis_sim = 0.0
        cand_rel = (sp.get("portrait_path") or "").strip()
        if src_feat is not None and cand_rel:
            cfeat = _get_image_features(ws / cand_rel)
            if cfeat is not None:
                h_sim = _cosine(src_feat[0], cfeat[0])
                s_sim = _cosine(src_feat[1], cfeat[1])
                vis_sim = round(max(0.0, min(1.0, 0.65 * h_sim + 0.35 * s_sim)), 4)

        # Prefer higher-frequency enabled characters slightly as tie-breakers
        lc = int(sp.get("line_count") or 0)
        tier_bonus = 0.05 if sp.get("enabled") else 0.0
        # Rank primarily by strongest signal (name or visual), boosted when BOTH match
        combined = max(name_sim * 1.05, vis_sim * 0.92) + 0.25 * min(name_sim, vis_sim) + tier_bonus

        reasons: list[str] = []
        if name_sim >= 0.55:
            reasons.append(f"名字 {int(round(name_sim * 100))}%")
        if vis_sim >= 0.72:
            reasons.append(f"立绘 {int(round(vis_sim * 100))}%")
        if not reasons and q:
            reasons.append("搜索命中")

        scored.append({
            "speaker_id": sid,
            "display_name": dname,
            "role_tier": sp.get("role_tier") or "unknown",
            "enabled": bool(sp.get("enabled")),
            "line_count": lc,
            "portrait_path": cand_rel,
            "name_score": name_sim,
            "visual_score": vis_sim,
            "combined_score": round(combined, 4),
            "reasons": reasons,
        })

    scored.sort(key=lambda x: (x["combined_score"], x["enabled"], x["line_count"]), reverse=True)
    return scored[: max(1, min(limit, 80))]
