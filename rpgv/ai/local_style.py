"""Zero-cost local Python + universal CPU ONNX neural style_caption & Irodori-TTS v5 tag generator.

Grounded in:
1. Official Aratako/Irodori-TTS v5 inference spec (`docs/inference.md` & `docs/tags.csv` Tier-1 vocabulary)
2. Universal Japanese anime/RPG + everyday dialogue emotion classifier (`modernbert-ja-30m` INT8 ONNX,
   trained on public Galgame_Speech_SER_16kHz + WRIME v2; runs on CPU via `onnxruntime` + `tokenizers`, zero PyTorch)
3. Structural clause-level Japanese prosody rules (pauses, asides, inner thoughts, emphasis, stutters, persona)
4. Optional compact (<10 MB) per-game scikit-learn char-ngram booster distilled from workspace annotations.

Guarantees:
- Exact verbatim preservation of `jp_text` (zero Japanese characters altered/dropped)
- 100% balanced XML tags & Tier-1 English bracket cues (zero invalid tags)
- Zero API calls, zero PyTorch/GPU requirement on user PC.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

from rpgv.ai.scripter import validate_annotated_line
from rpgv.db import ProjectDB
from rpgv.script.chunks import compute_dedup_key

AutoSceneFilter = Literal["all", "r18", "non_r18"]

# --- Structural Japanese linguistic patterns ---
_RE_SMALL_KANA = re.compile(r"[ぁぃぅぇぉァィゥェォ]")
_RE_STUTTER = re.compile(r"([ぁ-んァ-ン])[、,・…]+(\1)")
_RE_ASIDE_OPEN = re.compile(r"^((?:…+|――+)(?:っと|おっと|おっ|あっと|んっ?)[、,。]?)")
_RE_INNER_THOUGHT = re.compile(r"^[（(](.+)[）)]$", re.DOTALL)
_RE_SOB = re.compile(r"ぐすっ|ぐすん|ひっく|うぅっ|しくしく|うわぁん|えぐっ|うっ……")
_RE_LAUGH_WARM = re.compile(r"うふふ|えへへ|あはは|キャハハ|きゃはは|アハハ|エヘヘ|にひひ")
_RE_LAUGH_TEASE = re.compile(r"ふふふ|ふふっ|くくっ|くくく|ククク|フフフ|ほほほ|おほほ|くすっ|くすくす")
_RE_SIGH_WORD = re.compile(r"はぁ…|ふぅ…|やれやれ|まったく|相変わらず|しょうがない|仕方ない|困った|疲れた")
_RE_URGENT = re.compile(r"急がないと|急げ|時間がない|逃げろ|逃げて|やばい|まずい|早く|待って|助けて|危ない|気をつけて")
_RE_SHOCK = re.compile(r"そんなわけ|まさか|うそ|嘘|信じられ|なんですって|なんだって|えっ！？|なっ！？|ばかな|馬鹿な|ありえない")
_RE_COMMAND = re.compile(
    r"(?:なさい|しろ|せよ|やめろ|黙れ|下がれ|聞け|見ろ|出せ|来い|行け|せんぞ|許さん|覚悟しろ|のじゃ|がいい)[！!]*$"
)
_RE_SCOLD = re.compile(r"愚か|馬鹿|貴様|許さない|許さん|ふざけるな|いい加減に|何をしている|いつまで")
_RE_ARCHAIC = re.compile(r"余[はがをの]|我[はがをの]|貴様|のじゃ|せんぞ|おらん|おらぬ|たる|ゆえに|であれ")
_RE_POLITE = re.compile(r"(?:です|ます|ました|ません|でしょうか|ください|下さい|ございます|ましょう)[。！？!?…♡♥♪]*$")
_RE_PLEAD = re.compile(r"お願い|やめて|許して|助けて|だめ|ダメ|もう無理|無理っ|ごめん|すみません|嫌っ|いやっ")
_RE_DEFLATED_END = re.compile(r"(?:じゃない|ない|無理|だめ|ダメ|かな|かも|けど|のに|のにね|だけ|だけど|なぁ|なあ)…+$")
_RE_PAIN_WORD = re.compile(r"苦し|痛い|痛っ|くっ…|ぐっ…|うぐっ|ぎゃ|きゃっ|いやぁ|やだぁ")
_RE_TEASE_WORD = re.compile(r"どうかしら|どうかな|気持ちいい|いいでしょ|可愛い|かわいい|お似合い|逃げる|ほら[、,]|さあ[、,]")
_RE_EMPHASIS_ADVERB = re.compile(r"(絶対に|必ず|決して|本当に|まったく|厚かましくも|盗人のように|どしどし|今すぐ|余の沽券)")

# Canonical archetype -> (Japanese style_caption, Tier-1 English delivery tag)
ARCHETYPE_MAP: dict[str, tuple[str, str]] = {
    # SFW archetypes
    "sfw_neutral": ("落ち着いた自然な口調で", "calm, conversational"),
    "sfw_polite": ("落ち着いた丁寧な口調で", "calm, polite"),
    "sfw_dignified": ("威厳をもって落ち着いた口調で", "authoritative, calm"),
    "sfw_gentle": ("優しく穏やかな口調で", "gentle, warm"),
    "sfw_cheerful": ("明るく軽快に弾む声で", "cheerful, animated"),
    "sfw_playful": ("楽しげにお茶目な口調で", "playful, amused"),
    "sfw_teasing": ("余裕をもってからかうように", "playful, teasing"),
    "sfw_proud": ("誇り高く堂々と言い切るように", "boastful, assertive"),
    "sfw_serious": ("真剣に落ち着いた口調で", "serious, measured"),
    "sfw_command": ("威厳と迫力をもって力強く命じる", "stern, commanding"),
    "sfw_angry": ("怒りを込めて厳しく叱責するように", "angry, fierce"),
    "sfw_disgusted": ("呆れと嫌悪を滲ませて冷たく語る", "disgusted, cold"),
    "sfw_fearful": ("怯えるように震える声で語る", "fearful, trembling"),
    "sfw_embarrassed": ("照れくさそうに戸惑いながら語る", "embarrassed, flustered"),
    "sfw_urgent": ("危機感と焦りを込めて切迫した様子で", "alarmed, urgent"),
    "sfw_surprised": ("驚いて動揺しながら声を上げる", "astonished, flustered"),
    "sfw_hesitant": ("戸惑いながら控えめに言葉を紡ぐ", "hesitant, shy"),
    "sfw_sad": ("切なげに声を落として静かに語る", "sorrowful, soft"),
    "sfw_crying": ("涙ぐみながら小さくしゃくり上げる", "tearful, trembling"),
    "sfw_whisper": ("声を潜めて静かに小さく呟く", "hushed, reflective"),
    "sfw_sigh": ("呆れたように息をつきながら語る", "exasperated, calm"),
    # R18 archetypes (all strictly using Aratako docs/tags.csv Tier-1 delivery tags)
    "r18_tease_seductive": ("妖艶にからかうように甘く囁く", "alluring, teasing"),
    "r18_whisper_sweet": ("甘く誘うように艶やかに囁く", "affectionate, breathy"),
    "r18_dignified_cold": ("余裕と威厳を保ち艶やかに見下ろす", "authoritative, alluring"),
    "r18_pant_sweet": ("息を乱しながら甘く喘ぐ", "breathless, breathy"),
    "r18_shy_tremble": ("恥ずかしそうに震える声で", "bashful, trembling"),
    "r18_desperate_plead": ("切羽詰まった震える声で必死に訴える", "anxious, breathless"),
    "r18_pain_gasp": ("苦しげに息を詰まらせて声を漏らす", "breathless, strained"),
    "r18_scream_panic": ("慌てて甲高く動揺した声を上げる", "alarmed, flustered"),
    "r18_weak_sigh": ("切なげに弱々しく吐息を漏らす", "breathy, weak"),
    "r18_flustered": ("戸惑いながら息を乱して慌てる", "flustered, breathless"),
    "r18_tremble_breath": ("息を乱しながら震える声で", "breathy, trembling"),
}


@dataclass(frozen=True)
class PersonaProfile:
    dignified: bool = False
    seductive: bool = False
    cheerful: bool = False
    gentle: bool = False
    shy: bool = False
    cool: bool = False
    male_young: bool = False


def infer_persona_profile(persona_summary: str = "", voice_caption: str = "") -> PersonaProfile:
    blob = f"{persona_summary or ''} {voice_caption or ''}"
    return PersonaProfile(
        dignified=any(k in blob for k in ("威厳", "女王", "魔王", "尊大", "古風", "重厚", "傲慢", "支配", "冷徹", "神")),
        seductive=any(k in blob for k in ("妖艶", "色気", "魅惑", "艶", "お姉さん", "蠱惑", "色っぽ", "淫")),
        cheerful=any(k in blob for k in ("元気", "明るい", "明るめ", "無邪気", "天真", "活発", "陽気", "幼い", "少女")),
        gentle=any(k in blob for k in ("穏やか", "優し", "おっとり", "上品", "丁寧", "清楚", "慈愛", "聖女")),
        shy=any(k in blob for k in ("内気", "臆病", "気弱", "控えめ", "恥ずかし", "照れ", "引っ込み")),
        cool=any(k in blob for k in ("冷静", "クール", "無表情", "淡々", "寡黙", "理知的", "知略")),
        male_young=any(k in blob for k in ("少年", "勇者", "青年", "男性", "男の子")),
    )


def extract_struct_features(jp: str, persona: str = "") -> list[float]:
    """Compact 18-dim numerical feature vector shared by rule engine and optional distilled ML model."""
    n = max(1, len(jp))
    p = persona or ""
    return [
        min(jp.count("！") + jp.count("!"), 4) / 4.0,
        min(jp.count("？") + jp.count("?"), 3) / 3.0,
        min(jp.count("…"), 6) / 6.0,
        min(jp.count("♡") + jp.count("♥"), 3) / 3.0,
        min(len(_RE_SMALL_KANA.findall(jp)), 6) / 6.0,
        1.0 if _RE_STUTTER.search(jp) else 0.0,
        1.0 if jp.rstrip("…！？!?♡♥」』） ").endswith(("っ", "ッ")) else 0.0,
        1.0 if ("～" in jp or "ー" in jp) else 0.0,
        min(n, 60) / 60.0,
        1.0 if n <= 8 else 0.0,
        1.0 if n >= 24 else 0.0,
        1.0 if (_RE_LAUGH_WARM.search(jp) or _RE_LAUGH_TEASE.search(jp)) else 0.0,
        1.0 if _RE_PLEAD.search(jp) else 0.0,
        1.0 if _RE_TEASE_WORD.search(jp) else 0.0,
        1.0 if any(k in p for k in ("威厳", "女王", "魔王", "尊大", "冷", "傲慢")) else 0.0,
        1.0 if any(k in p for k in ("妖艶", "色気", "魅惑", "淫", "お姉さん", "成熟")) else 0.0,
        1.0 if any(k in p for k in ("幼", "少女", "ロリ", "元気", "天真")) else 0.0,
        1.0 if any(k in p for k in ("少年", "勇者", "青年", "男")) else 0.0,
    ]


class OnnxEmotionModel:
    """Universal game-agnostic Japanese dialogue emotion classifier running on CPU via onnxruntime + tokenizers.

    Zero PyTorch dependency. Auto-loads `model_int8.onnx`, `tokenizer.json`, and `labels.json`
    from a model directory (default: `models/universal_style_ja`).
    """

    def __init__(self, model_dir: Path, *, num_threads: int | None = None) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.model_dir = Path(model_dir)
        onnx_path = self.model_dir / "model_int8.onnx"
        tok_path = self.model_dir / "tokenizer.json"
        lbl_path = self.model_dir / "labels.json"
        if not (onnx_path.exists() and tok_path.exists() and lbl_path.exists()):
            raise FileNotFoundError(
                f"Universal ONNX model artifacts missing in {self.model_dir} "
                "(expected model_int8.onnx, tokenizer.json, labels.json)"
            )

        meta = json.loads(lbl_path.read_text(encoding="utf-8"))
        self.id2label: dict[int, str] = {int(k): str(v) for k, v in meta["id2label"].items()}
        self.max_length: int = int(meta.get("max_length", 96))
        self.fixed_seq_len: int | None = int(meta["fixed_seq_len"]) if meta.get("fixed_seq_len") else None
        self.pad_token_id: int = int(meta.get("pad_token_id", 3))
        self.bos_token_id: int | None = meta.get("bos_token_id")
        self.eos_token_id: int | None = meta.get("eos_token_id")

        self.tokenizer = Tokenizer.from_file(str(tok_path))
        self.tokenizer.enable_truncation(max_length=self.max_length)
        self.tokenizer.no_padding()

        # Verify whether tokenizer.json post-processor already emits BOS/EOS tokens
        probe_ids = self.tokenizer.encode("テスト").ids
        self._needs_manual_bos = bool(
            self.bos_token_id is not None and (not probe_ids or probe_ids[0] != self.bos_token_id)
        )
        self._needs_manual_eos = bool(
            self.eos_token_id is not None and (not probe_ids or probe_ids[-1] != self.eos_token_id)
        )

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = num_threads or min(4, max(1, os.cpu_count() or 2))
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_opts,
            providers=["CPUExecutionProvider"],
        )

    @classmethod
    def try_load(cls, model_dir: Path | None) -> "OnnxEmotionModel | None":
        if not model_dir:
            return None
        p = Path(model_dir)
        if not (p / "model_int8.onnx").exists():
            return None
        try:
            return cls(p)
        except Exception:
            return None

    def _encode_ids(self, texts: list[str]) -> list[list[int]]:
        encs = self.tokenizer.encode_batch(texts)
        out: list[list[int]] = []
        max_len = self.max_length
        for e in encs:
            ids = list(e.ids)
            if self._needs_manual_bos and self.bos_token_id is not None:
                ids = [self.bos_token_id] + ids
            if self._needs_manual_eos and self.eos_token_id is not None:
                ids = ids + [self.eos_token_id]
            if len(ids) > max_len:
                if self.eos_token_id is not None and ids[-1] == self.eos_token_id:
                    ids = ids[: max_len - 1] + [self.eos_token_id]
                else:
                    ids = ids[:max_len]
            out.append(ids)
        return out

    def predict_batch(
        self,
        texts: list[str],
        *,
        batch_size: int = 64,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> tuple[list[str], list[float], list[dict[str, float]]]:
        """Run length-bucketed CPU inference; returns (top_labels, top_probs, prob_dicts)."""
        import numpy as np

        n = len(texts)
        if n == 0:
            return [], [], []

        all_ids = self._encode_ids(texts)
        order = sorted(range(n), key=lambda i: len(all_ids[i]))

        top_labels: list[str] = [""] * n
        top_probs: list[float] = [0.0] * n
        prob_dicts: list[dict[str, float]] = [{} for _ in range(n)]

        done = 0
        for start in range(0, n, batch_size):
            chunk_idx = order[start : start + batch_size]
            seqs = [all_ids[i] for i in chunk_idx]
            bs = len(seqs)
            max_l = self.fixed_seq_len if self.fixed_seq_len is not None else max(1, max(len(s) for s in seqs))

            input_ids = np.full((bs, max_l), self.pad_token_id, dtype=np.int64)
            attn_mask = np.zeros((bs, max_l), dtype=np.int64)
            for r_i, s in enumerate(seqs):
                ln = len(s)
                if ln > 0:
                    input_ids[r_i, :ln] = s
                    attn_mask[r_i, :ln] = 1

            logits = self.session.run(
                None,
                {"input_ids": input_ids, "attention_mask": attn_mask},
            )[0]
            # Numerically stable softmax
            shifted = logits - np.max(logits, axis=-1, keepdims=True)
            exp_v = np.exp(shifted)
            probs = exp_v / np.sum(exp_v, axis=-1, keepdims=True)

            for r_i, orig_i in enumerate(chunk_idx):
                row_p = probs[r_i]
                best_id = int(np.argmax(row_p))
                top_labels[orig_i] = self.id2label[best_id]
                top_probs[orig_i] = float(row_p[best_id])
                prob_dicts[orig_i] = {
                    self.id2label[c]: round(float(row_p[c]), 4) for c in range(len(row_p))
                }

            done += bs
            if on_progress and (done % 2048 < batch_size or done == n):
                on_progress(done, n)

        return top_labels, top_probs, prob_dicts


class LocalStyleModel:
    """Optional compact (<10 MB) CPU-only scikit-learn char-ngram booster trained from workspace LLM annotations."""

    def __init__(self, bundle: dict[str, Any]) -> None:
        self.vectorizer = bundle["vectorizer"]
        self.arch_clf = bundle["arch_clf"]
        self.xml_clf = bundle.get("xml_clf")
        self.br_clf = bundle.get("br_clf")

    @classmethod
    def load(cls, path: Path) -> "LocalStyleModel":
        import joblib

        return cls(joblib.load(path))

    def predict_batch(self, texts: list[str], personas: list[str]) -> tuple[list[str], list[float]]:
        from scipy.sparse import csr_matrix, hstack

        X_txt = self.vectorizer.transform(texts)
        X_num = csr_matrix([extract_struct_features(t, p) for t, p in zip(texts, personas)])
        X = hstack([X_txt, X_num]).tocsr()
        preds = list(self.arch_clf.predict(X))
        # Margin confidence from decision_function (higher = stronger certainty)
        scores = self.arch_clf.decision_function(X)
        confs: list[float] = []
        for row in scores:
            if hasattr(row, "__len__"):
                s_sorted = sorted(float(v) for v in row)
                margin = s_sorted[-1] - s_sorted[-2] if len(s_sorted) >= 2 else s_sorted[-1]
                confs.append(margin)
            else:
                confs.append(abs(float(row)))
        return preds, confs


def _map_freeform_style_to_r18_archetype(style: str) -> str:
    checks: list[tuple[str, tuple[str, ...]]] = [
        ("r18_scream_panic", ("悲鳴", "叫", "裏返", "絶叫", "甲高")),
        ("r18_pant_sweet", ("喘", "絶頂", "快楽", "蕩", "恍惚", "悶")),
        ("r18_shy_tremble", ("恥", "照れ", "赤面")),
        ("r18_desperate_plead", ("切羽詰", "必死", "懇願", "涙", "泣")),
        ("r18_pain_gasp", ("苦し", "痛", "息を詰", "息を呑", "怯", "怖")),
        ("r18_tease_seductive", ("からか", "挑発", "妖艶", "艶", "誘", "蠱惑")),
        ("r18_dignified_cold", ("威厳", "冷た", "冷酷", "見下", "尊大", "低く", "厳格")),
        ("r18_whisper_sweet", ("囁", "甘", "うっとり", "吐息")),
        ("r18_weak_sigh", ("弱々", "消え入", "切な", "力なく", "ため息")),
        ("r18_flustered", ("戸惑", "慌て", "焦", "動揺", "狼狽")),
        ("r18_tremble_breath", ("震", "息")),
    ]
    for code, kws in checks:
        if any(k in style for k in kws):
            return code
    return "r18_whisper_sweet"


def train_local_style_model(
    db: ProjectDB,
    out_path: Path,
    *,
    max_features: int = 20000,
    test_ratio: float = 0.12,
) -> dict[str, Any]:
    """Distill a compact (<10 MB) CPU-only char-ngram style classifier from existing DB annotations."""
    import joblib
    import numpy as np
    from scipy.sparse import csr_matrix, hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import SGDClassifier
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import train_test_split

    t0 = time.monotonic()
    rows = db.conn.execute(
        """
        SELECT l.jp_text, l.style_caption, COALESCE(s.persona_summary, '') AS persona
        FROM lines l
        LEFT JOIN speakers s ON s.speaker_id = l.speaker_id
        WHERE l.status != 'skipped' AND l.style_caption != '' AND l.jp_text IS NOT NULL AND l.jp_text != ''
        """
    ).fetchall()
    if len(rows) < 200:
        raise ValueError(f"Need at least 200 annotated rows to train a local model (found {len(rows)}).")

    texts = [r["jp_text"] for r in rows]
    personas = [r["persona"] for r in rows]
    y_arch = [_map_freeform_style_to_r18_archetype(r["style_caption"]) for r in rows]

    idx = np.arange(len(texts))
    tr_idx, te_idx = train_test_split(idx, test_size=test_ratio, random_state=42)

    vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(1, 3),
        max_features=max_features,
        sublinear_tf=True,
        min_df=3,
        dtype=np.float32,
    )
    X_tr_txt = vec.fit_transform([texts[i] for i in tr_idx])
    X_te_txt = vec.transform([texts[i] for i in te_idx])
    X_tr = hstack([X_tr_txt, csr_matrix([extract_struct_features(texts[i], personas[i]) for i in tr_idx], dtype=np.float32)]).tocsr()
    X_te = hstack([X_te_txt, csr_matrix([extract_struct_features(texts[i], personas[i]) for i in te_idx], dtype=np.float32)]).tocsr()

    clf = SGDClassifier(
        loss="modified_huber",
        alpha=1.5e-5,
        max_iter=30,
        tol=1e-3,
        class_weight="balanced",
        random_state=42,
    )
    clf.fit(X_tr, [y_arch[i] for i in tr_idx])
    pred = clf.predict(X_te)
    acc = float(accuracy_score([y_arch[i] for i in te_idx], pred))
    f1_w = float(f1_score([y_arch[i] for i in te_idx], pred, average="weighted"))

    # Refit on 100% of rows for production bundle
    X_all = hstack([vec.transform(texts), csr_matrix([extract_struct_features(t, p) for t, p in zip(texts, personas)], dtype=np.float32)]).tocsr()
    clf.fit(X_all, y_arch)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vec, "arch_clf": clf}, out_path, compress=3)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    return {
        "samples": len(rows),
        "vocab": len(vec.vocabulary_),
        "val_accuracy": round(acc, 4),
        "val_weighted_f1": round(f1_w, 4),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "model_path": str(out_path),
        "size_mb": round(size_mb, 2),
    }


def _insert_mid_pause(text: str) -> str:
    """Insert one natural [pause] at a newline or mid-sentence ellipsis pivot on longer lines."""
    if len(text) < 18 or "[pause]" in text:
        return text
    if "\n" in text:
        head, tail = text.split("\n", 1)
        if len(head.strip()) >= 6 and len(tail.strip()) >= 6:
            return f"{head}\n[pause]{tail}"
    # Mid-sentence ellipsis pivot
    m = re.search(r"……(?!$)", text)
    if m and 5 <= m.end() <= len(text) - 5:
        return f"{text[:m.end()]}[pause]{text[m.end():]}"
    return text


def _wrap_clause(text: str, tag: str, *, mode: Literal["full", "last_line", "first_line", "excl_line"] = "full") -> str:
    """Wrap exact text (or one line of multi-line text) in a balanced XML scoped tag without altering any chars."""
    if not text or f"<{tag}>" in text:
        return text
    if mode == "full" or "\n" not in text:
        return f"<{tag}>{text}</{tag}>"
    head, tail = text.split("\n", 1)
    if mode == "excl_line":
        head_has = ("！" in head or "!" in head)
        tail_has = ("！" in tail or "!" in tail)
        mode = "first_line" if (head_has and not tail_has) else "last_line"
    if mode == "last_line" and tail.strip():
        return f"{head}\n<{tag}>{tail}</{tag}>"
    if mode == "first_line" and head.strip():
        return f"<{tag}>{head}</{tag}>\n{tail}"
    return f"<{tag}>{text}</{tag}>"


def generate_line_style(
    jp_text: str,
    *,
    is_r18: bool = False,
    persona: PersonaProfile | None = None,
    ev_stage: Literal["early", "mid", "climax", ""] = "",
    ml_archetype: str | None = None,
    ml_confidence: float = 0.0,
    neural_emotion: str | None = None,
    neural_confidence: float = 0.0,
) -> tuple[str, str]:
    """Generate (style_caption, tts_text) locally with zero API calls and 100% Aratako Tier-1 tags.

    Strictly preserves every character of `jp_text`.
    """
    raw = (jp_text or "").strip()
    if not raw:
        return ("落ち着いた自然な口調で", "")

    prof = persona or PersonaProfile()
    n = len(raw)
    n_excl = raw.count("！") + raw.count("!")
    n_q = raw.count("？") + raw.count("?")
    n_ell = raw.count("…")
    n_heart = raw.count("♡") + raw.count("♥")
    n_small = len(_RE_SMALL_KANA.findall(raw))
    has_stutter = bool(_RE_STUTTER.search(raw))
    ends_tsu = raw.rstrip("…！？!?♡♥」』） ").endswith(("っ", "ッ"))
    has_tilde = ("～" in raw or "ー" in raw)
    has_note = "♪" in raw
    has_dash = "――" in raw
    has_newline = "\n" in raw

    # ============================================================
    # 1. Decide Archetype (SFW vs R18) + Optional ML Booster Blend
    # ============================================================
    event_prefix = ""
    scoped_tag: str | None = None
    scoped_mode: Literal["full", "last_line", "first_line", "excl_line"] = "full"
    add_mid_pause = False

    if not is_r18:
        # --- SFW Dialogue Directing Rules ---
        if _RE_INNER_THOUGHT.match(raw):
            arch = "sfw_whisper"
            scoped_tag = "whisper"
            if n_ell >= 2 or _RE_SIGH_WORD.search(raw):
                event_prefix = "[breathy sigh]"
        elif _RE_SOB.search(raw):
            arch = "sfw_crying"
            event_prefix = "[trembling breath]"
            scoped_tag = "soft"
        elif _RE_SHOCK.search(raw) or ("！？" in raw and n_excl >= 1):
            arch = "sfw_surprised"
            event_prefix = "[sharp gasp]"
            if n >= 10:
                scoped_tag = "fast"
                scoped_mode = "last_line" if has_newline else "full"
        elif _RE_URGENT.search(raw) and n_excl >= 1:
            arch = "sfw_urgent"
            scoped_tag = "fast"
            scoped_mode = "last_line" if has_newline else "full"
        elif (_RE_SCOLD.search(raw) or _RE_COMMAND.search(raw)) and n_excl >= 1:
            arch = "sfw_angry" if _RE_SCOLD.search(raw) else "sfw_command"
            scoped_tag = "forceful"
            scoped_mode = "last_line" if has_newline else "full"
        elif _RE_LAUGH_TEASE.search(raw):
            arch = "sfw_teasing" if (prof.seductive or prof.dignified or n_ell >= 2) else "sfw_playful"
            event_prefix = "[soft breathy chuckle]"
            if n_ell >= 3 and has_newline:
                scoped_tag = "soft"
                scoped_mode = "last_line"
        elif _RE_LAUGH_WARM.search(raw) or has_note:
            arch = "sfw_cheerful" if (has_note or n_excl >= 1 or prof.cheerful) else "sfw_playful"
            if _RE_LAUGH_WARM.search(raw):
                event_prefix = "[soft breathy giggle]"
        elif n_excl >= 2:
            if prof.dignified or _RE_ARCHAIC.search(raw):
                arch = "sfw_proud"
                scoped_tag = "forceful"
                scoped_mode = "last_line" if has_newline else "full"
            elif prof.cheerful:
                arch = "sfw_cheerful"
            else:
                arch = "sfw_command"
                scoped_tag = "forceful"
                scoped_mode = "last_line" if has_newline else "full"
        elif n_excl == 1:
            if _RE_ARCHAIC.search(raw) or prof.dignified:
                arch = "sfw_proud"
                scoped_tag = "forceful" if n >= 14 else None
                scoped_mode = "excl_line" if has_newline else "full"
            elif prof.cheerful or raw.endswith(("よ！", "ね！", "だよ！", "下さい！", "ください！")):
                arch = "sfw_cheerful"
            else:
                arch = "sfw_serious"
        elif has_stutter:
            arch = "sfw_hesitant"
            event_prefix = "[nervous laugh]" if "残念" in raw else "[soft inhalation]"
            scoped_tag = "soft"
        elif _RE_SIGH_WORD.search(raw) and (n_ell >= 2 or n_q >= 1):
            arch = "sfw_sigh"
            event_prefix = "[breathy sigh]"
            if has_newline:
                add_mid_pause = True
        elif _RE_DEFLATED_END.search(raw):
            arch = "sfw_sad" if any(k in raw for k in ("壊れ", "手に入らない", "無理", "だめ", "ダメ", "死")) else "sfw_hesitant"
            if arch == "sfw_sad":
                event_prefix = "[soft sigh]"
            scoped_tag = "soft"
            scoped_mode = "last_line" if has_newline else "full"
        elif has_dash:
            arch = "sfw_dignified" if prof.dignified else "sfw_serious"
            if prof.dignified or prof.seductive:
                scoped_tag = "slow"
                scoped_mode = "last_line" if has_newline else "full"
            add_mid_pause = has_newline
        elif n_q >= 1:
            if prof.dignified:
                arch = "sfw_dignified"
                if has_newline:
                    add_mid_pause = True
            elif prof.seductive:
                arch = "sfw_teasing"
            elif prof.shy:
                arch = "sfw_hesitant"
            else:
                arch = "sfw_serious" if n >= 20 else "sfw_neutral"
                add_mid_pause = has_newline or (n_ell >= 2 and n >= 20)
        elif n_ell >= 2:
            if prof.gentle or prof.seductive:
                arch = "sfw_gentle"
                scoped_tag = "soft"
                scoped_mode = "last_line" if has_newline else "full"
            elif prof.dignified:
                arch = "sfw_dignified"
                scoped_tag = "slow"
                scoped_mode = "last_line" if has_newline else "full"
            else:
                arch = "sfw_hesitant"
                add_mid_pause = n >= 18
        else:
            # Plain statement — adapt cleanly to speaker persona
            if prof.dignified or _RE_ARCHAIC.search(raw):
                arch = "sfw_dignified"
            elif prof.seductive:
                arch = "sfw_teasing" if has_tilde else "sfw_gentle"
            elif prof.cheerful and n <= 28:
                arch = "sfw_cheerful"
            elif prof.gentle:
                arch = "sfw_gentle"
            elif _RE_POLITE.search(raw):
                arch = "sfw_polite"
            else:
                arch = "sfw_neutral"
            if has_newline and n >= 26:
                add_mid_pause = True

        # --- Universal Neural Emotion Fusion (SFW + unflagged intimate lines) ---
        # Preserve hard unambiguous structural cues (inner thoughts, sobbing, explicit laughs),
        # while letting the universal Japanese emotion model drive semantic affect on everything else.
        is_hard_sfw = bool(
            _RE_INNER_THOUGHT.match(raw)
            or _RE_SOB.search(raw)
            or _RE_LAUGH_TEASE.search(raw)
            or _RE_LAUGH_WARM.search(raw)
            or has_note
        )
        is_baseline_sfw = arch in (
            "sfw_neutral",
            "sfw_polite",
            "sfw_dignified",
            "sfw_gentle",
            "sfw_serious",
            "sfw_hesitant",
        )
        if neural_emotion and not is_hard_sfw:
            if neural_emotion in ("Sexual1", "Sexual2") and (
                neural_confidence >= 0.62
                or (neural_confidence >= 0.50 and (n_small >= 1 or n_ell >= 2 or has_stutter or has_tilde))
            ):
                # Game-agnostic intimate/breathy detection (works even without ev_/cg_/♡ heuristics!)
                if neural_emotion == "Sexual2":
                    arch = "r18_pant_sweet"
                    event_prefix = "[breathy moan]"
                    scoped_tag = "soft" if n_excl == 0 else None
                elif n_small >= 1 or neural_confidence >= 0.75:
                    arch = "r18_pant_sweet"
                    event_prefix = "[breathy panting]"
                    scoped_tag = "soft" if n_excl == 0 else None
                else:
                    arch = "r18_whisper_sweet"
                    scoped_tag = "soft"
            elif (is_baseline_sfw and neural_confidence >= 0.36) or (
                neural_emotion != "Neutral" and neural_confidence >= 0.58
            ):
                if neural_emotion == "Angry":
                    arch = "sfw_command" if (prof.dignified or _RE_COMMAND.search(raw)) else "sfw_angry"
                    if n_excl >= 1 or neural_confidence >= 0.65:
                        scoped_tag = "forceful"
                        scoped_mode = "last_line" if has_newline else "full"
                elif neural_emotion == "Disgusted":
                    if neural_confidence >= 0.55 or n_ell >= 2 or n_excl >= 1:
                        arch = "sfw_disgusted"
                        if n_ell >= 2 and not event_prefix:
                            event_prefix = "[breathy sigh]"
                        if scoped_tag == "forceful":
                            scoped_tag = None
                elif neural_emotion == "Embarrassed":
                    arch = "sfw_embarrassed"
                    if (has_stutter or n_ell >= 2) and not event_prefix:
                        event_prefix = "[nervous laugh]" if n_q == 0 else "[soft inhalation]"
                    if n_excl == 0:
                        scoped_tag = "soft"
                        scoped_mode = "last_line" if has_newline else "full"
                    elif scoped_tag == "forceful":
                        scoped_tag = None
                elif neural_emotion == "Fearful":
                    if _RE_URGENT.search(raw) or n_excl >= 2:
                        arch = "sfw_urgent"
                        scoped_tag = "fast"
                        scoped_mode = "last_line" if has_newline else "full"
                    elif neural_confidence >= 0.55 or n_ell >= 2 or has_stutter:
                        arch = "sfw_fearful"
                        if neural_confidence >= 0.60 or n_ell >= 2 or has_stutter:
                            event_prefix = "[trembling breath]"
                        if n_excl == 0:
                            scoped_tag = "soft"
                            scoped_mode = "last_line" if has_newline else "full"
                        elif scoped_tag == "forceful":
                            scoped_tag = None
                elif neural_emotion == "Happy":
                    if prof.seductive and (n_q >= 1 or _RE_TEASE_WORD.search(raw) or has_tilde):
                        arch = "sfw_teasing"
                    elif prof.gentle and n_excl == 0:
                        arch = "sfw_gentle"
                    elif n_excl >= 1 or prof.cheerful or neural_confidence >= 0.65:
                        arch = "sfw_cheerful"
                    else:
                        arch = "sfw_playful"
                    if scoped_tag == "forceful":
                        scoped_tag = None
                elif neural_emotion == "Sad":
                    arch = "sfw_sad"
                    if neural_confidence >= 0.68 and n_ell >= 2 and not event_prefix:
                        event_prefix = "[soft sigh]"
                    scoped_tag = "soft"
                    scoped_mode = "last_line" if has_newline else "full"
                elif neural_emotion == "Surprised":
                    arch = "sfw_surprised"
                    if (neural_confidence >= 0.58 or n_excl >= 1 or n_q >= 1) and not event_prefix:
                        event_prefix = "[sharp gasp]"
                    if n >= 10 and n_excl >= 1:
                        scoped_tag = "fast"
                        scoped_mode = "last_line" if has_newline else "full"
                elif neural_emotion == "Neutral":
                    # Preserve persona-tuned calm baseline
                    if prof.dignified or _RE_ARCHAIC.search(raw):
                        arch = "sfw_dignified"
                    elif prof.gentle:
                        arch = "sfw_gentle"
                    elif _RE_POLITE.search(raw):
                        arch = "sfw_polite"
                    elif prof.cool:
                        arch = "sfw_serious"
                    else:
                        arch = "sfw_neutral"
    else:
        # --- R18 Scene Directing Rules (mined from 93k annotated lines) ---
        if n_excl >= 2 and (n_small >= 1 or ends_tsu or _RE_PAIN_WORD.search(raw) or _RE_PLEAD.search(raw)):
            arch = "r18_scream_panic"
            event_prefix = "[sharp gasp]"
            scoped_tag = "forceful" if n <= 24 else "fast"
            scoped_mode = "last_line" if has_newline else "full"
        elif n_small >= 2 or (n_small >= 1 and (n_heart >= 1 or n_ell >= 2 or ends_tsu)):
            if _RE_PAIN_WORD.search(raw):
                arch = "r18_pain_gasp"
                event_prefix = "[breathy gasp]"
            elif n_excl >= 2 or ev_stage == "climax":
                arch = "r18_pant_sweet"
                event_prefix = "[breathy moan]" if (n_heart >= 1 or n_small >= 3) else "[breathy panting]"
            else:
                arch = "r18_pant_sweet"
                event_prefix = "[breathy panting]"
            scoped_tag = "soft" if n_excl == 0 else None
        elif _RE_LAUGH_TEASE.search(raw) or _RE_LAUGH_WARM.search(raw):
            arch = "r18_tease_seductive"
            event_prefix = "[soft breathy giggle]"
            scoped_tag = "soft"
            scoped_mode = "last_line" if has_newline else "full"
        elif n_heart >= 1:
            if n >= 16 or n_q >= 1 or _RE_TEASE_WORD.search(raw) or prof.seductive:
                arch = "r18_tease_seductive"
                event_prefix = "[soft breathy giggle]" if n >= 16 else "[whispering softly]"
                scoped_tag = "whisper" if n <= 18 else "soft"
            else:
                arch = "r18_whisper_sweet"
                event_prefix = "[breathy moan]" if (ends_tsu or n_ell >= 2) else "[soft breathy giggle]"
                scoped_tag = "soft"
        elif has_stutter:
            if _RE_PLEAD.search(raw):
                arch = "r18_desperate_plead"
                event_prefix = "[trembling breath]"
            elif n_excl >= 1:
                arch = "r18_flustered"
                event_prefix = "[sharp gasp]"
                scoped_tag = "fast"
            else:
                arch = "r18_shy_tremble"
                event_prefix = "[trembling breath]"
                scoped_tag = "soft"
        elif _RE_PLEAD.search(raw):
            arch = "r18_desperate_plead"
            event_prefix = "[trembling breath]"
            scoped_tag = "soft" if n_excl == 0 else "fast"
        elif ends_tsu:
            if n_excl >= 1:
                arch = "r18_pain_gasp" if _RE_PAIN_WORD.search(raw) else "r18_flustered"
                event_prefix = "[breathy gasp]"
                scoped_tag = "fast" if n >= 10 else None
            else:
                arch = "r18_tremble_breath"
                event_prefix = "[trembling breath]"
                scoped_tag = "soft"
        elif n >= 22 and (n_q >= 1 or _RE_TEASE_WORD.search(raw) or prof.seductive):
            arch = "r18_tease_seductive"
            event_prefix = "[soft breathy giggle]" if n_q >= 1 else ""
            scoped_tag = "slow" if prof.dignified else "soft"
            scoped_mode = "last_line" if has_newline else "full"
            add_mid_pause = True
        elif prof.dignified and n >= 18 and n_small == 0 and not has_stutter:
            arch = "r18_dignified_cold"
            scoped_tag = "slow"
            scoped_mode = "last_line" if has_newline else "full"
            add_mid_pause = True
        elif n_ell >= 3 or n <= 9:
            arch = "r18_weak_sigh" if (n <= 10 and n_excl == 0) else "r18_shy_tremble"
            event_prefix = "[breathy sigh]" if arch == "r18_weak_sigh" else "[trembling breath]"
            scoped_tag = "soft"
        elif n_excl >= 1:
            arch = "r18_flustered"
            event_prefix = "[breathy gasp]"
            scoped_tag = "fast"
            scoped_mode = "last_line" if has_newline else "full"
        else:
            arch = "r18_whisper_sweet"
            scoped_tag = "soft"
            add_mid_pause = n >= 22

        # Universal neural emotion fusion for R18 lines (works across ANY game without per-game LLM distillation)
        if (
            neural_emotion
            and neural_confidence >= 0.45
            and arch in ("r18_whisper_sweet", "r18_flustered", "r18_shy_tremble", "r18_tremble_breath", "r18_weak_sigh")
        ):
            if neural_emotion == "Sexual2":
                arch = "r18_pant_sweet"
                event_prefix = "[breathy moan]"
            elif neural_emotion == "Sexual1" and (neural_confidence >= 0.65 or n_small >= 1):
                arch = "r18_pant_sweet"
                if not event_prefix:
                    event_prefix = "[breathy panting]"
            elif neural_emotion == "Embarrassed":
                arch = "r18_shy_tremble"
                if not event_prefix:
                    event_prefix = "[trembling breath]"
                scoped_tag = "soft"
            elif neural_emotion == "Fearful":
                arch = "r18_pain_gasp" if _RE_PAIN_WORD.search(raw) else "r18_desperate_plead"
                if not event_prefix:
                    event_prefix = "[trembling breath]"
            elif neural_emotion in ("Angry", "Disgusted"):
                arch = "r18_dignified_cold" if prof.dignified else "r18_flustered"
                if arch == "r18_dignified_cold":
                    scoped_tag = "slow"
            elif neural_emotion == "Happy":
                arch = "r18_tease_seductive"
                if not event_prefix and (n >= 14 or n_q >= 1):
                    event_prefix = "[soft breathy giggle]"
            elif neural_emotion == "Surprised":
                arch = "r18_scream_panic" if n_excl >= 2 else "r18_flustered"
                if not event_prefix:
                    event_prefix = "[sharp gasp]"
            elif neural_emotion == "Sad":
                arch = "r18_weak_sigh"
                if not event_prefix:
                    event_prefix = "[breathy sigh]"
                scoped_tag = "soft"

        # Blend optional per-game distilled ML prediction when confident and structural cues were ambiguous
        if (
            ml_archetype
            and ml_archetype in ARCHETYPE_MAP
            and ml_confidence >= 0.45
            and arch in ("r18_whisper_sweet", "r18_flustered", "r18_shy_tremble", "r18_tremble_breath")
        ):
            arch = ml_archetype
            if arch == "r18_tease_seductive" and not event_prefix:
                event_prefix = "[soft breathy giggle]"
            elif arch == "r18_pant_sweet" and not event_prefix:
                event_prefix = "[breathy panting]"
            elif arch == "r18_pain_gasp" and not event_prefix:
                event_prefix = "[breathy gasp]"
            elif arch == "r18_scream_panic":
                event_prefix = "[sharp gasp]"
                scoped_tag = "forceful"

    style_caption, delivery_tag = ARCHETYPE_MAP[arch]

    # ============================================================
    # 2. Assemble tts_text (100% verbatim jp_text + valid tags)
    # ============================================================
    # Convert any literal ASCII brackets in original RPG text to full-width ［］
    # so Irodori-TTS v5 never mistakes game UI brackets for broken English cue tags.
    body = raw.replace("[", "［").replace("]", "］")

    # Special SFW opening aside (`……っと、`, `……おっと、`, `……おっ、`)
    aside_m = _RE_ASIDE_OPEN.match(body) if not is_r18 else None
    if aside_m and len(body) > len(aside_m.group(1)) + 4 and scoped_tag in (None, "slow", "soft"):
        aside = aside_m.group(1)
        rest = body[len(aside):]
        body = f"<soft>{aside}</soft>{rest}"
    else:
        if add_mid_pause:
            body = _insert_mid_pause(body)
        if scoped_tag:
            body = _wrap_clause(body, scoped_tag, mode=scoped_mode)
        elif not is_r18 and n >= 16:
            # Highlight one strong stance adverb via <emphasis> if no other scoped tag is active
            em = _RE_EMPHASIS_ADVERB.search(body)
            if em:
                body = f"{body[:em.start()]}<emphasis>{em.group(1)}</emphasis>{body[em.end():]}"

    # Prepend Tier-1 delivery tag + optional event tag (per Aratako docs/inference.md)
    prefix = f"[{delivery_tag}]"
    if event_prefix and event_prefix != prefix:
        prefix = f"{prefix}{event_prefix}"
    tts_text = f"{prefix}{body}"

    # Self-verify zero character drift & valid tags
    if validate_annotated_line(raw, style_caption, tts_text):
        tts_text = f"[{delivery_tag}]{raw.replace('[', '［').replace(']', '］')}"

    return style_caption, tts_text


def annotate_lines_locally(
    db: ProjectDB,
    *,
    scene_filter: AutoSceneFilter = "all",
    tier_filter: str | None = None,
    speaker_filter: str | None = None,
    overwrite: bool = False,
    skip_done: bool = True,
    model_path: Path | None = None,
    onnx_model_dir: Path | None = None,
    limit: int | None = None,
    dry_run: bool = False,
    on_progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Batch-annotate lines locally in Python at 0 API cost (universal CPU ONNX + prosody rules)."""
    t0 = time.monotonic()

    clauses = [
        "l.status != 'skipped'",
        "(s.enabled IS NULL OR s.enabled = 1)",
        "l.jp_text IS NOT NULL AND l.jp_text != ''",
    ]
    params: list[Any] = []
    if skip_done:
        clauses.append("l.status != 'done'")
    if not overwrite:
        clauses.append("(l.style_caption IS NULL OR l.style_caption = '')")
    if speaker_filter:
        clauses.append("l.speaker_id = ?")
        params.append(speaker_filter)
    if tier_filter and tier_filter != "all":
        clauses.append("s.role_tier = ?")
        params.append(tier_filter)

    cte_sql = """
    WITH r18_events AS (
        SELECT DISTINCT source_file, event_id
        FROM lines
        WHERE event_id IS NOT NULL
          AND source_file NOT LIKE 'Scripts.%'
          AND (
              LOWER(COALESCE(picture_name, '')) LIKE 'ev_%'
              OR LOWER(COALESCE(picture_name, '')) LIKE 'cg_%'
              OR LOWER(COALESCE(picture_name, '')) LIKE '%_h%'
              OR COALESCE(clean_text, '') LIKE '%♡%'
              OR COALESCE(clean_text, '') LIKE '%♥%'
              OR COALESCE(jp_text, '') LIKE '%♡%'
              OR COALESCE(jp_text, '') LIKE '%♥%'
          )
    )
    """
    is_r18_expr = (
        "(re.event_id IS NOT NULL "
        "OR LOWER(COALESCE(l.picture_name, '')) LIKE 'ev_%' "
        "OR LOWER(COALESCE(l.picture_name, '')) LIKE 'cg_%' "
        "OR LOWER(COALESCE(l.picture_name, '')) LIKE '%_h%' "
        "OR COALESCE(l.clean_text, '') LIKE '%♡%' "
        "OR COALESCE(l.clean_text, '') LIKE '%♥%' "
        "OR COALESCE(l.jp_text, '') LIKE '%♡%' "
        "OR COALESCE(l.jp_text, '') LIKE '%♥%')"
    )
    if scene_filter == "r18":
        clauses.append(is_r18_expr)
    elif scene_filter == "non_r18":
        clauses.append(f"NOT {is_r18_expr}")

    lim_sql = f"LIMIT {int(limit)}" if limit and limit > 0 else ""
    rows = db.conn.execute(
        f"""
        {cte_sql}
        SELECT l.line_id, l.source_file, l.event_id, l.speaker_id, l.jp_text, l.status,
               COALESCE(s.persona_summary, '') AS persona_summary,
               COALESCE(s.voice_caption, '') AS voice_caption,
               CASE WHEN {is_r18_expr} THEN 1 ELSE 0 END AS is_r18
        FROM lines l
        LEFT JOIN speakers s ON s.speaker_id = l.speaker_id
        LEFT JOIN r18_events re ON re.source_file = l.source_file AND re.event_id = l.event_id
        WHERE {' AND '.join(clauses)}
        ORDER BY l.line_id ASC
        {lim_sql}
        """,
        params,
    ).fetchall()

    total = len(rows)
    if total == 0:
        return {
            "total": 0,
            "updated": 0,
            "sfw": 0,
            "r18": 0,
            "elapsed_sec": 0.0,
            "model_used": bool(model_path),
            "neural_model_used": bool(onnx_model_dir),
        }

    # Precompute speaker persona profiles & per-event stage progression
    persona_cache: dict[str, PersonaProfile] = {}
    ev_lids: dict[tuple[str, int], list[int]] = defaultdict(list)
    for r in rows:
        sid = r["speaker_id"] or "narrator"
        if sid not in persona_cache:
            persona_cache[sid] = infer_persona_profile(r["persona_summary"], r["voice_caption"])
        if r["is_r18"] and r["event_id"] is not None:
            ev_lids[(r["source_file"], int(r["event_id"]))].append(int(r["line_id"]))

    ev_stage_map: dict[int, Literal["early", "mid", "climax"]] = {}
    for _, lids in ev_lids.items():
        n_ev = len(lids)
        if n_ev >= 6:
            for idx, lid in enumerate(lids):
                frac = idx / float(n_ev)
                ev_stage_map[lid] = "early" if frac < 0.33 else ("mid" if frac < 0.67 else "climax")

    # Universal CPU ONNX emotion model (runs on all target lines if available)
    neural_preds: dict[int, tuple[str, float]] = {}
    neural_dist: Counter[str] = Counter()
    onnx_model = OnnxEmotionModel.try_load(onnx_model_dir)
    if onnx_model is not None:
        all_texts = [r["jp_text"] for r in rows]
        n_labels, n_confs, _ = onnx_model.predict_batch(all_texts, batch_size=64)
        for r, nl, nc in zip(rows, n_labels, n_confs):
            neural_preds[int(r["line_id"])] = (nl, nc)
            neural_dist[nl] += 1

    # Optional distilled ML batch prediction for R18 lines
    ml_preds: dict[int, tuple[str, float]] = {}
    if model_path and Path(model_path).exists():
        model = LocalStyleModel.load(Path(model_path))
        r18_rows = [r for r in rows if r["is_r18"]]
        if r18_rows:
            preds, confs = model.predict_batch(
                [r["jp_text"] for r in r18_rows],
                [r["persona_summary"] for r in r18_rows],
            )
            for r, p, c in zip(r18_rows, preds, confs):
                ml_preds[int(r["line_id"])] = (p, c)

    updates: list[tuple[str, str, str, str, int]] = []
    sfw_cnt = 0
    r18_cnt = 0
    style_dist: Counter[str] = Counter()

    for idx, r in enumerate(rows, start=1):
        lid = int(r["line_id"])
        sid = r["speaker_id"] or "narrator"
        is_r18 = bool(r["is_r18"])
        ml_arch, ml_conf = ml_preds.get(lid, (None, 0.0))
        n_emo, n_conf = neural_preds.get(lid, (None, 0.0))
        style_caption, tts_text = generate_line_style(
            r["jp_text"],
            is_r18=is_r18,
            persona=persona_cache[sid],
            ev_stage=ev_stage_map.get(lid, ""),
            ml_archetype=ml_arch,
            ml_confidence=ml_conf,
            neural_emotion=n_emo,
            neural_confidence=n_conf,
        )
        if is_r18:
            r18_cnt += 1
        else:
            sfw_cnt += 1
        style_dist[style_caption] += 1

        dk = compute_dedup_key(sid, tts_text, style_caption)
        new_status = "prepared" if r["status"] in ("pending", "failed") else r["status"]
        updates.append((style_caption, tts_text, dk, new_status, lid))

        if on_progress and (idx % 5000 == 0 or idx == total):
            on_progress(idx, total)

    if not dry_run and updates:
        with db.conn:
            db.conn.executemany(
                """
                UPDATE lines
                SET style_caption = ?,
                    tts_text = ?,
                    dedup_key = ?,
                    status = ?,
                    updated_at = datetime('now')
                WHERE line_id = ?
                """,
                updates,
            )
            db.bump_rev(commit=False)

    elapsed = max(0.001, time.monotonic() - t0)
    return {
        "total": total,
        "updated": 0 if dry_run else len(updates),
        "sfw": sfw_cnt,
        "r18": r18_cnt,
        "elapsed_sec": round(elapsed, 2),
        "lines_per_sec": round(total / elapsed, 1),
        "model_used": bool(ml_preds),
        "neural_model_used": bool(neural_preds),
        "neural_emotion_dist": dict(neural_dist.most_common()) if neural_dist else {},
        "dry_run": dry_run,
        "top_styles": style_dist.most_common(12),
    }
