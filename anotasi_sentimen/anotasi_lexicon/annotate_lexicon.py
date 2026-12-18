#!/usr/bin/env python3
"""Pelabelan sentimen berbasis Lexicon (Persamaan Skor Sentimen) pada data hasil demojization."""

from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

try:
    import emoji
except ImportError:  # pragma: no cover
    emoji = None

# ==============================================================================
# 1. KONFIGURASI
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR.parent.parent / "normalization" / "output" / "all_data_normalized.csv"
CUSTOM_LEXICON_PATH = BASE_DIR / "lexicon" / "custom_lexicon.json"
INSET_POS_PATH = BASE_DIR.parent / "presentimen" / "lexicon" / "positive.tsv"
INSET_NEG_PATH = BASE_DIR.parent / "presentimen" / "lexicon" / "negative.tsv"

OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_CSV = OUTPUT_DIR / "all_data_lexicon.csv"

TEXT_COLUMN = "text"
LANG_COLUMN = "original_language"

USE_INSET_LEXICON = True
USE_VADER_EN_LEXICON = True
APPLY_NOISE_SIMULATION = False  # True = tambah kolom 'noisy_sentiment' (flip acak 5% non-netral)
NOISE_RATIO = 0.05
SEED = 42

TOKEN_RE = re.compile(r":[A-Za-z0-9_+-]+:|[A-Za-z]+(?:[-'][A-Za-z]+)?")
EXTRA_STOPWORDS = frozenset({"apa", "siapa", "mana", "kapan", "berapa", "saja"})


# ==============================================================================
# 2. PEMUAT KAMUS LEXICON MULTIBAHASA
# ==============================================================================
def _load_inset_terms(stopwords: set[str], negations: frozenset[str]) -> dict[str, float]:
    """Memuat leksikon InSet (skala dinormalisasi ke rentang [-2, 2])."""
    combined: dict[str, float] = {}
    for path in (INSET_POS_PATH, INSET_NEG_PATH):
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                term = (row.get("word") or "").strip().lower()
                raw_w = (row.get("weight") or "").strip()
                if not term or not raw_w:
                    continue
                try:
                    weight = float(raw_w) / 2.5  # Skala InSet [-5, 5] -> [-2, 2]
                except ValueError:
                    continue
                combined[term] = combined.get(term, 0.0) + weight

    return {
        k: v
        for k, v in combined.items()
        if v != 0.0 and k not in stopwords and k not in negations
    }


def load_lexicon_bundle() -> tuple[dict[str, float], dict[str, float], int, frozenset[str]]:
    """Menggabungkan kamus custom (id/ms/en/emoji), InSet, dan VADER (en)."""
    if not CUSTOM_LEXICON_PATH.exists():
        raise FileNotFoundError(f"File kamus custom tidak ditemukan: {CUSTOM_LEXICON_PATH}")

    raw_custom = json.loads(CUSTOM_LEXICON_PATH.read_text(encoding="utf-8"))
    negations = frozenset(w.strip().lower() for w in raw_custom.get("negations", []) if w.strip())
    stopwords = set(StopWordRemoverFactory().get_stop_words()) | EXTRA_STOPWORDS

    merged: dict[str, float] = {}

    if USE_INSET_LEXICON:
        merged.update(_load_inset_terms(stopwords, negations))

    if USE_VADER_EN_LEXICON:
        vader_lex = SentimentIntensityAnalyzer().lexicon
        for term, score in vader_lex.items():
            key = term.strip().lower()
            if key and " " not in key and key not in negations and score != 0.0:
                merged[key] = float(score) / 2.0  # Skala VADER [-4, 4] -> [-2, 2]

    # Lapisan kamus custom (id, ms, en, emoji) menjadi prioritas tertinggi
    for polarity in ("positive", "negative"):
        layers = raw_custom.get(polarity, {})
        for entries in layers.values():
            for term, weight in entries.items():
                key = term.strip().lower()
                if key:
                    merged[key] = float(weight)

    unigrams = {k: v for k, v in merged.items() if " " not in k and v != 0.0}
    phrases = {k: v for k, v in merged.items() if " " in k and v != 0.0}
    max_phrase_len = max((len(p.split()) for p in phrases), default=1)
    return unigrams, phrases, max_phrase_len, negations


# ==============================================================================
# 3. PERHITUNGAN SKOR SENTIMEN (PERSAMAAN 1) & PELABELAN
# ==============================================================================
def score_text_lexicon(
    text: str,
    unigrams: dict[str, float],
    phrases: dict[str, float],
    max_phrase_len: int,
    negations: frozenset[str],
) -> dict[str, Any]:
    """Menghitung (sum_pos - sum_neg) / total_words dengan pembalikan polaritas negasi."""
    probe = (
        emoji.demojize(text, delimiters=(" :", ": "), language="en")
        if emoji is not None and emoji.emoji_count(text) > 0
        else text
    )
    tokens = [tok.lower() for tok in TOKEN_RE.findall(probe)]
    n_tokens = len(tokens)
    if n_tokens == 0:
        return {
            "lexicon_pos_weight": "0.0000",
            "lexicon_neg_weight": "0.0000",
            "total_words": 0,
            "lexicon_score": "0.000000",
            "lexicon_sentiment": "neutral",
            "silver_label_type": "pseudo_label",
        }

    pos_weight = 0.0
    neg_weight = 0.0
    covered: set[int] = set()

    # 1. Cocokkan frasa multi-kata terlebih dahulu
    for n in range(min(max_phrase_len, n_tokens), 1, -1):
        for i in range(n_tokens - n + 1):
            if any(idx in covered for idx in range(i, i + n)):
                continue
            phrase = " ".join(tokens[i : i + n])
            w = phrases.get(phrase, 0.0)
            if w != 0.0:
                if i > 0 and tokens[i - 1] in negations:
                    w = -w
                if w > 0:
                    pos_weight += w
                else:
                    neg_weight += abs(w)
                covered.update(range(i, i + n))

    # 2. Cocokkan kata tunggal & token :emoji: dengan jendela negasi 1 kata
    for idx, tok in enumerate(tokens):
        if idx in covered:
            continue
        w = unigrams.get(tok, 0.0)
        if w == 0.0:
            continue
        if idx > 0 and tokens[idx - 1] in negations:
            w = -w
        if w > 0:
            pos_weight += w
        else:
            neg_weight += abs(w)

    score = (pos_weight - neg_weight) / n_tokens
    if score > 0.0:
        label = "positive"
    elif score < 0.0:
        label = "negative"
    else:
        label = "neutral"

    return {
        "lexicon_pos_weight": f"{pos_weight:.4f}",
        "lexicon_neg_weight": f"{neg_weight:.4f}",
        "total_words": n_tokens,
        "lexicon_score": f"{score:.6f}",
        "lexicon_sentiment": label,
        "silver_label_type": "pseudo_label",
    }


def apply_silver_noise(rows: list[dict[str, Any]], ratio: float = NOISE_RATIO, seed: int = SEED) -> int:
    """Membalik secara acak persentase tertentu label non-netral untuk simulasi noise."""
    non_neutral_idx = [
        i for i, r in enumerate(rows) if r["lexicon_sentiment"] in ("positive", "negative")
    ]
    n_flip = int(round(len(non_neutral_idx) * ratio))
    rng = random.Random(seed)
    flip_set = set(rng.sample(non_neutral_idx, min(n_flip, len(non_neutral_idx))))

    for i, r in enumerate(rows):
        lbl = r["lexicon_sentiment"]
        if i in flip_set:
            r["noisy_sentiment"] = "negative" if lbl == "positive" else "positive"
        else:
            r["noisy_sentiment"] = lbl
    return len(flip_set)


# ==============================================================================
# 4. PROSES UTAMA & SIMPAN CSV
# ==============================================================================
def run_lexicon_annotation() -> dict[str, Any]:
    """Menjalankan pelabelan berbasis lexicon pada seluruh baris input CSV."""
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"File input tidak ditemukan: {INPUT_CSV}")

    unigrams, phrases, max_phrase_len, negations = load_lexicon_bundle()

    with INPUT_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        if TEXT_COLUMN not in fieldnames:
            raise ValueError(f"Kolom '{TEXT_COLUMN}' tidak ditemukan di {INPUT_CSV}.")
        rows = list(reader)

    new_cols = [
        "lexicon_pos_weight",
        "lexicon_neg_weight",
        "total_words",
        "lexicon_score",
        "lexicon_sentiment",
        "silver_label_type",
    ]
    if APPLY_NOISE_SIMULATION:
        new_cols.append("noisy_sentiment")
    out_fields = fieldnames + [c for c in new_cols if c not in fieldnames]

    annotated: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    lang_counts: dict[str, Counter[str]] = {}

    for row in rows:
        text = row.get(TEXT_COLUMN, "") or ""
        lang = (row.get(LANG_COLUMN) or "unknown").strip().lower()
        res = score_text_lexicon(text, unigrams, phrases, max_phrase_len, negations)
        counts[res["lexicon_sentiment"]] += 1
        lang_counts.setdefault(lang, Counter())[res["lexicon_sentiment"]] += 1
        annotated.append({**row, **res})

    flipped = apply_silver_noise(annotated) if APPLY_NOISE_SIMULATION else 0

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=out_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(annotated)

    return {
        "total_rows": len(rows),
        "counts": dict(counts),
        "lang_counts": {k: dict(v) for k, v in lang_counts.items()},
        "lexicon_entries": len(unigrams) + len(phrases),
        "negations": len(negations),
        "flipped_noise": flipped,
        "output_csv": OUTPUT_CSV,
    }


def main() -> int:
    """Titik masuk utama skrip pelabelan berbasis lexicon."""
    try:
        summary = run_lexicon_annotation()
    except Exception as exc:
        print(f"[ERROR] Gagal menjalankan pelabelan lexicon: {exc}")
        return 1

    total = summary["total_rows"]
    print("=== RINGKASAN ANOTASI SENTIMEN BERBASIS LEXICON ===")
    print(f"File input            : {INPUT_CSV}")
    print(f"Total entri leksikon  : {summary['lexicon_entries']} entri ({summary['negations']} kata negasi)")
    print(f"Total baris diproses  : {total}")
    for label in ("positive", "neutral", "negative"):
        cnt = summary["counts"].get(label, 0)
        pct = (cnt / total * 100) if total else 0.0
        print(f"  - {label:8s}          : {cnt:5d} ({pct:.1f}%)")
    if APPLY_NOISE_SIMULATION:
        print(f"Simulasi noise (5%)   : {summary['flipped_noise']} label non-netral dibalik")
    print("\nDistribusi per Bahasa:")
    for lang, dist in sorted(summary["lang_counts"].items()):
        pos = dist.get("positive", 0)
        neu = dist.get("neutral", 0)
        neg = dist.get("negative", 0)
        print(f"  - {lang:6s}: positive={pos:4d}, neutral={neu:4d}, negative={neg:4d}")
    print(f"\nOutput CSV            : {summary['output_csv']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
