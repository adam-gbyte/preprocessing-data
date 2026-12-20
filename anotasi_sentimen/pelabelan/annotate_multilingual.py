#!/usr/bin/env python3
"""Pelabelan sentimen multibahasa berbasis leksikon akademik:
- Bahasa Indonesia (id) : InSet Lexicon (Koto & Rahmaningtyas, 2017)
- Bahasa Melayu    (ms) : SentiLexM (Tan et al., 2016)
- Bahasa Inggris   (en) : VADER (Hutto & Gilbert, 2014)
- Campuran/Lainnya (mixed/und) : Gabungan ketiga leksikon yang memiliki sinyal
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ==============================================================================
# 1. KONFIGURASI
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR.parent.parent / "normalization" / "output" / "all_data_normalized.csv"

INSET_POS_PATH = BASE_DIR.parent / "presentimen" / "lexicon" / "positive.tsv"
INSET_NEG_PATH = BASE_DIR.parent / "presentimen" / "lexicon" / "negative.tsv"
SENTILEXM_PATH = BASE_DIR / "lexicon" / "SentiLexM.txt"

OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_CSV = OUTPUT_DIR / "all_data_labeled.csv"

TEXT_COLUMN = "text"
LANG_COLUMN = "original_language"

# SentiLexM.txt: baris 1-2477 adalah AFINN-111 (en), baris 2478+ adalah Bahasa Melayu (ms)
SENTILEXM_MALAY_START_LINE = 2478

# Ambang label pada skala compound [-1, 1] (konsisten dengan konvensi VADER)
POS_THRESHOLD = 0.05
NEG_THRESHOLD = -0.05

TOKEN_RE = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)?")

EXTRA_STOPWORDS = frozenset({"apa", "siapa", "mana", "kapan", "berapa", "saja"})
NEGATIONS_ID = frozenset(
    {"tidak", "tak", "bukan", "jangan", "belum", "enggak", "gak", "ga", "nggak", "ngga", "ndak", "tiada"}
)
NEGATIONS_MS = frozenset(
    {"tidak", "tak", "bukan", "jangan", "belum", "tiada", "bkn", "x", "takde", "takda", "tk"}
)


# ==============================================================================
# 2. PEMUAT LEKSIKON
# ==============================================================================
def load_inset_lexicon(
    pos_path: Path = INSET_POS_PATH,
    neg_path: Path = INSET_NEG_PATH,
) -> tuple[dict[str, float], dict[str, float], int]:
    """Memuat InSet Lexicon (skala [-5, 5]) tanpa stopword Sastrawi dan kata negasi."""
    for path in (pos_path, neg_path):
        if not path.exists():
            raise FileNotFoundError(f"File InSet tidak ditemukan: {path}")

    stopwords = set(StopWordRemoverFactory().get_stop_words()) | EXTRA_STOPWORDS
    combined: dict[str, float] = {}

    for path in (pos_path, neg_path):
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                term = (row.get("word") or "").strip().lower()
                raw_w = (row.get("weight") or "").strip()
                if not term or not raw_w:
                    continue
                try:
                    weight = float(raw_w)
                except ValueError:
                    continue
                combined[term] = combined.get(term, 0.0) + weight

    unigrams = {
        k: v
        for k, v in combined.items()
        if " " not in k and v != 0.0 and k not in stopwords and k not in NEGATIONS_ID
    }
    phrases = {k: v for k, v in combined.items() if " " in k and v != 0.0}
    max_phrase_len = max((len(p.split()) for p in phrases), default=1)
    return unigrams, phrases, max_phrase_len


def load_sentilexm_lexicon(
    path: Path = SENTILEXM_PATH,
    malay_start_line: int = SENTILEXM_MALAY_START_LINE,
) -> tuple[dict[str, float], dict[str, float], int]:
    """Memuat bagian Bahasa Melayu dari SentiLexM (skala [-5, 5])."""
    if not path.exists():
        raise FileNotFoundError(f"File SentiLexM tidak ditemukan: {path}")

    combined: dict[str, float] = {}
    counts: Counter[str] = Counter()

    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            if line_no < malay_start_line:
                continue
            line = raw_line.strip()
            if not line or "\t" not in line:
                continue
            term, raw_w = line.rsplit("\t", 1)
            term = term.strip().lower()
            if not term or term in NEGATIONS_MS:
                continue
            try:
                weight = float(raw_w.strip())
            except ValueError:
                continue
            if weight == 0.0:
                continue
            combined[term] = combined.get(term, 0.0) + weight
            counts[term] += 1

    # Jika ada entri duplikat di SentiLexM, ambil rata-rata bobotnya
    averaged = {k: v / counts[k] for k, v in combined.items() if v != 0.0}
    unigrams = {k: v for k, v in averaged.items() if " " not in k}
    phrases = {k: v for k, v in averaged.items() if " " in k}
    max_phrase_len = max((len(p.split()) for p in phrases), default=1)
    return unigrams, phrases, max_phrase_len


# ==============================================================================
# 3. PERHITUNGAN SKOR & PELABELAN
# ==============================================================================
def _score_word_lexicon(
    text: str,
    unigrams: dict[str, float],
    phrases: dict[str, float],
    max_phrase_len: int,
    negations: frozenset[str],
) -> tuple[float, float, int, float]:
    """Menghitung skor positif, negatif, jumlah kata cocok, dan compound [-1, 1]."""
    tokens = TOKEN_RE.findall(text.lower())
    n_tokens = len(tokens)
    pos_sum = 0.0
    neg_sum = 0.0
    matched = 0
    covered: set[int] = set()

    # 1. Cocokkan frasa multi-kata terlebih dahulu
    for n in range(min(max_phrase_len, n_tokens), 1, -1):
        for i in range(n_tokens - n + 1):
            if any(idx in covered for idx in range(i, i + n)):
                continue
            phrase = " ".join(tokens[i : i + n])
            weight = phrases.get(phrase, 0.0)
            if weight != 0.0:
                if i > 0 and tokens[i - 1] in negations:
                    weight = -0.8 * weight
                if weight > 0:
                    pos_sum += weight
                else:
                    neg_sum += abs(weight)
                matched += 1
                covered.update(range(i, i + n))

    # 2. Cocokkan kata tunggal dengan jendela negasi 1 kata
    for idx, tok in enumerate(tokens):
        if idx in covered:
            continue
        weight = unigrams.get(tok, 0.0)
        if weight == 0.0:
            continue
        if idx > 0 and tokens[idx - 1] in negations:
            weight = -0.8 * weight
        if weight > 0:
            pos_sum += weight
        else:
            neg_sum += abs(weight)
        matched += 1

    net = pos_sum - neg_sum
    compound = math.tanh(net / 5.0) if matched > 0 else 0.0
    return pos_sum, neg_sum, matched, compound


def _compound_to_label(compound: float) -> str:
    if compound >= POS_THRESHOLD:
        return "positive"
    if compound <= NEG_THRESHOLD:
        return "negative"
    return "neutral"


def annotate_row(
    text: str,
    lang: str,
    inset_bundle: tuple[dict[str, float], dict[str, float], int],
    sentilexm_bundle: tuple[dict[str, float], dict[str, float], int],
    vader: SentimentIntensityAnalyzer,
) -> dict[str, Any]:
    """Melabeli satu baris teks sesuai bahasanya."""
    if lang == "id":
        pos_s, neg_s, matched, compound = _score_word_lexicon(
            text, *inset_bundle, NEGATIONS_ID
        )
        source = "inset"
    elif lang == "ms":
        pos_s, neg_s, matched, compound = _score_word_lexicon(
            text, *sentilexm_bundle, NEGATIONS_MS
        )
        source = "sentilexm"
    elif lang == "en":
        vs = vader.polarity_scores(text)
        pos_s = vs["pos"]
        neg_s = vs["neg"]
        compound = vs["compound"]
        matched = 1 if (vs["pos"] > 0 or vs["neg"] > 0) else 0
        source = "vader"
    else:
        # mixed / und / lainnya: gabungkan sinyal yang aktif dari ketiga leksikon
        pos_id, neg_id, m_id, c_id = _score_word_lexicon(text, *inset_bundle, NEGATIONS_ID)
        pos_ms, neg_ms, m_ms, c_ms = _score_word_lexicon(text, *sentilexm_bundle, NEGATIONS_MS)
        vs = vader.polarity_scores(text)
        m_en = 1 if (vs["pos"] > 0 or vs["neg"] > 0) else 0
        c_en = vs["compound"]

        active_scores = []
        if m_id > 0:
            active_scores.append(c_id)
        if m_ms > 0:
            active_scores.append(c_ms)
        if m_en > 0:
            active_scores.append(c_en)

        compound = sum(active_scores) / len(active_scores) if active_scores else 0.0
        pos_s = pos_id + pos_ms + vs["pos"]
        neg_s = neg_id + neg_ms + vs["neg"]
        matched = m_id + m_ms + m_en
        source = "combined"

    return {
        "lexicon_source": source,
        "pos_score": f"{pos_s:.4f}",
        "neg_score": f"{neg_s:.4f}",
        "matched_terms": matched,
        "sentiment_score": f"{compound:.6f}",
        "sentiment_label": _compound_to_label(compound),
    }


# ==============================================================================
# 4. PROSES UTAMA
# ==============================================================================
def run_labeling() -> dict[str, Any]:
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"File input tidak ditemukan: {INPUT_CSV}")

    inset_bundle = load_inset_lexicon()
    sentilexm_bundle = load_sentilexm_lexicon()
    vader = SentimentIntensityAnalyzer()

    with INPUT_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        if TEXT_COLUMN not in fieldnames:
            raise ValueError(f"Kolom '{TEXT_COLUMN}' tidak ditemukan di {INPUT_CSV}.")
        rows = list(reader)

    new_cols = [
        "lexicon_source",
        "pos_score",
        "neg_score",
        "matched_terms",
        "sentiment_score",
        "sentiment_label",
    ]
    out_fields = fieldnames + [c for c in new_cols if c not in fieldnames]

    annotated: list[dict[str, Any]] = []
    label_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    lang_label_counts: dict[str, Counter[str]] = {}

    for row in rows:
        text = row.get(TEXT_COLUMN, "") or ""
        lang = (row.get(LANG_COLUMN) or "und").strip().lower()
        res = annotate_row(text, lang, inset_bundle, sentilexm_bundle, vader)
        label_counts[res["sentiment_label"]] += 1
        source_counts[res["lexicon_source"]] += 1
        lang_label_counts.setdefault(lang, Counter())[res["sentiment_label"]] += 1
        annotated.append({**row, **res})

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=out_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(annotated)

    return {
        "total_rows": len(rows),
        "inset_entries": len(inset_bundle[0]) + len(inset_bundle[1]),
        "sentilexm_entries": len(sentilexm_bundle[0]) + len(sentilexm_bundle[1]),
        "vader_entries": len(vader.lexicon),
        "label_counts": dict(label_counts),
        "source_counts": dict(source_counts),
        "lang_label_counts": {k: dict(v) for k, v in lang_label_counts.items()},
        "output_csv": OUTPUT_CSV,
    }


def main() -> int:
    try:
        summary = run_labeling()
    except Exception as exc:
        print(f"[ERROR] Gagal menjalankan pelabelan multibahasa: {exc}")
        return 1

    total = summary["total_rows"]
    print("=== RINGKASAN PELABELAN SENTIMEN MULTIBAHASA ===")
    print(f"File input            : {INPUT_CSV}")
    print(f"InSet (id)            : {summary['inset_entries']} entri (Koto & Rahmaningtyas, 2017)")
    print(f"SentiLexM (ms)        : {summary['sentilexm_entries']} entri (Tan et al., 2016)")
    print(f"VADER (en)            : {summary['vader_entries']} entri (Hutto & Gilbert, 2014)")
    print(f"Total baris diproses  : {total}")
    print("\nDistribusi Label Keseluruhan:")
    for label in ("positive", "neutral", "negative"):
        cnt = summary["label_counts"].get(label, 0)
        pct = (cnt / total * 100) if total else 0.0
        print(f"  - {label:8s}          : {cnt:5d} ({pct:.1f}%)")
    print("\nDistribusi per Bahasa:")
    for lang, dist in sorted(summary["lang_label_counts"].items()):
        sub_total = sum(dist.values())
        pos = dist.get("positive", 0)
        neu = dist.get("neutral", 0)
        neg = dist.get("negative", 0)
        print(f"  - {lang:6s} (n={sub_total:5d}): positive={pos:4d}, neutral={neu:4d}, negative={neg:4d}")
    print("\nDistribusi Sumber Leksikon:")
    for src, cnt in sorted(summary["source_counts"].items()):
        print(f"  - {src:10s}: {cnt:5d}")
    print(f"\nOutput CSV            : {summary['output_csv']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
