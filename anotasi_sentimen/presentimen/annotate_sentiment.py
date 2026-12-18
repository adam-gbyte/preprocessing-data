from __future__ import annotations

import csv
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR.parent.parent / "normalisasi" / "output" / "all_data_normalized.csv"
INSET_POS_PATH = BASE_DIR / "lexicon" / "positive.tsv"
INSET_NEG_PATH = BASE_DIR / "lexicon" / "negative.tsv"

OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_CSV = OUTPUT_DIR / "all_data_sentiment.csv"

TEXT_COLUMN = "text"
LANG_COLUMN = "original_language"

NEGATION_WORDS = frozenset({"tidak", "tak", "bukan", "jangan", "belum", "enggak", "gak", "ga"})
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

def load_inset_lexicon(
    pos_path: Path = INSET_POS_PATH,
    neg_path: Path = INSET_NEG_PATH,
) -> tuple[dict[str, float], dict[str, float], int]:
    """Memuat leksikon InSet (Koto & Rahmaningtyas, 2017) tanpa bobot stopword Sastrawi."""
    for path in (pos_path, neg_path):
        if not path.exists():
            raise FileNotFoundError(f"File leksikon InSet tidak ditemukan: {path}")

    sastrawi_stopwords = set(StopWordRemoverFactory().get_stop_words())
    # Tambahan kata fungsi dasar yang sering bernilai bias di InSet unigram
    sastrawi_stopwords.update({"apa", "siapa", "mana", "kapan", "berapa", "saja"})

    combined: dict[str, float] = {}
    for path in (pos_path, neg_path):
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                term = (row.get("word") or "").strip().lower()
                raw_weight = (row.get("weight") or "").strip()
                if not term or not raw_weight:
                    continue
                try:
                    weight = float(raw_weight)
                except ValueError:
                    continue
                combined[term] = combined.get(term, 0.0) + weight

    unigrams = {
        k: v
        for k, v in combined.items()
        if " " not in k and v != 0.0 and k not in sastrawi_stopwords and k not in NEGATION_WORDS
    }
    phrases = {k: v for k, v in combined.items() if " " in k and v != 0.0}
    max_phrase_len = max((len(p.split()) for p in phrases), default=1)
    return unigrams, phrases, max_phrase_len


def _score_inset(
    text: str,
    unigrams: dict[str, float],
    phrases: dict[str, float],
    max_phrase_len: int,
) -> tuple[float, float, int]:
    """Menghitung skor positif & negatif InSet dalam O(n) dengan jendela n-gram & negasi."""
    tokens = WORD_RE.findall(text.lower())
    n_tokens = len(tokens)
    pos_sum = 0.0
    neg_sum = 0.0
    matched = 0
    covered_indices: set[int] = set()

    # 1. Cocokkan frasa InSet terlebih dahulu memakai jendela n-gram
    for n in range(min(max_phrase_len, n_tokens), 1, -1):
        for i in range(n_tokens - n + 1):
            if any(idx in covered_indices for idx in range(i, i + n)):
                continue
            phrase = " ".join(tokens[i : i + n])
            weight = phrases.get(phrase, 0.0)
            if weight != 0.0:
                if weight > 0:
                    pos_sum += weight
                else:
                    neg_sum += abs(weight)
                matched += 1
                covered_indices.update(range(i, i + n))

    # 2. Cocokkan kata tunggal yang belum tercakup frasa dengan jendela negasi 1 kata
    for idx, tok in enumerate(tokens):
        if idx in covered_indices:
            continue
        weight = unigrams.get(tok, 0.0)
        if weight == 0.0:
            continue
        prev_tok = tokens[idx - 1] if idx > 0 else ""
        if prev_tok in NEGATION_WORDS:
            weight = -0.8 * weight
        if weight > 0:
            pos_sum += weight
        else:
            neg_sum += abs(weight)
        matched += 1

    return pos_sum, neg_sum, matched


def _scores_to_distribution(neg_raw: float, pos_raw: float, matched_signals: int) -> tuple[str, float, float, float, float]:
    """Mengonversi skor mentah menjadi label & distribusi probabilitas 3 kelas yang konsisten."""
    net = pos_raw - neg_raw
    total_mag = pos_raw + neg_raw

    if matched_signals == 0 or total_mag == 0.0:
        return "neutral", 0.70, 0.15, 0.70, 0.15

    compound = math.tanh(net / 5.0)
    if compound >= 0.05:
        label = "positive"
    elif compound <= -0.05:
        label = "negative"
    else:
        label = "neutral"

    neu_weight = max(0.10, 1.0 - min(0.85, total_mag / (total_mag + 4.0)))
    polarity_budget = 1.0 - neu_weight
    pos_share = polarity_budget * (pos_raw / total_mag)
    neg_share = polarity_budget * (neg_raw / total_mag)

    if label == "neutral":
        neu_share = max(neu_weight, max(pos_share, neg_share) + 0.05)
        rem = max(0.0, 1.0 - neu_share)
        pos_share = rem * (pos_raw / total_mag)
        neg_share = rem * (neg_raw / total_mag)
    else:
        neu_share = neu_weight

    total = neg_share + neu_share + pos_share
    neg_p = round(neg_share / total, 6)
    neu_p = round(neu_share / total, 6)
    pos_p = round(1.0 - neg_p - neu_p, 6)
    conf = {"negative": neg_p, "neutral": neu_p, "positive": pos_p}[label]
    return label, conf, neg_p, neu_p, pos_p


def _vader_to_distribution(v_scores: dict[str, float]) -> tuple[str, float, float, float, float]:
    """Mengonversi output VADER ke distribusi 3 kelas dengan probabilitas pemenang konsisten."""
    compound = v_scores["compound"]
    if compound >= 0.05:
        label = "positive"
    elif compound <= -0.05:
        label = "negative"
    else:
        label = "neutral"

    if label == "neutral":
        neu_p = round(max(0.55, v_scores["neu"]), 6)
        rem = 1.0 - neu_p
        pn_sum = v_scores["pos"] + v_scores["neg"]
        if pn_sum > 0:
            neg_p = round(rem * (v_scores["neg"] / pn_sum), 6)
            pos_p = round(1.0 - neu_p - neg_p, 6)
        else:
            neg_p = round(rem / 2.0, 6)
            pos_p = round(1.0 - neu_p - neg_p, 6)
        return label, neu_p, neg_p, neu_p, pos_p

    # Gunakan kekuatan compound VADER agar skor kelas terpilih selalu paling dominan
    strength = abs(compound)
    win_p = round(0.50 + 0.45 * strength, 6)
    neu_p = round((1.0 - win_p) * 0.85, 6)
    lose_p = round(max(0.0, 1.0 - win_p - neu_p), 6)
    if label == "positive":
        return label, win_p, lose_p, neu_p, win_p
    return label, win_p, win_p, neu_p, lose_p


def annotate_row(
    text: str,
    lang: str,
    vader: SentimentIntensityAnalyzer,
    unigrams: dict[str, float],
    phrases: dict[str, float],
    max_phrase_len: int,
) -> dict[str, Any]:
    """Menentukan anotasi sentimen sementara untuk satu baris teks."""
    v_scores = vader.polarity_scores(text)

    if lang == "en":
        label, conf, neg_p, neu_p, pos_p = _vader_to_distribution(v_scores)
    else:
        pos_inset, neg_inset, matched = _score_inset(text, unigrams, phrases, max_phrase_len)
        vader_pos_bonus = v_scores["pos"] * 4.0 if v_scores["compound"] > 0.05 else 0.0
        vader_neg_bonus = v_scores["neg"] * 4.0 if v_scores["compound"] < -0.05 else 0.0

        pos_total = pos_inset + vader_pos_bonus
        neg_total = neg_inset + vader_neg_bonus
        total_signals = matched + (1 if (vader_pos_bonus > 0 or vader_neg_bonus > 0) else 0)
        label, conf, neg_p, neu_p, pos_p = _scores_to_distribution(neg_total, pos_total, total_signals)

    return {
        "suggested_sentiment": label,
        "suggestion_confidence": f"{conf:.6f}",
        "sentiment_negative": f"{neg_p:.6f}",
        "sentiment_neutral": f"{neu_p:.6f}",
        "sentiment_positive": f"{pos_p:.6f}",
    }

def run_annotation() -> dict[str, Any]:
    """Menjalankan anotasi sentimen sementara pada seluruh baris all_data_normalized.csv."""
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"File input tidak ditemukan: {INPUT_CSV}")

    unigrams, phrases, max_phrase_len = load_inset_lexicon()
    vader = SentimentIntensityAnalyzer()

    with INPUT_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        if TEXT_COLUMN not in fieldnames:
            raise ValueError(f"Kolom '{TEXT_COLUMN}' tidak ditemukan di {INPUT_CSV}.")
        rows = list(reader)

    sentiment_cols = [
        "suggested_sentiment",
        "suggestion_confidence",
        "sentiment_negative",
        "sentiment_neutral",
        "sentiment_positive",
    ]
    out_fields = fieldnames + [c for c in sentiment_cols if c not in fieldnames]

    annotated_rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()

    for row in rows:
        text = row.get(TEXT_COLUMN, "") or ""
        lang = (row.get(LANG_COLUMN) or "").strip().lower()
        sent = annotate_row(text, lang, vader, unigrams, phrases, max_phrase_len)
        counts[sent["suggested_sentiment"]] += 1
        annotated_rows.append({**row, **sent})

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=out_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(annotated_rows)

    return {
        "total_rows": len(rows),
        "counts": dict(counts),
        "inset_terms": len(unigrams) + len(phrases),
        "output_csv": OUTPUT_CSV,
    }


def main() -> int:
    """Titik masuk utama skrip anotasi sentimen sementara."""
    try:
        summary = run_annotation()
    except Exception as exc:
        print(f"[ERROR] Gagal melakukan anotasi sentimen: {exc}")
        return 1

    print("=== RINGKASAN ANOTASI SENTIMEN SEMENTARA (INSET + SASTRAWI + VADER) ===")
    print(f"File input            : {INPUT_CSV}")
    print(f"Leksikon InSet        : {summary['inset_terms']} entri (disaring stopword Sastrawi)")
    print("Model Inggris/Emoji   : vaderSentiment (Hutto & Gilbert, 2014)")
    print(f"Total baris dianotasi : {summary['total_rows']}")
    for label in ("positive", "neutral", "negative"):
        cnt = summary["counts"].get(label, 0)
        pct = (cnt / summary["total_rows"] * 100) if summary["total_rows"] else 0.0
        print(f"  - {label:8s}          : {cnt} ({pct:.1f}%)")
    print(f"Output CSV            : {summary['output_csv']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
