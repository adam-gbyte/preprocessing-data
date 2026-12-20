#!/usr/bin/env python3
"""Normalisasi teks komentar multibahasa (Indonesia, Melayu, Inggris).

Alur singkat per kata:
1. Lewati akronim huruf kapital penuh (mis. FIFA, PSSI, GBK).
2. Uraikan kontraksi bahasa Inggris (mis. don't -> do not).
3. Untuk non-Inggris, ubah reduplikasi angka 2 (mis. negara2 -> negara-negara).
4. Ringkas huruf yang diulang 3+ kali (mis. bagusss -> bagus, goooood -> good).
5. Ubah slang/kata tidak baku sesuai bahasa, dengan pengaman frekuensi wordfreq
   dan perlindungan kata campur kode.
"""

from __future__ import annotations

import csv
import os
import re
import tempfile
import warnings
from pathlib import Path
from typing import Any


# ==============================================================================
# 1. PERSIAPAN CACHE MALAYA & IMPORT LIBRARY
# ==============================================================================
def _ensure_malaya_cache() -> None:
    """Pastikan folder cache Malaya bisa ditulis sebelum library malaya diimpor."""
    if os.environ.get("MALAYA_CACHE"):
        return

    default_cache = Path.home() / "Malaya"
    try:
        default_cache.mkdir(parents=True, exist_ok=True)
        probe = default_cache / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "malaya_cache"
        fallback.mkdir(parents=True, exist_ok=True)
        os.environ["MALAYA_CACHE"] = str(fallback)


_ensure_malaya_cache()
warnings.filterwarnings("ignore", category=FutureWarning, module=r"^(?:ekphrasis|malaya)\.")

import contractions
from ekphrasis.classes.exmanager import ExManager
from ekphrasis.dicts.noslang.slangdict import slangdict as EKPHRASIS_SLANG_DICT
from ekphrasis.utils.nlp import unpack_contractions
from indoNLP.preprocessing import replace_slang, replace_word_elongation
from malaya.dictionary import is_malay
from malaya.normalizer.rules import groupby as malaya_groupby
from malaya.text.rules import rules_normalizer as MALAYA_RULES_NORMALIZER
from wordfreq import zipf_frequency


# ==============================================================================
# 2. KONFIGURASI & POLA REGEX
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR.parent / "data_cleaning" / "output" / "all_data_filter.csv"
OUTPUT_NORMALIZED_CSV = BASE_DIR / "output" / "all_data_normalized.csv"

TEXT_COLUMN = "text"
LANG_COLUMN = "original_language"

# Ambang batas frekuensi Zipf (wordfreq) untuk menjaga normalisasi tetap selektif
MIN_CANDIDATE_FREQ = 3.0        # Kandidat harus cukup umum di bahasa target
MIN_OTHER_LANG_FREQ = 3.5       # Ambang untuk mendeteksi kata campur kode
MIN_SHORT_OOV_CAND_FREQ = 5.5   # Kata <=3 huruf tak dikenal hanya diganti ke kata sangat umum
COMMON_WORD_FREQ_EN = 4.5       # Kata Inggris yang sudah umum tidak diturunkan ke kata lebih jarang
COMMON_WORD_FREQ_ID_MS = 5.0    # Sama seperti di atas, untuk Indonesia & Melayu
MIN_DOUBLE_LETTER_FREQ_EN = 3.5 # Ambang validasi huruf ganda Inggris (mis. good, ball)

# Batas keamanan lookup kamus slang bahasa Inggris
MAX_EN_SLANG_TOKENS = 4
ALLOWED_CAPITALIZED_EN = frozenset({"I", "God"})

# Pola regex untuk menangkap kata, huruf berulang, dan reduplikasi angka 2
TOKEN_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(?:[A-Za-z]{3,}2|[A-Za-z]+(?:'[A-Za-z]+)?)(?![A-Za-z0-9])"
)
TRIPLE_REPEAT_RE = re.compile(r"([A-Za-z])\1{2,}")
REDUP_TWO_RE = re.compile(r"^([A-Za-z]{3,})2$")
WHITESPACE_RE = re.compile(r"\s+")
EKPHRASIS_ELONG_RE = ExManager().get_compiled()["normalize_elong"]


# ==============================================================================
# 3. VALIDASI BAHASA & FREKUENSI KATA
# ==============================================================================
def _is_other_language_dominant(word_lower: str, target_lang: str) -> bool:
    """Cek apakah kata lebih umum di bahasa lain (melindungi campur kode)."""
    other_langs = ("id", "ms") if target_lang == "en" else ("en",)
    target_freq = zipf_frequency(word_lower, target_lang)
    other_freq = max(zipf_frequency(word_lower, lang) for lang in other_langs)
    return other_freq >= MIN_OTHER_LANG_FREQ and other_freq > target_freq


def _is_valid_candidate(word_lower: str, candidate_parts: list[str], lang: str) -> bool:
    """Validasi apakah hasil normalisasi lebih layak dipakai dibanding kata asal."""
    if not candidate_parts:
        return False

    # Semua kata hasil normalisasi harus benar-benar umum di bahasa target
    part_freqs = [zipf_frequency(part.lower(), lang) for part in candidate_parts]
    if any(freq < MIN_CANDIDATE_FREQ for freq in part_freqs):
        return False

    orig_freq = zipf_frequency(word_lower, lang)
    min_cand_freq = min(part_freqs)

    # Hindari mengubah singkatan pendek (<=3 huruf) yang tidak dikenal ke kata yang kurang umum
    if orig_freq == 0.0 and len(word_lower) <= 3 and min_cand_freq < MIN_SHORT_OOV_CAND_FREQ:
        return False

    # Hindari mengganti kata yang sudah umum dengan satu kata lain yang lebih jarang
    common_threshold = COMMON_WORD_FREQ_EN if lang == "en" else COMMON_WORD_FREQ_ID_MS
    if len(candidate_parts) == 1 and orig_freq >= common_threshold and min_cand_freq < orig_freq:
        return False

    return True


def _preserve_initial_case(original: str, normalized: str) -> str:
    """Pertahankan huruf kapital di awal kata bila kata asal diawali huruf kapital."""
    if original and normalized and original[0].isupper() and not original.isupper():
        return normalized[0].upper() + normalized[1:]
    return normalized


# ==============================================================================
# 4. NORMALISASI PER KATA
# ==============================================================================
def _collapse_elongation(word_lower: str, lang: str) -> str:
    """Ringkas huruf berulang 3+ kali sesuai bahasa."""
    if not TRIPLE_REPEAT_RE.search(word_lower):
        return word_lower

    # Pertahankan huruf ganda Inggris yang valid (mis. goooood -> good, baaaall -> ball)
    double_candidate = TRIPLE_REPEAT_RE.sub(r"\1\1", word_lower)
    if zipf_frequency(double_candidate, "en") >= MIN_DOUBLE_LETTER_FREQ_EN:
        return double_candidate

    if lang == "en":
        ekphrasis_word = EKPHRASIS_ELONG_RE.sub(r"\1\1", word_lower)
        if zipf_frequency(ekphrasis_word, "en") >= MIN_CANDIDATE_FREQ:
            return ekphrasis_word
        return TRIPLE_REPEAT_RE.sub(r"\1", word_lower)

    if lang == "ms":
        grouped = malaya_groupby(word_lower)
        if (
            grouped in MALAYA_RULES_NORMALIZER
            or is_malay(grouped)
            or zipf_frequency(grouped, "ms") >= MIN_OTHER_LANG_FREQ
        ):
            return grouped
        return TRIPLE_REPEAT_RE.sub(r"\1", word_lower)

    # Bahasa Indonesia
    reduced = replace_word_elongation(word_lower).lower()
    return TRIPLE_REPEAT_RE.sub(r"\1", reduced)


def _lookup_english_slang(word_lower: str) -> list[str] | None:
    """Cari padanan slang bahasa Inggris di kamus ekphrasis."""
    raw = EKPHRASIS_SLANG_DICT.get(word_lower)
    if not raw:
        return None

    raw_parts = raw.split()
    # Tolak definisi kamus yang terlalu panjang atau mengandung nama entitas berhuruf kapital
    if len(raw_parts) > MAX_EN_SLANG_TOKENS:
        return None
    for part in raw_parts:
        base_part = part.split("'")[0]
        if part[0].isupper() and base_part not in ALLOWED_CAPITALIZED_EN:
            return None

    expanded = contractions.fix(unpack_contractions(raw))
    return [part if part == "I" else part.lower() for part in expanded.split()]


def _lookup_malay_slang(word_lower: str) -> list[str] | None:
    """Cari padanan slang bahasa Melayu di kamus aturan Malaya."""
    candidate = MALAYA_RULES_NORMALIZER.get(word_lower)
    if candidate is None and len(word_lower) > 2 and word_lower[-1] == word_lower[-2]:
        candidate = MALAYA_RULES_NORMALIZER.get(word_lower[:-1])
    return candidate.lower().split() if candidate else None


def _lookup_indonesian_slang(word_lower: str) -> list[str] | None:
    """Cari padanan slang bahasa Indonesia memakai indoNLP."""
    candidate = replace_slang(word_lower).lower()
    return candidate.split() if candidate != word_lower else None


def _lookup_slang(word_lower: str, lang: str) -> list[str] | None:
    """Arahkan pencarian slang ke kamus sesuai bahasa target."""
    if lang == "en":
        return _lookup_english_slang(word_lower)
    if lang == "ms":
        return _lookup_malay_slang(word_lower)
    return _lookup_indonesian_slang(word_lower)


def _normalize_slang(word_lower: str, lang: str) -> str:
    """Ubah kata tidak baku jika lolos pengecekan campur kode dan frekuensi."""
    if len(word_lower) <= 1 or _is_other_language_dominant(word_lower, lang):
        return word_lower

    parts = _lookup_slang(word_lower, lang)
    if not parts:
        return word_lower

    candidate = " ".join(parts)
    if candidate.lower() == word_lower:
        return word_lower
    if not _is_valid_candidate(word_lower, parts, lang):
        return word_lower

    return candidate


def _normalize_token(token: str, lang: str) -> tuple[str, bool]:
    """Normalisasi satu kata. Mengembalikan (kata_hasil, apakah_berubah)."""
    # 1. Lindungi akronim kapital penuh tanpa huruf berulang (mis. FIFA, PSSI, GBK)
    if token.isupper() and len(token) >= 2 and not TRIPLE_REPEAT_RE.search(token):
        return token, False

    # 2. Uraikan kontraksi apostrof (mis. don't -> do not)
    if "'" in token:
        expanded = contractions.fix(unpack_contractions(token))
        if expanded != token:
            return expanded, True

    target_lang = lang if lang in ("en", "ms") else "id"
    lower = token.lower()

    # 3. Tangani reduplikasi angka 2 pada teks non-Inggris (mis. negara2 -> negara-negara)
    if target_lang != "en":
        redup_match = REDUP_TWO_RE.match(lower)
        if redup_match:
            root = _collapse_elongation(redup_match.group(1), target_lang)
            normalized_root = _normalize_slang(root, target_lang)
            if " " not in normalized_root:
                redup_word = f"{normalized_root}-{normalized_root}"
                return _preserve_initial_case(token, redup_word), True

    # 4. Ringkas huruf berulang lalu ubah slang
    collapsed = _collapse_elongation(lower, target_lang)
    normalized = _normalize_slang(collapsed, target_lang)

    if normalized != lower:
        return _preserve_initial_case(token, normalized), True
    return token, False


# ==============================================================================
# 5. NORMALISASI TEKS & PROSES FILE CSV
# ==============================================================================
def normalize_text(text: str, lang: str) -> tuple[str, int]:
    """Normalisasi seluruh teks komentar dan hitung jumlah kata yang berubah."""
    changed_tokens = 0

    def _replace_match(match: re.Match[str]) -> str:
        nonlocal changed_tokens
        new_token, changed = _normalize_token(match.group(0), lang)
        if changed:
            changed_tokens += 1
        return new_token

    replaced = TOKEN_PATTERN.sub(_replace_match, text)
    cleaned = WHITESPACE_RE.sub(" ", replaced).strip()
    return cleaned, changed_tokens


def run_normalization() -> dict[str, Any]:
    """Baca all_data_filter.csv, normalisasi kolom teks, lalu simpan hasil ke CSV."""
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"File input tidak ditemukan: {INPUT_CSV}")

    with INPUT_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        if TEXT_COLUMN not in fieldnames:
            raise ValueError(f"Kolom '{TEXT_COLUMN}' tidak ditemukan di {INPUT_CSV}.")
        rows = list(reader)

    normalized_rows: list[dict[str, Any]] = []
    rows_modified = 0
    total_tokens_changed = 0
    examples: list[tuple[str, str]] = []

    for row in rows:
        raw_text = row.get(TEXT_COLUMN, "")
        lang = (row.get(LANG_COLUMN) or "").strip().lower()

        norm_text, token_changes = normalize_text(raw_text, lang)
        if norm_text != raw_text:
            rows_modified += 1
            total_tokens_changed += token_changes
            if len(examples) < 5:
                examples.append((raw_text, norm_text))

        normalized_rows.append({**row, TEXT_COLUMN: norm_text})

    OUTPUT_NORMALIZED_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_NORMALIZED_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(normalized_rows)

    return {
        "total_rows": len(rows),
        "rows_modified": rows_modified,
        "total_tokens_changed": total_tokens_changed,
        "examples": examples,
    }


def main() -> int:
    """Titik masuk utama saat skrip dijalankan langsung."""
    try:
        summary = run_normalization()
    except Exception as exc:
        print(f"[ERROR] Gagal menormalisasi teks: {exc}")
        return 1

    print("=== RINGKASAN NORMALISASI TEKS (INDO_NLP + MALAYA + EKPHRASIS + WORDFREQ) ===")
    print(f"File input              : {INPUT_CSV}")
    print(f"Total baris diproses    : {summary['total_rows']}")
    print(f"Baris yang berubah      : {summary['rows_modified']}")
    print(f"Total kata dinormalisasi: {summary['total_tokens_changed']}")
    print(f"Output CSV              : {OUTPUT_NORMALIZED_CSV}")

    if summary["examples"]:
        print("\nContoh perubahan (sebelum -> sesudah):")
        for before, after in summary["examples"]:
            print(f"  - {before[:80]}\n    -> {after[:80]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
