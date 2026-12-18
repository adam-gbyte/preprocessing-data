from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path
from typing import Any

import emoji

# ==============================================================================
# 1. KONFIGURASI
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
# INPUT_CSV = BASE_DIR.parent / "normalisasi" / "output" / "all_data_normalized.csv"
INPUT_CSV = BASE_DIR.parent / "anotasi_sentimen" / "anotasi_lexicon" / "output" / "all_data_lexicon.csv"

OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DEMOJI_CSV = OUTPUT_DIR / "demojization.csv"

TEXT_COLUMN = "text"
LANG_COLUMN = "original_language"

DEFAULT_EMOJI_LANGUAGE = "en"
MATCH_ROW_LANGUAGE = False  # True = 'en' memakai 'en', selainnya 'id'; False = semua memakai DEFAULT_EMOJI_LANGUAGE

DELIM_START = "\x00"
DELIM_END = "\x01"
DELIM_RE = re.compile(rf"{re.escape(DELIM_START)}([^{re.escape(DELIM_START)}{re.escape(DELIM_END)}]+){re.escape(DELIM_END)}")
WHITESPACE_RE = re.compile(r"\s+")


# ==============================================================================
# 2. FUNGSI DEMOJIZATION BERBASIS LIBRARY `emoji`
# ==============================================================================
def _resolve_emoji_language(row_lang: str) -> str:
    """Menentukan bahasa deskripsi emoji berdasarkan konfigurasi."""
    if MATCH_ROW_LANGUAGE and row_lang == "en":
        return "en"
    return DEFAULT_EMOJI_LANGUAGE


def demojize_text(text: str, language: str = DEFAULT_EMOJI_LANGUAGE) -> tuple[str, int]:
    """Mengubah emoji Unicode menjadi teks deskriptif dengan tetap mempertahankan ':' dan '_'."""
    if not text:
        return text, 0

    emoji_hits = emoji.emoji_count(text)
    if emoji_hits == 0:
        return text, 0

    raw_demojized = emoji.demojize(
        text,
        delimiters=(DELIM_START, DELIM_END),
        language=language,
    )

    def _format_match(match: re.Match[str]) -> str:
        desc = WHITESPACE_RE.sub(" ", match.group(1)).strip()
        return f" :{desc}: " if desc else " "

    cleaned = DELIM_RE.sub(_format_match, raw_demojized)
    cleaned = WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned, emoji_hits


# ==============================================================================
# 3. PROSES UTAMA & SIMPAN CSV
# ==============================================================================
def run_demojization() -> dict[str, Any]:
    """Menjalankan demojization pada all_data_normalized.csv dan menyimpan hasilnya."""
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"File input tidak ditemukan: {INPUT_CSV}")

    with INPUT_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        if TEXT_COLUMN not in fieldnames:
            raise ValueError(f"Kolom '{TEXT_COLUMN}' tidak ditemukan di {INPUT_CSV}.")
        rows = list(reader)

    output_rows: list[dict[str, Any]] = []
    rows_modified = 0
    total_emojis_converted = 0
    remaining_emojis = 0
    emoji_freq: Counter[str] = Counter()
    examples: list[tuple[str, str]] = []

    for row in rows:
        raw_text = row.get(TEXT_COLUMN, "")
        row_lang = (row.get(LANG_COLUMN) or "").strip().lower()
        target_lang = _resolve_emoji_language(row_lang)

        for item in emoji.emoji_list(raw_text):
            emoji_freq[item["emoji"]] += 1

        demojized_text, converted_count = demojize_text(raw_text, language=target_lang)
        remaining_emojis += emoji.emoji_count(demojized_text)

        if demojized_text != raw_text:
            rows_modified += 1
            total_emojis_converted += converted_count
            if len(examples) < 5:
                examples.append((raw_text, demojized_text))

        output_rows.append({**row, TEXT_COLUMN: demojized_text})

    OUTPUT_DEMOJI_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_DEMOJI_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(output_rows)

    return {
        "total_rows": len(rows),
        "rows_modified": rows_modified,
        "total_emojis_converted": total_emojis_converted,
        "unique_emojis": len(emoji_freq),
        "remaining_emojis": remaining_emojis,
        "top_emojis": emoji_freq.most_common(10),
        "examples": examples,
    }


def main() -> int:
    """Titik masuk utama skrip demojization."""
    try:
        summary = run_demojization()
    except Exception as exc:
        print(f"[ERROR] Gagal menjalankan demojization: {exc}")
        return 1

    print("=== RINGKASAN PENANGANAN EMOJI (DEMOJIZATION) ===")
    print(f"File input               : {INPUT_CSV}")
    print(f"File output              : {OUTPUT_DEMOJI_CSV}")
    print(f"Bahasa default           : {DEFAULT_EMOJI_LANGUAGE} (match_row_lang={MATCH_ROW_LANGUAGE})")
    print(f"Total data diproses      : {summary['total_rows']}")
    print(f"Baris mengandung emoji   : {summary['rows_modified']}")
    print(f"Total emoji dikonversi   : {summary['total_emojis_converted']}")
    print(f"Emoji unik ditemukan     : {summary['unique_emojis']}")
    print(f"Sisa emoji Unicode       : {summary['remaining_emojis']}")
    print(f"Top 10 emoji             : {summary['top_emojis']}")
    print("\nContoh Sebelum -> Sesudah:")
    for before, after in summary["examples"]:
        print(f"  - BEFORE: {before}")
        print(f"    AFTER : {after}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
