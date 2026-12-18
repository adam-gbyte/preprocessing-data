from __future__ import annotations

import csv
import os
import re
import tempfile
import warnings
from pathlib import Path
from typing import Any


def _ensure_malaya_cache() -> None:
    """Memastikan direktori cache Malaya dapat ditulisi sebelum modul malaya diimpor."""
    if os.environ.get("MALAYA_CACHE"):
        return
    try:
        (Path.home() / "Malaya").mkdir(parents=True, exist_ok=True)
        probe = Path.home() / "Malaya" / ".write_test"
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

BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR.parent / "data_cleaning" / "output" / "all_data_filter.csv"
OUTPUT_NORMALIZED_CSV = BASE_DIR / "output" / "all_data_normalized.csv"

TEXT_COLUMN = "text"
LANG_COLUMN = "original_language"

TOKEN_PATTERN = re.compile(r"(?<![A-Za-z0-9])(?:[A-Za-z]{3,}2|[A-Za-z]+(?:'[A-Za-z]+)?)(?![A-Za-z0-9])")
TRIPLE_REPEAT_RE = re.compile(r"([A-Za-z])\1{2,}")
REDUP_TWO_RE = re.compile(r"^([A-Za-z]{3,})2$")
WHITESPACE_RE = re.compile(r"\s+")
EKPHRASIS_ELONG_RE = ExManager().get_compiled()["normalize_elong"]


def _is_other_language_dominant(word_lower: str, target_lang: str) -> bool:
    """Melindungi kata campur kode yang lebih umum di bahasa lain."""
    other_langs = ("id", "ms") if target_lang == "en" else ("en",)
    target_freq = zipf_frequency(word_lower, target_lang)
    other_freq = max(zipf_frequency(word_lower, lang) for lang in other_langs)
    return other_freq >= 3.5 and other_freq > target_freq


def _accept_by_freq(word_lower: str, parts: list[str], lang: str) -> bool:
    """Memvalidasi kelayakan kandidat normalisasi menggunakan frekuensi korpus wordfreq."""
    if not parts or not all(zipf_frequency(p.lower(), lang) >= 3.0 for p in parts):
        return False

    orig_freq = zipf_frequency(word_lower, lang)
    cand_freq = min(zipf_frequency(p.lower(), lang) for p in parts)

    if orig_freq == 0.0 and len(word_lower) <= 3 and cand_freq < 5.5:
        return False

    orig_threshold = 4.5 if lang == "en" else 5.0
    if orig_freq >= orig_threshold and cand_freq < orig_freq and len(parts) == 1:
        return False

    return True


def _collapse_elongation(word_lower: str, lang: str) -> str:
    """Menyingkat huruf berulang 3+ kali sesuai bahasa memakai indoNLP, malaya, dan ekphrasis."""
    if not TRIPLE_REPEAT_RE.search(word_lower):
        return word_lower

    # Pertahankan huruf ganda bahasa Inggris yang valid (mis. goooood -> good, baaaall -> ball)
    double_candidate = TRIPLE_REPEAT_RE.sub(r"\1\1", word_lower)
    if zipf_frequency(double_candidate, "en") >= 3.5:
        return double_candidate

    if lang == "en":
        ekphrasis_word = EKPHRASIS_ELONG_RE.sub(r"\1\1", word_lower)
        return ekphrasis_word if zipf_frequency(ekphrasis_word, "en") >= 3.0 else TRIPLE_REPEAT_RE.sub(r"\1", word_lower)

    if lang == "ms":
        grouped = malaya_groupby(word_lower)
        if grouped in MALAYA_RULES_NORMALIZER or is_malay(grouped) or zipf_frequency(grouped, "ms") >= 3.5:
            return grouped
        return TRIPLE_REPEAT_RE.sub(r"\1", word_lower)

    return TRIPLE_REPEAT_RE.sub(r"\1", replace_word_elongation(word_lower).lower())


def _lookup_slang(word_lower: str, lang: str) -> list[str] | None:
    """Mengambil daftar token kandidat normalisasi slang berdasarkan bahasa target."""
    if lang == "en":
        raw = EKPHRASIS_SLANG_DICT.get(word_lower)
        raw_parts = raw.split() if raw else []
        # Tolak definisi kamus panjang atau nama entitas berhuruf kapital
        if not raw_parts or len(raw_parts) > 4:
            return None
        if any(p[0].isupper() and p.split("'")[0] not in {"I", "God"} for p in raw_parts):
            return None
        expanded = contractions.fix(unpack_contractions(raw))
        return [p if p == "I" else p.lower() for p in expanded.split()]

    if lang == "ms":
        cand = MALAYA_RULES_NORMALIZER.get(word_lower)
        if cand is None and len(word_lower) > 2 and word_lower[-1] == word_lower[-2]:
            cand = MALAYA_RULES_NORMALIZER.get(word_lower[:-1])
        return cand.lower().split() if cand else None

    cand = replace_slang(word_lower).lower()
    return cand.split() if cand != word_lower else None


def _normalize_slang(word_lower: str, lang: str) -> str:
    """Menjalankan normalisasi kata tidak baku secara selektif dengan pengaman campur kode."""
    if len(word_lower) <= 1 or _is_other_language_dominant(word_lower, lang):
        return word_lower

    parts = _lookup_slang(word_lower, lang)
    if not parts:
        return word_lower

    candidate = " ".join(parts)
    if candidate.lower() == word_lower or not _accept_by_freq(word_lower, parts, lang):
        return word_lower
    return candidate


def _preserve_initial_case(original: str, normalized: str) -> str:
    """Mempertahankan kapitalisasi awal kata bila kata asal diawali huruf kapital."""
    if original and normalized and original[0].isupper() and not original.isupper():
        return normalized[0].upper() + normalized[1:]
    return normalized


def _normalize_token(token: str, lang: str) -> tuple[str, bool]:
    """Menormalisasi satu token secara selektif sesuai bahasanya."""
    # Lindungi akronim huruf kapital penuh tanpa pengulangan berlebih (mis. FIFA, PSSI, GBK, MBG)
    if token.isupper() and len(token) >= 2 and not TRIPLE_REPEAT_RE.search(token):
        return token, False

    if "'" in token:
        expanded = contractions.fix(unpack_contractions(token))
        if expanded != token:
            return expanded, True

    target_lang = lang if lang in ("en", "ms") else "id"
    lower = token.lower()

    # Reduplikasi angka 2 pada komentar non-Inggris (mis. negara2 -> negara-negara)
    if target_lang != "en":
        redup_match = REDUP_TWO_RE.match(lower)
        if redup_match:
            base = _normalize_slang(_collapse_elongation(redup_match.group(1), target_lang), target_lang)
            if " " not in base:
                return _preserve_initial_case(token, f"{base}-{base}"), True

    collapsed = _collapse_elongation(lower, target_lang)
    normalized = _normalize_slang(collapsed, target_lang)
    if normalized != lower:
        return _preserve_initial_case(token, normalized), True
    return token, False


def normalize_text(text: str, lang: str) -> tuple[str, int]:
    """Menormalisasi teks komentar dan menghitung jumlah kata yang berubah."""
    changed_tokens = 0

    def _replace(match: re.Match[str]) -> str:
        nonlocal changed_tokens
        new_tok, changed = _normalize_token(match.group(0), lang)
        if changed:
            changed_tokens += 1
        return new_tok

    normalized = WHITESPACE_RE.sub(" ", TOKEN_PATTERN.sub(_replace, text)).strip()
    return normalized, changed_tokens


def run_normalization() -> dict[str, Any]:
    """Menjalankan normalisasi teks pada all_data_filter.csv dan menyimpan hasilnya."""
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
    """Titik masuk utama skrip normalisasi."""
    try:
        summary = run_normalization()
    except Exception as exc:
        print(f"[ERROR] Gagal menormalisasi teks: {exc}")
        return 1

    print("=== RINGKASAN NORMALISASI TEKS (INDO_NLP + MALAYA + EKPHRASIS + WORDFREQ) ===")
    print(f"File input            : {INPUT_CSV}")
    print(f"Total baris diproses  : {summary['total_rows']}")
    print(f"Baris yang berubah    : {summary['rows_modified']}")
    print(f"Total kata dinormalisasi: {summary['total_tokens_changed']}")
    print(f"Output CSV            : {OUTPUT_NORMALIZED_CSV}")
    if summary["examples"]:
        print("\nContoh perubahan (sebelum -> sesudah):")
        for before, after in summary["examples"]:
            print(f"  - {before[:80]}\n    -> {after[:80]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
