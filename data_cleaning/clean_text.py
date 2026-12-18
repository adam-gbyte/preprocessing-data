from __future__ import annotations

import csv
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import fasttext

# ==============================================================================
# 1. KONFIGURASI
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR.parent / "scrapping" / "output" / "all_data.csv"
FASTTEXT_MODEL_PATH = BASE_DIR / "models" / "lid.176.ftz"

OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_CLEAN_CSV = OUTPUT_DIR / "all_data_filter.csv"

TEXT_COLUMN = "text"
ID_COLUMN = "record_id"

TARGET_LANGUAGES = frozenset({"id", "ms", "en"})
MIN_ALPHA_CHARS = 2
MIN_LATIN_RATIO = 0.80
MIN_WORDS_FOR_FOREIGN_CHECK = 7
FOREIGN_CONFIDENCE_THRESHOLD = 0.92
TARGET_RESCUE_PROB = 0.10

URL_RE = re.compile(
    r"(?:https?://\S+|www\.\S+|\b(?:bit\.ly|tinyurl\.com|t\.co|t\.me|wa\.me|shp\.ee|s\.shopee\.co\.id|tokopedia\.link)/\S*)",
    re.IGNORECASE,
)
MENTION_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_.]+")
WHITESPACE_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"[^\W\d_]+")
LAUGHTER_RE = re.compile(r"^(?:wk+|ha+|he+|hu+|hi+)$", re.IGNORECASE)


# ==============================================================================
# 2. FUNGSI PEMBERSIHAN & PENYARINGAN BERBASIS FASTTEXT
# ==============================================================================
def clean_urls_and_mentions(raw_text: Any) -> str:
    """Menghapus URL dan @mention sambil mempertahankan huruf kapital & tanda baca asli."""
    text = "" if raw_text is None else str(raw_text)
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    return WHITESPACE_RE.sub(" ", text).strip()


def _count_latin_ratio(text: str) -> tuple[int, float]:
    """Menghitung total huruf dan rasio huruf Latin (setelah NFKC sementara)."""
    normalized = unicodedata.normalize("NFKC", text)
    letters = [ch for ch in normalized if ch.isalpha()]
    if not letters:
        return 0, 0.0
    latin = sum(1 for ch in letters if unicodedata.name(ch, "").startswith("LATIN "))
    return len(letters), latin / len(letters)


def _is_laughter_only(text: str) -> bool:
    """Mendeteksi baris yang hanya berisi pola tawa berulang tanpa kata bermakna."""
    words = [w.lower() for w in WORD_RE.findall(unicodedata.normalize("NFKC", text))]
    if not words:
        return False
    if len(words) == 1:
        return bool(LAUGHTER_RE.match(words[0])) and len(words[0]) >= 4
    return all(LAUGHTER_RE.match(w) for w in words)


def _build_fasttext_probe(text: str) -> list[str]:
    """Menyiapkan token bersih sementara khusus untuk input fastText (tidak disimpan ke CSV)."""
    normalized = unicodedata.normalize("NFKC", text).lower()
    collapsed = re.sub(r"(.)\1{2,}", r"\1\1", normalized)
    return WORD_RE.findall(collapsed)


def check_scope_with_fasttext(
    cleaned_text: str,
    model: fasttext.FastText._FastText,
) -> tuple[bool, str, str]:
    """Memvalidasi bahasa komentar dengan fastText tanpa daftar kata manual."""
    total_letters, latin_ratio = _count_latin_ratio(cleaned_text)
    if total_letters < MIN_ALPHA_CHARS:
        return False, "tidak_berkaitan", f"teks_terlalu_pendek ({total_letters} huruf)"

    if _is_laughter_only(cleaned_text):
        return False, "tidak_berkaitan", "tawa_berulang_tanpa_makna"

    if latin_ratio < MIN_LATIN_RATIO:
        return False, "tidak_berkaitan", f"aksara_non_latin (rasio_latin={latin_ratio:.2f})"

    probe_tokens = _build_fasttext_probe(cleaned_text)
    if not probe_tokens:
        return False, "tidak_berkaitan", "tidak_ada_token_kata"

    labels, probs = model.predict(" ".join(probe_tokens), k=3)
    top_langs = [lbl.replace("__label__", "") for lbl in labels]
    top_probs = [float(p) for p in probs]

    # Lolos jika prediksi utama termasuk cakupan bahasa (id, ms, en)
    if top_langs[0] in TARGET_LANGUAGES:
        return True, top_langs[0], ""

    # Lolos jika salah satu bahasa target muncul cukup kuat pada top-3 (komentar campuran/pendek)
    has_target_in_top3 = any(
        lang in TARGET_LANGUAGES and prob >= TARGET_RESCUE_PROB
        for lang, prob in zip(top_langs, top_probs)
    )
    if has_target_in_top3:
        return True, top_langs[0], ""

    # Tolak hanya jika fastText sangat yakin bahasa asing pada kalimat cukup panjang
    if len(probe_tokens) >= MIN_WORDS_FOR_FOREIGN_CHECK and top_probs[0] >= FOREIGN_CONFIDENCE_THRESHOLD:
        return False, "tidak_berkaitan", f"fasttext_luar_cakupan ({top_langs[0]}={top_probs[0]:.3f})"

    return True, top_langs[0], ""


# ==============================================================================
# 3. PROSES UTAMA & PENYIMPANAN CSV
# ==============================================================================
def save_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    """Menyimpan daftar baris ke file CSV ber-encoding UTF-8 BOM."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_cleaning() -> str:
    """Menjalankan pembersihan data dan seleksi bahasa berbasis fastText."""
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"File input tidak ditemukan: {INPUT_CSV}")
    if not FASTTEXT_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model fastText tidak ditemukan di {FASTTEXT_MODEL_PATH}. "
            "Unduh lid.176.ftz terlebih dahulu."
        )

    # Suppress fastText v0.9 warning saat memuat model
    fasttext.FastText.eprint = lambda *args, **kwargs: None
    model = fasttext.load_model(str(FASTTEXT_MODEL_PATH))

    with INPUT_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        if TEXT_COLUMN not in fieldnames:
            raise ValueError(f"Kolom '{TEXT_COLUMN}' tidak ditemukan di {INPUT_CSV}.")
        rows = list(reader)

    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    clean_rows: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()

    for row in rows:
        cleaned = clean_urls_and_mentions(row.get(TEXT_COLUMN, ""))
        total_letters, _ = _count_latin_ratio(cleaned)

        # 1. Data kosong
        if not cleaned or total_letters == 0:
            stats["data_kosong"] += 1
            continue

        # 2. Duplikat (perbandingan sementara di memori; teks tersimpan tetap asli)
        rec_id = (row.get(ID_COLUMN) or "").strip()
        dup_key = WHITESPACE_RE.sub(" ", cleaned.casefold()).strip()
        if (rec_id and rec_id in seen_ids) or (dup_key in seen_texts):
            stats["duplikat"] += 1
            continue
        if rec_id:
            seen_ids.add(rec_id)
        seen_texts.add(dup_key)

        # 3. Seleksi bahasa & noise via fastText (tanpa daftar kata manual)
        passed, _, _ = check_scope_with_fasttext(cleaned, model)
        if not passed:
            stats["tidak_berkaitan"] += 1
            continue

        clean_rows.append({**row, TEXT_COLUMN: cleaned})

    save_csv(OUTPUT_CLEAN_CSV, fieldnames, clean_rows)
    total_removed = len(rows) - len(clean_rows)

    return "\n".join([
        "=== RINGKASAN PEMBERSIHAN & SELEKSI DATA (FASTTEXT) ===",
        f"File input            : {INPUT_CSV}",
        f"Model bahasa          : {FASTTEXT_MODEL_PATH.name} (Joulin et al., 2016)",
        f"Total data awal       : {len(rows)}",
        f"Total data bersih     : {len(clean_rows)}",
        f"Total data dihapus    : {total_removed}",
        "",
        "Rincian Data Dihapus:",
        f"  - Data kosong       : {stats['data_kosong']}",
        f"  - Duplikat          : {stats['duplikat']}",
        f"  - Tidak berkaitan   : {stats['tidak_berkaitan']}",
        "",
        f"Output data bersih    : {OUTPUT_CLEAN_CSV}",
        "",
    ])


def main() -> int:
    """Titik masuk utama program."""
    try:
        print(run_cleaning())
    except Exception as exc:
        print(f"[ERROR] Gagal memproses data: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
