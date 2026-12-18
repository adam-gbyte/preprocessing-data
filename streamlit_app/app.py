from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import streamlit as st
import torch

from predictor import (
    load_lora_model,
    load_no_lora_model,
    predict_sentiment,
    resolve_model_dir,
)

st.set_page_config(
    page_title="Analisis Sentimen XLM-RoBERTa (LoRA vs Tanpa LoRA)",
    page_icon="💬",
    layout="centered",
)

SAMPLE_TEXTS: tuple[tuple[str, str], ...] = (
    ("Positif (ID)", "Luar biasa permainan timnas Indonesia malam ini, penuh semangat dan bikin bangga! 🇮🇩🏆🔥"),
    ("Netral (Jadwal)", "Pertandingan selanjutnya dijadwalkan berlangsung hari Sabtu pukul 19.30 WIB di Stadion GBK."),
    ("Negatif (Kritik)", "Permainan sangat mengecewakan, banyak umpan salah dan pertahanan mudah ditembus lawan 😭"),
    ("Positif (EN)", "Great victory and solid teamwork from the squad tonight! 👏🔥"),
)

SENTIMENT_META: dict[str, dict[str, str]] = {
    "positive": {"title": "POSITIF", "icon": "😊", "bg": "#eaf7ef", "border": "#2e8b57", "bar": "#2e8b57"},
    "neutral": {"title": "NETRAL", "icon": "😐", "bg": "#f1f3f5", "border": "#6c757d", "bar": "#6c757d"},
    "negative": {"title": "NEGATIF", "icon": "😞", "bg": "#fdf0ef", "border": "#d9534f", "bar": "#d9534f"},
}

CUSTOM_CSS = """
<style>
.stApp { background-color: #f8f9fb; }
.wire-card {
    background: #ffffff;
    border: 1px solid #d9dee5;
    border-radius: 10px;
    padding: 18px 20px;
    margin-bottom: 14px;
}
.result-grid {
    display: flex;
    gap: 20px;
    align-items: center;
}
.sentiment-square {
    width: 132px;
    min-width: 132px;
    height: 132px;
    border-radius: 10px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 10px;
}
.sentiment-icon { font-size: 34px; line-height: 1.1; }
.sentiment-title { font-weight: 700; font-size: 15px; margin-top: 6px; letter-spacing: 0.4px; }
.sentiment-conf { font-size: 12px; color: #495057; margin-top: 2px; }
.prob-list { flex: 1; display: flex; flex-direction: column; gap: 11px; }
.prob-row { display: flex; align-items: center; gap: 12px; font-size: 13px; }
.prob-label { width: 68px; font-weight: 600; color: #343a40; text-transform: capitalize; }
.prob-track {
    flex: 1;
    height: 14px;
    background: #eceff3;
    border-radius: 6px;
    overflow: hidden;
}
.prob-fill { height: 100%; border-radius: 6px; }
.prob-pct { width: 52px; text-align: right; font-weight: 600; color: #343a40; }
.card-header {
    font-size: 13px;
    font-weight: 700;
    color: #495057;
    margin-bottom: 12px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}
.bottom-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
}
.status-pill {
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    background: #eef2f6;
    color: #212529;
    white-space: nowrap;
}
</style>
"""


@st.cache_resource(show_spinner="Memuat model XLM-RoBERTa...")
def get_cached_model(model_kind: str, model_dir_str: str) -> tuple[Any, Any, torch.device]:
    """Memuat dan meng-cache model LoRA atau Tanpa LoRA agar inferensi cepat."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = Path(model_dir_str)
    if model_kind == "lora":
        model, tokenizer = load_lora_model(model_dir, device)
    else:
        model, tokenizer = load_no_lora_model(model_dir, device)
    return model, tokenizer, device


def render_result_card(title: str, result: dict[str, Any]) -> None:
    """Merender kartu hasil prediksi (kotak sentimen kiri + 3 bar probabilitas kanan)."""
    label = result["label"]
    meta = SENTIMENT_META[label]
    conf_pct = result["confidence"] * 100

    rows_html = []
    for cls_name in ("positive", "neutral", "negative"):
        pct = result["probs"][cls_name] * 100
        bar_color = SENTIMENT_META[cls_name]["bar"]
        rows_html.append(
            f'<div class="prob-row">'
            f'<span class="prob-label">{cls_name}</span>'
            f'<div class="prob-track"><div class="prob-fill" style="width:{pct:.1f}%;background:{bar_color};"></div></div>'
            f'<span class="prob-pct">{pct:.1f}%</span>'
            f"</div>"
        )

    card_html = (
        f'<div class="wire-card">'
        f'<div class="card-header">{html.escape(title)} &bull; {result["inference_ms"]:.1f} ms</div>'
        f'<div class="result-grid">'
        f'<div class="sentiment-square" style="background:{meta["bg"]};border:2px solid {meta["border"]};">'
        f'<div class="sentiment-icon">{meta["icon"]}</div>'
        f'<div class="sentiment-title" style="color:{meta["border"]};">{meta["title"]}</div>'
        f'<div class="sentiment-conf">{conf_pct:.1f}% yakin</div>'
        f"</div>"
        f'<div class="prob-list">{"".join(rows_html)}</div>'
        f"</div></div>"
    )
    st.markdown(card_html, unsafe_allow_html=True)


def render_bottom_bar(results: dict[str, dict[str, Any]]) -> None:
    """Merender kartu status ringkasan di bagian bawah sesuai wireframe."""
    sample_res = next(iter(results.values()))
    processed = html.escape(sample_res["processed_text"])
    if len(processed) > 95:
        processed = processed[:92] + "..."

    if "lora" in results and "no_lora" in results:
        agreed = results["lora"]["label"] == results["no_lora"]["label"]
        badge = (
            f"Sepakat: {SENTIMENT_META[results['lora']['label']]['title']}"
            if agreed
            else f"Berbeda ({results['lora']['label']} vs {results['no_lora']['label']})"
        )
    else:
        only_key = next(iter(results))
        badge = f"Mode: {'Dengan LoRA' if only_key == 'lora' else 'Tanpa LoRA'}"

    bar_html = (
        f'<div class="wire-card">'
        f'<div class="bottom-bar">'
        f'<div style="font-size:13px;color:#495057;"><strong>Teks diproses:</strong> {processed}</div>'
        f'<div class="status-pill">{html.escape(badge)}</div>'
        f"</div></div>"
    )
    st.markdown(bar_html, unsafe_allow_html=True)


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.title("Analisis Sentimen XLM-RoBERTa")
    st.caption("Implementasi perbandingan model **Dengan LoRA** dan **Tanpa LoRA (Full Fine-Tuning)**")

    if "input_text" not in st.session_state:
        st.session_state.input_text = ""
    if "last_results" not in st.session_state:
        st.session_state.last_results = None

    lora_dir = resolve_model_dir("xlm_roberta_lora")
    no_lora_dir = resolve_model_dir("xlm_roberta_no_lora")

    with st.sidebar:
        st.subheader("Status Model")
        st.write(f"Dengan LoRA: {'✅ Tersedia' if lora_dir else '❌ Belum ditemukan'}")
        st.write(f"Tanpa LoRA : {'✅ Tersedia' if no_lora_dir else '❌ Belum ditemukan'}")
        use_demojize = st.checkbox("Konversi emoji ke token (`:emoji:`)", value=True)
        st.caption(
            "Letakkan folder hasil training Colab ke `streamlit_app/models/xlm_roberta_lora` "
            "dan `streamlit_app/models/xlm_roberta_no_lora` (atau `colab/models/...`)."
        )

    # --- Card 1: Input & Contoh ---
    with st.container(border=True):
        mode = st.radio(
            "Model yang digunakan",
            options=("Bandingkan Keduanya", "Dengan LoRA", "Tanpa LoRA"),
            horizontal=True,
        )
        st.text_area(
            "Masukkan komentar atau teks:",
            key="input_text",
            height=130,
            placeholder="Contoh: Luar biasa permainan timnas Indonesia malam ini! 🇮🇩🔥",
        )

        pill_cols = st.columns(len(SAMPLE_TEXTS))
        for col, (pill_label, sample_text) in zip(pill_cols, SAMPLE_TEXTS):
            if col.button(pill_label, use_container_width=True):
                st.session_state.input_text = sample_text
                st.rerun()

        btn_col1, btn_col2, _ = st.columns([1.4, 1.0, 2.6])
        analyze_clicked = btn_col1.button("Analisis Sentimen", type="primary", use_container_width=True)
        if btn_col2.button("Reset", use_container_width=True):
            st.session_state.input_text = ""
            st.session_state.last_results = None
            st.rerun()

    if analyze_clicked:
        raw_text = st.session_state.input_text.strip()
        if not raw_text:
            st.warning("Silakan masukkan teks terlebih dahulu.")
        else:
            targets: list[tuple[str, Path | None]] = []
            if mode in ("Bandingkan Keduanya", "Dengan LoRA"):
                targets.append(("lora", lora_dir))
            if mode in ("Bandingkan Keduanya", "Tanpa LoRA"):
                targets.append(("no_lora", no_lora_dir))

            results: dict[str, dict[str, Any]] = {}
            for kind, mdir in targets:
                if mdir is None:
                    name = "xlm_roberta_lora" if kind == "lora" else "xlm_roberta_no_lora"
                    st.error(f"Folder model `{name}` belum ditemukan di `models/` atau `colab/models/`.")
                    continue
                try:
                    model, tokenizer, device = get_cached_model(kind, str(mdir))
                    results[kind] = predict_sentiment(
                        raw_text, model, tokenizer, device, use_demojize=use_demojize
                    )
                except Exception as exc:
                    st.error(f"Gagal memuat/menjalankan model {kind}: {exc}")

            st.session_state.last_results = results if results else None

    # --- Card 2 & 3: Hasil Prediksi & Status Ringkas ---
    if st.session_state.last_results:
        res_map = st.session_state.last_results
        if "lora" in res_map:
            render_result_card("Model Dengan LoRA", res_map["lora"])
        if "no_lora" in res_map:
            render_result_card("Model Tanpa LoRA (Full Fine-Tuning)", res_map["no_lora"])
        render_bottom_bar(res_map)


if __name__ == "__main__":
    main()
