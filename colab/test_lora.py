# %% [1] Instalasi & Import
# !pip install -q torch transformers peft accelerate sentencepiece matplotlib

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# %% [2] Konfigurasi & Data Uji Baru
LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for idx, label in enumerate(LABELS)}

MODEL_DIR = "./models/xlm_roberta_lora"
PLOT_PATH = "./plots/test_lora_predictions.png"
MAX_LENGTH = 128

NEW_TEST_TEXTS = [
    "Luar biasa permainan timnas Indonesia malam ini, penuh semangat dan bikin bangga! :Indonesia: :trophy: :fire:",
    "Pertandingan selanjutnya dijadwalkan berlangsung hari Sabtu pukul 19.30 WIB di Stadion GBK.",
    "Permainan sangat mengecewakan, banyak umpan salah dan pertahanan mudah ditembus lawan :loudly_crying_face:",
    "Great victory and solid teamwork from the squad tonight! :clapping_hands: :fire:",
    "The official match schedule and squad list have just been released by the federation.",
    "Teruk betul mutu pengadilan malam ini, merosakkan rentak perlawanan.",
]


# %% [3] Muat Model LoRA Tersimpan
def resolve_model_dir() -> Path:
    """Mencari folder model LoRA hasil pelatihan."""
    base = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    for path in (Path(MODEL_DIR), base / "models" / "xlm_roberta_lora"):
        if path.is_dir():
            return path
    raise FileNotFoundError(
        f"Folder model '{MODEL_DIR}' tidak ditemukan. Jalankan train_lora.py terlebih dahulu."
    )


def load_trained_model(model_dir: Path, device: torch.device):
    """Memuat model XLM-RoBERTa + adapter LoRA dan tokenizer tersimpan."""
    peft_config = PeftConfig.from_pretrained(model_dir)
    base_model = AutoModelForSequenceClassification.from_pretrained(
        peft_config.base_model_name_or_path,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    model = PeftModel.from_pretrained(base_model, model_dir).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    return model, tokenizer


# %% [4] Prediksi & Plot Probabilitas
@torch.no_grad()
def predict_texts(texts: list[str], model, tokenizer, device: torch.device) -> None:
    """Menguji model pada daftar teks baru dan menampilkan hasil prediksinya."""
    if not texts:
        return
    model.eval()
    inputs = tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    ).to(device)
    logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1).cpu().tolist()

    print("=== PENGUJIAN SISTEM PADA DATA BARU ===")
    for text, prob in zip(texts, probs):
        pred_idx = max(range(len(prob)), key=prob.__getitem__)
        pred_label = ID2LABEL[pred_idx]
        prob_str = ", ".join(f"{lbl}={p:.4f}" for lbl, p in zip(LABELS, prob))
        print(f"- Teks : {text}")
        print(f"  Pred : {pred_label} (conf={prob[pred_idx]:.4f}) | [{prob_str}]")

    plot_predictions(texts, probs, PLOT_PATH)


def plot_predictions(texts: list[str], probs: list[list[float]], plot_path: str) -> None:
    """Membuat diagram batang horizontal probabilitas prediksi untuk data baru."""
    fig, ax = plt.subplots(figsize=(10, max(3.5, 0.75 * len(texts))))
    y_pos = list(range(len(texts)))
    short_labels = [t[:45] + "..." if len(t) > 45 else t for t in texts]
    colors = ["#d9534f", "#6c757d", "#2e8b57"]

    left = [0.0] * len(texts)
    for idx, (lbl, color) in enumerate(zip(LABELS, colors)):
        vals = [p[idx] * 100 for p in probs]
        ax.barh(y_pos, vals, left=left, label=lbl, color=color, alpha=0.9)
        left = [l + v for l, v in zip(left, vals)]

    ax.set_yticks(y_pos, short_labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Probabilitas (%)")
    ax.set_title("Distribusi Probabilitas Prediksi Sentimen (Data Baru)", pad=42)
    ax.legend(title="Sentimen", loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=len(LABELS))
    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    out = Path(plot_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    if "google.colab" in sys.modules:
        plt.show()
    plt.close(fig)
    print(f"Plot prediksi disimpan ke: {out}")


# %% [5] Eksekusi Pengujian
def main() -> None:
    """Titik masuk pengujian sistem menggunakan model LoRA tersimpan."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = resolve_model_dir()
    print(f"Device: {device} | Model: {model_dir}")

    model, tokenizer = load_trained_model(model_dir, device)
    predict_texts(NEW_TEST_TEXTS, model, tokenizer, device)


if __name__ == "__main__":
    main()
