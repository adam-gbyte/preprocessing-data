# %% [1] Instalasi & Import
# !pip install -q torch transformers peft accelerate sentencepiece scikit-learn pandas matplotlib

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

# %% [2] Konfigurasi
LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for idx, label in enumerate(LABELS)}

MODEL_NAME = "xlm-roberta-base"
INPUT_CSV = ""  # Kosongkan untuk deteksi otomatis atau upload di Colab
SAVE_DIR = "./models/xlm_roberta_lora"
PLOT_DIR = "./plots/train_lora"
LABEL_COL = "lexicon_sentiment"

MAX_LENGTH = 128
BATCH_SIZE = 32
EPOCHS = 5
LR = 2e-4
SEED = 42
USE_RANDOM_UNDERSAMPLING = True


# %% [3] Pemuatan, Pengenalan Data, & Pembagian Data (80:10:10)
def resolve_csv_path() -> Path:
    """Mencari file demojization.csv di path lokal atau upload manual di Colab."""
    base = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    candidates = [
        Path(INPUT_CSV) if INPUT_CSV else None,
        base.parent / "demojization/output/demojization.csv",
        Path("demojization/output/demojization.csv"),
        Path("demojization.csv"),
    ]
    for path in candidates:
        if path and path.is_file():
            return path

    if "google.colab" in sys.modules:
        from google.colab import files  # type: ignore

        uploaded = files.upload()
        if uploaded:
            return Path(next(iter(uploaded)))

    raise FileNotFoundError("File demojization.csv tidak ditemukan.")


def _print_group_counts(df: pd.DataFrame, col: str, title: str) -> None:
    if col not in df.columns:
        return
    print(f"\nDistribusi {title}:")
    counts = df[col].fillna("unknown").value_counts()
    total = len(df)
    for key, cnt in counts.items():
        pct = cnt / total * 100 if total else 0.0
        print(f"  - {str(key):10s}: {int(cnt):5d} ({pct:5.1f}%)")


def random_undersample(df: pd.DataFrame, label_col: str = LABEL_COL, seed: int = SEED) -> pd.DataFrame:
    """Menyeimbangkan jumlah data tiap kelas sentimen dengan random undersampling."""
    min_count = int(df[label_col].value_counts().min())
    sampled_parts = [
        df[df[label_col] == label].sample(n=min_count, random_state=seed)
        for label in LABELS
        if (df[label_col] == label).any()
    ]
    return pd.concat(sampled_parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def show_data_overview(
    raw_rows: int,
    unique_rows: int,
    before_counts: dict[str, int],
    df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Menampilkan pengenalan data sebelum/sesudah balancing serta pembagian stratified 80:10:10."""
    word_lens = df["text"].str.split().str.len()
    print("\n=== PENGENALAN DATA (HASIL DEMOJIZATION) ===")
    print(f"Total baris CSV awal          : {raw_rows:,}")
    print(f"Duplikat teks dihapus         : {raw_rows - unique_rows:,}")
    print(f"Data unik sebelum balancing   : {unique_rows:,}")
    before_str = ", ".join(f"{lbl}={before_counts.get(lbl, 0):,}" for lbl in LABELS)
    print(f"  Distribusi awal             : {before_str}")
    if USE_RANDOM_UNDERSAMPLING:
        print(f"Dihapus (random undersampling): {unique_rows - len(df):,}")
        print(f"Total data dipakai (balanced) : {len(df):,}")
    else:
        print(f"Total data dipakai            : {len(df):,}")
    print(
        f"Panjang teks (kata)           : rata-rata={word_lens.mean():.1f}, "
        f"median={word_lens.median():.0f}, min={word_lens.min()}, maks={word_lens.max()}"
    )

    _print_group_counts(df, LABEL_COL, f"Label Sentimen ({LABEL_COL})")
    _print_group_counts(df, "original_language", "Bahasa Asli")
    _print_group_counts(df, "platform", "Platform")
    _print_group_counts(df, "record_type", "Tipe Record")

    split_summary = pd.DataFrame(
        {
            "Train (80%)": [int((train_df[LABEL_COL] == l).sum()) for l in LABELS],
            "Val (10%)": [int((val_df[LABEL_COL] == l).sum()) for l in LABELS],
            "Test (10%)": [int((test_df[LABEL_COL] == l).sum()) for l in LABELS],
        },
        index=LABELS,
    )
    split_summary["Total"] = split_summary.sum(axis=1)
    split_summary.loc["Total"] = split_summary.sum(axis=0)
    print("\n=== PEMBAGIAN DATA STRATIFIED (80:10:10) ===")
    print(split_summary)

    preview_cols = [c for c in ("platform", "original_language", LABEL_COL, "text") if c in df.columns]
    sample_df = df[preview_cols].head(5).copy()
    sample_df["text"] = sample_df["text"].str.slice(0, 70)
    print("\nContoh 5 Data Pertama:")
    print(sample_df.to_string(index=False))


def load_splits(csv_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Memuat CSV demojization, menerapkan random undersampling, dan membagi 80:10:10."""
    df = pd.read_csv(csv_path, encoding="utf-8-sig", dtype={"record_id": str, "post_id": str})
    raw_rows = len(df)
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    df[LABEL_COL] = df[LABEL_COL].fillna("").astype(str).str.strip().str.lower()

    df = df[(df["text"] != "") & df[LABEL_COL].isin(LABEL2ID)]
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    if df.empty:
        raise ValueError("Tidak ada data valid setelah filtering.")

    unique_rows = len(df)
    before_counts = {lbl: int((df[LABEL_COL] == lbl).sum()) for lbl in LABELS}
    if USE_RANDOM_UNDERSAMPLING:
        df = random_undersample(df, LABEL_COL, SEED)

    df["label"] = df[LABEL_COL].map(LABEL2ID)

    train_df, temp_df = train_test_split(df, test_size=0.20, random_state=SEED, stratify=df["label"])
    val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=SEED, stratify=temp_df["label"])
    show_data_overview(raw_rows, unique_rows, before_counts, df, train_df, val_df, test_df)
    return df, train_df, val_df, test_df


# %% [4] Dataset & DataLoader
class XLMRobertaDataset(Dataset):
    """Dataset PyTorch dengan tokenisasi untuk dynamic padding."""

    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_length: int = MAX_LENGTH):
        self.encodings = tokenizer(texts, truncation=True, max_length=max_length)
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


def make_loader(df: pd.DataFrame, tokenizer, collator, shuffle: bool = False) -> DataLoader:
    """Membuat DataLoader dari DataFrame split."""
    dataset = XLMRobertaDataset(df["text"].tolist(), df["label"].tolist(), tokenizer, MAX_LENGTH)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, collate_fn=collator)


# %% [5] Pelatihan & Evaluasi Model
def train_epoch(model, dataloader, optimizer, scheduler, device) -> float:
    """Melatih model selama satu epoch."""
    model.train()
    total_loss = 0.0
    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        optimizer.zero_grad()
        loss = model(**batch).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
    return total_loss / max(1, len(dataloader))


@torch.no_grad()
def evaluate(model, dataloader, device) -> dict:
    """Mengevaluasi model dan menghitung metrik klasifikasi."""
    model.eval()
    total_loss, preds_all, labels_all = 0.0, [], []
    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        total_loss += outputs.loss.item()
        preds_all.extend(outputs.logits.argmax(dim=-1).cpu().tolist())
        labels_all.extend(batch["labels"].cpu().tolist())

    acc = accuracy_score(labels_all, preds_all)
    w_prec, w_rec, w_f1, _ = precision_recall_fscore_support(
        labels_all, preds_all, average="weighted", zero_division=0
    )
    m_prec, m_rec, m_f1, _ = precision_recall_fscore_support(
        labels_all, preds_all, average="macro", zero_division=0
    )
    return {
        "loss": total_loss / max(1, len(dataloader)),
        "accuracy": acc,
        "precision": w_prec,
        "recall": w_rec,
        "f1": w_f1,
        "macro_precision": m_prec,
        "macro_recall": m_rec,
        "macro_f1": m_f1,
        "y_true": labels_all,
        "y_pred": preds_all,
    }


def count_parameters(model) -> tuple[int, int]:
    """Menghitung jumlah parameter yang dilatih dan total parameter model."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def format_duration(seconds: float) -> str:
    """Memformat durasi pelatihan dalam detik atau menit-detik."""
    mins, secs = divmod(seconds, 60)
    return f"{seconds:.2f} detik ({int(mins)}m {secs:.2f}d)" if mins >= 1 else f"{seconds:.2f} detik"


def print_test_evaluation(metrics: dict) -> None:
    """Menampilkan Akurasi, Presisi, Recall, F1-Score, Macro F1-Score, dan Confusion Matrix."""
    y_true, y_pred = metrics["y_true"], metrics["y_pred"]
    print("\n=== HASIL EVALUASI TEST SET ===")
    print(f"Loss            : {metrics['loss']:.4f}")
    print(f"Akurasi         : {metrics['accuracy']:.4f}")
    print(f"Presisi         : {metrics['precision']:.4f} (Macro: {metrics['macro_precision']:.4f})")
    print(f"Recall          : {metrics['recall']:.4f} (Macro: {metrics['macro_recall']:.4f})")
    print(f"F1-Score        : {metrics['f1']:.4f}")
    print(f"Macro F1-Score  : {metrics['macro_f1']:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=LABELS, digits=4, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS))))
    cm_df = pd.DataFrame(
        cm,
        index=[f"Actual:{lbl}" for lbl in LABELS],
        columns=[f"Pred:{lbl}" for lbl in LABELS],
    )
    print("Confusion Matrix:")
    print(cm_df)


# %% [6] Visualisasi Plot (Terpisah per Gambar)
def _save_and_show(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    if "google.colab" in sys.modules:
        plt.show()
    plt.close(fig)
    print(f"Plot disimpan ke: {path}")


def plot_data_overview(
    df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    plot_dir: str,
) -> None:
    """Membuat plot terpisah untuk distribusi pembagian data dan metadata dataset."""
    out_dir = Path(plot_dir)

    # Plot A: Pembagian Data per Kelas Sentimen (Train 80% / Val 10% / Test 10%)
    x = list(range(len(LABELS)))
    width = 0.25
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for offset, name, split_df, color in (
        (-width, "Train (80%)", train_df, "#1f4e79"),
        (0.0, "Val (10%)", val_df, "#4a90d9"),
        (width, "Test (10%)", test_df, "#9bb7d4"),
    ):
        counts = [int((split_df[LABEL_COL] == lbl).sum()) for lbl in LABELS]
        bars = ax.bar([i + offset for i in x], counts, width, label=name, color=color)
        for bar, cnt in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, cnt + 20, str(cnt), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, LABELS)
    title_suffix = " (Random Undersampling)" if USE_RANDOM_UNDERSAMPLING else ""
    ax.set_title(f"Pembagian Data Stratified per Kelas (80:10:10){title_suffix}")
    ax.set_ylabel("Jumlah Data")
    ax.margins(y=0.14)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    _save_and_show(fig, out_dir / "data_split_distribution.png")

    # Plot B: Distribusi Bahasa & Platform
    if "original_language" in df.columns and "platform" in df.columns:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
        lang_counts = df["original_language"].fillna("unknown").value_counts()
        axes[0].bar(lang_counts.index.astype(str), lang_counts.values, color="#2e8b57")
        axes[0].set_title("Distribusi Bahasa Asli")
        axes[0].set_ylabel("Jumlah Data")
        axes[0].grid(axis="y", alpha=0.3)

        plat_counts = df["platform"].fillna("unknown").value_counts()
        axes[1].bar(plat_counts.index.astype(str), plat_counts.values, color="#d97724")
        axes[1].set_title("Distribusi Platform")
        axes[1].set_ylabel("Jumlah Data")
        axes[1].grid(axis="y", alpha=0.3)
        _save_and_show(fig, out_dir / "data_platform_language.png")


def plot_results(history: list[dict], metrics: dict, plot_dir: str) -> None:
    """Membuat 3 plot terpisah: Kurva Loss, Akurasi & Macro-F1, dan Confusion Matrix."""
    out_dir = Path(plot_dir)
    epochs = [h["epoch"] for h in history]

    # Plot 1: Kurva Loss
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(epochs, [h["train_loss"] for h in history], marker="o", label="Train Loss")
    ax.plot(epochs, [h["val_loss"] for h in history], marker="s", label="Val Loss")
    ax.set_title("Kurva Loss (LoRA)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(alpha=0.3)
    _save_and_show(fig, out_dir / "loss_curve.png")

    # Plot 2: Akurasi & Macro-F1 Validasi
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(epochs, [h["val_acc"] for h in history], marker="o", label="Val Akurasi")
    ax.plot(epochs, [h["val_macro_f1"] for h in history], marker="s", label="Val Macro-F1")
    ax.set_title("Akurasi & Macro-F1 Validasi (LoRA)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Skor")
    ax.set_ylim(0.0, 1.0)
    ax.legend()
    ax.grid(alpha=0.3)
    _save_and_show(fig, out_dir / "val_metrics_curve.png")

    # Plot 3: Confusion Matrix
    cm = confusion_matrix(metrics["y_true"], metrics["y_pred"], labels=list(range(len(LABELS))))
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title("Confusion Matrix Test Set (LoRA)")
    ax.set_xticks(range(len(LABELS)), LABELS)
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]), ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    _save_and_show(fig, out_dir / "confusion_matrix.png")


# %% [7] Eksekusi Pelatihan
def main() -> None:
    """Titik masuk utama pelatihan XLM-RoBERTa-base + LoRA."""
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    df_all, train_df, val_df, test_df = load_splits(resolve_csv_path())
    plot_data_overview(df_all, train_df, val_df, test_df, PLOT_DIR)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    collator = DataCollatorWithPadding(tokenizer)

    train_loader = make_loader(train_df, tokenizer, collator, shuffle=True)
    val_loader = make_loader(val_df, tokenizer, collator)
    test_loader = make_loader(test_df, tokenizer, collator)

    base_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID
    )
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        bias="none",
        target_modules=["query", "key", "value"],
    )
    model = get_peft_model(base_model, lora_config).to(device)
    trainable_params, total_params = count_parameters(model)
    trainable_pct = (trainable_params / total_params * 100) if total_params else 0.0
    print(f"Parameter Dilatih: {trainable_params:,} / {total_params:,} ({trainable_pct:.4f}%)")

    optimizer = AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    best_f1, best_weights = -1.0, None
    history: list[dict] = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_start = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        if device.type == "cuda":
            torch.cuda.synchronize()
        epoch_start = time.perf_counter()
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device)
        val = evaluate(model, val_loader, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        epoch_time = time.perf_counter() - epoch_start

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val["loss"],
            "val_acc": val["accuracy"],
            "val_macro_f1": val["macro_f1"],
        })
        print(
            f"Epoch {epoch}/{EPOCHS} | Train Loss: {train_loss:.4f} | Val Loss: {val['loss']:.4f} | "
            f"Acc: {val['accuracy']:.4f} | Prec: {val['precision']:.4f} | "
            f"Rec: {val['recall']:.4f} | F1: {val['f1']:.4f} | Macro-F1: {val['macro_f1']:.4f} | "
            f"Time: {epoch_time:.2f}s",
            flush=True,
        )
        if val["macro_f1"] > best_f1:
            best_f1 = val["macro_f1"]
            best_weights = {
                k: v.detach().cpu().clone()
                for k, v in model.named_parameters()
                if v.requires_grad
            }
            model.save_pretrained(SAVE_DIR)
            tokenizer.save_pretrained(SAVE_DIR)

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_train_time = time.perf_counter() - train_start

    if best_weights is not None:
        model.load_state_dict(best_weights, strict=False)

    print("\n=== RINGKASAN PELATIHAN (LORA) ===")
    print(f"Waktu Pelatihan  : {format_duration(total_train_time)}")
    print(f"Parameter Dilatih: {trainable_params:,} / {total_params:,} ({trainable_pct:.4f}%)")

    test_metrics = evaluate(model, test_loader, device)
    print_test_evaluation(test_metrics)
    plot_results(history, test_metrics, PLOT_DIR)
    print(f"\nModel tersimpan di: {SAVE_DIR}")


if __name__ == "__main__":
    main()
