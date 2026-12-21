# %% [1] Instalasi, Import & Setup Device
# !pip install -q torch transformers peft accelerate sentencepiece scikit-learn pandas matplotlib

import shutil
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

SEED = 42
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {device}")
if device.type == "cuda":
    print(f"GPU    : {torch.cuda.get_device_name(0)}")


# %% [2] Konfigurasi
LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for idx, label in enumerate(LABELS)}

MODEL_NAME = "xlm-roberta-base"
INPUT_CSV = ""  # Kosongkan untuk deteksi otomatis atau upload manual di Colab
SAVE_DIR = "./models/xlm_roberta_lora"
ZIP_BASE_NAME = "./models/xlm_roberta_lora"  # Hasil: xlm_roberta_lora.zip
PLOT_DIR = "./plots/train_lora"
LABEL_COL = "sentiment_label"

MAX_LENGTH = 128
BATCH_SIZE = 32
EPOCHS = 15
LR = 2e-4
USE_RANDOM_OVERSAMPLING = True


# %% [3] Pemuatan Data, Balancing & Split Stratified (80:10:10)
def resolve_csv_path() -> Path:
    """Mencari file demojization.csv di path lokal atau upload manual di Colab."""
    base = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    candidates = [
        Path(INPUT_CSV) if INPUT_CSV else None,
        base.parent / "demojization/output/demojization.csv",
        base.parent / "anotasi_sentimen/claude/all_data_labeled.csv",
        Path("demojization/output/demojization.csv"),
        Path("demojization.csv"),
        Path("all_data_labeled.csv"),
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


def random_oversample(df: pd.DataFrame, label_col: str = LABEL_COL, seed: int = SEED) -> pd.DataFrame:
    """Menyeimbangkan jumlah data tiap kelas sentimen dengan random oversampling."""
    max_count = int(df[label_col].value_counts().max())
    parts = []
    for label in LABELS:
        subset = df[df[label_col] == label]
        if subset.empty:
            continue
        extra_n = max_count - len(subset)
        if extra_n > 0:
            extra = subset.sample(n=extra_n, replace=True, random_state=seed)
            parts.append(pd.concat([subset, extra], ignore_index=True))
        else:
            parts.append(subset)
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


csv_path = resolve_csv_path()
df_all = pd.read_csv(csv_path, encoding="utf-8-sig", dtype={"record_id": str, "post_id": str})
df_all["text"] = df_all["text"].astype(str)
df_all["label"] = df_all[LABEL_COL].map(LABEL2ID)

total_rows = len(df_all)
before_counts = {lbl: int((df_all[LABEL_COL] == lbl).sum()) for lbl in LABELS}

# Split dulu agar tidak ada kebocoran duplikat dari oversampling ke val/test
train_df, temp_df = train_test_split(df_all, test_size=0.20, random_state=SEED, stratify=df_all["label"])
val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=SEED, stratify=temp_df["label"])

train_before_counts = {lbl: int((train_df[LABEL_COL] == lbl).sum()) for lbl in LABELS}
train_before_len = len(train_df)
if USE_RANDOM_OVERSAMPLING:
    train_df = random_oversample(train_df, LABEL_COL, SEED)

word_lens = df_all["text"].str.split().str.len()
print(f"File input                    : {csv_path}")
print("\n=== PENGENALAN DATA ===")
print(f"Total baris : {total_rows:,}")
print("  Distribusi awal             :", ", ".join(f"{lbl}={before_counts.get(lbl, 0):,}" for lbl in LABELS))
if USE_RANDOM_OVERSAMPLING:
    print(f"Train sebelum oversampling    : {train_before_len:,} (" + ", ".join(f"{lbl}={train_before_counts.get(lbl, 0):,}" for lbl in LABELS) + ")")
    print(f"Ditambah (random oversampling): {len(train_df) - train_before_len:,}")
    print(f"Train sesudah oversampling    : {len(train_df):,}")
print(
    f"Panjang teks (kata)           : rata-rata={word_lens.mean():.1f}, "
    f"median={word_lens.median():.0f}, min={word_lens.min()}, maks={word_lens.max()}"
)

_print_group_counts(df_all, LABEL_COL, f"Label Sentimen ({LABEL_COL})")
_print_group_counts(df_all, "original_language", "Bahasa Asli")
_print_group_counts(df_all, "platform", "Platform")
_print_group_counts(df_all, "record_type", "Tipe Record")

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

preview_cols = [c for c in ("platform", "original_language", LABEL_COL, "text") if c in df_all.columns]
sample_df = df_all[preview_cols].head(5).copy()
sample_df["text"] = sample_df["text"].str.slice(0, 70)
print("\nContoh 5 Data Pertama:")
print(sample_df.to_string(index=False))


# %% [4] Visualisasi Distribusi Data
def _save_and_show(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    if "google.colab" in sys.modules:
        plt.show()
    plt.close(fig)
    print(f"Plot disimpan ke: {path}")


out_plot_dir = Path(PLOT_DIR)

# Plot A: Pembagian Data per Kelas Sentimen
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
title_suffix = " (Train Random Oversampling)" if USE_RANDOM_OVERSAMPLING else ""
ax.set_title(f"Pembagian Data Stratified per Kelas (80:10:10){title_suffix}")
ax.set_ylabel("Jumlah Data")
ax.margins(y=0.14)
ax.legend()
ax.grid(axis="y", alpha=0.3)
_save_and_show(fig, out_plot_dir / "data_split_distribution.png")

# Plot B: Distribusi Bahasa & Platform
if "original_language" in df_all.columns and "platform" in df_all.columns:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    lang_counts = df_all["original_language"].fillna("unknown").value_counts()
    axes[0].bar(lang_counts.index.astype(str), lang_counts.values, color="#2e8b57")
    axes[0].set_title("Distribusi Bahasa Asli")
    axes[0].set_ylabel("Jumlah Data")
    axes[0].grid(axis="y", alpha=0.3)

    plat_counts = df_all["platform"].fillna("unknown").value_counts()
    axes[1].bar(plat_counts.index.astype(str), plat_counts.values, color="#d97724")
    axes[1].set_title("Distribusi Platform")
    axes[1].set_ylabel("Jumlah Data")
    axes[1].grid(axis="y", alpha=0.3)
    _save_and_show(fig, out_plot_dir / "data_platform_language.png")


# %% [5] Dataset, DataLoader & Inisialisasi Model LoRA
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
    dataset = XLMRobertaDataset(df["text"].tolist(), df["label"].tolist(), tokenizer, MAX_LENGTH)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, collate_fn=collator)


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

trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
trainable_pct = (trainable_params / total_params * 100) if total_params else 0.0

print("=== INFO MODEL & DATALOADER (LORA) ===")
print(f"Batch train / val / test : {len(train_loader)} / {len(val_loader)} / {len(test_loader)}")
print(f"Parameter Dilatih        : {trainable_params:,} / {total_params:,} ({trainable_pct:.4f}%)")


# %% [6] Pelatihan Model (Training Loop)
def train_epoch(model, dataloader, optimizer, scheduler, device) -> float:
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
    return {
        "loss": total_loss / max(1, len(dataloader)),
        "accuracy": acc,
        "precision": w_prec,
        "recall": w_rec,
        "f1": w_f1,
        "y_true": labels_all,
        "y_pred": preds_all,
    }


def format_duration(seconds: float) -> str:
    mins, secs = divmod(seconds, 60)
    return f"{seconds:.2f} detik ({int(mins)}m {secs:.2f}d)" if mins >= 1 else f"{seconds:.2f} detik"


optimizer = AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
total_steps = len(train_loader) * EPOCHS
scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

best_f1, best_weights = -1.0, None
history: list[dict] = []

if device.type == "cuda":
    torch.cuda.synchronize()
train_start = time.perf_counter()

print("=== MULAI PELATIHAN (LORA) ===")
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
        "val_f1": val["f1"],
    })
    print(
        f"Epoch {epoch}/{EPOCHS} | Akurasi: {val['accuracy']:.4f} | "
        f"Presisi: {val['precision']:.4f} | Recall: {val['recall']:.4f} | "
        f"F1-Score: {val['f1']:.4f} | Time: {epoch_time:.2f}s",
        flush=True,
    )
    if val["f1"] > best_f1:
        best_f1 = val["f1"]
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
print(f"Waktu Pelatihan   : {format_duration(total_train_time)}")
print(f"Parameter Dilatih : {trainable_params:,} / {total_params:,} ({trainable_pct:.4f}%)")
print(f"Best Val F1-Score : {best_f1:.4f}")


# %% [7] Evaluasi Test Set & Plot Hasil Pelatihan
test_metrics = evaluate(model, test_loader, device)
print("=== HASIL EVALUASI TEST SET (LORA) ===")
print(f"Akurasi   : {test_metrics['accuracy']:.4f}")
print(f"Presisi   : {test_metrics['precision']:.4f}")
print(f"Recall    : {test_metrics['recall']:.4f}")
print(f"F1-Score  : {test_metrics['f1']:.4f}")

cm = confusion_matrix(test_metrics["y_true"], test_metrics["y_pred"], labels=list(range(len(LABELS))))
cm_df = pd.DataFrame(
    cm,
    index=[f"Actual:{lbl}" for lbl in LABELS],
    columns=[f"Pred:{lbl}" for lbl in LABELS],
)
print("\nConfusion Matrix:")
print(cm_df)

epochs_list = [h["epoch"] for h in history]

# Plot 1: Kurva Loss
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.plot(epochs_list, [h["train_loss"] for h in history], marker="o", label="Train Loss")
ax.plot(epochs_list, [h["val_loss"] for h in history], marker="s", label="Val Loss")
ax.set_title("Kurva Loss (LoRA)")
ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
ax.legend()
ax.grid(alpha=0.3)
_save_and_show(fig, out_plot_dir / "loss_curve.png")

# Plot 2: Akurasi & F1-Score Validasi
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.plot(epochs_list, [h["val_acc"] for h in history], marker="o", label="Val Akurasi")
ax.plot(epochs_list, [h["val_f1"] for h in history], marker="s", label="Val F1-Score")
ax.set_title("Akurasi & F1-Score Validasi (LoRA)")
ax.set_xlabel("Epoch")
ax.set_ylabel("Skor")
ax.set_ylim(0.0, 1.0)
ax.legend()
ax.grid(alpha=0.3)
_save_and_show(fig, out_plot_dir / "val_metrics_curve.png")

# Plot 3: Confusion Matrix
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
_save_and_show(fig, out_plot_dir / "confusion_matrix.png")


# %% [8] Ukuran Model & Kompres ke ZIP (+ Download di Colab)
def get_size_mb(path: str | Path) -> float:
    target = Path(path)
    if not target.exists():
        return 0.0
    if target.is_file():
        return target.stat().st_size / (1024 * 1024)
    return sum(f.stat().st_size for f in target.rglob("*") if f.is_file()) / (1024 * 1024)


save_path = Path(SAVE_DIR)
folder_size_mb = get_size_mb(save_path)
print(f"Ukuran model     : {folder_size_mb:.2f} MB")

zip_path = shutil.make_archive(ZIP_BASE_NAME, "zip", root_dir=str(save_path))
if "google.colab" in sys.modules:
    from google.colab import files  # type: ignore

    files.download(zip_path)
