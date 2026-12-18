from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

try:
    import emoji
except ImportError:  # pragma: no cover
    emoji = None

LABELS: tuple[str, ...] = ("negative", "neutral", "positive")
LABEL2ID: dict[str, int] = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL: dict[int, str] = {idx: label for idx, label in enumerate(LABELS)}

MAX_LENGTH = 128

_BASE_DIR = Path(__file__).resolve().parent
_DELIM_START = "\x00"
_DELIM_END = "\x01"
_DELIM_RE = re.compile(
    rf"{re.escape(_DELIM_START)}([^{re.escape(_DELIM_START)}{re.escape(_DELIM_END)}]+){re.escape(_DELIM_END)}"
)
_WHITESPACE_RE = re.compile(r"\s+")


def demojize_input(text: str) -> str:
    """Mengonversi emoji Unicode menjadi token :nama_emoji: agar sesuai data latih."""
    cleaned = str(text or "").strip()
    if not cleaned or emoji is None or emoji.emoji_count(cleaned) == 0:
        return cleaned

    raw = emoji.demojize(
        cleaned,
        delimiters=(_DELIM_START, _DELIM_END),
        language="en",
    )

    def _format_match(match: re.Match[str]) -> str:
        desc = _WHITESPACE_RE.sub(" ", match.group(1)).strip()
        return f" :{desc}: " if desc else " "

    result = _DELIM_RE.sub(_format_match, raw)
    return _WHITESPACE_RE.sub(" ", result).strip()


def resolve_model_dir(model_folder_name: str) -> Path | None:
    """Mencari folder model hasil pelatihan di streamlit_app/models atau colab/models."""
    candidates = [
        _BASE_DIR / "models" / model_folder_name,
        _BASE_DIR.parent / "colab" / "models" / model_folder_name,
        Path("models") / model_folder_name,
        Path("colab") / "models" / model_folder_name,
    ]
    for path in candidates:
        if path.is_dir():
            return path.resolve()
    return None


def load_lora_model(model_dir: Path, device: torch.device) -> tuple[Any, Any]:
    """Memuat model XLM-RoBERTa + adapter LoRA dan tokenizer tersimpan."""
    from peft import PeftConfig, PeftModel

    peft_config = PeftConfig.from_pretrained(model_dir)
    base_model = AutoModelForSequenceClassification.from_pretrained(
        peft_config.base_model_name_or_path,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    model = PeftModel.from_pretrained(base_model, model_dir).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model.eval()
    return model, tokenizer


def load_no_lora_model(model_dir: Path, device: torch.device) -> tuple[Any, Any]:
    """Memuat model full fine-tuning XLM-RoBERTa (tanpa LoRA) dan tokenizer tersimpan."""
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model.eval()
    return model, tokenizer


@torch.no_grad()
def predict_sentiment(
    text: str,
    model: Any,
    tokenizer: Any,
    device: torch.device,
    use_demojize: bool = True,
) -> dict[str, Any]:
    """Menjalankan inferensi sentimen 3-kelas dan mengembalikan label, probabilitas, dan latensi."""
    processed_text = demojize_input(text) if use_demojize else str(text or "").strip()
    if not processed_text:
        raise ValueError("Teks input tidak boleh kosong.")

    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()

    inputs = tokenizer(
        [processed_text],
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    ).to(device)
    logits = model(**inputs).logits
    probs_tensor = torch.softmax(logits, dim=-1).squeeze(0).cpu()

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    probs_list = probs_tensor.tolist()
    pred_idx = max(range(len(probs_list)), key=probs_list.__getitem__)
    probs_map = {lbl: float(probs_list[idx]) for idx, lbl in enumerate(LABELS)}

    return {
        "label": ID2LABEL[pred_idx],
        "confidence": float(probs_list[pred_idx]),
        "probs": probs_map,
        "processed_text": processed_text,
        "inference_ms": elapsed_ms,
    }
