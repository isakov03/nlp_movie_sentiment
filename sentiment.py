import html
import os
import re
from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path(
    os.getenv(
        "SENTIMENT_MODEL_DIR",
        PROJECT_DIR / "artifacts" / "rubert_tiny2_sentiment",
    )
)
CLASS_NAMES = ["negative", "neutral", "positive"]
CLASS_NAMES_RU = ["Негативный", "Нейтральный", "Позитивный"]
MAX_LENGTH = 192

torch.set_num_threads(min(4, os.cpu_count() or 1))


@lru_cache(maxsize=1)
def get_classifier():
    if not (MODEL_DIR / "model.safetensors").is_file():
        raise FileNotFoundError(f"Модель не найдена: {MODEL_DIR}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    return tokenizer, model


def clean_review(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def predict_sentiment(text: str) -> dict:
    text = clean_review(text)
    if not text:
        raise ValueError("Пустой текст для классификации")

    tokenizer, model = get_classifier()
    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
    )

    with torch.inference_mode():
        probabilities = torch.softmax(model(**encoded).logits, dim=-1)[0]

    class_id = probabilities.argmax().item()
    return {
        "text": text,
        "label": CLASS_NAMES[class_id],
        "label_ru": CLASS_NAMES_RU[class_id],
        "confidence": float(probabilities[class_id]),
        "probabilities": {
            label: float(probabilities[index])
            for index, label in enumerate(CLASS_NAMES)
        },
    }
