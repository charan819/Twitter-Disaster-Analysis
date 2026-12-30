"""Load the trained models behind one interface: list of texts -> P(disaster)."""
import json

import joblib
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .data import ROOT, clean
from .metrics import apply_temperature

MODELS = ROOT / "models"
BASELINE = MODELS / "baseline.joblib"
TRANSFORMER = MODELS / "transformer"
MAX_LENGTH = 128
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@torch.inference_mode()
def transformer_proba(model, tokenizer, texts, batch_size: int = 64) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(texts), batch_size):
        batch = tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                          max_length=MAX_LENGTH, return_tensors="pt").to(model.device)
        out.append(model(**batch).logits.softmax(-1)[:, 1].cpu().numpy())
    return np.concatenate(out)


class Classifier:
    def __init__(self, name: str, raw_proba, settings: dict):
        self.name = name
        self._raw_proba = raw_proba
        self.threshold = settings["threshold"]
        self.temperature = settings["temperature"]

    def proba(self, texts: list[str]) -> np.ndarray:
        """Calibrated probabilities for raw tweet text."""
        return apply_temperature(self._raw_proba([clean(t) for t in texts]), self.temperature)


def load_baseline() -> Classifier:
    saved = joblib.load(BASELINE)  # trusted: written by train_baseline.py
    pipeline = saved["pipeline"]
    return Classifier("TF-IDF + logistic regression",
                      lambda t: pipeline.predict_proba(t)[:, 1], saved["settings"])


def load_transformer() -> Classifier:
    tokenizer = AutoTokenizer.from_pretrained(TRANSFORMER)
    model = AutoModelForSequenceClassification.from_pretrained(TRANSFORMER).to(DEVICE)
    settings = json.loads((TRANSFORMER / "settings.json").read_text())
    return Classifier("DistilBERT",
                      lambda t: transformer_proba(model, tokenizer, t), settings)
