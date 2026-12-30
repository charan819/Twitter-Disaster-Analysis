"""Fine-tune DistilBERT. The epoch and seed are chosen on validation PR-AUC.

Run: python -m src.train_transformer
"""
import json

import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup, set_seed)

from .data import load_splits
from .metrics import apply_temperature, best_threshold, fit_temperature
from .models import DEVICE, MAX_LENGTH, TRANSFORMER, transformer_proba

BASE_MODEL = "distilbert-base-uncased"
SEEDS = (13, 42, 2024)
EPOCHS = 4
BATCH_SIZE = 32
LEARNING_RATE = 3e-5


def train_one(seed, tokenizer, train, val):
    """Return (best val PR-AUC, its epoch, val probabilities, weights) for one seed."""
    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=2).to(DEVICE)

    def collate(rows):
        texts, labels = zip(*rows)
        batch = tokenizer(list(texts), padding=True, truncation=True,
                          max_length=MAX_LENGTH, return_tensors="pt")
        batch["labels"] = torch.tensor(labels)
        return batch

    loader = DataLoader(list(zip(train["clean"], train["target"])), batch_size=BATCH_SIZE,
                        shuffle=True, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    steps = len(loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)

    y_val = val["target"].to_numpy()
    best = None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for batch in loader:
            loss = model(**batch.to(DEVICE)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        p = transformer_proba(model, tokenizer, val["clean"].tolist())
        ap = average_precision_score(y_val, p)
        print(f"seed {seed} epoch {epoch}: val PR-AUC {ap:.4f}", flush=True)
        if best is None or ap > best[0]:
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best = (ap, epoch, p, weights)
    return best


def main():
    splits = load_splits()
    train, val = splits["train"], splits["val"]
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    y_val = val["target"].to_numpy()

    runs = {seed: train_one(seed, tokenizer, train, val) for seed in SEEDS}
    seed = max(runs, key=lambda s: runs[s][0])
    _, epoch, p, weights = runs[seed]

    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=2)
    model.load_state_dict(weights)
    model.save_pretrained(TRANSFORMER)
    tokenizer.save_pretrained(TRANSFORMER)
    temperature = fit_temperature(y_val, p)
    settings = {
        "base_model": BASE_MODEL, "seed": seed, "epoch": epoch,
        "temperature": temperature,
        "threshold": best_threshold(y_val, apply_temperature(p, temperature)),
        "val_pr_auc_by_seed": {s: float(r[0]) for s, r in runs.items()},
    }
    (TRANSFORMER / "settings.json").write_text(json.dumps(settings, indent=2))
    print(json.dumps(settings, indent=2))


if __name__ == "__main__":
    main()
