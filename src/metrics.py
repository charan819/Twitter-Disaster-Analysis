"""Metrics, threshold choice and probability calibration."""
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score)


def best_threshold(y, p) -> float:
    """Threshold that maximizes F1. Call on validation data only."""
    grid = np.linspace(0.05, 0.95, 181)
    return float(grid[np.argmax([f1_score(y, p >= t) for t in grid])])


def _logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def apply_temperature(p, temperature: float):
    return 1 / (1 + np.exp(-_logit(p) / temperature))


def fit_temperature(y, p) -> float:
    """Temperature that minimizes log loss. Call on validation data only."""
    def loss(t):
        q = np.clip(apply_temperature(p, t), 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
    return float(minimize_scalar(loss, bounds=(0.05, 20), method="bounded").x)


def expected_calibration_error(y, p, bins: int = 10) -> float:
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * np.mean(idx == b)
                     for b in range(bins) if np.any(idx == b)))


def scores(y, p, threshold: float) -> dict[str, float]:
    pred = p >= threshold
    return {
        "f1": f1_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "ece": expected_calibration_error(y, p),
    }
