"""Metrics used in the paper (AUROC, F1, ECE, Brier) plus a few extras."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)


def _safe(fn, *a, **k):
    try:
        return float(fn(*a, **k))
    except ValueError:  # e.g. only one class present
        return float("nan")


def ece_score(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Top-label expected calibration error with equal-width bins.

    p is P(hallucination); confidence = max(p, 1-p), prediction = p >= 0.5.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    pred = (p >= 0.5).astype(int)
    conf = np.where(pred == 1, p, 1 - p)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)  # top-label confidence lives in [0.5, 1]
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf >= lo) & ((conf < hi) if i < n_bins - 1 else (conf <= hi))
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def binary_metrics(y, p, threshold: float = 0.5, n_bins: int = 10) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    pred = (p >= threshold).astype(int)
    return {
        "auroc": _safe(roc_auc_score, y, p),
        "aupr": _safe(average_precision_score, y, p),
        "f1": _safe(f1_score, y, pred, zero_division=0),  # positive class = hallucination
        "macro_f1": _safe(f1_score, y, pred, average="macro", zero_division=0),
        "accuracy": _safe(accuracy_score, y, pred),
        "precision": _safe(precision_score, y, pred, zero_division=0),
        "recall": _safe(recall_score, y, pred, zero_division=0),
        "ece": ece_score(y, p, n_bins),
        "brier": brier_score(y, p),
        "n": int(len(y)),
        "pos_rate": float(y.mean()) if len(y) else float("nan"),
    }


def bootstrap_auroc_ci(y, p, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    if n_boot <= 0 or len(np.unique(y)) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], p[idx]))
    return [float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))]


def bootstrap_mean_auroc_ci(y, P, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """95% CI of the reported number (AUROC averaged over seeds) under resampling of test questions.

    P is [n_seeds, n_examples]. Each bootstrap draw resamples the same questions for every seed, so
    the interval reflects test-set sampling noise, which the seed std alone does not show."""
    y = np.asarray(y).astype(int)
    P = np.asarray(P, dtype=float)
    if n_boot <= 0 or len(np.unique(y)) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(np.mean([roc_auc_score(y[idx], p[idx]) for p in P]))
    return [float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))]
