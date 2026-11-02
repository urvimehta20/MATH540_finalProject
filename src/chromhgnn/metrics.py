"""Classification and enrichment metrics."""

from __future__ import annotations

from typing import Dict, Iterable, Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def binary_scores(y_true: np.ndarray, y_score: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if len(np.unique(y_true)) < 2:
        return {"auc": float("nan"), "aupr": float("nan")}
    return {
        "auc": float(roc_auc_score(y_true, y_score)),
        "aupr": float(average_precision_score(y_true, y_score)),
    }


def roc_pr_points(y_true: np.ndarray, y_score: np.ndarray):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    return {"fpr": fpr, "tpr": tpr, "precision": prec, "recall": rec}


def enrichment(flags_pos: np.ndarray, flags_neg: np.ndarray) -> Dict[str, float]:
    p = float(np.mean(flags_pos)) if len(flags_pos) else 0.0
    n = float(np.mean(flags_neg)) if len(flags_neg) else 0.0
    return {"positive_rate": p, "negative_rate": n, "fold": p / n if n > 0 else float("inf")}


def precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    order = np.argsort(-y_score)
    top = y_true[order[:k]]
    return float(top.mean()) if len(top) else float("nan")
