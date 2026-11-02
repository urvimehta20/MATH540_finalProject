"""HAT-style SVD hyperlink prediction and logistic regression baseline."""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def edge_vector(X: np.ndarray, spec: np.ndarray, members: Sequence[int]) -> np.ndarray:
    idx = np.array(list(members), dtype=int)
    feat = np.concatenate(
        [
            X[idx].mean(axis=0),
            X[idx].max(axis=0),
            spec[idx].mean(axis=0),
            spec[idx].max(axis=0),
            np.array(
                [
                    (max(members) - min(members)) / max(X.shape[0] - 1, 1),
                    float(len(members)),
                    np.std(idx),
                ],
                dtype=np.float32,
            ),
        ]
    )
    return feat.astype(np.float32)


def fit_svd_logistic(
    X: np.ndarray,
    spec: np.ndarray,
    positives: List[Sequence[int]],
    negatives: List[Sequence[int]],
) -> tuple:
    rows = [edge_vector(X, spec, e) for e in positives + negatives]
    y = np.array([1] * len(positives) + [0] * len(negatives))
    scaler = StandardScaler()
    Z = scaler.fit_transform(np.stack(rows))
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(Z, y)
    return clf, scaler


def predict_svd_logistic(model, X, spec, edges: List[Sequence[int]]) -> np.ndarray:
    clf, scaler = model
    Z = scaler.transform(np.stack([edge_vector(X, spec, e) for e in edges]))
    return clf.predict_proba(Z)[:, 1]
