"""Credit-risk model evaluation utilities (NumPy and scikit-learn only)."""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import roc_auc_score, roc_curve


def _validate_binary_scores(
    y_true: ArrayLike, y_score: ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    """Validate aligned 1D binary targets and continuous risk scores."""
    targets = np.asarray(y_true, dtype=int)
    scores = np.asarray(y_score, dtype=float)
    if targets.ndim != 1 or scores.ndim != 1 or len(targets) != len(scores):
        raise ValueError("y_true and y_score must be 1D arrays of equal length.")
    if len(targets) == 0:
        raise ValueError("y_true and y_score must not be empty.")
    unique = set(np.unique(targets).tolist())
    if not unique.issubset({0, 1}) or len(unique) < 2:
        raise ValueError("y_true must contain both 0 and 1 classes.")
    return targets, scores


def gini(y_true: ArrayLike, y_score: ArrayLike) -> float:
    """Compute Gini coefficient (2 * ROC-AUC - 1) for binary credit outcomes."""
    targets, scores = _validate_binary_scores(y_true, y_score)
    return float(2.0 * roc_auc_score(targets, scores) - 1.0)


def ks_statistic(y_true: ArrayLike, y_score: ArrayLike) -> tuple[float, float]:
    """Compute Kolmogorov-Smirnov separation and the score threshold where it occurs.

    KS = max_t |CDF_default(t) - CDF_good(t)| = max_t |TPR(t) - FPR(t)| over ROC thresholds.
    Returns ``(ks_value, threshold)`` with a finite score threshold.
    """
    targets, scores = _validate_binary_scores(y_true, y_score)
    fpr, tpr, thresholds = roc_curve(targets, scores)
    finite_mask = np.isfinite(thresholds)
    if not np.any(finite_mask):
        return 0.0, float(np.max(scores))

    finite_fpr = fpr[finite_mask]
    finite_tpr = tpr[finite_mask]
    finite_thresholds = thresholds[finite_mask]
    diffs = np.abs(finite_tpr - finite_fpr)
    best_idx = int(np.argmax(diffs))
    return float(diffs[best_idx]), float(finite_thresholds[best_idx])
