"""Credit-risk model evaluation utilities (NumPy and scikit-learn only)."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _validate_binary_scores(
    y_true: ArrayLike, y_score: ArrayLike, require_both_classes: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Validate aligned 1D binary targets and continuous risk scores."""
    targets = np.asarray(y_true, dtype=int)
    scores = np.asarray(y_score, dtype=float)
    if targets.ndim != 1 or scores.ndim != 1 or len(targets) != len(scores):
        raise ValueError("y_true and y_score must be 1D arrays of equal length.")
    if len(targets) == 0:
        raise ValueError("y_true and y_score must not be empty.")
    unique = set(np.unique(targets).tolist())
    if not unique.issubset({0, 1}):
        raise ValueError("y_true must contain only binary 0 and 1 values.")
    if require_both_classes and len(unique) < 2:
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


def expected_calibration_error(
    y_true: ArrayLike,
    y_score: ArrayLike,
    n_bins: int = 10,
) -> float:
    """Compute sample-weighted Expected Calibration Error across equal-width probability bins."""
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1.")
    targets, scores = _validate_binary_scores(y_true, y_score, require_both_classes=False)
    clipped = np.clip(scores, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(targets)
    ece = 0.0
    for idx in range(n_bins):
        left, right = edges[idx], edges[idx + 1]
        if idx == n_bins - 1:
            mask = (clipped >= left) & (clipped <= right)
        else:
            mask = (clipped >= left) & (clipped < right)
        count = int(np.sum(mask))
        if count == 0:
            continue
        mean_conf = float(np.mean(clipped[mask]))
        mean_acc = float(np.mean(targets[mask]))
        ece += (count / n) * abs(mean_acc - mean_conf)
    return float(ece)


def optimal_threshold_by_cost(
    y_true: ArrayLike,
    y_score: ArrayLike,
    cost_fn: float = 5.0,
    cost_fp: float = 1.0,
) -> tuple[float, dict[str, float]]:
    """Select the decision threshold minimizing expected default/rejection misclassification cost."""
    if cost_fn <= 0 or cost_fp <= 0:
        raise ValueError("cost_fn and cost_fp must be positive.")
    targets, scores = _validate_binary_scores(y_true, y_score)

    candidate_grid = np.unique(np.concatenate([np.linspace(0.05, 0.95, 91), scores]))
    n = len(targets)
    best_thresh = 0.5
    best_cost = float("inf")
    best_preds = (scores >= best_thresh).astype(int)

    for thresh in candidate_grid:
        preds = (scores >= thresh).astype(int)
        fn = int(np.sum((preds == 0) & (targets == 1)))
        fp = int(np.sum((preds == 1) & (targets == 0)))
        expected_cost = (fn * cost_fn + fp * cost_fp) / n
        if expected_cost < best_cost - 1e-12 or (
            abs(expected_cost - best_cost) <= 1e-12 and abs(float(thresh) - 0.5) < abs(best_thresh - 0.5)
        ):
            best_cost = float(expected_cost)
            best_thresh = float(thresh)
            best_preds = preds

    details = {
        "threshold": round(best_thresh, 4),
        "expected_cost_per_loan": round(best_cost, 4),
        "cost_fn": float(cost_fn),
        "cost_fp": float(cost_fp),
        "precision": round(float(precision_score(targets, best_preds, zero_division=0)), 4),
        "recall": round(float(recall_score(targets, best_preds, zero_division=0)), 4),
        "f1": round(float(f1_score(targets, best_preds, zero_division=0)), 4),
    }
    return best_thresh, details


def decile_lift_table(
    y_true: ArrayLike,
    y_score: ArrayLike,
    n_bins: int = 10,
) -> list[dict[str, float | int]]:
    """Compute top-to-bottom score quantile lift and cumulative default capture table."""
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")
    targets, scores = _validate_binary_scores(y_true, y_score)
    n = len(targets)
    bins = min(n_bins, n)
    order = np.argsort(-scores, kind="mergesort")
    sorted_targets = targets[order]
    sorted_scores = scores[order]

    total_defaults = max(int(targets.sum()), 1)
    baseline_rate = float(targets.mean())
    slices = np.array_split(np.arange(n), bins)
    rows: list[dict[str, float | int]] = []
    cum_defaults = 0

    for decile_idx, idx_slice in enumerate(slices, start=1):
        slice_targets = sorted_targets[idx_slice]
        slice_scores = sorted_scores[idx_slice]
        count = int(len(idx_slice))
        defaults = int(slice_targets.sum())
        cum_defaults += defaults
        default_rate = float(defaults / count)
        capture_rate = float(defaults / total_defaults)
        cum_capture_rate = float(cum_defaults / total_defaults)
        lift = float(default_rate / baseline_rate) if baseline_rate > 0 else 0.0
        rows.append(
            {
                "decile": decile_idx,
                "count": count,
                "defaults": defaults,
                "min_score": round(float(slice_scores.min()), 4),
                "max_score": round(float(slice_scores.max()), 4),
                "default_rate": round(default_rate, 4),
                "capture_rate": round(capture_rate, 4),
                "cumulative_capture_rate": round(cum_capture_rate, 4),
                "lift": round(lift, 4),
            }
        )
    return rows


def bootstrap_metric_ci(
    y_true: ArrayLike,
    y_score: ArrayLike,
    n_bootstrap: int = 300,
    confidence: float = 0.95,
    random_state: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute stratified-safe percentile bootstrap CIs for ranking credit metrics."""
    if n_bootstrap < 10:
        raise ValueError("n_bootstrap must be at least 10.")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be strictly between 0 and 1.")
    targets, scores = _validate_binary_scores(y_true, y_score)

    rng = np.random.default_rng(random_state)
    n = len(targets)
    aucs: list[float] = []
    ginis: list[float] = []
    kss: list[float] = []
    aps: list[float] = []

    for _ in range(n_bootstrap):
        sample_idx = rng.integers(0, n, size=n)
        yb = targets[sample_idx]
        if len(np.unique(yb)) < 2:
            continue
        sb = scores[sample_idx]
        auc_val = float(roc_auc_score(yb, sb))
        ks_val, _ = ks_statistic(yb, sb)
        aucs.append(auc_val)
        ginis.append(2.0 * auc_val - 1.0)
        kss.append(ks_val)
        aps.append(float(average_precision_score(yb, sb)))

    if not aucs:
        auc_val = float(roc_auc_score(targets, scores))
        ks_val, _ = ks_statistic(targets, scores)
        ap_val = float(average_precision_score(targets, scores))
        return {
            "roc_auc": {"lower": round(auc_val, 4), "upper": round(auc_val, 4)},
            "gini": {"lower": round(2.0 * auc_val - 1.0, 4), "upper": round(2.0 * auc_val - 1.0, 4)},
            "ks_statistic": {"lower": round(ks_val, 4), "upper": round(ks_val, 4)},
            "average_precision": {"lower": round(ap_val, 4), "upper": round(ap_val, 4)},
        }

    alpha = (1.0 - confidence) / 2.0
    low_q, high_q = alpha * 100.0, (1.0 - alpha) * 100.0
    summary: dict[str, dict[str, float]] = {}
    for name, values in (
        ("roc_auc", aucs),
        ("gini", ginis),
        ("ks_statistic", kss),
        ("average_precision", aps),
    ):
        arr = np.asarray(values, dtype=float)
        summary[name] = {
            "lower": round(float(np.percentile(arr, low_q)), 4),
            "upper": round(float(np.percentile(arr, high_q)), 4),
        }
    return summary


def group_roc_auc(
    y_true: ArrayLike,
    y_score: ArrayLike,
    groups: Sequence[str] | ArrayLike,
) -> dict[str, dict[str, float | int]]:
    """Compute ROC-AUC and Gini per demographic subgroup when both outcome classes exist."""
    targets, scores = _validate_binary_scores(y_true, y_score, require_both_classes=False)
    group_arr = np.asarray(list(groups) if not isinstance(groups, np.ndarray) else groups)
    if len(group_arr) != len(targets):
        raise ValueError("groups must align in length with y_true.")

    result: dict[str, dict[str, float | int]] = {}
    for group in sorted({str(g) for g in group_arr}):
        mask = group_arr.astype(str) == group
        yt = targets[mask]
        ys = scores[mask]
        entry: dict[str, float | int] = {
            "count": int(mask.sum()),
            "default_rate": round(float(yt.mean()), 4),
        }
        if len(np.unique(yt)) == 2:
            auc_val = float(roc_auc_score(yt, ys))
            entry["roc_auc"] = round(auc_val, 4)
            entry["gini"] = round(2.0 * auc_val - 1.0, 4)
        else:
            entry["roc_auc"] = 0.0
            entry["gini"] = 0.0
        result[group] = entry
    return result
