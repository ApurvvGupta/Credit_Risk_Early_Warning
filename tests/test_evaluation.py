"""Unit tests for credit-risk evaluation metrics."""
from __future__ import annotations

import numpy as np
import pytest

from src.evaluation import (
    bootstrap_metric_ci,
    decile_lift_table,
    expected_calibration_error,
    gini,
    group_roc_auc,
    ks_statistic,
    optimal_threshold_by_cost,
)


def test_gini_perfect_random_and_inverted() -> None:
    y_true = np.array([0, 0, 1, 1])
    assert gini(y_true, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert gini(y_true, np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.0)
    assert gini(y_true, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(-1.0)


def test_gini_hand_checked_partial_overlap() -> None:
    # 3 goods [0.1, 0.4, 0.7] and 2 defaults [0.5, 0.9]:
    # 5 out of 6 pairs ordered correctly -> AUC = 5/6 -> Gini = 2*(5/6) - 1 = 2/3.
    y_true = np.array([0, 0, 0, 1, 1])
    y_score = np.array([0.1, 0.4, 0.7, 0.5, 0.9])
    assert gini(y_true, y_score) == pytest.approx(2.0 / 3.0)


def test_ks_statistic_hand_checked_values() -> None:
    # Perfect separation -> KS = 1.0 at score 0.8
    ks_perfect, thresh_perfect = ks_statistic([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert ks_perfect == pytest.approx(1.0)
    assert thresh_perfect == pytest.approx(0.8)

    # 3 goods [0.1, 0.4, 0.7] and 2 defaults [0.5, 0.9]:
    # At threshold 0.5: TPR = 2/2 = 1.0, FPR = 1/3 -> KS = 1 - 1/3 = 2/3.
    ks_val, thresh = ks_statistic([0, 0, 0, 1, 1], [0.1, 0.4, 0.7, 0.5, 0.9])
    assert ks_val == pytest.approx(2.0 / 3.0)
    assert thresh == pytest.approx(0.5)


def test_ks_statistic_tied_scores_returns_zero() -> None:
    ks_val, thresh = ks_statistic([0, 1, 0, 1], [0.4, 0.4, 0.4, 0.4])
    assert ks_val == pytest.approx(0.0)
    assert thresh == pytest.approx(0.4)


def test_evaluation_rejects_single_class_or_mismatched_inputs() -> None:
    with pytest.raises(ValueError):
        gini([0, 0, 0], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        ks_statistic([0, 1], [0.1])


def test_expected_calibration_error_hand_checked() -> None:
    assert expected_calibration_error([0, 1], [0.0, 1.0], n_bins=5) == pytest.approx(0.0)
    # Bin [0.2, 0.3): 2 goods avg conf 0.2, acc 0 -> 0.5*0.2 = 0.10
    # Bin [0.7, 0.8): 2 defaults avg conf 0.7, acc 1 -> 0.5*0.3 = 0.15
    assert expected_calibration_error([0, 0, 1, 1], [0.2, 0.2, 0.7, 0.7], n_bins=10) == pytest.approx(0.25)


def test_optimal_threshold_by_cost_respects_asymmetric_costs() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_score = np.array([0.1, 0.35, 0.75, 0.30, 0.60, 0.85])
    thresh_fn_heavy, details_fn_heavy = optimal_threshold_by_cost(y_true, y_score, cost_fn=5.0, cost_fp=1.0)
    thresh_fp_heavy, details_fp_heavy = optimal_threshold_by_cost(y_true, y_score, cost_fn=1.0, cost_fp=5.0)
    assert thresh_fn_heavy <= thresh_fp_heavy
    assert 0.0 < thresh_fn_heavy < 1.0
    assert details_fn_heavy["recall"] >= details_fp_heavy["recall"]


def test_decile_lift_table_and_group_roc_auc() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.2, 0.8, 0.9])
    lift = decile_lift_table(y_true, y_score, n_bins=2)
    assert len(lift) == 2
    assert lift[0]["decile"] == 1
    assert lift[0]["lift"] == pytest.approx(2.0)
    assert lift[0]["cumulative_capture_rate"] == pytest.approx(1.0)
    assert lift[1]["lift"] == pytest.approx(0.0)

    subgroups = group_roc_auc(y_true, y_score, ["young", "older", "young", "older"])
    assert subgroups["older"]["roc_auc"] == pytest.approx(1.0)
    assert subgroups["young"]["roc_auc"] == pytest.approx(1.0)


def test_bootstrap_metric_ci_is_reproducible_and_bounded() -> None:
    rng = np.random.default_rng(12)
    y_true = np.array([0, 1] * 25)
    y_score = np.clip(y_true * 0.6 + rng.normal(0.2, 0.12, size=50), 0.01, 0.99)
    ci_a = bootstrap_metric_ci(y_true, y_score, n_bootstrap=40, random_state=42)
    ci_b = bootstrap_metric_ci(y_true, y_score, n_bootstrap=40, random_state=42)
    assert ci_a == ci_b
    for metric in ("roc_auc", "gini", "ks_statistic", "average_precision"):
        assert ci_a[metric]["lower"] <= ci_a[metric]["upper"]
