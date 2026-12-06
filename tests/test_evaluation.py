"""Unit tests for credit-risk evaluation metrics."""
from __future__ import annotations

import numpy as np
import pytest

from src.evaluation import gini, ks_statistic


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
