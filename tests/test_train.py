"""Unit tests for preprocessing, fairness metrics, and calibrated training pipeline."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.train import (
    COLUMNS,
    NUMERIC,
    build_candidates,
    fairness_summary,
    main as train_main,
    make_preprocessor,
)


def _synthetic_german_credit(path: Path, n_rows: int = 80) -> None:
    rng = np.random.default_rng(42)
    records = []
    for idx in range(n_rows):
        bad = 1 if idx % 3 == 0 else 0
        age = int(rng.integers(20, 29)) if bad else int(rng.integers(32, 65))
        duration = int(rng.integers(30, 60)) if bad else int(rng.integers(6, 24))
        amount = int(rng.integers(5000, 12000)) if bad else int(rng.integers(800, 3500))
        checking = "A11" if bad else "A14"
        records.append(
            [
                checking,
                duration,
                "A34" if not bad else "A30",
                "A43",
                amount,
                "A61",
                "A73",
                3,
                "A93",
                "A101",
                2,
                "A121",
                age,
                "A143",
                "A152",
                1,
                "A173",
                1,
                "A192",
                "A201",
                2 if bad else 1,
            ]
        )
    frame = pd.DataFrame(records, columns=COLUMNS)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write space-delimited file matching UCI german.data format without headers.
    frame.to_csv(path, sep=" ", header=False, index=False)


def test_make_preprocessor_splits_numeric_and_categorical() -> None:
    features = pd.DataFrame(
        [
            {
                "checking_status": "A11",
                "duration_months": 12,
                "credit_history": "A34",
                "purpose": "A43",
                "credit_amount": 2000,
                "savings_status": "A61",
                "employment": "A73",
                "installment_rate": 2,
                "personal_status_sex": "A93",
                "other_debtors": "A101",
                "residence_since": 2,
                "property_magnitude": "A121",
                "age_years": 35,
                "other_installment_plans": "A143",
                "housing": "A152",
                "existing_credits": 1,
                "job": "A173",
                "num_dependents": 1,
                "telephone": "A192",
                "foreign_worker": "A201",
            }
        ]
    )
    transformer = make_preprocessor(features)
    names = {name: cols for name, _tr, cols in transformer.transformers}
    assert names["numeric"] == NUMERIC
    assert len(names["categorical"]) == 13


def test_fairness_summary_reports_age_groups() -> None:
    y_true = pd.Series([1, 0, 1, 0])
    predictions = np.array([1, 1, 0, 0])
    ages = pd.Series([24, 26, 42, 50])

    summary = fairness_summary(y_true, predictions, ages)
    assert set(summary) == {"under_30", "30_and_over"}
    assert summary["under_30"] == {
        "default_rate": 0.5,
        "true_positive_rate": 1.0,
        "false_positive_rate": 1.0,
    }
    assert summary["30_and_over"] == {
        "default_rate": 0.5,
        "true_positive_rate": 0.0,
        "false_positive_rate": 0.0,
    }


def test_training_pipeline_writes_calibrated_artifacts(tmp_path: Path) -> None:
    data_file = tmp_path / "synthetic.data"
    out_dir = tmp_path / "artifacts"
    _synthetic_german_credit(data_file, n_rows=90)

    train_main(str(data_file), str(out_dir))

    model_file = out_dir / "credit_risk_pipeline.joblib"
    metrics_file = out_dir / "metrics.json"
    importance_file = out_dir / "permutation_importance.csv"
    baseline_file = out_dir / "feature_baseline.json"

    assert model_file.exists()
    assert metrics_file.exists()
    assert importance_file.exists()
    assert baseline_file.exists()

    baseline = json.loads(baseline_file.read_text(encoding="utf-8"))
    assert len(baseline) == 20

    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    expected_models = {"logistic_regression", "random_forest", "xgboost", "lightgbm"}
    assert set(build_candidates(pd.Series([0, 1] * 10))) == expected_models
    assert metrics["selected_model"] in expected_models
    assert set(metrics["cv_roc_auc"]) == expected_models
    assert set(metrics["model_benchmark"]) == expected_models
    for model_stats in metrics["model_benchmark"].values():
        assert {
            "cv_roc_auc",
            "test_roc_auc",
            "test_average_precision",
            "uncalibrated_test_brier_score",
            "calibrated_test_brier_score",
            "brier_reduction",
        } <= set(model_stats)
    cal_rel = metrics["calibration_reliability"]
    assert cal_rel["calibrated_brier"] == metrics["test_brier_score"]
    assert cal_rel["uncalibrated_brier"] == metrics["uncalibrated_test_brier_score"]
    assert len(cal_rel["calibrated_curve"]) > 0
    assert len(cal_rel["uncalibrated_curve"]) > 0
    assert metrics["calibration_method"] == "sigmoid"
    assert (out_dir / "feature_reference_bins.json").exists()
    assert 0.0 <= metrics["test_brier_score"] <= 1.0
    assert 0.0 <= metrics["uncalibrated_test_brier_score"] <= 1.0
    assert 0.0 <= metrics["test_ece"] <= 1.0
    assert 0.0 <= metrics["uncalibrated_test_ece"] <= 1.0
    assert 0.0 <= metrics["cost_optimal_threshold"] <= 1.0
    assert {"roc_auc", "gini", "ks_statistic", "average_precision"} <= set(metrics["confidence_intervals_95"])
    assert len(metrics["decile_lift"]) > 0
    assert set(metrics["fairness_roc_auc_by_age"]) == {"30_and_over", "under_30"}
    assert 0.0 <= metrics["test_roc_auc"] <= 1.0
    assert metrics["test_gini"] == pytest.approx(2.0 * metrics["test_roc_auc"] - 1.0, abs=1e-3)
    assert 0.0 <= metrics["test_ks_statistic"] <= 1.0
    assert 0.0 <= metrics["ks_threshold"] <= 1.0
    assert -1.0 <= metrics["uncalibrated_test_gini"] <= 1.0
    assert 0.0 <= metrics["uncalibrated_test_ks_statistic"] <= 1.0
    assert 0.0 <= metrics["uncalibrated_ks_threshold"] <= 1.0

    loaded = joblib.load(model_file)
    sample = pd.read_csv(data_file, sep=r"\s+", header=None, names=COLUMNS).drop(columns="target").head(2)
    probs = loaded.predict_proba(sample)[:, 1]
    assert probs.shape == (2,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_gmsc_pipeline_handles_nans_and_writes_dataset_metadata(tmp_path):
    from src.datasets import GMSC_NUMERIC, GMSC_TARGET

    rng = np.random.default_rng(7)
    n_rows = 50
    rows = []
    for i in range(n_rows):
        high_risk = i % 3 == 0
        rows.append(
            {
                "Unnamed: 0": i + 1,
                GMSC_TARGET: 1 if high_risk else 0,
                "RevolvingUtilizationOfUnsecuredLines": round(float(0.85 if high_risk else 0.18 + rng.uniform(0, 0.2)), 4),
                "age": 25 if i % 4 == 0 else 42 + (i % 20),
                "NumberOfTime30-59DaysPastDueNotWorse": 2 if high_risk else 0,
                "DebtRatio": round(float(0.65 if high_risk else 0.22 + rng.uniform(0, 0.15)), 4),
                "MonthlyIncome": np.nan if i % 5 == 0 else float(3200 + (i % 7) * 650),
                "NumberOfOpenCreditLinesAndLoans": 3 + (i % 8),
                "NumberOfTimes90DaysLate": 1 if i % 6 == 0 else 0,
                "NumberRealEstateLoansOrLines": i % 3,
                "NumberOfTime60-89DaysPastDueNotWorse": 1 if i % 9 == 0 else 0,
                "NumberOfDependents": np.nan if i % 7 == 0 else float(i % 4),
            }
        )
    csv_path = tmp_path / "gmsc_synth.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    out_dir = tmp_path / "gmsc_artifacts"
    train_main(data_path=str(csv_path), output_dir=str(out_dir), dataset="gmsc")

    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    baseline = json.loads((out_dir / "feature_baseline.json").read_text(encoding="utf-8"))
    assert len(baseline) == len(GMSC_NUMERIC)
    assert metrics["dataset_info"]["dataset"] == "gmsc"
    assert metrics["dataset_info"]["n_rows"] == n_rows
    assert metrics["dataset_info"]["n_features"] == len(GMSC_NUMERIC)
    assert metrics["dataset_info"]["missing_cells"] > 0
    for stats in metrics["model_benchmark"].values():
        assert stats["training_time_seconds"] >= 0.0

    loaded = joblib.load(out_dir / "credit_risk_pipeline.joblib")
    sample = pd.read_csv(csv_path).drop(columns=["Unnamed: 0", GMSC_TARGET]).head(3)
    probs = loaded.predict_proba(sample)[:, 1]
    assert probs.shape == (3,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
