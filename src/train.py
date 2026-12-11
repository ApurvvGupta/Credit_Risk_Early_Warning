"""Train and evaluate an explainable credit-risk classification pipeline."""
from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.datasets import (
    DATASETS,
    GERMAN_COLUMNS,
    GERMAN_NUMERIC,
    GERMAN_URL,
    load_dataset,
    load_german_data,
)
from src.evaluation import (
    bootstrap_metric_ci,
    decile_lift_table,
    expected_calibration_error,
    gini,
    group_roc_auc,
    ks_statistic,
    optimal_threshold_by_cost,
)
from src.explain import compute_baseline_from_frame
from src.monitoring import compute_reference_bins

DATA_URL = GERMAN_URL
COLUMNS = GERMAN_COLUMNS
NUMERIC = GERMAN_NUMERIC


def load_data(path: Path) -> pd.DataFrame:
    """Download the public UCI German Credit data once, then load it locally."""
    return load_german_data(path)


def make_preprocessor(
    features: pd.DataFrame,
    numeric_columns: Sequence[str] | None = None,
) -> ColumnTransformer:
    numeric = list(numeric_columns) if numeric_columns is not None else list(NUMERIC)
    categorical = [column for column in features.columns if column not in numeric]
    numeric_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    transformers: list[tuple[str, Any, list[str]]] = [("numeric", numeric_pipeline, numeric)]
    if categorical:
        transformers.append(
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical)
        )
    return ColumnTransformer(transformers=transformers)


def build_candidates(y_train: pd.Series, large_scale: bool = False) -> dict[str, Any]:
    """Build linear, bagging, and gradient-boosted candidate classifiers."""
    pos_count = max(int((y_train == 1).sum()), 1)
    neg_count = max(int((y_train == 0).sum()), 1)
    scale_pos_weight = float(neg_count / pos_count)
    min_child = 50 if large_scale else min(20, max(5, len(y_train) // 20))
    worker_threads = -1 if large_scale else 1
    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=42
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=150 if large_scale else 500,
            max_depth=14 if large_scale else None,
            min_samples_leaf=20 if large_scale else 5,
            class_weight="balanced",
            random_state=42,
            n_jobs=worker_threads,
        ),
        "xgboost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            tree_method="hist",
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=worker_threads,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=300,
            max_depth=4,
            num_leaves=15,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=min_child,
            class_weight="balanced",
            random_state=42,
            n_jobs=worker_threads,
            verbose=-1,
        ),
    }


def select_model(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    numeric_columns: Sequence[str] | None = None,
) -> tuple[str, Pipeline, dict[str, float]]:
    large_scale = len(y_train) > 5000
    candidates = build_candidates(y_train, large_scale=large_scale)
    scores: dict[str, float] = {}
    cv_splits = 3 if large_scale else 5
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    for name, classifier in candidates.items():
        pipeline = Pipeline(
            [("preprocess", make_preprocessor(x_train, numeric_columns)), ("model", classifier)]
        )
        scores[name] = float(
            cross_val_score(pipeline, x_train, y_train, scoring="roc_auc", cv=cv, n_jobs=1).mean()
        )
    winner = max(scores, key=scores.get)
    fitted = Pipeline(
        [
            ("preprocess", make_preprocessor(x_train, numeric_columns)),
            ("model", build_candidates(y_train, large_scale=large_scale)[winner]),
        ]
    )
    fitted.fit(x_train, y_train)
    return winner, fitted, scores


def benchmark_candidates(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    cv_scores: dict[str, float],
    numeric_columns: Sequence[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluate all candidate models before and after sigmoid calibration on the held-out split."""
    large_scale = len(y_train) > 5000
    cal_folds = 3 if large_scale else 5
    benchmark: dict[str, dict[str, float]] = {}
    for name, classifier in build_candidates(y_train, large_scale=large_scale).items():
        t0 = time.perf_counter()
        raw_pipeline = Pipeline(
            [("preprocess", make_preprocessor(x_train, numeric_columns)), ("model", classifier)]
        )
        raw_pipeline.fit(x_train, y_train)
        raw_probs = raw_pipeline.predict_proba(x_test)[:, 1]
        cal_model = calibrate_pipeline(
            x_train,
            y_train,
            raw_pipeline,
            method="sigmoid",
            numeric_columns=numeric_columns,
            max_folds=cal_folds,
        )
        cal_probs = cal_model.predict_proba(x_test)[:, 1]
        train_seconds = round(time.perf_counter() - t0, 3)

        raw_brier = float(brier_score_loss(y_test, raw_probs))
        cal_brier = float(brier_score_loss(y_test, cal_probs))
        ks_val, _ = ks_statistic(y_test, cal_probs)
        benchmark[name] = {
            "cv_roc_auc": round(float(cv_scores[name]), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, cal_probs)), 4),
            "test_gini": round(gini(y_test, cal_probs), 4),
            "test_ks_statistic": round(ks_val, 4),
            "test_average_precision": round(float(average_precision_score(y_test, cal_probs)), 4),
            "uncalibrated_test_brier_score": round(raw_brier, 4),
            "calibrated_test_brier_score": round(cal_brier, 4),
            "brier_reduction": round(raw_brier - cal_brier, 4),
            "training_time_seconds": train_seconds,
        }
    return benchmark


def reliability_points(y_true: pd.Series, y_prob: np.ndarray, n_bins: int = 10) -> list[dict[str, float]]:
    """Compute quantile calibration reliability curve coordinates."""
    bins = min(n_bins, max(2, len(y_true) // 10))
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=bins, strategy="quantile")
    return [
        {"mean_predicted": round(float(pred), 4), "observed_default_rate": round(float(obs), 4)}
        for pred, obs in zip(mean_pred, frac_pos)
    ]


def calibrate_pipeline(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    base_pipeline: Pipeline,
    method: str = "sigmoid",
    numeric_columns: Sequence[str] | None = None,
    max_folds: int = 5,
) -> CalibratedClassifierCV:
    """Apply cross-validated probability calibration on top of the selected pipeline."""
    from sklearn.base import clone

    min_class_count = int(y_train.value_counts().min())
    folds = max(2, min(max_folds, min_class_count))
    calibrated = CalibratedClassifierCV(
        estimator=Pipeline(
            [
                ("preprocess", make_preprocessor(x_train, numeric_columns)),
                ("model", clone(base_pipeline.named_steps["model"])),
            ]
        ),
        method=method,
        cv=folds,
    )
    calibrated.fit(x_train, y_train)
    return calibrated


def fairness_summary(y_true: pd.Series, predictions: np.ndarray, age: pd.Series) -> dict[str, dict[str, float]]:
    groups = pd.Series(np.where(age < 30, "under_30", "30_and_over"), index=y_true.index)
    output: dict[str, dict[str, float]] = {}
    for group in sorted(groups.unique()):
        mask = groups == group
        actual, predicted = y_true[mask], predictions[mask]
        positives = max(int(actual.sum()), 1)
        negatives = max(int((1 - actual).sum()), 1)
        output[group] = {
            "default_rate": round(float(actual.mean()), 4),
            "true_positive_rate": round(float(((predicted == 1) & (actual == 1)).sum() / positives), 4),
            "false_positive_rate": round(float(((predicted == 1) & (actual == 0)).sum() / negatives), 4),
        }
    return output


def main(
    data_path: str | None = None,
    output_dir: str | None = None,
    dataset: str = "german",
) -> None:
    data, spec, dataset_info = load_dataset(dataset, data_path)
    features, target = data.drop(columns=spec.target_column), data[spec.target_column]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, stratify=target, random_state=42
    )
    dataset_info["n_train"] = int(len(x_train))
    dataset_info["n_test"] = int(len(x_test))
    large_scale = len(y_train) > 5000
    cal_folds = 3 if large_scale else 5

    name, raw_model, cv_scores = select_model(x_train, y_train, numeric_columns=spec.numeric_columns)
    raw_probabilities = raw_model.predict_proba(x_test)[:, 1]
    model = calibrate_pipeline(
        x_train,
        y_train,
        raw_model,
        method="sigmoid",
        numeric_columns=spec.numeric_columns,
        max_folds=cal_folds,
    )
    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    test_ks, test_ks_threshold = ks_statistic(y_test, probabilities)
    raw_ks, raw_ks_threshold = ks_statistic(y_test, raw_probabilities)
    raw_brier = float(brier_score_loss(y_test, raw_probabilities))
    cal_brier = float(brier_score_loss(y_test, probabilities))
    raw_ece = expected_calibration_error(y_test, raw_probabilities)
    cal_ece = expected_calibration_error(y_test, probabilities)
    cost_threshold, cost_metrics = optimal_threshold_by_cost(y_test, probabilities, cost_fn=5.0, cost_fp=1.0)
    age_groups = np.where(x_test[spec.age_column] < 30, "under_30", "30_and_over")
    ci_95 = bootstrap_metric_ci(y_test, probabilities, n_bootstrap=200, random_state=42)
    deciles = decile_lift_table(y_test, probabilities, n_bins=10 if len(y_test) >= 20 else max(2, len(y_test) // 2))
    model_benchmark = benchmark_candidates(
        x_train,
        y_train,
        x_test,
        y_test,
        cv_scores,
        numeric_columns=spec.numeric_columns,
    )
    metrics = {
        "dataset_info": dataset_info,
        "selected_model": name,
        "calibration_method": "sigmoid",
        "cv_roc_auc": {key: round(value, 4) for key, value in cv_scores.items()},
        "test_roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "test_gini": round(gini(y_test, probabilities), 4),
        "test_ks_statistic": round(test_ks, 4),
        "ks_threshold": round(test_ks_threshold, 4),
        "test_average_precision": round(float(average_precision_score(y_test, probabilities)), 4),
        "test_f1": round(float(f1_score(y_test, predictions)), 4),
        "test_brier_score": round(cal_brier, 4),
        "uncalibrated_test_brier_score": round(raw_brier, 4),
        "test_ece": round(cal_ece, 4),
        "uncalibrated_test_ece": round(raw_ece, 4),
        "uncalibrated_test_gini": round(gini(y_test, raw_probabilities), 4),
        "uncalibrated_test_ks_statistic": round(raw_ks, 4),
        "uncalibrated_ks_threshold": round(raw_ks_threshold, 4),
        "cost_optimal_threshold": round(cost_threshold, 4),
        "cost_optimal_metrics": cost_metrics,
        "confidence_intervals_95": ci_95,
        "decile_lift": deciles,
        "mean_predicted_probability": round(float(probabilities.mean()), 4),
        "model_benchmark": model_benchmark,
        "calibration_reliability": {
            "uncalibrated_brier": round(raw_brier, 4),
            "calibrated_brier": round(cal_brier, 4),
            "brier_reduction": round(raw_brier - cal_brier, 4),
            "uncalibrated_ece": round(raw_ece, 4),
            "calibrated_ece": round(cal_ece, 4),
            "uncalibrated_curve": reliability_points(y_test, raw_probabilities),
            "calibrated_curve": reliability_points(y_test, probabilities),
        },
        "classification_report": classification_report(y_test, predictions, output_dict=True),
        "fairness_by_age_group": fairness_summary(y_test, predictions, x_test[spec.age_column]),
        "fairness_roc_auc_by_age": group_roc_auc(y_test, probabilities, age_groups),
    }
    importance = permutation_importance(
        model,
        x_test,
        y_test,
        n_repeats=10 if large_scale else 30,
        max_samples=5000 if large_scale else 1.0,
        scoring="roc_auc",
        random_state=42,
    )
    importance_frame = pd.DataFrame(
        {"feature": x_test.columns, "importance_mean": importance.importances_mean}
    ).sort_values("importance_mean", ascending=False)
    destination = Path(output_dir) if output_dir is not None else spec.default_output_dir
    destination.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, destination / "credit_risk_pipeline.joblib")
    importance_frame.to_csv(destination / "permutation_importance.csv", index=False)
    baseline = compute_baseline_from_frame(x_train)
    (destination / "feature_baseline.json").write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    reference_bins = compute_reference_bins(x_train, numeric_columns=spec.numeric_columns)
    (destination / "feature_reference_bins.json").write_text(
        json.dumps(reference_bins, indent=2), encoding="utf-8"
    )
    (destination / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                key: metrics[key]
                for key in (
                    "dataset_info",
                    "selected_model",
                    "calibration_method",
                    "cv_roc_auc",
                    "test_roc_auc",
                    "test_gini",
                    "test_ks_statistic",
                    "ks_threshold",
                    "test_average_precision",
                    "test_f1",
                    "test_brier_score",
                    "uncalibrated_test_brier_score",
                    "uncalibrated_test_gini",
                    "uncalibrated_test_ks_statistic",
                    "uncalibrated_ks_threshold",
                    "model_benchmark",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="german")
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    main(args.data_path, args.output_dir, dataset=args.dataset)
