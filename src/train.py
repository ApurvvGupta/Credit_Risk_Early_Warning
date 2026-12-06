"""Train and evaluate an explainable credit-risk classification pipeline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from urllib.request import urlretrieve

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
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

from src.evaluation import gini, ks_statistic
from src.explain import compute_baseline_from_frame

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
COLUMNS = [
    "checking_status", "duration_months", "credit_history", "purpose", "credit_amount",
    "savings_status", "employment", "installment_rate", "personal_status_sex",
    "other_debtors", "residence_since", "property_magnitude", "age_years",
    "other_installment_plans", "housing", "existing_credits", "job", "num_dependents",
    "telephone", "foreign_worker", "target",
]
NUMERIC = ["duration_months", "credit_amount", "installment_rate", "residence_since", "age_years", "existing_credits", "num_dependents"]


def load_data(path: Path) -> pd.DataFrame:
    """Download the public UCI German Credit data once, then load it locally."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urlretrieve(DATA_URL, path)
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)
    # UCI labels 1 as good credit and 2 as bad credit. Predict default risk as 1.
    df["target"] = (df["target"] == 2).astype(int)
    return df


def make_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    categorical = [column for column in features.columns if column not in NUMERIC]
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )


def build_candidates(y_train: pd.Series) -> dict[str, Any]:
    """Build linear, bagging, and gradient-boosted candidate classifiers."""
    pos_count = max(int((y_train == 1).sum()), 1)
    neg_count = max(int((y_train == 0).sum()), 1)
    scale_pos_weight = float(neg_count / pos_count)
    min_child = min(20, max(5, len(y_train) // 20))
    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=42
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=500, min_samples_leaf=5, class_weight="balanced", random_state=42, n_jobs=1
        ),
        "xgboost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=1,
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
            n_jobs=1,
            verbose=-1,
        ),
    }


def select_model(x_train: pd.DataFrame, y_train: pd.Series) -> tuple[str, Pipeline, dict[str, float]]:
    candidates = build_candidates(y_train)
    scores: dict[str, float] = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, classifier in candidates.items():
        pipeline = Pipeline([("preprocess", make_preprocessor(x_train)), ("model", classifier)])
        scores[name] = float(cross_val_score(pipeline, x_train, y_train, scoring="roc_auc", cv=cv, n_jobs=1).mean())
    winner = max(scores, key=scores.get)
    fitted = Pipeline([("preprocess", make_preprocessor(x_train)), ("model", build_candidates(y_train)[winner])])
    fitted.fit(x_train, y_train)
    return winner, fitted, scores


def benchmark_candidates(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    cv_scores: dict[str, float],
) -> dict[str, dict[str, float]]:
    """Evaluate all candidate models before and after sigmoid calibration on the held-out split."""
    benchmark: dict[str, dict[str, float]] = {}
    for name, classifier in build_candidates(y_train).items():
        raw_pipeline = Pipeline([("preprocess", make_preprocessor(x_train)), ("model", classifier)])
        raw_pipeline.fit(x_train, y_train)
        raw_probs = raw_pipeline.predict_proba(x_test)[:, 1]
        cal_model = calibrate_pipeline(x_train, y_train, raw_pipeline, method="sigmoid")
        cal_probs = cal_model.predict_proba(x_test)[:, 1]

        raw_brier = float(brier_score_loss(y_test, raw_probs))
        cal_brier = float(brier_score_loss(y_test, cal_probs))
        benchmark[name] = {
            "cv_roc_auc": round(float(cv_scores[name]), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, cal_probs)), 4),
            "test_average_precision": round(float(average_precision_score(y_test, cal_probs)), 4),
            "uncalibrated_test_brier_score": round(raw_brier, 4),
            "calibrated_test_brier_score": round(cal_brier, 4),
            "brier_reduction": round(raw_brier - cal_brier, 4),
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
) -> CalibratedClassifierCV:
    """Apply cross-validated probability calibration on top of the selected pipeline."""
    from sklearn.base import clone

    min_class_count = int(y_train.value_counts().min())
    folds = max(2, min(5, min_class_count))
    calibrated = CalibratedClassifierCV(
        estimator=Pipeline(
            [
                ("preprocess", make_preprocessor(x_train)),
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


def main(data_path: str, output_dir: str) -> None:
    data = load_data(Path(data_path))
    features, target = data.drop(columns="target"), data["target"]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, stratify=target, random_state=42
    )
    name, raw_model, cv_scores = select_model(x_train, y_train)
    raw_probabilities = raw_model.predict_proba(x_test)[:, 1]
    model = calibrate_pipeline(x_train, y_train, raw_model, method="sigmoid")
    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    test_ks, test_ks_threshold = ks_statistic(y_test, probabilities)
    raw_ks, raw_ks_threshold = ks_statistic(y_test, raw_probabilities)
    raw_brier = float(brier_score_loss(y_test, raw_probabilities))
    cal_brier = float(brier_score_loss(y_test, probabilities))
    model_benchmark = benchmark_candidates(x_train, y_train, x_test, y_test, cv_scores)
    metrics = {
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
        "uncalibrated_test_gini": round(gini(y_test, raw_probabilities), 4),
        "uncalibrated_test_ks_statistic": round(raw_ks, 4),
        "uncalibrated_ks_threshold": round(raw_ks_threshold, 4),
        "mean_predicted_probability": round(float(probabilities.mean()), 4),
        "model_benchmark": model_benchmark,
        "calibration_reliability": {
            "uncalibrated_brier": round(raw_brier, 4),
            "calibrated_brier": round(cal_brier, 4),
            "brier_reduction": round(raw_brier - cal_brier, 4),
            "uncalibrated_curve": reliability_points(y_test, raw_probabilities),
            "calibrated_curve": reliability_points(y_test, probabilities),
        },
        "classification_report": classification_report(y_test, predictions, output_dict=True),
        "fairness_by_age_group": fairness_summary(y_test, predictions, x_test["age_years"]),
    }
    importance = permutation_importance(model, x_test, y_test, n_repeats=30, scoring="roc_auc", random_state=42)
    importance_frame = pd.DataFrame({"feature": x_test.columns, "importance_mean": importance.importances_mean}).sort_values("importance_mean", ascending=False)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, destination / "credit_risk_pipeline.joblib")
    importance_frame.to_csv(destination / "permutation_importance.csv", index=False)
    baseline = compute_baseline_from_frame(x_train)
    (destination / "feature_baseline.json").write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    (destination / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                key: metrics[key]
                for key in (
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
    parser.add_argument("--data-path", default="data/german_credit.data")
    parser.add_argument("--output-dir", default="artifacts")
    args = parser.parse_args()
    main(args.data_path, args.output_dir)
