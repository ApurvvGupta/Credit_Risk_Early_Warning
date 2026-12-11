"""Self-serve Bring-Your-Own-Data (BYO-CSV) Auto-ML trainer and scorer."""
from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from src.evaluation import expected_calibration_error, gini, ks_statistic
from src.explain import compute_baseline_from_frame
from src.monitoring import compute_reference_bins
from src.train import calibrate_pipeline, make_preprocessor

IDENTIFIER_COLUMNS = {
    "id",
    "account_id",
    "customer_id",
    "client_id",
    "counterparty_id",
    "counterparty_name",
    "customer_name",
    "company_name",
    "account_name",
    "name",
    "unnamed: 0",
}


def slugify_model_name(name: str) -> str:
    """Create a URL-safe lowercase slug from a user-supplied model display name."""
    cleaned = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    return (cleaned[:48].strip("-") or "custom-risk-model")


def generate_sample_b2b_trade_credit_csv(n_rows: int = 150) -> str:
    """Generate a realistic B2B trade-credit / invoice portfolio CSV for instant product trials."""
    rng = np.random.default_rng(42)
    industries = ["Manufacturing", "Logistics", "Wholesale Retail", "Construction", "SaaS & Tech"]
    rows: list[dict[str, Any]] = []
    for idx in range(n_rows):
        industry = industries[idx % len(industries)]
        tenure_months = int(rng.integers(3, 84))
        credit_limit = float(rng.integers(50, 500) * 1000)
        utilization = round(float(np.clip(rng.beta(2.2, 2.8) * 1.25, 0.05, 1.35)), 3)
        current_ar = round(credit_limit * utilization, 2)
        annual_rev = round(credit_limit * float(rng.uniform(8.0, 26.0)), 2)
        avg_dpd = int(max(0, round(rng.gamma(1.6, 8.0) + (utilization - 0.5) * 18.0)))
        overdue_90 = int(rng.poisson(0.75 if utilization > 0.85 or avg_dpd > 25 else 0.12))
        disputes = int(rng.poisson(0.5 if avg_dpd > 20 else 0.1))

        logit = (
            -1.9
            + 4.5 * (utilization - 0.55)
            + 0.12 * (avg_dpd - 14)
            + 1.6 * overdue_90
            + 1.0 * disputes
            - 0.03 * min(tenure_months, 48)
            + (0.7 if industry == "Construction" else -0.45 if industry == "SaaS & Tech" else 0.0)
        )
        prob = 1.0 / (1.0 + np.exp(-logit))
        defaulted = int(rng.random() < prob)

        rows.append(
            {
                "counterparty_name": f"B2B Account {idx + 1:03d} ({industry.split()[0]})",
                "industry": industry,
                "annual_revenue_usd": np.nan if idx % 17 == 0 else annual_rev,
                "credit_limit_usd": credit_limit,
                "current_ar_balance": current_ar,
                "utilization_pct": round(utilization * 100.0, 1),
                "avg_days_past_due": avg_dpd,
                "overdue_invoices_90d": overdue_90,
                "payment_disputes_12m": disputes,
                "tenure_months": tenure_months,
                "defaulted": defaulted,
            }
        )
    return pd.DataFrame(rows).to_csv(index=False)


def normalize_binary_target(series: pd.Series) -> pd.Series:
    """Coerce common binary target representations (0/1, yes/no, true/false) into int8 {0, 1}."""
    if pd.api.types.is_bool_dtype(series):
        out = series.astype(np.int8)
    elif pd.api.types.is_numeric_dtype(series):
        clean = series.dropna()
        unique_vals = set(clean.unique().tolist())
        if not unique_vals.issubset({0, 1, 0.0, 1.0}):
            raise ValueError(
                f"Target column must contain binary values (0/1), found sample values: {sorted(list(unique_vals))[:5]}."
            )
        out = series.astype(np.int8)
    else:
        mapping = {
            "1": 1, "0": 0,
            "true": 1, "false": 0,
            "yes": 1, "no": 0,
            "y": 1, "n": 0,
            "default": 1, "good": 0,
            "bad": 1, "paid": 0,
        }
        lowered = series.astype(str).str.strip().str.lower()
        unmapped = set(lowered.unique()) - set(mapping)
        if unmapped:
            raise ValueError(
                f"Target column contains non-binary labels: {sorted(list(unmapped))[:5]}."
            )
        out = lowered.map(mapping).astype(np.int8)

    counts = out.value_counts()
    if len(counts) < 2:
        raise ValueError("Target column must contain both positive (default=1) and negative (non-default=0) examples.")
    if int(counts.min()) < 4:
        raise ValueError("Need at least 4 examples in the minority target class to run stratified cross-validation.")
    return out


def _infer_feature_types(features: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    df = features.copy()
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)
            numeric_cols.append(col)
            continue
        coerced = pd.to_numeric(df[col], errors="coerce")
        non_null = df[col].dropna()
        if len(non_null) > 0 and coerced.notna().sum() / max(len(non_null), 1) >= 0.9:
            df[col] = coerced.astype(np.float32)
            numeric_cols.append(col)
        else:
            df[col] = df[col].fillna("Missing").astype(str)
            categorical_cols.append(col)
    return df, numeric_cols, categorical_cols


def _build_feature_schema(
    df: pd.DataFrame,
    numeric_cols: list[str],
    baseline: dict[str, Any],
) -> list[dict[str, Any]]:
    schema: list[dict[str, Any]] = []
    numeric_set = set(numeric_cols)
    for col in df.columns:
        label = col.replace("_", " ").strip().title()
        if col in numeric_set:
            series = pd.to_numeric(df[col], errors="coerce").dropna()
            schema.append(
                {
                    "name": col,
                    "label": label,
                    "type": "numeric",
                    "default": baseline.get(col, 0.0),
                    "min": round(float(series.min()), 4) if not series.empty else 0.0,
                    "max": round(float(series.max()), 4) if not series.empty else 100.0,
                }
            )
        else:
            options = [str(v) for v in df[col].dropna().astype(str).value_counts().head(15).index.tolist()]
            schema.append(
                {
                    "name": col,
                    "label": label,
                    "type": "categorical",
                    "default": str(baseline.get(col, options[0] if options else "Missing")),
                    "options": options,
                }
            )
    return schema


def train_custom_model_from_csv(
    csv_content: str,
    display_name: str,
    target_column: str,
    artifact_root: Path,
    slug: str | None = None,
) -> dict[str, Any]:
    """Train, calibrate, benchmark, and persist a custom CSV credit-risk pipeline."""
    raw = pd.read_csv(io.StringIO(csv_content.strip()))
    raw.columns = [str(c).strip() for c in raw.columns]

    if len(raw) < 20:
        raise ValueError("Custom dataset requires at least 20 rows for train/test validation.")
    if target_column not in raw.columns:
        raise ValueError(f"Target column '{target_column}' not found in CSV headers: {list(raw.columns)}")

    raw = raw.dropna(subset=[target_column]).reset_index(drop=True)
    y = normalize_binary_target(raw[target_column])

    drop_cols = [
        col
        for col in raw.columns
        if col == target_column
        or col.lower() in IDENTIFIER_COLUMNS
        or raw[col].dropna().empty
    ]
    x_raw = raw.drop(columns=drop_cols)
    if x_raw.shape[1] == 0:
        raise ValueError("No predictive feature columns remain after removing target and ID columns.")

    x, numeric_cols, _categorical_cols = _infer_feature_types(x_raw)
    if not numeric_cols and x.shape[1] == 0:
        raise ValueError("Custom dataset must include at least one valid feature column.")

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=42
    )
    min_train_class = int(y_train.value_counts().min())
    cv_splits = max(2, min(3, min_train_class))
    min_child = max(2, min(20, len(y_train) // 10))
    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42),
        "random_forest": RandomForestClassifier(
            n_estimators=150, min_samples_leaf=max(2, min(10, len(y_train) // 20)), class_weight="balanced", random_state=42, n_jobs=1
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=180, max_depth=4, num_leaves=15, learning_rate=0.05, min_child_samples=min_child, class_weight="balanced", random_state=42, n_jobs=1, verbose=-1
        ),
    }

    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    cv_scores: dict[str, float] = {}
    for name, clf in candidates.items():
        pipe = Pipeline([("preprocess", make_preprocessor(x_train, numeric_cols)), ("model", clf)])
        cv_scores[name] = round(
            float(cross_val_score(pipe, x_train, y_train, scoring="roc_auc", cv=cv, n_jobs=1).mean()),
            4,
        )

    winner = max(cv_scores, key=cv_scores.get)
    raw_pipe = Pipeline(
        [("preprocess", make_preprocessor(x_train, numeric_cols)), ("model", candidates[winner])]
    )
    raw_pipe.fit(x_train, y_train)
    cal_model = calibrate_pipeline(
        x_train,
        y_train,
        raw_pipe,
        method="sigmoid",
        numeric_columns=numeric_cols,
        max_folds=cv_splits,
    )
    probs = cal_model.predict_proba(x_test)[:, 1]
    raw_probs = raw_pipe.predict_proba(x_test)[:, 1]

    test_auc = round(float(roc_auc_score(y_test, probs)), 4)
    test_ks, ks_thresh = ks_statistic(y_test, probs)
    test_ece = expected_calibration_error(y_test, probs)
    perm = permutation_importance(
        cal_model, x_test, y_test, n_repeats=10, scoring="roc_auc", random_state=42
    )
    top_drivers = [
        {"feature": str(feat), "importance_mean": round(float(val), 4)}
        for feat, val in sorted(zip(x_test.columns, perm.importances_mean), key=lambda kv: kv[1], reverse=True)
    ][:8]

    model_slug = slugify_model_name(slug or display_name)
    out_dir = artifact_root / model_slug
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline = compute_baseline_from_frame(x_train)
    ref_bins = compute_reference_bins(x_train, numeric_columns=numeric_cols)
    feature_schema = _build_feature_schema(x_train, numeric_cols, baseline)

    metrics = {
        "dataset_info": {
            "n_rows": int(len(x)),
            "n_train": int(len(x_train)),
            "n_test": int(len(x_test)),
            "n_features": int(x.shape[1]),
            "default_rate": round(float(y.mean()), 4),
        },
        "selected_model": winner,
        "calibration_method": "sigmoid",
        "cv_roc_auc": cv_scores,
        "test_roc_auc": test_auc,
        "test_gini": round(gini(y_test, probs), 4),
        "test_ks_statistic": round(test_ks, 4),
        "ks_threshold": round(ks_thresh, 4),
        "test_average_precision": round(float(average_precision_score(y_test, probs)), 4),
        "test_brier_score": round(float(brier_score_loss(y_test, probs)), 4),
        "uncalibrated_test_brier_score": round(float(brier_score_loss(y_test, raw_probs)), 4),
        "test_ece": round(test_ece, 4),
        "top_global_features": top_drivers,
    }

    joblib.dump(cal_model, out_dir / "credit_risk_pipeline.joblib")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "feature_baseline.json").write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    (out_dir / "feature_reference_bins.json").write_text(json.dumps(ref_bins, indent=2), encoding="utf-8")
    (out_dir / "feature_schema.json").write_text(json.dumps(feature_schema, indent=2), encoding="utf-8")

    return {
        "slug": model_slug,
        "display_name": display_name.strip() or model_slug,
        "target_column": target_column,
        "feature_schema": feature_schema,
        "selected_model": winner,
        "metrics": metrics,
        "artifact_dir": str(out_dir),
    }
