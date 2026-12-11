from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.custom_models import (
    generate_sample_b2b_trade_credit_csv,
    normalize_binary_target,
    slugify_model_name,
    train_custom_model_from_csv,
)


def test_slugify_and_normalize_binary_target() -> None:
    assert slugify_model_name("  B2B SaaS & Trade Credit 2026! ") == "b2b-saas-trade-credit-2026"
    yes_no = normalize_binary_target(pd.Series(["Yes", "No", "yes", "no", "yes", "no", "yes", "no"]))
    assert yes_no.tolist() == [1, 0, 1, 0, 1, 0, 1, 0]

    with pytest.raises(ValueError, match="binary"):
        normalize_binary_target(pd.Series([0, 1, 2, 1, 0, 1, 0, 1]))
    with pytest.raises(ValueError, match="minority"):
        normalize_binary_target(pd.Series([0] * 18 + [1, 1]))


def test_train_custom_model_from_b2b_sample_csv(tmp_path: Path) -> None:
    csv_text = generate_sample_b2b_trade_credit_csv(n_rows=100)
    result = train_custom_model_from_csv(
        csv_content=csv_text,
        display_name="B2B Trade Credit Risk",
        target_column="defaulted",
        artifact_root=tmp_path,
    )

    assert result["slug"] == "b2b-trade-credit-risk"
    assert result["selected_model"] in {"logistic_regression", "random_forest", "lightgbm"}
    metrics = result["metrics"]
    assert metrics["dataset_info"]["n_rows"] == 100
    assert 0.7 <= metrics["test_roc_auc"] <= 1.0
    assert 0.0 <= metrics["test_ece"] <= 1.0

    schema_by_name = {s["name"]: s for s in result["feature_schema"]}
    assert "counterparty_name" not in schema_by_name
    assert "defaulted" not in schema_by_name
    assert schema_by_name["industry"]["type"] == "categorical"
    assert "Manufacturing" in schema_by_name["industry"]["options"]
    assert schema_by_name["utilization_pct"]["type"] == "numeric"

    out_dir = Path(result["artifact_dir"])
    for expected in (
        "credit_risk_pipeline.joblib",
        "metrics.json",
        "feature_baseline.json",
        "feature_reference_bins.json",
        "feature_schema.json",
    ):
        assert (out_dir / expected).exists()


def test_train_custom_model_rejects_too_few_rows_or_missing_target(tmp_path: Path) -> None:
    tiny_csv = "a,b,defaulted\n1,2,0\n3,4,1\n"
    with pytest.raises(ValueError, match="at least 20 rows"):
        train_custom_model_from_csv(tiny_csv, "Tiny", "defaulted", tmp_path)

    valid_header = "a,b,outcome\n" + "\n".join(f"{i},{i*2},{i%2}" for i in range(25))
    with pytest.raises(ValueError, match="not found"):
        train_custom_model_from_csv(valid_header, "Wrong Target", "defaulted", tmp_path)
