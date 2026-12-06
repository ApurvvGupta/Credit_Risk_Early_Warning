from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.datasets import DATASETS, GMSC_NUMERIC, GMSC_TARGET, frame_memory_mb, load_dataset, load_gmsc_data


def _sample_gmsc_csv(tmp_path, include_index: bool = True) -> str:
    rows = [
        {
            "Unnamed: 0": i + 1,
            GMSC_TARGET: 1 if i % 4 == 0 else 0,
            "RevolvingUtilizationOfUnsecuredLines": 0.15 + 0.1 * (i % 5),
            "age": 24 + (i * 5) % 45,
            "NumberOfTime30-59DaysPastDueNotWorse": i % 2,
            "DebtRatio": 0.25 + 0.08 * (i % 4),
            "MonthlyIncome": np.nan if i % 3 == 0 else 4200.5 + i * 150.0,
            "NumberOfOpenCreditLinesAndLoans": 4 + (i % 6),
            "NumberOfTimes90DaysLate": 1 if i % 5 == 0 else 0,
            "NumberRealEstateLoansOrLines": i % 3,
            "NumberOfTime60-89DaysPastDueNotWorse": 0,
            "NumberOfDependents": np.nan if i % 4 == 1 else float(i % 3),
        }
        for i in range(10)
    ]
    df = pd.DataFrame(rows)
    if not include_index:
        df = df.drop(columns=["Unnamed: 0"])
    csv_path = tmp_path / "gmsc_sample.csv"
    df.to_csv(csv_path, index=False)
    return str(csv_path)


def test_datasets_registry_contains_german_and_gmsc():
    assert set(DATASETS) == {"german", "gmsc"}
    assert DATASETS["german"].target_column == "target"
    assert DATASETS["gmsc"].target_column == GMSC_TARGET
    assert DATASETS["gmsc"].numeric_columns == tuple(GMSC_NUMERIC)


def test_load_gmsc_data_streams_chunks_drops_unnamed_and_preserves_nans(tmp_path):
    csv_path = _sample_gmsc_csv(tmp_path, include_index=True)
    df = load_gmsc_data(Path(csv_path), chunk_size=3)

    assert len(df) == 10
    assert "Unnamed: 0" not in df.columns
    assert list(df.columns) == [GMSC_TARGET, *GMSC_NUMERIC]
    assert df[GMSC_TARGET].dtype == np.int8
    assert df["MonthlyIncome"].dtype == np.float32
    assert df["age"].dtype == np.int32
    assert int(df["MonthlyIncome"].isna().sum()) == 4
    assert int(df["NumberOfDependents"].isna().sum()) == 3
    assert frame_memory_mb(df) >= 0.0


def test_load_dataset_returns_stats_and_rejects_unknown_name(tmp_path):
    csv_path = _sample_gmsc_csv(tmp_path)
    df, spec, stats = load_dataset("gmsc", path=csv_path)

    assert spec.name == "gmsc"
    assert len(df) == 10
    assert stats["dataset"] == "gmsc"
    assert stats["n_rows"] == 10
    assert stats["n_features"] == 10
    assert stats["default_rate"] == pytest.approx(0.3, abs=1e-4)
    assert stats["missing_cells"] == 7
    assert stats["load_seconds"] >= 0.0

    with pytest.raises(ValueError, match="Unknown dataset"):
        load_dataset("unknown_dataset")


def test_load_gmsc_data_raises_on_missing_columns(tmp_path):
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"SeriousDlqin2yrs": [0, 1], "age": [30, 40]}).to_csv(bad_csv, index=False)

    with pytest.raises(ValueError, match="Missing required GMSC columns"):
        load_gmsc_data(bad_csv, chunk_size=2)
