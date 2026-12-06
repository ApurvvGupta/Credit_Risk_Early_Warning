"""Dataset adapters for small benchmark and large-scale (100k+) credit risk datasets."""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

GERMAN_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
GERMAN_COLUMNS = [
    "checking_status", "duration_months", "credit_history", "purpose", "credit_amount",
    "savings_status", "employment", "installment_rate", "personal_status_sex",
    "other_debtors", "residence_since", "property_magnitude", "age_years",
    "other_installment_plans", "housing", "existing_credits", "job", "num_dependents",
    "telephone", "foreign_worker", "target",
]
GERMAN_NUMERIC = [
    "duration_months", "credit_amount", "installment_rate", "residence_since",
    "age_years", "existing_credits", "num_dependents",
]

GMSC_URLS = [
    "https://raw.githubusercontent.com/timmoti/give_me_some_credit/master/cs-training.csv",
    "https://raw.githubusercontent.com/JLZml/Credit-Scoring-Data-Sets/master/3.%20Kaggle/Give%20Me%20Some%20Credit/cs-training.csv",
]
GMSC_TARGET = "SeriousDlqin2yrs"
GMSC_NUMERIC = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]


@dataclass(frozen=True)
class DatasetSpec:
    """Configuration describing a supported credit-risk dataset."""

    name: str
    display_name: str
    default_data_path: Path
    default_output_dir: Path
    target_column: str
    age_column: str
    numeric_columns: tuple[str, ...]
    loader: Callable[[Path], pd.DataFrame]


def load_german_data(path: Path) -> pd.DataFrame:
    """Download the UCI German Credit dataset once if missing, then load it locally."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urlretrieve(GERMAN_URL, path)
    df = pd.read_csv(path, sep=r"\s+", header=None, names=GERMAN_COLUMNS)
    # UCI labels 1 as good credit and 2 as bad credit. Predict default risk as 1.
    df["target"] = (df["target"] == 2).astype(np.int8)
    return df


def _download_first_available(urls: list[str], destination: Path) -> None:
    last_error: Exception | None = None
    for url in urls:
        try:
            urlretrieve(url, destination)
            return
        except Exception as exc:  # pragma: no cover - network fallback path
            last_error = exc
    raise RuntimeError(f"Failed to download dataset from all mirrors: {last_error}")


def load_gmsc_data(path: Path, chunk_size: int = 25_000) -> pd.DataFrame:
    """Stream Give Me Some Credit (150k rows) in chunks and downcast numeric dtypes.

    Preserves missing values in float32 columns so SimpleImputer inside the sklearn
    Pipeline handles imputation and missing-indicator features without train/test leakage.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        _download_first_available(GMSC_URLS, path)

    expected = {GMSC_TARGET, *GMSC_NUMERIC}
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, chunksize=chunk_size):
        if "Unnamed: 0" in chunk.columns:
            chunk = chunk.drop(columns=["Unnamed: 0"])
        missing = expected - set(chunk.columns)
        if missing:
            raise ValueError(f"Missing required GMSC columns: {sorted(missing)}")
        for col in chunk.columns:
            if col == GMSC_TARGET:
                chunk[col] = chunk[col].astype(np.int8)
            elif pd.api.types.is_float_dtype(chunk[col]):
                chunk[col] = chunk[col].astype(np.float32)
            else:
                chunk[col] = chunk[col].astype(np.int32)
        chunks.append(chunk)

    if not chunks:
        raise ValueError(f"Dataset file is empty: {path}")
    return pd.concat(chunks, ignore_index=True)


DATASETS: dict[str, DatasetSpec] = {
    "german": DatasetSpec(
        name="german",
        display_name="UCI German Credit (1k rows)",
        default_data_path=Path("data/german_credit.data"),
        default_output_dir=Path("artifacts"),
        target_column="target",
        age_column="age_years",
        numeric_columns=tuple(GERMAN_NUMERIC),
        loader=load_german_data,
    ),
    "gmsc": DatasetSpec(
        name="gmsc",
        display_name="Give Me Some Credit (150k rows)",
        default_data_path=Path("data/give_me_some_credit.csv"),
        default_output_dir=Path("artifacts/gmsc"),
        target_column=GMSC_TARGET,
        age_column="age",
        numeric_columns=tuple(GMSC_NUMERIC),
        loader=load_gmsc_data,
    ),
}


def frame_memory_mb(df: pd.DataFrame) -> float:
    """Return total in-memory footprint of a DataFrame in megabytes."""
    return round(float(df.memory_usage(deep=True).sum() / (1024.0 * 1024.0)), 2)


def load_dataset(name: str, path: str | Path | None = None) -> tuple[pd.DataFrame, DatasetSpec, dict[str, Any]]:
    """Load a registered dataset by name and return (frame, spec, ingestion_stats)."""
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Supported: {sorted(DATASETS)}")
    spec = DATASETS[name]
    resolved_path = Path(path) if path is not None else spec.default_data_path
    t0 = time.perf_counter()
    df = spec.loader(resolved_path)
    load_seconds = round(time.perf_counter() - t0, 4)
    stats = {
        "dataset": spec.name,
        "display_name": spec.display_name,
        "n_rows": int(len(df)),
        "n_features": int(df.shape[1] - 1),
        "default_rate": round(float(df[spec.target_column].mean()), 4),
        "missing_cells": int(df.isna().sum().sum()),
        "memory_mb": frame_memory_mb(df),
        "load_seconds": load_seconds,
    }
    return df, spec, stats
