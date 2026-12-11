from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.monitoring import (
    compute_reference_bins,
    main as monitoring_main,
    population_stability_index,
    psi_from_reference_bins,
)


def test_psi_is_zero_for_identical_distributions():
    values = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    assert population_stability_index(values, values) == 0.0


def test_psi_detects_major_distribution_shift():
    reference = pd.Series(list(range(1, 101)))
    shifted = pd.Series(list(range(60, 160)))
    psi = population_stability_index(reference, shifted)
    assert psi > 0.25


def test_psi_returns_zero_for_constant_distribution():
    constant = pd.Series([42.0] * 20)
    assert population_stability_index(constant, constant) == 0.0


def test_monitoring_cli_writes_psi_report(tmp_path: Path):
    ref_path = tmp_path / "reference.csv"
    cur_path = tmp_path / "current.csv"
    out_path = tmp_path / "psi_report.json"

    pd.DataFrame(
        {"credit_amount": list(range(100, 200)), "checking_status": ["A11"] * 100}
    ).to_csv(ref_path, index=False)
    pd.DataFrame(
        {"credit_amount": list(range(180, 280)), "checking_status": ["A14"] * 100}
    ).to_csv(cur_path, index=False)

    monitoring_main(str(ref_path), str(cur_path), str(out_path))
    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert "credit_amount" in report
    assert "checking_status" not in report
    assert report["credit_amount"] > 0.25


def test_reference_bins_live_psi_handles_insufficient_stable_and_drifted():
    ref_frame = pd.DataFrame({"credit_amount": list(range(100, 300)), "age_years": [20 + (i % 40) for i in range(200)]})
    bins = compute_reference_bins(ref_frame, numeric_columns=["credit_amount", "age_years"])
    assert "credit_amount" in bins and len(bins["credit_amount"]["edges"]) >= 3

    too_small = psi_from_reference_bins(bins, ref_frame.head(3))
    assert too_small["status"] == "insufficient_data"

    stable = psi_from_reference_bins(bins, ref_frame)
    assert stable["status"] == "stable"
    assert stable["max_psi"] < 0.05

    drifted_df = pd.DataFrame({"credit_amount": [900.0] * 25, "age_years": [85] * 25})
    drifted = psi_from_reference_bins(bins, drifted_df)
    assert drifted["status"] == "drift_detected"
    assert drifted["max_psi"] >= 0.25
