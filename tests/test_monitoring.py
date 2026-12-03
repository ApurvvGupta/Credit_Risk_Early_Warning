from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.monitoring import main as monitoring_main, population_stability_index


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
