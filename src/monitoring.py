"""Population Stability Index monitoring for numeric model inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def population_stability_index(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    edges = np.unique(np.quantile(reference.dropna(), np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    ref_counts, _ = np.histogram(reference.dropna(), bins=edges)
    cur_counts, _ = np.histogram(current.dropna(), bins=edges)
    ref_share = np.clip(ref_counts / max(ref_counts.sum(), 1), 1e-6, None)
    cur_share = np.clip(cur_counts / max(cur_counts.sum(), 1), 1e-6, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def main(reference_path: str, current_path: str, output_path: str) -> None:
    reference, current = pd.read_csv(reference_path), pd.read_csv(current_path)
    common_numeric = [column for column in reference.columns if column in current.columns and pd.api.types.is_numeric_dtype(reference[column])]
    report = {column: round(population_stability_index(reference[column], current[column]), 4) for column in common_numeric}
    Path(output_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True)
    parser.add_argument("--current", required=True)
    parser.add_argument("--output", default="artifacts/psi_report.json")
    args = parser.parse_args()
    main(args.reference, args.current, args.output)
