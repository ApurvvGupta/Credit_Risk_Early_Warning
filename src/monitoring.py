"""Population Stability Index monitoring for offline CSV batches and live API traffic."""
from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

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


def drift_status_label(psi: float) -> str:
    """Map numeric PSI magnitude to standard risk monitoring status tiers."""
    if psi >= 0.25:
        return "drift_detected"
    if psi >= 0.10:
        return "watch"
    return "stable"


def compute_reference_bins(
    frame: pd.DataFrame,
    numeric_columns: Sequence[str] | None = None,
    bins: int = 10,
) -> dict[str, dict[str, Any]]:
    """Serialize quantile histogram edges and reference shares for live PSI drift monitoring."""
    cols = (
        list(numeric_columns)
        if numeric_columns is not None
        else [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
    )
    output: dict[str, dict[str, Any]] = {}
    for col in cols:
        if col not in frame.columns:
            continue
        series = pd.to_numeric(frame[col], errors="coerce").dropna()
        if series.empty:
            continue
        edges = np.unique(np.quantile(series, np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:
            output[col] = {"edges": [], "ref_shares": [], "mean": round(float(series.mean()), 4)}
            continue
        counts, _ = np.histogram(series, bins=edges)
        shares = np.clip(counts / max(int(counts.sum()), 1), 1e-6, None)
        output[col] = {
            "edges": [round(float(e), 6) for e in edges],
            "ref_shares": [round(float(s), 6) for s in shares],
            "mean": round(float(series.mean()), 4),
            "std": round(float(series.std(ddof=0)), 4),
        }
    return output


def psi_from_reference_bins(
    reference_bins: dict[str, dict[str, Any]],
    live_frame: pd.DataFrame,
) -> dict[str, Any]:
    """Compare live scored numeric feature payloads against training reference histogram bins."""
    sample_size = int(len(live_frame))
    if sample_size < 5:
        return {
            "sample_size": sample_size,
            "min_samples_required": 5,
            "status": "insufficient_data",
            "max_psi": 0.0,
            "features": [],
        }

    feature_reports: list[dict[str, Any]] = []
    max_psi = 0.0
    for col, ref_info in reference_bins.items():
        edges_raw = ref_info.get("edges") or []
        ref_shares_raw = ref_info.get("ref_shares") or []
        if len(edges_raw) < 3 or not ref_shares_raw or col not in live_frame.columns:
            continue
        live_series = pd.to_numeric(live_frame[col], errors="coerce").dropna()
        if live_series.empty:
            continue
        edges = np.asarray(edges_raw, dtype=float)
        # Widen outermost edges so extreme live outliers still land in end bins cleanly.
        clipped_edges = edges.copy()
        clipped_edges[0] = -np.inf
        clipped_edges[-1] = np.inf
        cur_counts, _ = np.histogram(live_series, bins=clipped_edges)
        ref_share = np.clip(np.asarray(ref_shares_raw, dtype=float), 1e-6, None)
        cur_share = np.clip(cur_counts / max(int(cur_counts.sum()), 1), 1e-6, None)
        psi_val = round(float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share))), 4)
        max_psi = max(max_psi, psi_val)
        feature_reports.append(
            {
                "feature": col,
                "psi": psi_val,
                "status": drift_status_label(psi_val),
                "reference_mean": ref_info.get("mean"),
                "live_mean": round(float(live_series.mean()), 4),
            }
        )

    feature_reports.sort(key=lambda item: item["psi"], reverse=True)
    return {
        "sample_size": sample_size,
        "min_samples_required": 5,
        "status": drift_status_label(max_psi) if feature_reports else "insufficient_data",
        "max_psi": round(max_psi, 4),
        "features": feature_reports,
    }


def main(reference_path: str, current_path: str, output_path: str) -> None:
    reference, current = pd.read_csv(reference_path), pd.read_csv(current_path)
    common_numeric = [
        column
        for column in reference.columns
        if column in current.columns and pd.api.types.is_numeric_dtype(reference[column])
    ]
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
