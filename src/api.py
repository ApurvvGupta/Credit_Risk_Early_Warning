"""FastAPI service for credit-risk scoring and persistence."""
from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Path as ApiPath
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from src.db import (
    ensure_db_initialized,
    get_alerts,
    get_counterparty,
    get_latest_score,
    get_or_create_counterparty,
    get_portfolio_summary,
    get_risk_ranking,
    list_counterparties_overview,
    record_credit_score,
    update_counterparty_exposure,
)
from src.explain import normalize_model_for_inference, score_with_explanation

MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/credit_risk_pipeline.joblib"))
DASHBOARD_PATH = Path(__file__).resolve().parent / "static" / "index.html"
model = normalize_model_for_inference(joblib.load(MODEL_PATH)) if MODEL_PATH.exists() else None


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Ensure the SQLite schema is initialized before serving requests."""
    ensure_db_initialized()
    yield


app = FastAPI(title="Credit Risk Early Warning API", version="1.0.0", lifespan=lifespan)


class CreditApplication(BaseModel):
    counterparty_id: int | None = Field(default=None, ge=1)
    counterparty_name: str | None = None
    checking_status: str
    duration_months: int = Field(ge=1, le=72)
    credit_history: str
    purpose: str
    credit_amount: float = Field(gt=0)
    savings_status: str
    employment: str
    installment_rate: int = Field(ge=1, le=4)
    personal_status_sex: str
    other_debtors: str
    residence_since: int = Field(ge=1, le=4)
    property_magnitude: str
    age_years: int = Field(ge=18, le=100)
    other_installment_plans: str
    housing: str
    existing_credits: int = Field(ge=1)
    job: str
    num_dependents: int = Field(ge=1)
    telephone: str
    foreign_worker: str

    @field_validator("counterparty_name")
    @classmethod
    def validate_counterparty_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("counterparty_name must not be blank.")
        return stripped


class ExposureUpdate(BaseModel):
    current_exposure: float = Field(ge=0)
    limit_amount: float | None = Field(default=None, ge=0)


def _resolve_counterparty(application: CreditApplication) -> dict[str, Any]:
    """Resolve an existing counterparty by id, or look up/create by name."""
    if application.counterparty_id is not None:
        counterparty = get_counterparty(application.counterparty_id)
        if counterparty is None:
            raise HTTPException(
                status_code=404,
                detail=f"Counterparty {application.counterparty_id} not found.",
            )
        return counterparty
    if application.counterparty_name is not None:
        return get_or_create_counterparty(application.counterparty_name)
    return get_or_create_counterparty("Unassigned")


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    """Serve the live Credit Risk Early Warning interactive dashboard."""
    return FileResponse(DASHBOARD_PATH)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ready" if model is not None else "model_not_trained"}


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    """Return saved model evaluation metrics and top permutation-importance features."""
    artifacts_dir = MODEL_PATH.parent
    metrics_path = artifacts_dir / "metrics.json"
    importance_path = artifacts_dir / "permutation_importance.csv"
    if not metrics_path.exists():
        return {"available": False, "model_ready": model is not None}

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    top_features: list[dict[str, Any]] = []
    if importance_path.exists():
        frame = pd.read_csv(importance_path).head(8)
        top_features = [
            {"feature": str(row["feature"]), "importance_mean": round(float(row["importance_mean"]), 4)}
            for _, row in frame.iterrows()
        ]
    benchmarks: dict[str, Any] = {"german": metrics}
    gmsc_metrics_path = artifacts_dir / "gmsc" / "metrics.json"
    if gmsc_metrics_path.exists():
        benchmarks["gmsc"] = json.loads(gmsc_metrics_path.read_text(encoding="utf-8"))
    return {
        "available": True,
        "model_ready": model is not None,
        "metrics": metrics,
        "top_global_features": top_features,
        "benchmarks": benchmarks,
    }


@app.get("/counterparties")
def counterparties() -> dict[str, Any]:
    ensure_db_initialized()
    items = list_counterparties_overview()
    return {"count": len(items), "counterparties": items}


@app.post("/score")
def score(application: CreditApplication) -> dict[str, Any]:
    if model is None:
        raise HTTPException(status_code=503, detail="Train the model before serving predictions.")

    ensure_db_initialized()
    counterparty = _resolve_counterparty(application)

    features = application.model_dump(exclude={"counterparty_id", "counterparty_name"})
    probability, top_drivers, explanation_summary = score_with_explanation(model, features)
    band = "high" if probability >= 0.5 else "moderate" if probability >= 0.25 else "low"
    rounded_probability = round(probability, 4)

    saved = record_credit_score(counterparty["id"], rounded_probability, band)
    return {
        "score_id": saved["id"],
        "counterparty_id": counterparty["id"],
        "counterparty_name": counterparty["name"],
        "default_probability": rounded_probability,
        "risk_band": band,
        "top_drivers": top_drivers,
        "explanation_summary": explanation_summary,
    }


@app.get("/counterparties/{counterparty_id}/latest-score")
def latest_score(counterparty_id: int = ApiPath(..., ge=1)) -> dict[str, Any]:
    ensure_db_initialized()
    if get_counterparty(counterparty_id) is None:
        raise HTTPException(
            status_code=404,
            detail=f"Counterparty {counterparty_id} not found.",
        )
    latest = get_latest_score(counterparty_id)
    if latest is None:
        raise HTTPException(
            status_code=404,
            detail=f"No credit scores found for counterparty {counterparty_id}.",
        )
    return latest


@app.get("/reports/risk-ranking")
def risk_ranking() -> dict[str, Any]:
    ensure_db_initialized()
    rankings = get_risk_ranking()
    return {"count": len(rankings), "rankings": rankings}


@app.get("/reports/portfolio-summary")
def portfolio_summary() -> dict[str, Any]:
    ensure_db_initialized()
    summary = get_portfolio_summary()
    total = sum(int(row["count"]) for row in summary)
    return {"total_counterparties": total, "summary": summary}


@app.put("/counterparties/{counterparty_id}/exposure")
def update_exposure(
    payload: ExposureUpdate,
    counterparty_id: int = ApiPath(..., ge=1),
) -> dict[str, Any]:
    ensure_db_initialized()
    counterparty = get_counterparty(counterparty_id)
    if counterparty is None:
        raise HTTPException(
            status_code=404,
            detail=f"Counterparty {counterparty_id} not found.",
        )
    updated = update_counterparty_exposure(
        counterparty_id,
        payload.current_exposure,
        payload.limit_amount,
    )
    if updated is None:
        raise HTTPException(
            status_code=404,
            detail=f"Credit limit not found for counterparty {counterparty_id}. Supply limit_amount to create one.",
        )
    return {
        "counterparty_id": counterparty["id"],
        "counterparty_name": counterparty["name"],
        "limit_amount": updated["limit_amount"],
        "current_exposure": updated["current_exposure"],
        "over_limit": updated["current_exposure"] > updated["limit_amount"],
    }


@app.get("/alerts")
def alerts() -> dict[str, Any]:
    ensure_db_initialized()
    items = get_alerts()
    return {"count": len(items), "alerts": items}
