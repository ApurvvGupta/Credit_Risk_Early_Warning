"""Minimal FastAPI service for credit-risk scoring."""
from __future__ import annotations

import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/credit_risk_pipeline.joblib"))
app = FastAPI(title="Credit Risk Early Warning API", version="1.0.0")
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


class CreditApplication(BaseModel):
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


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ready" if model is not None else "model_not_trained"}


@app.post("/score")
def score(application: CreditApplication) -> dict[str, float | str]:
    if model is None:
        raise HTTPException(status_code=503, detail="Train the model before serving predictions.")
    probability = float(model.predict_proba(pd.DataFrame([application.model_dump()]))[:, 1][0])
    band = "high" if probability >= 0.5 else "moderate" if probability >= 0.25 else "low"
    return {"default_probability": round(probability, 4), "risk_band": band}
