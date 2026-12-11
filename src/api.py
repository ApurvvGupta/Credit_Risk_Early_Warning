"""FastAPI service for credit-risk scoring, batch processing, drift monitoring, and persistence."""
from __future__ import annotations

import csv
import hmac
import html
import io
import ipaddress
import json
import logging
import os
import shutil
import threading
import time
from collections import defaultdict, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
import joblib
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Path as ApiPath, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from src.custom_models import (
    generate_sample_b2b_trade_credit_csv,
    train_custom_model_from_csv,
)
from src.datasets import GMSC_NUMERIC
from src.db import (
    DEFAULT_LGD,
    compute_expected_loss,
    delete_custom_model,
    ensure_db_initialized,
    get_alert_dispatches,
    get_alerts,
    get_audit_log,
    get_counterparty,
    get_counterparty_detail,
    get_credit_limit,
    get_custom_model,
    get_latest_score,
    get_or_create_counterparty,
    get_policy_settings,
    get_portfolio_summary,
    get_recent_scored_features,
    get_risk_ranking,
    import_counterparties_watchlist,
    list_counterparties_overview,
    list_custom_models,
    log_scored_features,
    record_alert_dispatch,
    record_credit_score,
    record_credit_scores_batch,
    reset_demo_portfolio,
    save_custom_model,
    seed_if_empty,
    set_credit_limit,
    update_counterparty_exposure,
    update_policy_settings,
)
from src.explain import (
    GMSC_DEFAULT_BASELINE,
    GMSC_FEATURE_LABELS,
    build_policy_decision,
    load_baseline,
    normalize_model_for_inference,
    score_with_explanation,
)
from src.monitoring import psi_from_reference_bins

MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/credit_risk_pipeline.joblib"))
_GMSC_ENV = os.getenv("GMSC_MODEL_PATH")
GMSC_MODEL_PATH = Path(_GMSC_ENV) if _GMSC_ENV else MODEL_PATH.parent / "gmsc" / "credit_risk_pipeline.joblib"
DASHBOARD_PATH = Path(__file__).resolve().parent / "static" / "index.html"
LOGGER = logging.getLogger(__name__)

MAX_CUSTOM_CSV_BYTES = 2 * 1024 * 1024
MAX_CUSTOM_CSV_ROWS = 5_000
MAX_TRAIN_REQUESTS_PER_MINUTE = int(os.getenv("MAX_TRAIN_REQUESTS_PER_MINUTE", "10"))
_TRAIN_RATE_WINDOW: dict[str, deque[float]] = defaultdict(deque)
_MODEL_LOAD_LOCK = threading.Lock()

model = normalize_model_for_inference(joblib.load(MODEL_PATH)) if MODEL_PATH.exists() else None
gmsc_model = (
    normalize_model_for_inference(joblib.load(GMSC_MODEL_PATH)) if GMSC_MODEL_PATH.exists() else None
)


def _bootstrap_default_model() -> None:
    """Train and hot-load the primary UCI German Credit model in background when enabled."""
    global model
    try:
        from src.train import main as train_main

        train_main(output_dir=str(MODEL_PATH.parent), dataset="german")
        if MODEL_PATH.exists():
            loaded = normalize_model_for_inference(joblib.load(MODEL_PATH))
            with _MODEL_LOAD_LOCK:
                model = loaded
            LOGGER.info("Background startup training completed for %s", MODEL_PATH)
    except Exception as exc:  # pragma: no cover - runtime network resilience guard
        LOGGER.warning("Background auto-training failed: %s", exc)


def _load_model_version(metrics_path: Path, default_name: str) -> str:
    if metrics_path.exists():
        try:
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            selected = payload.get("selected_model")
            dataset_name = (payload.get("dataset_info") or {}).get("dataset")
            if dataset_name and selected:
                return f"{dataset_name}:{selected}"
            if selected:
                return f"{default_name}:{selected}"
        except Exception:
            pass
    return default_name


def _api_key_required() -> str:
    return os.getenv("API_KEY", "").strip()


def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    """Enforce optional X-API-Key protection on mutating endpoints when API_KEY is set."""
    expected = _api_key_required()
    if expected and not hmac.compare_digest(x_api_key or "", expected):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Ensure schema initialization, optional seeding, and optional background auto-training."""
    if os.getenv("AUTO_SEED_DB", "").strip().lower() in {"1", "true", "yes"}:
        seed_if_empty()
    else:
        ensure_db_initialized()
    if (
        os.getenv("AUTO_TRAIN", "").strip().lower() in {"1", "true", "yes"}
        and model is None
        and not MODEL_PATH.exists()
    ):
        threading.Thread(target=_bootstrap_default_model, daemon=True).start()
    yield


app = FastAPI(title="Credit Risk Early Warning API", version="1.1.0", lifespan=lifespan)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next: Any) -> Any:
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    return response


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


class GmscApplication(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    counterparty_id: int | None = Field(default=None, ge=1)
    counterparty_name: str | None = None
    revolving_utilization: float = Field(alias="RevolvingUtilizationOfUnsecuredLines", ge=0)
    age: int = Field(ge=18, le=110)
    past_due_30_59: int = Field(alias="NumberOfTime30-59DaysPastDueNotWorse", ge=0, le=98)
    debt_ratio: float = Field(alias="DebtRatio", ge=0)
    monthly_income: float | None = Field(default=None, alias="MonthlyIncome", ge=0)
    open_credit_lines: int = Field(alias="NumberOfOpenCreditLinesAndLoans", ge=0, le=100)
    times_90_days_late: int = Field(alias="NumberOfTimes90DaysLate", ge=0, le=98)
    real_estate_loans: int = Field(alias="NumberRealEstateLoansOrLines", ge=0, le=60)
    past_due_60_89: int = Field(alias="NumberOfTime60-89DaysPastDueNotWorse", ge=0, le=98)
    num_dependents: float | None = Field(default=None, alias="NumberOfDependents", ge=0, le=30)

    @field_validator("counterparty_name")
    @classmethod
    def validate_counterparty_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("counterparty_name must not be blank.")
        return stripped


class BatchScoreRequest(BaseModel):
    dataset: Literal["german", "gmsc"] = "german"
    applications: list[dict[str, Any]] = Field(min_length=1, max_length=500)


class BatchCsvScoreRequest(BaseModel):
    dataset: Literal["german", "gmsc"] = "german"
    csv_content: str = Field(min_length=1)


class ExposureUpdate(BaseModel):
    current_exposure: float = Field(ge=0)
    limit_amount: float | None = Field(default=None, ge=0)
    note: str | None = Field(default=None, max_length=240)


class PolicyUpdate(BaseModel):
    moderate_pd_threshold: float = Field(gt=0.0, lt=1.0)
    high_pd_threshold: float = Field(gt=0.0, lt=1.0)
    lgd: float = Field(gt=0.0, le=1.0)
    webhook_url: str = Field(default="", max_length=300)


class StressTestRequest(BaseModel):
    pd_multiplier: float = Field(default=1.5, ge=0.5, le=10.0)
    exposure_shock_pct: float = Field(default=15.0, ge=-50.0, le=200.0)
    stressed_lgd: float = Field(default=0.55, gt=0.0, le=1.0)


class CustomModelTrainRequest(BaseModel):
    display_name: str = Field(min_length=2, max_length=80)
    target_column: str = Field(min_length=1, max_length=80)
    csv_content: str = Field(min_length=20)
    slug: str | None = Field(default=None, max_length=64)


class CustomModelScoreRequest(BaseModel):
    counterparty_id: int | None = Field(default=None, ge=1)
    counterparty_name: str | None = None
    features: dict[str, Any]


class CustomModelCsvScoreRequest(BaseModel):
    csv_content: str = Field(min_length=1)


class CounterpartyCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    limit_amount: float = Field(default=150000.0, ge=0)
    current_exposure: float = Field(default=0.0, ge=0)
    note: str = Field(default="Initial credit facility setup", max_length=240)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Counterparty name must not be blank.")
        return stripped


class WatchlistImportRequest(BaseModel):
    csv_content: str = Field(min_length=1)


class AlertDispatchRequest(BaseModel):
    webhook_url: str | None = Field(default=None, max_length=300)
    dry_run: bool = True


def _risk_band_for_probability(
    probability: float,
    moderate_threshold: float = 0.25,
    high_threshold: float = 0.5,
) -> str:
    if probability >= high_threshold:
        return "high"
    if probability >= moderate_threshold:
        return "moderate"
    return "low"


def _resolve_counterparty(application: CreditApplication | GmscApplication) -> dict[str, Any]:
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


def _active_gmsc_model_path() -> Path:
    env_override = os.getenv("GMSC_MODEL_PATH")
    if env_override:
        return Path(env_override)
    sibling = MODEL_PATH.parent / "gmsc" / "credit_risk_pipeline.joblib"
    if sibling.exists() or MODEL_PATH != Path("artifacts/credit_risk_pipeline.joblib"):
        return sibling
    return GMSC_MODEL_PATH


def _get_gmsc_model() -> Any:
    if gmsc_model is not None:
        return gmsc_model
    candidate_path = _active_gmsc_model_path()
    if candidate_path.exists():
        return normalize_model_for_inference(joblib.load(candidate_path))
    return None


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    """Serve the live Credit Risk Early Warning interactive dashboard."""
    return FileResponse(DASHBOARD_PATH)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ready" if model is not None else "model_not_trained"}


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    """Return saved model evaluation metrics, top features, and readiness flags."""
    artifacts_dir = MODEL_PATH.parent
    metrics_path = artifacts_dir / "metrics.json"
    importance_path = artifacts_dir / "permutation_importance.csv"
    gmsc_ready = _get_gmsc_model() is not None
    auth_enabled = bool(_api_key_required())
    if not metrics_path.exists():
        return {
            "available": False,
            "model_ready": model is not None,
            "gmsc_ready": gmsc_ready,
            "auth_enabled": auth_enabled,
        }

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
        "gmsc_ready": gmsc_ready,
        "auth_enabled": auth_enabled,
        "metrics": metrics,
        "top_global_features": top_features,
        "benchmarks": benchmarks,
    }


@app.get("/counterparties")
def counterparties() -> dict[str, Any]:
    ensure_db_initialized()
    items = list_counterparties_overview()
    return {"count": len(items), "counterparties": items}


@app.post("/counterparties", dependencies=[Depends(require_api_key)])
def create_or_update_counterparty_endpoint(payload: CounterpartyCreateRequest) -> dict[str, Any]:
    """Create a counterparty and initialize its credit limit and current exposure."""
    ensure_db_initialized()
    cp = get_or_create_counterparty(payload.name)
    limit = set_credit_limit(
        cp["id"],
        limit_amount=payload.limit_amount,
        current_exposure=payload.current_exposure,
        note=payload.note,
    )
    return {
        "counterparty_id": cp["id"],
        "counterparty_name": cp["name"],
        "limit_amount": limit["limit_amount"],
        "current_exposure": limit["current_exposure"],
        "over_limit": limit["current_exposure"] > limit["limit_amount"],
    }


@app.get("/counterparties/sample-csv")
def counterparty_sample_csv() -> dict[str, str]:
    """Return a ready-to-import customer watchlist CSV with credit limits and exposures."""
    return {
        "filename": "customer_watchlist_sample.csv",
        "csv_content": "\n".join(
            [
                "counterparty_name,limit_amount,current_exposure,note",
                "Nordic Freight Systems,300000,195000,Q1 logistics facility",
                "Pacific Semicon Supply,450000,480000,Peak seasonal draw",
                "Atlas Foods Wholesale,175000,62000,Standard net-45 terms",
                "Summit Packaging Ltd,220000,150000,Verified supplier account",
            ]
        ),
    }


@app.post("/counterparties/import-csv", dependencies=[Depends(require_api_key)])
def import_counterparties_csv(payload: WatchlistImportRequest) -> dict[str, Any]:
    """Bulk upsert customer counterparties, credit limits, and exposures from CSV."""
    ensure_db_initialized()
    reader = csv.DictReader(io.StringIO(payload.csv_content.strip()))
    rows = list(reader)
    if not rows:
        raise HTTPException(status_code=422, detail="Watchlist CSV contains no data rows.")
    if len(rows) > 500:
        raise HTTPException(status_code=422, detail="Watchlist import limit is 500 rows per request.")

    valid_items: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        name = (row.get("counterparty_name") or row.get("name") or "").strip()
        if not name:
            errors.append({"row_index": idx, "error": "Missing counterparty_name."})
            continue
        try:
            limit_amt = float(row.get("limit_amount") or 0)
            exp_amt = float(row.get("current_exposure") or 0)
            if limit_amt < 0 or exp_amt < 0:
                raise ValueError("limit_amount and current_exposure must be non-negative.")
        except (TypeError, ValueError) as exc:
            errors.append({"row_index": idx, "error": str(exc)})
            continue
        valid_items.append(
            {
                "counterparty_name": name,
                "limit_amount": limit_amt,
                "current_exposure": exp_amt,
                "note": (row.get("note") or "CSV watchlist import").strip(),
            }
        )

    imported = import_counterparties_watchlist(valid_items) if valid_items else []
    return {
        "imported_count": len(imported),
        "error_count": len(errors),
        "items": imported,
        "errors": errors,
    }


@app.get("/counterparties/{counterparty_id}")
def counterparty_detail(counterparty_id: int = ApiPath(..., ge=1)) -> dict[str, Any]:
    """Return counterparty limits, Expected Loss, historical score trend, and audit log."""
    ensure_db_initialized()
    detail = get_counterparty_detail(counterparty_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Counterparty {counterparty_id} not found.")
    return detail


def _score_single_applicant(
    active_model: Any,
    features: dict[str, Any],
    counterparty: dict[str, Any],
    dataset: str,
    model_version: str,
    baseline: dict[str, Any] | None = None,
    feature_labels: dict[str, str] | None = None,
) -> dict[str, Any]:
    policy = get_policy_settings()
    mod_t = float(policy["moderate_pd_threshold"])
    high_t = float(policy["high_pd_threshold"])
    probability, top_drivers, explanation_summary = score_with_explanation(
        active_model,
        features,
        baseline=baseline,
        feature_labels=feature_labels,
    )
    band = _risk_band_for_probability(probability, moderate_threshold=mod_t, high_threshold=high_t)
    rounded_probability = round(probability, 4)
    limit_row = get_credit_limit(counterparty["id"])
    decision, reasons = build_policy_decision(
        rounded_probability,
        top_drivers,
        current_exposure=None if limit_row is None else limit_row["current_exposure"],
        limit_amount=None if limit_row is None else limit_row["limit_amount"],
        moderate_threshold=mod_t,
        high_threshold=high_t,
    )
    saved = record_credit_score(
        counterparty["id"],
        rounded_probability,
        band,
        model_version=model_version,
        decision=decision,
    )
    log_scored_features(dataset, features, rounded_probability, counterparty["id"])
    return {
        "score_id": saved["id"],
        "counterparty_id": counterparty["id"],
        "counterparty_name": counterparty["name"],
        "default_probability": rounded_probability,
        "risk_band": band,
        "model_version": model_version,
        "decision_recommendation": decision,
        "adverse_action_reasons": reasons,
        "top_drivers": top_drivers,
        "explanation_summary": explanation_summary,
    }


@app.post("/score", dependencies=[Depends(require_api_key)])
def score(application: CreditApplication) -> dict[str, Any]:
    if model is None:
        raise HTTPException(status_code=503, detail="Train the model before serving predictions.")

    ensure_db_initialized()
    counterparty = _resolve_counterparty(application)
    features = application.model_dump(exclude={"counterparty_id", "counterparty_name"})
    model_version = _load_model_version(MODEL_PATH.parent / "metrics.json", "german:random_forest")
    return _score_single_applicant(
        model,
        features,
        counterparty,
        dataset="german",
        model_version=model_version,
        baseline=load_baseline(MODEL_PATH.parent / "feature_baseline.json"),
    )


@app.post("/score/gmsc", dependencies=[Depends(require_api_key)])
def score_gmsc(application: GmscApplication) -> dict[str, Any]:
    """Score a 10-feature Give Me Some Credit consumer profile using the 150k LightGBM model."""
    active_gmsc = _get_gmsc_model()
    if active_gmsc is None:
        raise HTTPException(
            status_code=503,
            detail="Train the GMSC model (`python -m src.train --dataset gmsc`) before serving /score/gmsc.",
        )

    ensure_db_initialized()
    counterparty = _resolve_counterparty(application)
    features = application.model_dump(by_alias=True, exclude={"counterparty_id", "counterparty_name"})
    gmsc_dir = _active_gmsc_model_path().parent
    model_version = _load_model_version(gmsc_dir / "metrics.json", "gmsc:lightgbm")
    baseline = load_baseline(gmsc_dir / "feature_baseline.json", fallback=GMSC_DEFAULT_BASELINE)
    return _score_single_applicant(
        active_gmsc,
        features,
        counterparty,
        dataset="gmsc",
        model_version=model_version,
        baseline=baseline,
        feature_labels=GMSC_FEATURE_LABELS,
    )


def _score_batch_rows(
    dataset: Literal["german", "gmsc"],
    raw_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate rows, score in a single vectorized predict_proba call, and persist transactionally."""
    t0 = time.perf_counter()
    active_model = model if dataset == "german" else _get_gmsc_model()
    if active_model is None:
        detail = (
            "Train the model before serving predictions."
            if dataset == "german"
            else "Train the GMSC model (`python -m src.train --dataset gmsc`) first."
        )
        raise HTTPException(status_code=503, detail=detail)

    model_cls = CreditApplication if dataset == "german" else GmscApplication
    valid_payloads: list[tuple[str, dict[str, Any]]] = []
    errors: list[dict[str, Any]] = []

    for idx, row in enumerate(raw_rows):
        cleaned = {
            k: (None if isinstance(v, str) and v.strip() == "" else v)
            for k, v in row.items()
        }
        try:
            parsed = model_cls.model_validate(cleaned)
            cp_name = parsed.counterparty_name or f"Batch Entity {idx + 1}"
            feat = parsed.model_dump(by_alias=True, exclude={"counterparty_id", "counterparty_name"})
            valid_payloads.append((cp_name, feat))
        except ValidationError as exc:
            errors.append({"row_index": idx, "error": exc.errors()[0]["msg"]})

    scored_results: list[dict[str, Any]] = []
    band_counts = {"low": 0, "moderate": 0, "high": 0}
    if valid_payloads:
        frame = pd.DataFrame([item[1] for item in valid_payloads])
        if dataset == "gmsc":
            for col in GMSC_NUMERIC:
                if col in frame.columns:
                    frame[col] = pd.to_numeric(frame[col], errors="coerce")
        probs = active_model.predict_proba(frame)[:, 1]
        metrics_dir = MODEL_PATH.parent if dataset == "german" else _active_gmsc_model_path().parent
        default_name = "german:random_forest" if dataset == "german" else "gmsc:lightgbm"
        model_version = _load_model_version(metrics_dir / "metrics.json", default_name)

        policy = get_policy_settings()
        mod_t = float(policy["moderate_pd_threshold"])
        high_t = float(policy["high_pd_threshold"])
        batch_entries: list[dict[str, Any]] = []
        for (cp_name, feat), prob in zip(valid_payloads, probs):
            rounded = round(float(prob), 4)
            band = _risk_band_for_probability(rounded, moderate_threshold=mod_t, high_threshold=high_t)
            band_counts[band] += 1
            decision, _ = build_policy_decision(rounded, [], moderate_threshold=mod_t, high_threshold=high_t)
            batch_entries.append(
                {
                    "counterparty_name": cp_name,
                    "default_probability": rounded,
                    "risk_band": band,
                    "model_version": model_version,
                    "decision": decision,
                    "dataset": dataset,
                    "features": feat,
                }
            )
        scored_results = record_credit_scores_batch(batch_entries)
    else:
        default_name = "german:random_forest" if dataset == "german" else "gmsc:lightgbm"
        model_version = default_name

    avg_pd = (
        round(sum(r["default_probability"] for r in scored_results) / len(scored_results), 4)
        if scored_results
        else 0.0
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "dataset": dataset,
        "model_version": model_version,
        "scored_count": len(scored_results),
        "error_count": len(errors),
        "elapsed_ms": elapsed_ms,
        "summary": {**band_counts, "average_probability": avg_pd},
        "results": scored_results,
        "errors": errors,
    }


@app.post("/score/batch", dependencies=[Depends(require_api_key)])
def score_batch(payload: BatchScoreRequest) -> dict[str, Any]:
    """Vectorized batch scoring for JSON arrays of applications."""
    ensure_db_initialized()
    return _score_batch_rows(payload.dataset, payload.applications)


@app.post("/score/batch-csv", dependencies=[Depends(require_api_key)])
def score_batch_csv(payload: BatchCsvScoreRequest) -> dict[str, Any]:
    """Parse an uploaded CSV payload, score rows in bulk, and return scored CSV output."""
    ensure_db_initialized()
    reader = csv.DictReader(io.StringIO(payload.csv_content.strip()))
    rows = list(reader)
    if not rows:
        raise HTTPException(status_code=422, detail="CSV contains no data rows.")
    if len(rows) > 500:
        raise HTTPException(status_code=422, detail="CSV batch limit is 500 rows per request.")
    result = _score_batch_rows(payload.dataset, rows)

    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=[
            "score_id",
            "counterparty_id",
            "counterparty_name",
            "default_probability",
            "risk_band",
            "decision",
            "model_version",
        ],
    )
    writer.writeheader()
    for row in result["results"]:
        writer.writerow(row)
    result["csv_output"] = buf.getvalue()
    return result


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
    overview = list_counterparties_overview()
    total_exposure = round(sum(float(item["current_exposure"] or 0.0) for item in overview), 2)
    total_limit = round(sum(float(item["limit_amount"] or 0.0) for item in overview), 2)
    total_expected_loss = round(sum(float(item["expected_loss"] or 0.0) for item in overview), 2)
    weighted_numerator = sum(
        float(item["default_probability"]) * float(item["current_exposure"])
        for item in overview
        if item["default_probability"] is not None and item["current_exposure"] is not None
    )
    weighted_pd = (
        round(weighted_numerator / total_exposure, 4) if total_exposure > 0 else None
    )
    policy = get_policy_settings()
    lgd = float(policy["lgd"])
    return {
        "total_counterparties": total,
        "summary": summary,
        "total_exposure": total_exposure,
        "total_limit": total_limit,
        "total_expected_loss": total_expected_loss,
        "exposure_weighted_pd": weighted_pd,
        "lgd_assumption": lgd,
    }


@app.put("/counterparties/{counterparty_id}/exposure", dependencies=[Depends(require_api_key)])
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
        note=payload.note or "",
    )
    if updated is None:
        raise HTTPException(
            status_code=404,
            detail=f"Credit limit not found for counterparty {counterparty_id}. Supply limit_amount to create one.",
        )
    latest = get_latest_score(counterparty_id)
    lgd = float(get_policy_settings()["lgd"])
    expected_loss = compute_expected_loss(
        None if latest is None else latest["default_probability"],
        updated["current_exposure"],
        lgd=lgd,
    )
    return {
        "counterparty_id": counterparty["id"],
        "counterparty_name": counterparty["name"],
        "limit_amount": updated["limit_amount"],
        "current_exposure": updated["current_exposure"],
        "over_limit": updated["current_exposure"] > updated["limit_amount"],
        "expected_loss": expected_loss,
    }


@app.get("/alerts")
def alerts() -> dict[str, Any]:
    ensure_db_initialized()
    items = get_alerts()
    return {"count": len(items), "alerts": items}


@app.get("/audit-log")
def audit_log(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
    """Return recent credit-limit and exposure changes across all counterparties."""
    ensure_db_initialized()
    entries = get_audit_log(limit=limit)
    return {"count": len(entries), "entries": entries}


@app.get("/monitoring/drift")
def live_drift(dataset: str = Query(default="german")) -> dict[str, Any]:
    """Compare recent live scored payloads against training quantile histograms via PSI."""
    ensure_db_initialized()
    if dataset == "german":
        bins_dir = MODEL_PATH.parent
    elif dataset == "gmsc":
        bins_dir = _active_gmsc_model_path().parent
    elif dataset.startswith("custom:"):
        slug = dataset.split(":", 1)[1]
        meta = get_custom_model(slug)
        if meta is None:
            raise HTTPException(status_code=404, detail=f"Custom model '{slug}' not found.")
        bins_dir = Path(meta["artifact_dir"])
    else:
        raise HTTPException(status_code=422, detail="dataset must be 'german', 'gmsc', or 'custom:<slug>'.")

    bins_path = bins_dir / "feature_reference_bins.json"
    if not bins_path.exists():
        return {
            "dataset": dataset,
            "baseline_available": False,
            "sample_size": 0,
            "status": "baseline_missing",
            "max_psi": 0.0,
            "features": [],
        }

    ref_bins = json.loads(bins_path.read_text(encoding="utf-8"))
    recent = get_recent_scored_features(dataset, limit=250)
    live_frame = pd.DataFrame(recent) if recent else pd.DataFrame()
    report = psi_from_reference_bins(ref_bins, live_frame)
    return {"dataset": dataset, "baseline_available": True, **report}


@app.get("/policy")
def read_policy() -> dict[str, Any]:
    """Return active portfolio PD thresholds and LGD assumptions."""
    ensure_db_initialized()
    return get_policy_settings()


@app.put("/policy", dependencies=[Depends(require_api_key)])
def write_policy(payload: PolicyUpdate) -> dict[str, Any]:
    """Update portfolio underwriting PD cutoffs and Expected Loss LGD assumption."""
    ensure_db_initialized()
    try:
        return update_policy_settings(
            moderate_pd_threshold=payload.moderate_pd_threshold,
            high_pd_threshold=payload.high_pd_threshold,
            lgd=payload.lgd,
            webhook_url=payload.webhook_url,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/reports/stress-test")
def run_stress_test(payload: StressTestRequest) -> dict[str, Any]:
    """Simulate macro PD and exposure shocks across the active counterparty portfolio."""
    ensure_db_initialized()
    policy = get_policy_settings()
    base_lgd = float(policy["lgd"])
    high_threshold = float(policy["high_pd_threshold"])
    overview = list_counterparties_overview()

    base_exposure = 0.0
    base_el = 0.0
    base_high = 0
    base_breach = 0
    stressed_exposure_total = 0.0
    stressed_el_total = 0.0
    stressed_high = 0
    stressed_breach = 0
    newly_flagged = 0
    impacted: list[dict[str, Any]] = []

    for cp in overview:
        exp = float(cp["current_exposure"] or 0.0)
        limit = None if cp["limit_amount"] is None else float(cp["limit_amount"])
        pd_val = None if cp["default_probability"] is None else float(cp["default_probability"])

        base_exposure += exp
        cp_base_el = 0.0 if pd_val is None else round(pd_val * exp * base_lgd, 2)
        base_el += cp_base_el
        is_base_high = pd_val is not None and pd_val >= high_threshold
        is_base_breach = bool(cp["over_limit"])
        if is_base_high:
            base_high += 1
        if is_base_breach:
            base_breach += 1

        s_exp = round(exp * (1.0 + payload.exposure_shock_pct / 100.0), 2)
        stressed_exposure_total += s_exp
        s_pd = None if pd_val is None else round(min(1.0, pd_val * payload.pd_multiplier), 4)
        cp_stressed_el = 0.0 if s_pd is None else round(s_pd * s_exp * payload.stressed_lgd, 2)
        stressed_el_total += cp_stressed_el

        is_s_high = s_pd is not None and s_pd >= high_threshold
        is_s_breach = limit is not None and s_exp > limit
        if is_s_high:
            stressed_high += 1
        if is_s_breach:
            stressed_breach += 1
        if (is_s_high and not is_base_high) or (is_s_breach and not is_base_breach):
            newly_flagged += 1

        delta_el = round(cp_stressed_el - cp_base_el, 2)
        if exp > 0 or pd_val is not None:
            impacted.append(
                {
                    "counterparty_id": cp["counterparty_id"],
                    "counterparty_name": cp["counterparty_name"],
                    "base_pd": pd_val,
                    "stressed_pd": s_pd,
                    "base_exposure": round(exp, 2),
                    "stressed_exposure": s_exp,
                    "limit_amount": limit,
                    "base_expected_loss": cp_base_el,
                    "stressed_expected_loss": cp_stressed_el,
                    "delta_expected_loss": delta_el,
                    "newly_flagged": (is_s_high and not is_base_high) or (is_s_breach and not is_base_breach),
                }
            )

    impacted.sort(key=lambda row: row["delta_expected_loss"], reverse=True)
    delta_total = round(stressed_el_total - base_el, 2)
    el_pct = round((delta_total / base_el) * 100.0, 1) if base_el > 0 else 0.0
    return {
        "scenario": payload.model_dump(),
        "baseline": {
            "total_exposure": round(base_exposure, 2),
            "total_expected_loss": round(base_el, 2),
            "high_risk_count": base_high,
            "over_limit_count": base_breach,
            "lgd": base_lgd,
        },
        "stressed": {
            "total_exposure": round(stressed_exposure_total, 2),
            "total_expected_loss": round(stressed_el_total, 2),
            "delta_expected_loss": delta_total,
            "el_increase_pct": el_pct,
            "high_risk_count": stressed_high,
            "over_limit_count": stressed_breach,
            "newly_flagged_count": newly_flagged,
        },
        "impacted_counterparties": impacted[:10],
    }


@app.get("/reports/executive-brief")
def executive_brief() -> HTMLResponse:
    """Render a standalone printable HTML executive risk brief for sharing or export."""
    ensure_db_initialized()
    summary_data = portfolio_summary()
    overview = list_counterparties_overview()
    alert_items = get_alerts()
    rankings = get_risk_ranking()
    info = model_info()
    metrics = info.get("metrics") or {}
    policy = get_policy_settings()

    top_rows = "".join(
        f"<tr><td>#{r['risk_rank']}</td><td>{html.escape(str(r['counterparty_name']))}</td>"
        f"<td>{r['default_probability']*100:.2f}%</td><td>{html.escape(str(r['risk_band']).upper())}</td></tr>"
        for r in rankings[:10]
    ) or "<tr><td colspan='4'>No counterparties scored yet.</td></tr>"

    alert_rows = "".join(
        f"<tr><td>{html.escape(str(a['counterparty_name']))}</td>"
        f"<td>${float(a['current_exposure'] or 0):,.0f} / ${float(a['limit_amount'] or 0):,.0f}</td>"
        f"<td>${float(a['expected_loss'] or 0):,.0f}</td><td>{html.escape(str(a['reason']))}</td></tr>"
        for a in alert_items
    ) or "<tr><td colspan='4'>No active high-risk or limit-breach alerts.</td></tr>"

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>Credit Risk Executive Brief</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #1E293B; max-width: 920px; margin: 36px auto; padding: 0 20px; line-height: 1.5; }}
  h1, h2 {{ margin: 0 0 8px; }}
  .sub {{ color: #64748B; font-size: 13px; margin-bottom: 24px; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 24px; }}
  .kpi {{ border: 1px solid #E2E8F0; border-radius: 6px; padding: 14px; background: #F8FAFC; }}
  .kpi-lbl {{ font-size: 12px; color: #64748B; }}
  .kpi-val {{ font-size: 22px; font-weight: 600; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; margin-bottom: 24px; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #E2E8F0; padding: 9px 10px; text-align: left; }}
  th {{ background: #F8FAFC; color: #475569; font-weight: 600; }}
</style>
</head>
<body>
  <h1>Credit Risk Portfolio Executive Brief</h1>
  <div class="sub">Counterparties Monitored: {len(overview)} &middot; Policy High Cutoff: {float(policy['high_pd_threshold'])*100:.0f}% PD &middot; LGD: {float(policy['lgd'])*100:.0f}% &middot; Model: {html.escape(str(metrics.get('selected_model', 'N/A')))} (AUC {metrics.get('test_roc_auc', '-')})</div>
  <div class="grid">
    <div class="kpi"><div class="kpi-lbl">Portfolio Exposure</div><div class="kpi-val">${summary_data['total_exposure']:,.0f}</div></div>
    <div class="kpi"><div class="kpi-lbl">Credit Limits</div><div class="kpi-val">${summary_data['total_limit']:,.0f}</div></div>
    <div class="kpi"><div class="kpi-lbl">Expected Loss (EL)</div><div class="kpi-val">${summary_data['total_expected_loss']:,.0f}</div></div>
    <div class="kpi"><div class="kpi-lbl">Active Alerts</div><div class="kpi-val">{len(alert_items)}</div></div>
  </div>
  <h2>Active Early-Warning Alerts</h2>
  <table><thead><tr><th>Counterparty</th><th>Exposure / Limit</th><th>Expected Loss</th><th>Trigger Reason</th></tr></thead><tbody>{alert_rows}</tbody></table>
  <h2>Top Ranked Counterparties (By Default Probability)</h2>
  <table><thead><tr><th>Rank</th><th>Counterparty</th><th>Default PD</th><th>Risk Band</th></tr></thead><tbody>{top_rows}</tbody></table>
</body>
</html>"""
    return HTMLResponse(
        content=doc,
        headers={"Content-Disposition": 'attachment; filename="credit_risk_executive_brief.html"'},
    )


def _custom_artifact_root() -> Path:
    return MODEL_PATH.parent / "custom"


def _coerce_custom_row(raw: dict[str, Any], feature_schema: list[dict[str, Any]]) -> dict[str, Any]:
    coerced: dict[str, Any] = {}
    for spec in feature_schema:
        col = spec["name"]
        val = raw.get(col)
        if spec["type"] == "numeric":
            if val is None or (isinstance(val, str) and val.strip() == ""):
                coerced[col] = np.nan
            else:
                try:
                    coerced[col] = float(val)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Feature '{col}' must be numeric (got {val!r}).") from exc
        else:
            coerced[col] = "Missing" if (val is None or str(val).strip() == "") else str(val).strip()
    return coerced


@app.get("/models/sample-csv")
def custom_sample_csv() -> dict[str, str]:
    """Return a ready-to-train modern B2B Trade-Credit sample CSV dataset."""
    return {
        "filename": "b2b_trade_credit_sample.csv",
        "display_name": "B2B Trade Credit Risk Model",
        "target_column": "defaulted",
        "csv_content": generate_sample_b2b_trade_credit_csv(),
    }


@app.get("/models")
def get_custom_models_list() -> dict[str, Any]:
    """List user-trained custom CSV credit risk models."""
    ensure_db_initialized()
    items = list_custom_models()
    return {"count": len(items), "models": items}


def _enforce_train_rate_limit(client_host: str) -> None:
    limit = int(os.getenv("MAX_TRAIN_REQUESTS_PER_MINUTE", str(MAX_TRAIN_REQUESTS_PER_MINUTE)))
    if limit <= 0:
        return
    now = time.monotonic()
    bucket = _TRAIN_RATE_WINDOW[client_host]
    while bucket and (now - bucket[0]) > 60.0:
        bucket.popleft()
    if len(bucket) >= limit:
        raise HTTPException(
            status_code=429,
            detail=f"Custom model training rate limit exceeded ({limit}/min). Try again shortly.",
        )
    bucket.append(now)


@app.post("/models/train-csv", dependencies=[Depends(require_api_key)])
def train_custom_model(payload: CustomModelTrainRequest, request: Request) -> dict[str, Any]:
    """Train, calibrate, benchmark, and deploy a custom credit model from any user CSV."""
    client_host = request.client.host if request.client else "unknown"
    _enforce_train_rate_limit(client_host)
    if len(payload.csv_content.encode("utf-8")) > MAX_CUSTOM_CSV_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"CSV payload exceeds {MAX_CUSTOM_CSV_BYTES // (1024 * 1024)} MB safety limit.",
        )
    line_count = len(payload.csv_content.strip().splitlines())
    if line_count > MAX_CUSTOM_CSV_ROWS + 1:
        raise HTTPException(
            status_code=422,
            detail=f"Custom CSV training is limited to {MAX_CUSTOM_CSV_ROWS} data rows per request.",
        )

    ensure_db_initialized()
    try:
        trained = train_custom_model_from_csv(
            csv_content=payload.csv_content,
            display_name=payload.display_name,
            target_column=payload.target_column.strip(),
            artifact_root=_custom_artifact_root(),
            slug=payload.slug,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    saved = save_custom_model(
        slug=trained["slug"],
        display_name=trained["display_name"],
        target_column=trained["target_column"],
        feature_schema=trained["feature_schema"],
        selected_model=trained["selected_model"],
        metrics=trained["metrics"],
        artifact_dir=trained["artifact_dir"],
    )
    return saved


@app.get("/models/{slug}")
def read_custom_model(slug: str) -> dict[str, Any]:
    ensure_db_initialized()
    meta = get_custom_model(slug)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Custom model '{slug}' not found.")
    return meta


@app.delete("/models/{slug}", dependencies=[Depends(require_api_key)])
def remove_custom_model(slug: str) -> dict[str, Any]:
    ensure_db_initialized()
    meta = get_custom_model(slug)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Custom model '{slug}' not found.")
    deleted = delete_custom_model(slug)
    artifact_path = Path(meta["artifact_dir"])
    if artifact_path.exists():
        shutil.rmtree(artifact_path, ignore_errors=True)
    return {"deleted": deleted, "slug": slug}


@app.post("/models/{slug}/score", dependencies=[Depends(require_api_key)])
def score_with_custom_model(slug: str, payload: CustomModelScoreRequest) -> dict[str, Any]:
    """Score a single application using a user-trained custom model and persist result."""
    ensure_db_initialized()
    meta = get_custom_model(slug)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Custom model '{slug}' not found.")
    artifact_dir = Path(meta["artifact_dir"])
    pipe_path = artifact_dir / "credit_risk_pipeline.joblib"
    if not pipe_path.exists():
        raise HTTPException(status_code=503, detail=f"Model artifact missing for '{slug}'. Retrain it.")

    try:
        coerced = _coerce_custom_row(payload.features, meta["feature_schema"])
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if payload.counterparty_id is not None:
        cp = get_counterparty(payload.counterparty_id)
        if cp is None:
            raise HTTPException(status_code=404, detail=f"Counterparty {payload.counterparty_id} not found.")
    elif payload.counterparty_name and payload.counterparty_name.strip():
        cp = get_or_create_counterparty(payload.counterparty_name.strip())
    else:
        cp = get_or_create_counterparty(f"{meta['display_name']} Account")

    custom_pipe = normalize_model_for_inference(joblib.load(pipe_path))
    fallback_baseline = {spec["name"]: spec["default"] for spec in meta["feature_schema"]}
    baseline = load_baseline(artifact_dir / "feature_baseline.json", fallback=fallback_baseline)
    labels = {spec["name"]: spec["label"] for spec in meta["feature_schema"]}
    model_version = f"custom:{slug}:{meta['selected_model']}"
    return _score_single_applicant(
        custom_pipe,
        coerced,
        cp,
        dataset=f"custom:{slug}",
        model_version=model_version,
        baseline=baseline,
        feature_labels=labels,
    )


@app.post("/models/{slug}/score-csv", dependencies=[Depends(require_api_key)])
def score_csv_with_custom_model(slug: str, payload: CustomModelCsvScoreRequest) -> dict[str, Any]:
    """Vectorized CSV batch scoring against a user-trained custom risk model."""
    ensure_db_initialized()
    meta = get_custom_model(slug)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Custom model '{slug}' not found.")
    artifact_dir = Path(meta["artifact_dir"])
    pipe_path = artifact_dir / "credit_risk_pipeline.joblib"
    if not pipe_path.exists():
        raise HTTPException(status_code=503, detail=f"Model artifact missing for '{slug}'.")

    reader = csv.DictReader(io.StringIO(payload.csv_content.strip()))
    rows = list(reader)
    if not rows:
        raise HTTPException(status_code=422, detail="CSV contains no data rows.")
    if len(rows) > 500:
        raise HTTPException(status_code=422, detail="CSV batch limit is 500 rows per request.")

    custom_pipe = normalize_model_for_inference(joblib.load(pipe_path))
    policy = get_policy_settings()
    mod_t = float(policy["moderate_pd_threshold"])
    high_t = float(policy["high_pd_threshold"])
    model_version = f"custom:{slug}:{meta['selected_model']}"

    valid_items: list[tuple[str, dict[str, Any]]] = []
    errors: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        try:
            coerced = _coerce_custom_row(row, meta["feature_schema"])
            cp_name = (
                row.get("counterparty_name")
                or row.get("customer_name")
                or row.get("company_name")
                or f"{slug} Row {idx + 1}"
            ).strip()
            valid_items.append((cp_name, coerced))
        except ValueError as exc:
            errors.append({"row_index": idx, "error": str(exc)})

    scored_results: list[dict[str, Any]] = []
    if valid_items:
        frame = pd.DataFrame([item[1] for item in valid_items])
        probs = custom_pipe.predict_proba(frame)[:, 1]
        batch_entries = []
        for (cp_name, feat), prob in zip(valid_items, probs):
            rounded = round(float(prob), 4)
            band = _risk_band_for_probability(rounded, moderate_threshold=mod_t, high_threshold=high_t)
            decision, _ = build_policy_decision(rounded, [], moderate_threshold=mod_t, high_threshold=high_t)
            batch_entries.append(
                {
                    "counterparty_name": cp_name,
                    "default_probability": rounded,
                    "risk_band": band,
                    "model_version": model_version,
                    "decision": decision,
                    "dataset": f"custom:{slug}",
                    "features": feat,
                }
            )
        scored_results = record_credit_scores_batch(batch_entries)

    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=[
            "score_id",
            "counterparty_id",
            "counterparty_name",
            "default_probability",
            "risk_band",
            "decision",
            "model_version",
        ],
    )
    writer.writeheader()
    for r in scored_results:
        writer.writerow(r)
    avg_pd = (
        round(sum(r["default_probability"] for r in scored_results) / len(scored_results), 4)
        if scored_results
        else 0.0
    )
    return {
        "slug": slug,
        "model_version": model_version,
        "scored_count": len(scored_results),
        "error_count": len(errors),
        "average_probability": avg_pd,
        "results": scored_results,
        "errors": errors,
        "csv_output": buf.getvalue(),
    }


@app.get("/reports/portfolio.csv")
def export_portfolio_csv() -> Response:
    """Download the entire monitored portfolio with PD, policy decision, limits, and EL as CSV."""
    ensure_db_initialized()
    overview = list_counterparties_overview()
    rank_map = {r["counterparty_id"]: r["risk_rank"] for r in get_risk_ranking()}
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=[
            "risk_rank",
            "counterparty_id",
            "counterparty_name",
            "default_probability",
            "risk_band",
            "decision",
            "model_version",
            "current_exposure",
            "limit_amount",
            "over_limit",
            "expected_loss",
            "scored_at",
        ],
    )
    writer.writeheader()
    for item in overview:
        writer.writerow(
            {
                "risk_rank": rank_map.get(item["counterparty_id"], ""),
                "counterparty_id": item["counterparty_id"],
                "counterparty_name": item["counterparty_name"],
                "default_probability": item["default_probability"] if item["default_probability"] is not None else "",
                "risk_band": item["risk_band"] or "",
                "decision": item["decision"] or "",
                "model_version": item["model_version"] or "",
                "current_exposure": item["current_exposure"] if item["current_exposure"] is not None else "",
                "limit_amount": item["limit_amount"] if item["limit_amount"] is not None else "",
                "over_limit": item["over_limit"],
                "expected_loss": item["expected_loss"] if item["expected_loss"] is not None else "",
                "scored_at": item["scored_at"] or "",
            }
        )
    return Response(
        content=buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="portfolio_risk_export.csv"'},
    )


def _validate_public_webhook_url(raw_url: str) -> str:
    parsed = urlparse(raw_url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Webhook URL must use http:// or https:// with a valid hostname.")
    host = parsed.hostname.lower()
    if host in {"localhost", "127.0.0.1", "::1", "0.0.0.0"} or host.endswith(".local"):
        raise ValueError("Private or localhost webhook destinations are blocked.")
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise ValueError("Private or link-local IP webhook targets are blocked.")
    except ValueError as exc:
        if "blocked" in str(exc):
            raise
    return parsed.geturl()


@app.post("/alerts/dispatch", dependencies=[Depends(require_api_key)])
def dispatch_alert_webhook(payload: AlertDispatchRequest) -> dict[str, Any]:
    """Build (and optionally send) a Slack-ready early-warning webhook for active alerts."""
    ensure_db_initialized()
    policy = get_policy_settings()
    target_url = (payload.webhook_url if payload.webhook_url is not None else policy["webhook_url"]).strip()
    active_alerts = get_alerts()
    summary = portfolio_summary()

    alert_lines = [
        f"- *{a['counterparty_name']}*: PD={(float(a['default_probability'])*100):.1f}%, "
        f"Exp=${float(a['current_exposure'] or 0):,.0f}, EL=${float(a['expected_loss'] or 0):,.0f} ({a['reason']})"
        if a.get("default_probability") is not None
        else f"- *{a['counterparty_name']}*: Exp=${float(a['current_exposure'] or 0):,.0f} / Limit=${float(a['limit_amount'] or 0):,.0f} ({a['reason']})"
        for a in active_alerts[:8]
    ]
    headline = (
        f"Credit Risk Early Warning: {len(active_alerts)} active alert(s) | "
        f"Portfolio Exposure ${summary['total_exposure']:,.0f} | EL ${summary['total_expected_loss']:,.0f}"
    )
    webhook_body = {
        "text": headline + ("\n" + "\n".join(alert_lines) if alert_lines else "\nNo active alerts."),
        "summary": {
            "alert_count": len(active_alerts),
            "total_exposure": summary["total_exposure"],
            "total_expected_loss": summary["total_expected_loss"],
        },
        "alerts": active_alerts[:15],
    }

    if payload.dry_run or not target_url:
        return record_alert_dispatch(
            webhook_url=target_url or "preview://dry-run",
            alert_count=len(active_alerts),
            payload=webhook_body,
            status="preview",
            http_status=None,
            response_snippet="Dry-run preview generated without external HTTP call.",
        )

    try:
        safe_url = _validate_public_webhook_url(target_url)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    status = "sent"
    http_status: int | None = None
    snippet = ""
    try:
        resp = httpx.post(safe_url, json=webhook_body, timeout=4.0)
        http_status = int(resp.status_code)
        snippet = resp.text[:300]
        if resp.status_code >= 400:
            status = "failed"
    except httpx.HTTPError as exc:
        status = "failed"
        snippet = str(exc)[:300]

    return record_alert_dispatch(
        webhook_url=safe_url,
        alert_count=len(active_alerts),
        payload=webhook_body,
        status=status,
        http_status=http_status,
        response_snippet=snippet,
    )


@app.get("/alerts/dispatches")
def list_alert_dispatches(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
    """Return recent webhook alert dispatch logs."""
    ensure_db_initialized()
    items = get_alert_dispatches(limit=limit)
    return {"count": len(items), "dispatches": items}


@app.post("/demo/reset", dependencies=[Depends(require_api_key)])
def reset_sandbox_demo() -> dict[str, Any]:
    """Reset portfolio counters/scores/limits cleanly back to the 10-entity seeded baseline."""
    ensure_db_initialized()
    seeded_count = reset_demo_portfolio()
    return {"reset": True, "counterparties_seeded": seeded_count}
