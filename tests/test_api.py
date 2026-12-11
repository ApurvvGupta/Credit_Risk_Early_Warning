"""API, database, reporting, and alert tests using isolated temporary SQLite DBs."""
from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import src.api as api
from src.db import (
    create_counterparty,
    db_session,
    init_db,
    seed_db,
    set_credit_limit,
)


class DummyPredictor:
    """Lightweight deterministic predictor stub for testing without trained artifacts."""

    def __init__(self, probabilities: list[float]) -> None:
        self._probabilities = iter(probabilities)
        self.last_columns: list[str] | None = None

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        self.last_columns = list(features.columns)
        prob = float(next(self._probabilities))
        return np.array([[1.0 - prob, prob]])


def valid_application(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "checking_status": "A11",
        "duration_months": 24,
        "credit_history": "A34",
        "purpose": "A43",
        "credit_amount": 3500.0,
        "savings_status": "A61",
        "employment": "A73",
        "installment_rate": 3,
        "personal_status_sex": "A93",
        "other_debtors": "A101",
        "residence_since": 2,
        "property_magnitude": "A121",
        "age_years": 35,
        "other_installment_plans": "A143",
        "housing": "A152",
        "existing_credits": 1,
        "job": "A173",
        "num_dependents": 1,
        "telephone": "A192",
        "foreign_worker": "A201",
    }
    payload.update(overrides)
    return payload


@pytest.fixture()
def temp_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db_file = tmp_path / "test_credit_risk.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    init_db(db_file)
    return db_file


@pytest.fixture()
def client(temp_db: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setattr(api, "model", DummyPredictor([0.15] * 20))
    with TestClient(api.app) as test_client:
        yield test_client


def test_health_ready_and_untrained(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ready"}

    monkeypatch.setattr(api, "model", None)
    untrained_response = client.get("/health")
    assert untrained_response.status_code == 200
    assert untrained_response.json() == {"status": "model_not_trained"}

    score_response = client.post("/score", json=valid_application())
    assert score_response.status_code == 503


@pytest.mark.parametrize(
    "bad_overrides",
    [
        {"duration_months": 0},
        {"duration_months": 73},
        {"credit_amount": 0},
        {"age_years": 17},
        {"installment_rate": 5},
        {"counterparty_id": 0},
        {"counterparty_name": "   "},
    ],
)
def test_score_rejects_invalid_input(client: TestClient, bad_overrides: dict[str, Any]) -> None:
    response = client.post("/score", json=valid_application(**bad_overrides))
    assert response.status_code == 422


def test_score_missing_field_and_unknown_counterparty(client: TestClient) -> None:
    payload = valid_application()
    del payload["checking_status"]
    assert client.post("/score", json=payload).status_code == 422

    missing_cp = client.post("/score", json=valid_application(counterparty_id=9999))
    assert missing_cp.status_code == 404


@pytest.mark.parametrize(
    ("probability", "expected_band"),
    [
        (0.0, "low"),
        (0.2499, "low"),
        (0.25, "moderate"),
        (0.4999, "moderate"),
        (0.5, "high"),
        (0.89, "high"),
    ],
)
def test_score_risk_band_boundaries(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    probability: float,
    expected_band: str,
) -> None:
    predictor = DummyPredictor([probability])
    monkeypatch.setattr(api, "model", predictor)

    response = client.post(
        "/score",
        json=valid_application(counterparty_name="Boundary Test Corp"),
    )
    assert response.status_code == 200
    body = response.json()
    assert body["default_probability"] == round(probability, 4)
    assert body["risk_band"] == expected_band
    assert isinstance(body["score_id"], int)
    assert predictor.last_columns is not None
    assert "counterparty_id" not in predictor.last_columns
    assert "counterparty_name" not in predictor.last_columns


def test_score_persists_to_database(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api, "model", DummyPredictor([0.31, 0.62, 0.12]))

    first = client.post("/score", json=valid_application(counterparty_name="Northstar Ltd"))
    assert first.status_code == 200
    first_data = first.json()
    assert first_data["counterparty_name"] == "Northstar Ltd"

    second = client.post("/score", json=valid_application(counterparty_id=first_data["counterparty_id"]))
    assert second.status_code == 200
    second_data = second.json()
    assert second_data["counterparty_id"] == first_data["counterparty_id"]
    assert second_data["score_id"] > first_data["score_id"]

    legacy = client.post("/score", json=valid_application())
    assert legacy.status_code == 200
    assert legacy.json()["counterparty_name"] == "Unassigned"

    with db_session() as conn:
        rows = conn.execute(
            "SELECT id, counterparty_id, default_probability, risk_band FROM credit_scores ORDER BY id"
        ).fetchall()
    assert len(rows) == 3
    assert [dict(row) for row in rows] == [
        {
            "id": first_data["score_id"],
            "counterparty_id": first_data["counterparty_id"],
            "default_probability": 0.31,
            "risk_band": "moderate",
        },
        {
            "id": second_data["score_id"],
            "counterparty_id": first_data["counterparty_id"],
            "default_probability": 0.62,
            "risk_band": "high",
        },
        {
            "id": legacy.json()["score_id"],
            "counterparty_id": legacy.json()["counterparty_id"],
            "default_probability": 0.12,
            "risk_band": "low",
        },
    ]


def test_latest_score_and_window_function_reports_ordering(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Alpha receives two scores (0.90 then 0.20) to verify ROW_NUMBER() picks latest score;
    # Beta and Gamma both receive 0.80 to verify RANK() competition ranking (1, 1, 3).
    monkeypatch.setattr(api, "model", DummyPredictor([0.90, 0.20, 0.80, 0.80]))

    alpha_old = client.post("/score", json=valid_application(counterparty_name="Alpha Corp")).json()
    alpha_new = client.post("/score", json=valid_application(counterparty_id=alpha_old["counterparty_id"])).json()
    beta = client.post("/score", json=valid_application(counterparty_name="Beta Corp")).json()
    gamma = client.post("/score", json=valid_application(counterparty_name="Gamma Corp")).json()

    unscored = create_counterparty("Unscored Corp")
    assert client.get(f"/counterparties/{unscored['id']}/latest-score").status_code == 404
    assert client.get("/counterparties/9999/latest-score").status_code == 404

    latest = client.get(f"/counterparties/{alpha_old['counterparty_id']}/latest-score")
    assert latest.status_code == 200
    assert latest.json()["score_id"] == alpha_new["score_id"]
    assert latest.json()["default_probability"] == 0.2
    assert latest.json()["risk_band"] == "low"

    ranking_resp = client.get("/reports/risk-ranking")
    assert ranking_resp.status_code == 200
    rankings = ranking_resp.json()["rankings"]
    assert [(r["risk_rank"], r["counterparty_id"], r["default_probability"]) for r in rankings] == [
        (1, beta["counterparty_id"], 0.8),
        (1, gamma["counterparty_id"], 0.8),
        (3, alpha_old["counterparty_id"], 0.2),
    ]

    summary_resp = client.get("/reports/portfolio-summary")
    assert summary_resp.status_code == 200
    summary_body = summary_resp.json()
    assert summary_body["total_counterparties"] == 3
    assert summary_body["summary"] == [
        {"risk_band": "high", "count": 2, "average_probability": 0.8},
        {"risk_band": "low", "count": 1, "average_probability": 0.2},
    ]


def test_alerts_flags_high_risk_and_over_limit_counterparties(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api, "model", DummyPredictor([0.75, 0.10, 0.85, 0.15]))

    high_only = client.post("/score", json=valid_application(counterparty_name="High Risk Co")).json()
    set_credit_limit(high_only["counterparty_id"], limit_amount=100_000.0, current_exposure=40_000.0)

    over_limit_low = client.post("/score", json=valid_application(counterparty_name="Over Limit Co")).json()
    set_credit_limit(over_limit_low["counterparty_id"], limit_amount=50_000.0, current_exposure=20_000.0)
    put_resp = client.put(
        f"/counterparties/{over_limit_low['counterparty_id']}/exposure",
        json={"current_exposure": 65_000.0},
    )
    assert put_resp.status_code == 200
    assert put_resp.json()["over_limit"] is True

    dual = client.post("/score", json=valid_application(counterparty_name="Dual Breach Co")).json()
    set_credit_limit(dual["counterparty_id"], limit_amount=80_000.0, current_exposure=90_000.0)

    healthy = client.post("/score", json=valid_application(counterparty_name="Healthy Co")).json()
    set_credit_limit(healthy["counterparty_id"], limit_amount=100_000.0, current_exposure=100_000.0)

    unscored_over = create_counterparty("Unscored Breach Co")
    set_credit_limit(unscored_over["id"], limit_amount=25_000.0, current_exposure=30_000.0)

    alerts_resp = client.get("/alerts")
    assert alerts_resp.status_code == 200
    alerts_by_name = {item["counterparty_name"]: item for item in alerts_resp.json()["alerts"]}

    assert set(alerts_by_name) == {
        "High Risk Co",
        "Over Limit Co",
        "Dual Breach Co",
        "Unscored Breach Co",
    }
    assert "high_risk" in alerts_by_name["High Risk Co"]["reason"]
    assert "limit_breach" not in alerts_by_name["High Risk Co"]["reason"]
    assert "limit_breach" in alerts_by_name["Over Limit Co"]["reason"]
    assert "high_risk" not in alerts_by_name["Over Limit Co"]["reason"]
    assert "high_risk" in alerts_by_name["Dual Breach Co"]["reason"]
    assert "limit_breach" in alerts_by_name["Dual Breach Co"]["reason"]
    assert "limit_breach" in alerts_by_name["Unscored Breach Co"]["reason"]

    # Reducing exposure below the limit clears the limit breach alert.
    clear_resp = client.put(
        f"/counterparties/{over_limit_low['counterparty_id']}/exposure",
        json={"current_exposure": 45_000.0},
    )
    assert clear_resp.status_code == 200
    assert clear_resp.json()["over_limit"] is False
    updated_alerts = {item["counterparty_name"] for item in client.get("/alerts").json()["alerts"]}
    assert "Over Limit Co" not in updated_alerts


def test_exposure_update_error_cases(client: TestClient) -> None:
    no_limit_cp = create_counterparty("No Limit Yet Co")
    assert (
        client.put(
            f"/counterparties/{no_limit_cp['id']}/exposure",
            json={"current_exposure": 10_000.0},
        ).status_code
        == 404
    )
    assert (
        client.put(
            "/counterparties/9999/exposure",
            json={"current_exposure": 10_000.0},
        ).status_code
        == 404
    )
    assert (
        client.put(
            f"/counterparties/{no_limit_cp['id']}/exposure",
            json={"current_exposure": -1.0},
        ).status_code
        == 422
    )


def test_database_constraints_and_idempotent_seed(temp_db: Path) -> None:
    seed_db(temp_db)
    seed_db(temp_db)

    with db_session(temp_db) as conn:
        fk_enabled = conn.execute("PRAGMA foreign_keys").fetchone()[0]
        journal_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        cp_count = conn.execute("SELECT COUNT(*) FROM counterparties").fetchone()[0]
        cl_count = conn.execute("SELECT COUNT(*) FROM credit_limits").fetchone()[0]
        assert fk_enabled == 1
        assert journal_mode.lower() == "wal"
        assert cp_count == 10
        assert cl_count == 10

        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO credit_scores (counterparty_id, default_probability, risk_band) VALUES (?, ?, ?)",
                (9999, 0.5, "high"),
            )


def test_dashboard_counterparties_and_model_info_endpoints(
    client: TestClient,
    temp_db: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dashboard_resp = client.get("/")
    assert dashboard_resp.status_code == 200
    assert "text/html" in dashboard_resp.headers["content-type"]
    assert "Credit Risk Early Warning Console" in dashboard_resp.text

    seed_db(temp_db)
    cp_resp = client.get("/counterparties")
    assert cp_resp.status_code == 200
    cp_body = cp_resp.json()
    assert cp_body["count"] == 10
    granite = next(c for c in cp_body["counterparties"] if c["counterparty_name"] == "Granite Construction Co")
    assert granite["over_limit"] is True

    # Point MODEL_PATH into tmp_path with no metrics.json to verify graceful fallback.
    monkeypatch.setattr(api, "MODEL_PATH", tmp_path / "model.joblib")
    missing_info = client.get("/model-info")
    assert missing_info.status_code == 200
    assert missing_info.json()["available"] is False

    # Verify /model-info exposes benchmark and top global features when metrics exist.
    import json

    (tmp_path / "metrics.json").write_text(
        json.dumps({"selected_model": "random_forest", "model_benchmark": {"xgboost": {"cv_roc_auc": 0.79}}}),
        encoding="utf-8",
    )
    (tmp_path / "gmsc").mkdir()
    (tmp_path / "gmsc" / "metrics.json").write_text(
        json.dumps({"selected_model": "lightgbm", "dataset_info": {"n_rows": 150000}}),
        encoding="utf-8",
    )
    (tmp_path / "permutation_importance.csv").write_text(
        "feature,importance_mean\nchecking_status,0.13\n", encoding="utf-8"
    )
    present_info = client.get("/model-info")
    assert present_info.status_code == 200
    body = present_info.json()
    assert body["available"] is True
    assert body["metrics"]["model_benchmark"]["xgboost"]["cv_roc_auc"] == 0.79
    assert body["benchmarks"]["german"]["selected_model"] == "random_forest"
    assert body["benchmarks"]["gmsc"]["selected_model"] == "lightgbm"
    assert body["top_global_features"] == [{"feature": "checking_status", "importance_mean": 0.13}]


def test_score_returns_per_applicant_explanations_for_sklearn_model(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from src.train import make_preprocessor

    good = valid_application(checking_status="A14", duration_months=6, credit_amount=800.0, age_years=50)
    bad = valid_application(checking_status="A11", duration_months=48, credit_amount=9500.0, age_years=22)
    rows = [good, bad] * 4
    labels = [0, 1] * 4
    frame = pd.DataFrame(rows)
    sklearn_pipe = Pipeline([("preprocess", make_preprocessor(frame)), ("model", LogisticRegression())])
    sklearn_pipe.fit(frame, labels)

    monkeypatch.setattr(api, "model", sklearn_pipe)
    response = client.post(
        "/score",
        json=valid_application(
            counterparty_name="Explain Test Corp",
            checking_status="A11",
            duration_months=48,
            credit_amount=9500.0,
            age_years=22,
        ),
    )
    assert response.status_code == 200
    body = response.json()
    assert len(body["top_drivers"]) > 0
    impacts = [abs(d["impact"]) for d in body["top_drivers"]]
    assert impacts == sorted(impacts, reverse=True)
    assert all(
        {"feature", "label", "display_value", "impact", "direction", "description"} <= set(d)
        for d in body["top_drivers"]
    )
    assert isinstance(body["explanation_summary"], str) and body["explanation_summary"]
    assert body["decision_recommendation"] in {"approve", "manual_review", "decline"}
    assert isinstance(body["adverse_action_reasons"], list)


def test_counterparty_detail_expected_loss_and_audit_log(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api, "model", DummyPredictor([0.40, 0.60]))
    first = client.post("/score", json=valid_application(counterparty_name="Atlas Steel"))
    assert first.status_code == 200
    cp_id = first.json()["counterparty_id"]

    # Create limit & exposure, then update exposure with audit note.
    put1 = client.put(
        f"/counterparties/{cp_id}/exposure",
        json={"current_exposure": 100_000.0, "limit_amount": 200_000.0, "note": "Initial line"},
    )
    assert put1.status_code == 200
    assert put1.json()["expected_loss"] == pytest.approx(18_000.0)  # 0.40 * 100k * 0.45

    second = client.post("/score", json=valid_application(counterparty_id=cp_id))
    assert second.status_code == 200
    assert second.json()["decision_recommendation"] == "decline"

    put2 = client.put(
        f"/counterparties/{cp_id}/exposure",
        json={"current_exposure": 150_000.0, "note": "Q4 draw"},
    )
    assert put2.status_code == 200
    assert put2.json()["expected_loss"] == pytest.approx(40_500.0)  # 0.60 * 150k * 0.45

    detail_resp = client.get(f"/counterparties/{cp_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["expected_loss"] == pytest.approx(40_500.0)
    assert len(detail["score_history"]) == 2
    assert len(detail["audit_log"]) == 2
    assert detail["audit_log"][0]["note"] == "Q4 draw"

    summary = client.get("/reports/portfolio-summary").json()
    assert summary["total_exposure"] == pytest.approx(150_000.0)
    assert summary["total_expected_loss"] == pytest.approx(40_500.0)
    assert summary["exposure_weighted_pd"] == pytest.approx(0.6)

    audit_resp = client.get("/audit-log")
    assert audit_resp.status_code == 200
    assert audit_resp.json()["count"] == 2
    assert client.get("/counterparties/9999").status_code == 404


def test_gmsc_score_batch_csv_and_live_drift(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from src.datasets import GMSC_NUMERIC
    from src.monitoring import compute_reference_bins
    from src.train import make_preprocessor

    class VectorPredictor:
        def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
            p = np.where(frame["credit_amount"].astype(float) > 4000, 0.68, 0.14)
            return np.column_stack([1.0 - p, p])

    monkeypatch.setattr(api, "model", VectorPredictor())

    # Fit a tiny GMSC pipeline handling missing MonthlyIncome / NumberOfDependents.
    gmsc_rows = [
        {
            "RevolvingUtilizationOfUnsecuredLines": 0.1,
            "age": 45,
            "NumberOfTime30-59DaysPastDueNotWorse": 0,
            "DebtRatio": 0.25,
            "MonthlyIncome": 6500.0,
            "NumberOfOpenCreditLinesAndLoans": 6,
            "NumberOfTimes90DaysLate": 0,
            "NumberRealEstateLoansOrLines": 1,
            "NumberOfTime60-89DaysPastDueNotWorse": 0,
            "NumberOfDependents": 1.0,
        },
        {
            "RevolvingUtilizationOfUnsecuredLines": 1.1,
            "age": 25,
            "NumberOfTime30-59DaysPastDueNotWorse": 3,
            "DebtRatio": 0.9,
            "MonthlyIncome": np.nan,
            "NumberOfOpenCreditLinesAndLoans": 10,
            "NumberOfTimes90DaysLate": 2,
            "NumberRealEstateLoansOrLines": 0,
            "NumberOfTime60-89DaysPastDueNotWorse": 2,
            "NumberOfDependents": np.nan,
        },
    ] * 4
    gmsc_df = pd.DataFrame(gmsc_rows, columns=GMSC_NUMERIC)
    gmsc_pipe = Pipeline(
        [("preprocess", make_preprocessor(gmsc_df, numeric_columns=GMSC_NUMERIC)), ("model", LogisticRegression())]
    )
    gmsc_pipe.fit(gmsc_df, [0, 1] * 4)
    monkeypatch.setattr(api, "gmsc_model", gmsc_pipe)

    gmsc_resp = client.post(
        "/score/gmsc",
        json={
            "counterparty_name": "Consumer Missing Income",
            "RevolvingUtilizationOfUnsecuredLines": 0.95,
            "age": 27,
            "NumberOfTime30-59DaysPastDueNotWorse": 2,
            "DebtRatio": 0.85,
            "MonthlyIncome": None,
            "NumberOfOpenCreditLinesAndLoans": 9,
            "NumberOfTimes90DaysLate": 1,
            "NumberRealEstateLoansOrLines": 0,
            "NumberOfTime60-89DaysPastDueNotWorse": 1,
            "NumberOfDependents": None,
        },
    )
    assert gmsc_resp.status_code == 200
    gmsc_body = gmsc_resp.json()
    assert 0.0 <= gmsc_body["default_probability"] <= 1.0
    assert "gmsc" in gmsc_body["model_version"]
    assert len(gmsc_body["top_drivers"]) > 0

    # Prepare reference drift bins under tmp_path / MODEL_PATH.
    import json

    monkeypatch.setattr(api, "MODEL_PATH", tmp_path / "model.joblib")
    ref_df = pd.DataFrame([valid_application(credit_amount=float(1000 + i * 200)) for i in range(30)])
    ref_bins = compute_reference_bins(ref_df, numeric_columns=["credit_amount", "duration_months", "age_years"])
    (tmp_path / "feature_reference_bins.json").write_text(json.dumps(ref_bins), encoding="utf-8")

    # Vectorized JSON batch (2 valid + 1 invalid age).
    batch_resp = client.post(
        "/score/batch",
        json={
            "dataset": "german",
            "applications": [
                valid_application(counterparty_name="Batch Good", credit_amount=1500),
                valid_application(counterparty_name="Batch Bad", credit_amount=8500),
                valid_application(counterparty_name="Batch Invalid", age_years=12),
            ],
        },
    )
    assert batch_resp.status_code == 200
    batch_data = batch_resp.json()
    assert batch_data["scored_count"] == 2
    assert batch_data["error_count"] == 1

    # Batch CSV scoring + live PSI drift check after >= 5 logged rows.
    header = "counterparty_name," + ",".join(valid_application().keys())
    csv_lines = [header] + [
        f"CSV Entity {i}," + ",".join(str(v) for v in valid_application(credit_amount=2000 + i * 500).values())
        for i in range(4)
    ]
    csv_resp = client.post("/score/batch-csv", json={"dataset": "german", "csv_content": "\n".join(csv_lines)})
    assert csv_resp.status_code == 200
    assert csv_resp.json()["scored_count"] == 4
    assert "score_id,counterparty_id,counterparty_name" in csv_resp.json()["csv_output"]

    drift_resp = client.get("/monitoring/drift?dataset=german")
    assert drift_resp.status_code == 200
    drift_data = drift_resp.json()
    assert drift_data["baseline_available"] is True
    assert drift_data["sample_size"] == 6
    assert len(drift_data["features"]) > 0


def test_optional_api_key_and_legacy_db_migration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.db import ensure_db_initialized

    # Legacy DB without model_version, decision, exposure_audit_log, scored_feature_logs.
    legacy_db = tmp_path / "legacy.db"
    conn = sqlite3.connect(legacy_db)
    conn.executescript(
        """
        CREATE TABLE counterparties (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE credit_scores (id INTEGER PRIMARY KEY, counterparty_id INTEGER NOT NULL, default_probability REAL NOT NULL, risk_band TEXT NOT NULL, scored_at TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE credit_limits (counterparty_id INTEGER PRIMARY KEY, limit_amount REAL NOT NULL, current_exposure REAL NOT NULL DEFAULT 0.0);
        INSERT INTO counterparties (id, name) VALUES (1, 'Legacy Corp');
        INSERT INTO credit_scores (counterparty_id, default_probability, risk_band) VALUES (1, 0.42, 'moderate');
        """
    )
    conn.commit()
    conn.close()

    monkeypatch.setenv("DB_PATH", str(legacy_db))
    ensure_db_initialized(legacy_db)
    with db_session(legacy_db) as upgraded:
        tables = {r[0] for r in upgraded.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert {"exposure_audit_log", "scored_feature_logs"} <= tables
        score_row = upgraded.execute("SELECT model_version, decision FROM credit_scores WHERE id = 1").fetchone()
        assert score_row["model_version"] == "german:random_forest"

    monkeypatch.setattr(api, "model", DummyPredictor([0.22]))
    monkeypatch.setenv("API_KEY", "prod-secret-123")
    with TestClient(api.app) as auth_client:
        assert auth_client.get("/health").status_code == 200
        assert auth_client.get("/model-info").json()["auth_enabled"] is True
        assert auth_client.post("/score", json=valid_application()).status_code == 401
        assert (
            auth_client.post("/score", json=valid_application(), headers={"X-API-Key": "wrong"}).status_code == 401
        )
        ok_resp = auth_client.post(
            "/score", json=valid_application(counterparty_name="Authed Co"), headers={"X-API-Key": "prod-secret-123"}
        )
        assert ok_resp.status_code == 200
        assert ok_resp.json()["counterparty_name"] == "Authed Co"


def test_policy_stress_test_custom_models_and_executive_brief(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api, "MODEL_PATH", tmp_path / "model.joblib")
    monkeypatch.setattr(api, "model", DummyPredictor([0.40, 0.35]))

    # 1. Score counterparty + set credit limit -> check dynamic policy thresholds & LGD.
    scored = client.post("/score", json=valid_application(counterparty_name="Trade Partner A")).json()
    cp_id = scored["counterparty_id"]
    client.put(f"/counterparties/{cp_id}/exposure", json={"current_exposure": 100_000.0, "limit_amount": 120_000.0})

    default_policy = client.get("/policy").json()
    assert default_policy["lgd"] == pytest.approx(0.45)

    assert (
        client.put(
            "/policy", json={"moderate_pd_threshold": 0.60, "high_pd_threshold": 0.40, "lgd": 0.50}
        ).status_code
        == 422
    )
    updated_policy = client.put(
        "/policy",
        json={"moderate_pd_threshold": 0.20, "high_pd_threshold": 0.35, "lgd": 0.60, "webhook_url": ""},
    )
    assert updated_policy.status_code == 200
    assert updated_policy.json()["lgd"] == pytest.approx(0.60)

    detail = client.get(f"/counterparties/{cp_id}").json()
    assert detail["expected_loss"] == pytest.approx(24_000.0)  # 0.40 * 100k * 0.60
    rescored = client.post("/score", json=valid_application(counterparty_id=cp_id)).json()
    assert rescored["risk_band"] == "high"  # 0.35 now crosses updated high cutoff 0.35

    # 2. Macro recession stress test simulation.
    stress_resp = client.post(
        "/reports/stress-test",
        json={"pd_multiplier": 2.0, "exposure_shock_pct": 25.0, "stressed_lgd": 0.70},
    )
    assert stress_resp.status_code == 200
    stress = stress_resp.json()
    assert stress["stressed"]["over_limit_count"] == 1  # 100k * 1.25 = 125k > 120k limit
    assert stress["stressed"]["total_expected_loss"] > stress["baseline"]["total_expected_loss"]
    assert stress["impacted_counterparties"][0]["counterparty_name"] == "Trade Partner A"

    # 3. BYO-CSV custom model training + single scoring + CSV batch + drift + delete.
    sample = client.get("/models/sample-csv").json()
    train_resp = client.post(
        "/models/train-csv",
        json={
            "display_name": "B2B Trade Credit Risk Model",
            "target_column": sample["target_column"],
            "csv_content": sample["csv_content"],
        },
    )
    assert train_resp.status_code == 200
    custom = train_resp.json()
    slug = custom["slug"]
    assert len(client.get("/models").json()["models"]) == 1

    single_custom = client.post(
        f"/models/{slug}/score",
        json={
            "counterparty_name": "Custom Account Alpha",
            "features": {
                "industry": "Construction",
                "annual_revenue_usd": 1200000.0,
                "credit_limit_usd": 150000.0,
                "current_ar_balance": 145000.0,
                "utilization_pct": 96.7,
                "avg_days_past_due": 42,
                "overdue_invoices_90d": 3,
                "payment_disputes_12m": 2,
                "tenure_months": 8,
            },
        },
    )
    assert single_custom.status_code == 200
    assert len(single_custom.json()["top_drivers"]) > 0
    assert single_custom.json()["model_version"].startswith(f"custom:{slug}:")

    csv_lines = sample["csv_content"].strip().splitlines()[:7]
    csv_custom = client.post(f"/models/{slug}/score-csv", json={"csv_content": "\n".join(csv_lines)})
    assert csv_custom.status_code == 200
    assert csv_custom.json()["scored_count"] == 6
    assert "default_probability" in csv_custom.json()["csv_output"]

    custom_drift = client.get(f"/monitoring/drift?dataset=custom:{slug}")
    assert custom_drift.status_code == 200
    assert custom_drift.json()["sample_size"] == 7
    assert custom_drift.json()["baseline_available"] is True

    # 4. Executive Brief HTML export.
    brief = client.get("/reports/executive-brief")
    assert brief.status_code == 200
    assert "text/html" in brief.headers["content-type"]
    assert "Trade Partner A" in brief.text

    assert client.delete(f"/models/{slug}").json()["deleted"] is True
    assert client.get(f"/models/{slug}").status_code == 404


def test_watchlist_onboarding_portfolio_csv_webhook_and_demo_reset(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Create single counterparty + limit and import bulk watchlist CSV (with 1 invalid row).
    created = client.post(
        "/counterparties",
        json={"name": "Vanguard Exports", "limit_amount": 200_000.0, "current_exposure": 250_000.0},
    )
    assert created.status_code == 200
    assert created.json()["over_limit"] is True

    sample_wl = client.get("/counterparties/sample-csv").json()["csv_content"]
    mixed_wl = sample_wl + "\n,100000,5000,Missing name should fail\nBad Limit Corp,-50,100,Negative limit\n"
    imported = client.post("/counterparties/import-csv", json={"csv_content": mixed_wl})
    assert imported.status_code == 200
    assert imported.json()["imported_count"] == 4
    assert imported.json()["error_count"] == 2

    # 2. Portfolio CSV export contains newly imported accounts.
    csv_export = client.get("/reports/portfolio.csv")
    assert csv_export.status_code == 200
    assert "text/csv" in csv_export.headers["content-type"]
    assert "Vanguard Exports" in csv_export.text
    assert "Pacific Semicon Supply" in csv_export.text

    # 3. Dry-run webhook preview logs cleanly; SSRF internal targets return 422; mocked HTTPS succeeds.
    preview = client.post("/alerts/dispatch", json={"dry_run": True})
    assert preview.status_code == 200
    assert preview.json()["status"] == "preview"
    assert preview.json()["alert_count"] >= 2

    for unsafe_url in ("http://127.0.0.1:8000/hook", "http://169.254.169.254/latest", "ftp://example.com/a"):
        blocked = client.post("/alerts/dispatch", json={"webhook_url": unsafe_url, "dry_run": False})
        assert blocked.status_code == 422

    class DummyHttpResponse:
        status_code = 200
        text = "ok"

    monkeypatch.setattr(api.httpx, "post", lambda url, json, timeout: DummyHttpResponse())
    sent = client.post(
        "/alerts/dispatch", json={"webhook_url": "https://hooks.example.com/credit-alerts", "dry_run": False}
    )
    assert sent.status_code == 200
    assert sent.json()["status"] == "sent"
    assert client.get("/alerts/dispatches").json()["count"] == 2

    # 4. Sandbox reset restores exactly 10 seeded counterparties.
    reset_resp = client.post("/demo/reset")
    assert reset_resp.status_code == 200
    assert reset_resp.json() == {"reset": True, "counterparties_seeded": 10}
    assert client.get("/counterparties").json()["count"] == 10


def test_custom_train_limits_rate_guard_and_auto_train_hook(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api, "MODEL_PATH", tmp_path / "model.joblib")
    api._TRAIN_RATE_WINDOW.clear()

    # 1. Payload byte limit returns 413.
    monkeypatch.setattr(api, "MAX_CUSTOM_CSV_BYTES", 60)
    oversize = client.post(
        "/models/train-csv",
        json={"display_name": "Big", "target_column": "y", "csv_content": "a,b,y\n" + "1,2,0\n" * 20},
    )
    assert oversize.status_code == 413

    # 2. Row count limit returns 422.
    monkeypatch.setattr(api, "MAX_CUSTOM_CSV_BYTES", 2 * 1024 * 1024)
    monkeypatch.setattr(api, "MAX_CUSTOM_CSV_ROWS", 10)
    too_many_rows = client.post(
        "/models/train-csv",
        json={"display_name": "Many", "target_column": "y", "csv_content": "a,b,y\n" + "1,2,0\n" * 15},
    )
    assert too_many_rows.status_code == 422

    # 3. Sliding-window rate limit returns 429 on 2nd rapid request when limit=1.
    monkeypatch.setenv("MAX_TRAIN_REQUESTS_PER_MINUTE", "1")
    api._TRAIN_RATE_WINDOW.clear()
    short_csv = "a,b,y\n" + "1,2,0\n" * 4
    first = client.post(
        "/models/train-csv",
        json={"display_name": "Rate Test", "target_column": "y", "csv_content": short_csv},
    )
    assert first.status_code == 422  # Passes rate limiter & Pydantic, fails >= 20 rows check
    second = client.post(
        "/models/train-csv",
        json={"display_name": "Rate Test", "target_column": "y", "csv_content": short_csv},
    )
    assert second.status_code == 429

    # 4. Verify _bootstrap_default_model hot-loads api.model safely.
    import joblib
    import src.train as train_mod

    monkeypatch.setenv("MAX_TRAIN_REQUESTS_PER_MINUTE", "10")
    api._TRAIN_RATE_WINDOW.clear()

    def fake_train(output_dir: str | None = None, dataset: str = "german") -> None:
        Path(output_dir or tmp_path).mkdir(parents=True, exist_ok=True)
        joblib.dump(DummyPredictor([0.33]), Path(output_dir or tmp_path) / "credit_risk_pipeline.joblib")

    monkeypatch.setattr(train_mod, "main", fake_train)
    monkeypatch.setattr(api, "MODEL_PATH", tmp_path / "auto" / "credit_risk_pipeline.joblib")
    monkeypatch.setattr(api, "model", None)
    api._bootstrap_default_model()
    assert api.model is not None
