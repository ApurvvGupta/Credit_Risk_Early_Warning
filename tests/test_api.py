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
