from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

import src.api as api
from src.db import (
    create_counterparty,
    ensure_db_initialized,
    get_alert_dispatches,
    get_alerts,
    get_counterparty_detail,
    get_latest_score,
    get_portfolio_summary,
    get_risk_ranking,
    init_db,
    record_alert_dispatch,
    record_credit_score,
    seed_db,
    set_credit_limit,
    update_policy_settings,
)

LIVE_POSTGRES_URL = os.getenv("LIVE_POSTGRES_URL", "").strip()

pytestmark = pytest.mark.skipif(
    not LIVE_POSTGRES_URL,
    reason="LIVE_POSTGRES_URL not set; PostgreSQL integration tests run in Postgres CI / staging.",
)


def test_postgres_live_schema_seed_window_queries_and_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", LIVE_POSTGRES_URL)
    monkeypatch.delenv("DB_PATH", raising=False)

    init_db()
    ensure_db_initialized()
    seed_db()

    cp = create_counterparty("Postgres Live Corp")
    set_credit_limit(cp["id"], limit_amount=150_000.0, current_exposure=180_000.0, note="PG integration")
    score = record_credit_score(
        cp["id"],
        default_probability=0.64,
        risk_band="high",
        model_version="german:random_forest",
        decision="decline",
    )
    assert score["default_probability"] == pytest.approx(0.64)

    latest = get_latest_score(cp["id"])
    assert latest is not None
    assert latest["score_id"] == score["id"]

    rankings = get_risk_ranking()
    assert any(r["counterparty_id"] == cp["id"] for r in rankings)

    summary = get_portfolio_summary()
    assert any(row["risk_band"] == "high" for row in summary)

    alerts = get_alerts()
    matched = next(a for a in alerts if a["counterparty_id"] == cp["id"])
    assert "high_risk" in matched["reason"]
    assert "limit_breach" in matched["reason"]

    detail = get_counterparty_detail(cp["id"])
    assert detail is not None
    assert detail["expected_loss"] == pytest.approx(0.64 * 180_000.0 * 0.45, abs=0.05)

    policy = update_policy_settings(0.25, 0.50, 0.45, webhook_url="")
    assert policy["lgd"] == pytest.approx(0.45)

    dispatch = record_alert_dispatch("preview://pg", len(alerts), {"ok": True}, "preview")
    assert dispatch["id"] > 0
    assert len(get_alert_dispatches()) >= 1

    with TestClient(api.app) as client:
        assert client.get("/counterparties").status_code == 200
        assert client.get("/reports/portfolio-summary").status_code == 200
        assert client.post("/reports/stress-test", json={"pd_multiplier": 1.5}).status_code == 200
