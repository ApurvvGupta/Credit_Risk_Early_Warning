from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.db import REPO_ROOT, get_database_url, translate_sql_for_postgres


def _extract_table_names(sql_text: str) -> set[str]:
    return set(re.findall(r"CREATE TABLE IF NOT EXISTS\s+([a-zA-Z0-9_]+)", sql_text))


def test_schema_parity_between_sqlite_and_postgres() -> None:
    sqlite_sql = (REPO_ROOT / "db" / "schema.sql").read_text(encoding="utf-8")
    pg_sql = (REPO_ROOT / "db" / "schema_postgres.sql").read_text(encoding="utf-8")
    expected_tables = {
        "counterparties",
        "credit_scores",
        "credit_limits",
        "exposure_audit_log",
        "scored_feature_logs",
        "policy_settings",
        "custom_models",
        "alert_dispatches",
    }
    assert _extract_table_names(sqlite_sql) == expected_tables
    assert _extract_table_names(pg_sql) == expected_tables


def test_translate_sql_for_postgres_handles_literals_and_params() -> None:
    sql = "SELECT * FROM counterparties WHERE name = '?' AND id = ? AND score > ?"
    assert (
        translate_sql_for_postgres(sql)
        == "SELECT * FROM counterparties WHERE name = '?' AND id = %s AND score > %s"
    )


def test_database_url_normalization_and_render_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert get_database_url() is None

    monkeypatch.setenv("DATABASE_URL", "postgres://user:pass@db.example.com:5432/credit")
    assert get_database_url() == "postgresql://user:pass@db.example.com:5432/credit"

    render_yaml = (REPO_ROOT / "render.yaml").read_text(encoding="utf-8")
    assert "healthCheckPath: /health" in render_yaml
    assert "DATABASE_URL" in render_yaml
