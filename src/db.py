"""Database abstraction (SQLite local WAL + PostgreSQL via DATABASE_URL), migrations, and queries."""
from __future__ import annotations

import argparse
import functools
import json
import os
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("data/credit_risk.db")
DEFAULT_LGD = 0.45  # Standard Basel II foundation LGD assumption for senior unsecured exposure.
DEFAULT_MODERATE_THRESHOLD = 0.25
DEFAULT_HIGH_THRESHOLD = 0.50
REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "db" / "schema.sql"
POSTGRES_SCHEMA_PATH = REPO_ROOT / "db" / "schema_postgres.sql"
SEED_PATH = REPO_ROOT / "db" / "seed.sql"
QUERIES_PATH = REPO_ROOT / "db" / "queries.sql"

DEMO_PORTFOLIO_SEEDS: tuple[tuple[str, float, float], ...] = (
    ("Apex Manufacturing Ltd", 250000.0, 120000.0),
    ("Beacon Retail Group", 150000.0, 95000.0),
    ("Crestline Logistics Inc", 300000.0, 180000.0),
    ("Delta Precision Engineering", 200000.0, 45000.0),
    ("Evergreen Agri Supply", 100000.0, 82000.0),
    ("Frontier Tech Solutions", 500000.0, 310000.0),
    ("Granite Construction Co", 175000.0, 190000.0),
    ("Harbor Marine Exports", 225000.0, 110000.0),
    ("Ironwood Metals Corp", 400000.0, 260000.0),
    ("Keystone Energy Partners", 350000.0, 140000.0),
)


def compute_expected_loss(
    default_probability: float | None,
    current_exposure: float | None,
    lgd: float = DEFAULT_LGD,
) -> float | None:
    """Compute dollar Expected Loss (EL = PD * EAD * LGD)."""
    if default_probability is None or current_exposure is None:
        return None
    return round(float(default_probability) * float(current_exposure) * lgd, 2)


def get_database_url() -> str | None:
    """Return normalized PostgreSQL DSN from DATABASE_URL if configured, else None."""
    raw = os.getenv("DATABASE_URL", "").strip()
    if not raw:
        return None
    if raw.startswith("postgres://"):
        raw = "postgresql://" + raw[len("postgres://") :]
    if raw.startswith("postgresql://") or raw.startswith("postgresql+"):
        return raw
    return None


def translate_sql_for_postgres(sql: str) -> str:
    """Convert SQLite '?' positional parameters outside string literals to psycopg '%s'."""
    out: list[str] = []
    in_single_quote = False
    i = 0
    while i < len(sql):
        ch = sql[i]
        if ch == "'":
            out.append(ch)
            if in_single_quote and i + 1 < len(sql) and sql[i + 1] == "'":
                out.append("'")
                i += 2
                continue
            in_single_quote = not in_single_quote
        elif ch == "?" and not in_single_quote:
            out.append("%s")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def _normalize_scalar(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    return value


def _normalize_row(row: Any) -> dict[str, Any]:
    return {k: _normalize_scalar(v) for k, v in dict(row).items()}


class _PostgresConnectionWrapper:
    """Thin psycopg connection adapter matching sqlite3.Connection helpers used in src/db.py."""

    is_postgres = True

    def __init__(self, conn: Any) -> None:
        self._conn = conn

    def execute(self, sql: str, params: Sequence[Any] = ()) -> Any:
        pg_sql = translate_sql_for_postgres(sql)
        return self._conn.execute(pg_sql, tuple(params))

    def executescript(self, script: str) -> None:
        for stmt in script.split(";"):
            clean = stmt.strip()
            if clean:
                self._conn.execute(clean)

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()

    def close(self) -> None:
        self._conn.close()


def _is_postgres_conn(conn: Any) -> bool:
    return bool(getattr(conn, "is_postgres", False))


def _insert_returning_id(conn: Any, sql_insert: str, params: Sequence[Any]) -> int:
    if _is_postgres_conn(conn):
        row = conn.execute(f"{sql_insert.rstrip(';')} RETURNING id", params).fetchone()
        return int(row["id"])
    cursor = conn.execute(sql_insert, params)
    return int(cursor.lastrowid)


@functools.lru_cache(maxsize=1)
def load_queries(path: Path = QUERIES_PATH) -> dict[str, str]:
    """Load named SQL queries demarcated by '-- name: <key>' from db/queries.sql."""
    queries: dict[str, str] = {}
    current_name: str | None = None
    buffer: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("-- name:"):
            if current_name is not None:
                queries[current_name] = "\n".join(buffer).strip().rstrip(";")
            current_name = line.split(":", 1)[1].strip()
            buffer = []
        elif current_name is not None:
            buffer.append(line)
    if current_name is not None:
        queries[current_name] = "\n".join(buffer).strip().rstrip(";")
    return queries


def get_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve the SQLite database path from an explicit argument or DB_PATH env var."""
    if db_path is not None:
        return Path(db_path)
    return Path(os.getenv("DB_PATH", str(DEFAULT_DB_PATH)))


def get_connection(db_path: str | Path | None = None) -> Any:
    """Open a PostgreSQL (if DATABASE_URL is set & db_path omitted) or WAL SQLite connection."""
    dsn = None if db_path is not None else get_database_url()
    if dsn is not None:
        import psycopg
        from psycopg.rows import dict_row

        conn = psycopg.connect(dsn, row_factory=dict_row)
        return _PostgresConnectionWrapper(conn)

    resolved = get_db_path(db_path)
    is_memory = str(resolved) == ":memory:"
    if not is_memory:
        resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(resolved, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    if not is_memory:
        conn.execute("PRAGMA journal_mode = WAL;")
    return conn


@contextmanager
def db_session(db_path: str | Path | None = None) -> Iterator[Any]:
    """Provide a transactional DB session that commits or rolls back and always closes."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _apply_migrations(conn: Any) -> None:
    """Idempotently apply base schema and upgrade existing tables across SQLite and PostgreSQL."""
    if _is_postgres_conn(conn):
        conn.executescript(POSTGRES_SCHEMA_PATH.read_text(encoding="utf-8"))
        score_cols = {
            row["column_name"]
            for row in conn.execute(
                "SELECT column_name FROM information_schema.columns WHERE table_schema = 'public' AND table_name = 'credit_scores'"
            ).fetchall()
        }
        if "model_version" not in score_cols:
            conn.execute(
                "ALTER TABLE credit_scores ADD COLUMN IF NOT EXISTS model_version TEXT NOT NULL DEFAULT 'german:random_forest'"
            )
        if "decision" not in score_cols:
            conn.execute(
                "ALTER TABLE credit_scores ADD COLUMN IF NOT EXISTS decision TEXT NOT NULL DEFAULT 'review'"
            )
        conn.execute(
            """
            INSERT INTO policy_settings (id, moderate_pd_threshold, high_pd_threshold, lgd, webhook_url)
            VALUES (1, ?, ?, ?, '')
            ON CONFLICT (id) DO NOTHING
            """,
            (DEFAULT_MODERATE_THRESHOLD, DEFAULT_HIGH_THRESHOLD, DEFAULT_LGD),
        )
        return

    score_cols = {row["name"] for row in conn.execute("PRAGMA table_info(credit_scores)").fetchall()}
    if score_cols:
        if "model_version" not in score_cols:
            conn.execute(
                "ALTER TABLE credit_scores ADD COLUMN model_version TEXT NOT NULL DEFAULT 'german:random_forest'"
            )
        if "decision" not in score_cols:
            conn.execute(
                "ALTER TABLE credit_scores ADD COLUMN decision TEXT NOT NULL DEFAULT 'review'"
            )
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    conn.execute(
        """
        INSERT OR IGNORE INTO policy_settings (id, moderate_pd_threshold, high_pd_threshold, lgd, webhook_url)
        VALUES (1, ?, ?, ?, '')
        """,
        (DEFAULT_MODERATE_THRESHOLD, DEFAULT_HIGH_THRESHOLD, DEFAULT_LGD),
    )
    conn.execute("PRAGMA foreign_keys = ON;")


def init_db(db_path: str | Path | None = None) -> Path | str:
    """Apply schema migrations to SQLite (Path) or PostgreSQL (DATABASE_URL)."""
    dsn = None if db_path is not None else get_database_url()
    with db_session(db_path) as conn:
        _apply_migrations(conn)
    return dsn if dsn is not None else get_db_path(db_path)


def ensure_db_initialized(db_path: str | Path | None = None) -> Path | str:
    """Initialize or migrate the schema cleanly before serving requests."""
    dsn = None if db_path is not None else get_database_url()
    with db_session(db_path) as conn:
        if _is_postgres_conn(conn):
            tables = {
                row["table_name"]
                for row in conn.execute(
                    "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
                ).fetchall()
            }
            score_cols = {
                row["column_name"]
                for row in conn.execute(
                    "SELECT column_name FROM information_schema.columns WHERE table_schema = 'public' AND table_name = 'credit_scores'"
                ).fetchall()
            }
        else:
            tables = {
                row[0]
                for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            score_cols = {row["name"] for row in conn.execute("PRAGMA table_info(credit_scores)").fetchall()}

        required_tables = {
            "counterparties",
            "credit_scores",
            "credit_limits",
            "exposure_audit_log",
            "scored_feature_logs",
            "policy_settings",
            "custom_models",
            "alert_dispatches",
        }
        needs_upgrade = not required_tables.issubset(tables) or not {"model_version", "decision"}.issubset(score_cols)
        if needs_upgrade:
            _apply_migrations(conn)
    return dsn if dsn is not None else get_db_path(db_path)


def seed_db(db_path: str | Path | None = None) -> Path | str:
    """Initialize schema if needed and load sample counterparties and credit limits."""
    target = init_db(db_path)
    with db_session(db_path) as conn:
        if _is_postgres_conn(conn):
            for name, limit_amt, exp_amt in DEMO_PORTFOLIO_SEEDS:
                conn.execute(
                    "INSERT INTO counterparties (name) VALUES (?) ON CONFLICT (name) DO NOTHING",
                    (name,),
                )
                cp = conn.execute("SELECT id FROM counterparties WHERE name = ?", (name,)).fetchone()
                conn.execute(
                    """
                    INSERT INTO credit_limits (counterparty_id, limit_amount, current_exposure)
                    VALUES (?, ?, ?)
                    ON CONFLICT (counterparty_id) DO NOTHING
                    """,
                    (cp["id"], limit_amt, exp_amt),
                )
        else:
            conn.executescript(SEED_PATH.read_text(encoding="utf-8"))
            conn.execute("PRAGMA foreign_keys = ON;")
    return target


def seed_if_empty(db_path: str | Path | None = None) -> Path | str:
    """Seed sample counterparties only when the database has no counterparties yet."""
    target = init_db(db_path)
    with db_session(db_path) as conn:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM counterparties").fetchone()
        count = int(row["cnt"] if isinstance(row, dict) else row[0])
    if count == 0:
        return seed_db(db_path)
    return target


def reset_demo_portfolio(db_path: str | Path | None = None) -> int:
    """Restore the 10-counterparty seeded portfolio for live sandbox demonstrations."""
    init_db(db_path)
    with db_session(db_path) as conn:
        conn.execute("DELETE FROM exposure_audit_log")
        conn.execute("DELETE FROM credit_scores")
        conn.execute("DELETE FROM credit_limits")
        conn.execute("DELETE FROM counterparties")
    seed_db(db_path)
    return len(DEMO_PORTFOLIO_SEEDS)


def create_counterparty(name: str, db_path: str | Path | None = None) -> dict[str, Any]:
    """Insert a new counterparty and return the created row as a dictionary."""
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Counterparty name must not be empty.")
    with db_session(db_path) as conn:
        new_id = _insert_returning_id(
            conn,
            "INSERT INTO counterparties (name) VALUES (?)",
            (clean_name,),
        )
        row = conn.execute(
            "SELECT id, name, created_at FROM counterparties WHERE id = ?",
            (new_id,),
        ).fetchone()
    return _normalize_row(row)


def get_or_create_counterparty(name: str, db_path: str | Path | None = None) -> dict[str, Any]:
    """Fetch an existing counterparty by name or create one if it does not exist."""
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Counterparty name must not be empty.")
    with db_session(db_path) as conn:
        conn.execute(
            "INSERT INTO counterparties (name) VALUES (?) ON CONFLICT(name) DO NOTHING",
            (clean_name,),
        )
        row = conn.execute(
            "SELECT id, name, created_at FROM counterparties WHERE name = ?",
            (clean_name,),
        ).fetchone()
    return _normalize_row(row)


def get_counterparty(counterparty_id: int, db_path: str | Path | None = None) -> dict[str, Any] | None:
    """Return a single counterparty by id, or None if not found."""
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT id, name, created_at FROM counterparties WHERE id = ?",
            (counterparty_id,),
        ).fetchone()
    return _normalize_row(row) if row is not None else None


def list_counterparties(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Return all counterparties joined with their optional credit limits, ordered by id."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                c.id,
                c.name,
                c.created_at,
                cl.limit_amount,
                cl.current_exposure
            FROM counterparties c
            LEFT JOIN credit_limits cl ON cl.counterparty_id = c.id
            ORDER BY c.id
            """
        ).fetchall()
    return [_normalize_row(row) for row in rows]


def _insert_audit_entry(
    conn: Any,
    counterparty_id: int,
    action: str,
    previous_limit: float | None,
    new_limit: float | None,
    previous_exposure: float | None,
    new_exposure: float | None,
    note: str = "",
) -> None:
    conn.execute(
        """
        INSERT INTO exposure_audit_log (
            counterparty_id, action, previous_limit, new_limit,
            previous_exposure, new_exposure, note
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            counterparty_id,
            action,
            previous_limit,
            new_limit,
            previous_exposure,
            new_exposure,
            (note or "").strip(),
        ),
    )


def set_credit_limit(
    counterparty_id: int,
    limit_amount: float,
    current_exposure: float = 0.0,
    db_path: str | Path | None = None,
    note: str = "",
) -> dict[str, Any]:
    """Insert or update a counterparty's credit limit and current exposure with audit logging."""
    with db_session(db_path) as conn:
        prev = conn.execute(
            "SELECT limit_amount, current_exposure FROM credit_limits WHERE counterparty_id = ?",
            (counterparty_id,),
        ).fetchone()
        conn.execute(
            """
            INSERT INTO credit_limits (counterparty_id, limit_amount, current_exposure)
            VALUES (?, ?, ?)
            ON CONFLICT(counterparty_id) DO UPDATE SET
                limit_amount = excluded.limit_amount,
                current_exposure = excluded.current_exposure
            """,
            (counterparty_id, limit_amount, current_exposure),
        )
        _insert_audit_entry(
            conn,
            counterparty_id=counterparty_id,
            action="set_credit_limit" if prev is None else "update_limit_and_exposure",
            previous_limit=None if prev is None else float(prev["limit_amount"]),
            new_limit=float(limit_amount),
            previous_exposure=None if prev is None else float(prev["current_exposure"]),
            new_exposure=float(current_exposure),
            note=note,
        )
        row = conn.execute(
            "SELECT counterparty_id, limit_amount, current_exposure FROM credit_limits WHERE counterparty_id = ?",
            (counterparty_id,),
        ).fetchone()
    return _normalize_row(row)


def import_counterparties_watchlist(
    items: Sequence[dict[str, Any]],
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Upsert counterparties and credit limits in a single transaction."""
    imported: list[dict[str, Any]] = []
    with db_session(db_path) as conn:
        for item in items:
            name = str(item["counterparty_name"]).strip()
            limit_amt = float(item["limit_amount"])
            exposure_amt = float(item.get("current_exposure", 0.0))
            note = str(item.get("note", "Watchlist import")).strip()
            conn.execute(
                "INSERT INTO counterparties (name) VALUES (?) ON CONFLICT(name) DO NOTHING",
                (name,),
            )
            cp = conn.execute("SELECT id, name FROM counterparties WHERE name = ?", (name,)).fetchone()
            cp_id = int(cp["id"])
            prev = conn.execute(
                "SELECT limit_amount, current_exposure FROM credit_limits WHERE counterparty_id = ?",
                (cp_id,),
            ).fetchone()
            conn.execute(
                """
                INSERT INTO credit_limits (counterparty_id, limit_amount, current_exposure)
                VALUES (?, ?, ?)
                ON CONFLICT(counterparty_id) DO UPDATE SET
                    limit_amount = excluded.limit_amount,
                    current_exposure = excluded.current_exposure
                """,
                (cp_id, limit_amt, exposure_amt),
            )
            _insert_audit_entry(
                conn,
                counterparty_id=cp_id,
                action="watchlist_import",
                previous_limit=None if prev is None else float(prev["limit_amount"]),
                new_limit=limit_amt,
                previous_exposure=None if prev is None else float(prev["current_exposure"]),
                new_exposure=exposure_amt,
                note=note,
            )
            imported.append(
                {
                    "counterparty_id": cp_id,
                    "counterparty_name": str(cp["name"]),
                    "limit_amount": limit_amt,
                    "current_exposure": exposure_amt,
                    "over_limit": exposure_amt > limit_amt,
                }
            )
    return imported


def get_credit_limit(counterparty_id: int, db_path: str | Path | None = None) -> dict[str, Any] | None:
    """Return the credit limit record for a counterparty, or None if unset."""
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT counterparty_id, limit_amount, current_exposure FROM credit_limits WHERE counterparty_id = ?",
            (counterparty_id,),
        ).fetchone()
    return _normalize_row(row) if row is not None else None


def record_credit_score(
    counterparty_id: int,
    default_probability: float,
    risk_band: str,
    db_path: str | Path | None = None,
    model_version: str = "german:random_forest",
    decision: str = "review",
) -> dict[str, Any]:
    """Persist a credit score row for an existing counterparty and return the inserted record."""
    with db_session(db_path) as conn:
        new_id = _insert_returning_id(
            conn,
            """
            INSERT INTO credit_scores (
                counterparty_id, default_probability, risk_band, model_version, decision
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (counterparty_id, default_probability, risk_band, model_version, decision),
        )
        row = conn.execute(
            """
            SELECT id, counterparty_id, default_probability, risk_band, model_version, decision, scored_at
            FROM credit_scores
            WHERE id = ?
            """,
            (new_id,),
        ).fetchone()
    return _normalize_row(row)


def record_credit_scores_batch(
    items: Sequence[dict[str, Any]],
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Persist a batch of counterparties, credit scores, and feature telemetry in one transaction."""
    persisted: list[dict[str, Any]] = []
    with db_session(db_path) as conn:
        for item in items:
            name = str(item["counterparty_name"]).strip() or "Unassigned"
            conn.execute(
                "INSERT INTO counterparties (name) VALUES (?) ON CONFLICT(name) DO NOTHING",
                (name,),
            )
            cp_row = conn.execute(
                "SELECT id, name FROM counterparties WHERE name = ?",
                (name,),
            ).fetchone()
            cp_id = int(cp_row["id"])
            score_id = _insert_returning_id(
                conn,
                """
                INSERT INTO credit_scores (
                    counterparty_id, default_probability, risk_band, model_version, decision
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    cp_id,
                    float(item["default_probability"]),
                    str(item["risk_band"]),
                    str(item.get("model_version", "german:random_forest")),
                    str(item.get("decision", "review")),
                ),
            )
            if "features" in item and "dataset" in item:
                conn.execute(
                    """
                    INSERT INTO scored_feature_logs (
                        dataset, counterparty_id, features_json, default_probability
                    )
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        str(item["dataset"]),
                        cp_id,
                        json.dumps(item["features"], default=str),
                        float(item["default_probability"]),
                    ),
                )
            persisted.append(
                {
                    "score_id": score_id,
                    "counterparty_id": cp_id,
                    "counterparty_name": str(cp_row["name"]),
                    "default_probability": float(item["default_probability"]),
                    "risk_band": str(item["risk_band"]),
                    "model_version": str(item.get("model_version", "german:random_forest")),
                    "decision": str(item.get("decision", "review")),
                }
            )
    return persisted


def log_scored_features(
    dataset: str,
    features: dict[str, Any],
    default_probability: float,
    counterparty_id: int | None = None,
    db_path: str | Path | None = None,
) -> None:
    """Store live inference feature payload for ongoing PSI drift monitoring."""
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO scored_feature_logs (dataset, counterparty_id, features_json, default_probability)
            VALUES (?, ?, ?, ?)
            """,
            (dataset, counterparty_id, json.dumps(features, default=str), float(default_probability)),
        )


def get_recent_scored_features(
    dataset: str,
    limit: int = 250,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return recent logged live feature dictionaries for the target dataset."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT features_json
            FROM scored_feature_logs
            WHERE dataset = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (dataset, limit),
        ).fetchall()
    return [json.loads(row["features_json"]) for row in rows]


def get_latest_score(
    counterparty_id: int, db_path: str | Path | None = None
) -> dict[str, Any] | None:
    """Return the latest credit score row for a counterparty using db/queries.sql."""
    base_query = load_queries()["latest_scores_per_counterparty"]
    with db_session(db_path) as conn:
        row = conn.execute(
            f"SELECT * FROM ({base_query}) AS latest_scores_sub WHERE counterparty_id = ?",
            (counterparty_id,),
        ).fetchone()
    return _normalize_row(row) if row is not None else None


def get_risk_ranking(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Return counterparties ranked by latest default probability descending."""
    query = load_queries()["risk_ranking"]
    with db_session(db_path) as conn:
        rows = conn.execute(query).fetchall()
    return [_normalize_row(row) for row in rows]


def get_portfolio_summary(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Return counterparty count and average default probability grouped by risk band."""
    query = load_queries()["portfolio_summary"]
    with db_session(db_path) as conn:
        rows = conn.execute(query).fetchall()
    return [_normalize_row(row) for row in rows]


def update_counterparty_exposure(
    counterparty_id: int,
    current_exposure: float,
    limit_amount: float | None = None,
    db_path: str | Path | None = None,
    note: str = "",
) -> dict[str, Any] | None:
    """Update current_exposure (and optionally limit_amount) with audit history."""
    if limit_amount is not None:
        return set_credit_limit(
            counterparty_id,
            limit_amount,
            current_exposure,
            db_path=db_path,
            note=note,
        )
    with db_session(db_path) as conn:
        prev = conn.execute(
            "SELECT limit_amount, current_exposure FROM credit_limits WHERE counterparty_id = ?",
            (counterparty_id,),
        ).fetchone()
        if prev is None:
            return None
        conn.execute(
            "UPDATE credit_limits SET current_exposure = ? WHERE counterparty_id = ?",
            (current_exposure, counterparty_id),
        )
        _insert_audit_entry(
            conn,
            counterparty_id=counterparty_id,
            action="update_exposure",
            previous_limit=float(prev["limit_amount"]),
            new_limit=float(prev["limit_amount"]),
            previous_exposure=float(prev["current_exposure"]),
            new_exposure=float(current_exposure),
            note=note,
        )
        row = conn.execute(
            "SELECT counterparty_id, limit_amount, current_exposure FROM credit_limits WHERE counterparty_id = ?",
            (counterparty_id,),
        ).fetchone()
    return _normalize_row(row)


def get_alerts(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Return counterparties flagged for high risk band or credit limit breach."""
    query = load_queries()["alerts"]
    lgd = get_policy_settings(db_path)["lgd"]
    with db_session(db_path) as conn:
        rows = conn.execute(query).fetchall()
    items = []
    for row in rows:
        entry = _normalize_row(row)
        entry["expected_loss"] = compute_expected_loss(
            entry.get("default_probability"), entry.get("current_exposure"), lgd=lgd
        )
        items.append(entry)
    return items


def list_counterparties_overview(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Return all counterparties with credit limits, Expected Loss, and latest score."""
    latest_query = load_queries()["latest_scores_per_counterparty"]
    lgd = get_policy_settings(db_path)["lgd"]
    with db_session(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT
                c.id AS counterparty_id,
                c.name AS counterparty_name,
                c.created_at,
                cl.limit_amount,
                cl.current_exposure,
                CASE
                    WHEN cl.limit_amount IS NOT NULL AND cl.current_exposure > cl.limit_amount THEN 1
                    ELSE 0
                END AS over_limit,
                ls.score_id,
                ls.default_probability,
                ls.risk_band,
                ls.model_version,
                ls.decision,
                ls.scored_at
            FROM counterparties c
            LEFT JOIN credit_limits cl ON cl.counterparty_id = c.id
            LEFT JOIN ({latest_query}) AS ls ON ls.counterparty_id = c.id
            ORDER BY c.id ASC
            """
        ).fetchall()
    result: list[dict[str, Any]] = []
    for row in rows:
        item = _normalize_row(row)
        item["over_limit"] = bool(item["over_limit"])
        item["expected_loss"] = compute_expected_loss(
            item["default_probability"], item["current_exposure"], lgd=lgd
        )
        result.append(item)
    return result


def get_counterparty_detail(
    counterparty_id: int,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Return full counterparty risk profile: limits, Expected Loss, score history, and audit log."""
    lgd = get_policy_settings(db_path)["lgd"]
    with db_session(db_path) as conn:
        cp_row = conn.execute(
            """
            SELECT
                c.id AS counterparty_id,
                c.name AS counterparty_name,
                c.created_at,
                cl.limit_amount,
                cl.current_exposure
            FROM counterparties c
            LEFT JOIN credit_limits cl ON cl.counterparty_id = c.id
            WHERE c.id = ?
            """,
            (counterparty_id,),
        ).fetchone()
        if cp_row is None:
            return None
        history_rows = conn.execute(
            """
            SELECT id AS score_id, default_probability, risk_band, model_version, decision, scored_at
            FROM credit_scores
            WHERE counterparty_id = ?
            ORDER BY scored_at DESC, id DESC
            LIMIT 50
            """,
            (counterparty_id,),
        ).fetchall()
        audit_rows = conn.execute(
            """
            SELECT id, action, previous_limit, new_limit, previous_exposure, new_exposure, note, created_at
            FROM exposure_audit_log
            WHERE counterparty_id = ?
            ORDER BY id DESC
            LIMIT 30
            """,
            (counterparty_id,),
        ).fetchall()

    profile = _normalize_row(cp_row)
    history = [_normalize_row(r) for r in history_rows]
    latest = history[0] if history else None
    profile["over_limit"] = bool(
        profile["limit_amount"] is not None
        and profile["current_exposure"] is not None
        and profile["current_exposure"] > profile["limit_amount"]
    )
    profile["latest_score"] = latest
    profile["expected_loss"] = compute_expected_loss(
        latest["default_probability"] if latest else None,
        profile["current_exposure"],
        lgd=lgd,
    )
    profile["lgd_assumption"] = lgd
    profile["score_history"] = history
    profile["audit_log"] = [_normalize_row(r) for r in audit_rows]
    return profile


def get_policy_settings(db_path: str | Path | None = None) -> dict[str, Any]:
    """Return configured underwriting PD cutoffs and portfolio LGD assumption."""
    with db_session(db_path) as conn:
        row = conn.execute(
            """
            SELECT moderate_pd_threshold, high_pd_threshold, lgd, webhook_url, updated_at
            FROM policy_settings
            WHERE id = 1
            """
        ).fetchone()
    if row is None:
        return {
            "moderate_pd_threshold": DEFAULT_MODERATE_THRESHOLD,
            "high_pd_threshold": DEFAULT_HIGH_THRESHOLD,
            "lgd": DEFAULT_LGD,
            "webhook_url": "",
            "updated_at": None,
        }
    return _normalize_row(row)


def update_policy_settings(
    moderate_pd_threshold: float,
    high_pd_threshold: float,
    lgd: float,
    webhook_url: str = "",
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Update portfolio underwriting thresholds and LGD assumption."""
    if not (0.0 < moderate_pd_threshold < high_pd_threshold < 1.0):
        raise ValueError("Require 0 < moderate_pd_threshold < high_pd_threshold < 1.")
    if not (0.0 < lgd <= 1.0):
        raise ValueError("Require 0 < lgd <= 1.")
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO policy_settings (id, moderate_pd_threshold, high_pd_threshold, lgd, webhook_url, updated_at)
            VALUES (1, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(id) DO UPDATE SET
                moderate_pd_threshold = excluded.moderate_pd_threshold,
                high_pd_threshold = excluded.high_pd_threshold,
                lgd = excluded.lgd,
                webhook_url = excluded.webhook_url,
                updated_at = CURRENT_TIMESTAMP
            """,
            (moderate_pd_threshold, high_pd_threshold, lgd, webhook_url.strip()),
        )
    return get_policy_settings(db_path)


def save_custom_model(
    slug: str,
    display_name: str,
    target_column: str,
    feature_schema: list[dict[str, Any]],
    selected_model: str,
    metrics: dict[str, Any],
    artifact_dir: str,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Insert or update metadata for a user-trained custom credit risk model."""
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO custom_models (
                slug, display_name, target_column, feature_schema_json,
                selected_model, metrics_json, artifact_dir
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(slug) DO UPDATE SET
                display_name = excluded.display_name,
                target_column = excluded.target_column,
                feature_schema_json = excluded.feature_schema_json,
                selected_model = excluded.selected_model,
                metrics_json = excluded.metrics_json,
                artifact_dir = excluded.artifact_dir,
                created_at = CURRENT_TIMESTAMP
            """,
            (
                slug,
                display_name,
                target_column,
                json.dumps(feature_schema),
                selected_model,
                json.dumps(metrics),
                artifact_dir,
            ),
        )
    saved = get_custom_model(slug, db_path=db_path)
    assert saved is not None
    return saved


def _decode_custom_model_row(row: Any) -> dict[str, Any]:
    item = _normalize_row(row)
    item["feature_schema"] = json.loads(item.pop("feature_schema_json"))
    item["metrics"] = json.loads(item.pop("metrics_json"))
    return item


def list_custom_models(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Return all user-trained custom models ordered newest-first."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, slug, display_name, target_column, feature_schema_json,
                   selected_model, metrics_json, artifact_dir, created_at
            FROM custom_models
            ORDER BY id DESC
            """
        ).fetchall()
    return [_decode_custom_model_row(row) for row in rows]


def get_custom_model(slug: str, db_path: str | Path | None = None) -> dict[str, Any] | None:
    """Return a single registered custom model by slug, or None."""
    with db_session(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, slug, display_name, target_column, feature_schema_json,
                   selected_model, metrics_json, artifact_dir, created_at
            FROM custom_models
            WHERE slug = ?
            """,
            (slug,),
        ).fetchone()
    return _decode_custom_model_row(row) if row is not None else None


def delete_custom_model(slug: str, db_path: str | Path | None = None) -> bool:
    """Delete a custom model record by slug, returning True if a row was removed."""
    with db_session(db_path) as conn:
        cursor = conn.execute("DELETE FROM custom_models WHERE slug = ?", (slug,))
        return cursor.rowcount > 0


def record_alert_dispatch(
    webhook_url: str,
    alert_count: int,
    payload: dict[str, Any],
    status: str,
    http_status: int | None = None,
    response_snippet: str = "",
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Persist an alert webhook preview or outbound delivery attempt."""
    with db_session(db_path) as conn:
        new_id = _insert_returning_id(
            conn,
            """
            INSERT INTO alert_dispatches (
                webhook_url, alert_count, payload_json, status, http_status, response_snippet
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                webhook_url,
                alert_count,
                json.dumps(payload),
                status,
                http_status,
                response_snippet[:300],
            ),
        )
        row = conn.execute(
            """
            SELECT id, webhook_url, alert_count, payload_json, status, http_status, response_snippet, created_at
            FROM alert_dispatches
            WHERE id = ?
            """,
            (new_id,),
        ).fetchone()
    entry = _normalize_row(row)
    entry["payload"] = json.loads(entry.pop("payload_json"))
    return entry


def get_alert_dispatches(limit: int = 20, db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Return recent webhook alert dispatch logs newest-first."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, webhook_url, alert_count, payload_json, status, http_status, response_snippet, created_at
            FROM alert_dispatches
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    output: list[dict[str, Any]] = []
    for row in rows:
        item = _normalize_row(row)
        item["payload"] = json.loads(item.pop("payload_json"))
        output.append(item)
    return output


def get_audit_log(limit: int = 50, db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Return recent limit and exposure adjustment events across all counterparties."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                a.id,
                a.counterparty_id,
                c.name AS counterparty_name,
                a.action,
                a.previous_limit,
                a.new_limit,
                a.previous_exposure,
                a.new_exposure,
                a.note,
                a.created_at
            FROM exposure_audit_log a
            JOIN counterparties c ON c.id = a.counterparty_id
            ORDER BY a.id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [_normalize_row(row) for row in rows]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Initialize and optionally seed the database.")
    parser.add_argument("--db-path", default=None, help="Override DB_PATH (default: data/credit_risk.db)")
    parser.add_argument("--seed", action="store_true", help="Also load sample counterparties and limits")
    parser.add_argument(
        "--seed-if-empty",
        action="store_true",
        help="Seed sample counterparties only if the database is empty",
    )
    args = parser.parse_args()

    if args.seed:
        target = seed_db(args.db_path)
    elif args.seed_if_empty:
        target = seed_if_empty(args.db_path)
    else:
        target = init_db(args.db_path)
    rows = list_counterparties(target)
    print(f"Database ready at {target} ({len(rows)} counterparties)")
    for item in rows:
        print(
            f"  [{item['id']}] {item['name']} | limit={item['limit_amount']} | exposure={item['current_exposure']}"
        )
