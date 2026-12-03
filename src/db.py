"""SQLite database connection handling, schema initialization, and query helpers."""
from __future__ import annotations

import argparse
import functools
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("data/credit_risk.db")
REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "db" / "schema.sql"
SEED_PATH = REPO_ROOT / "db" / "seed.sql"
QUERIES_PATH = REPO_ROOT / "db" / "queries.sql"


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


def get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with Row mapping, foreign keys, and WAL concurrency."""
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
def db_session(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Provide a transactional SQLite session that commits or rolls back and always closes."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path | None = None) -> Path:
    """Apply db/schema.sql to the target SQLite database and return its path."""
    resolved = get_db_path(db_path)
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    with db_session(resolved) as conn:
        conn.executescript(schema_sql)
        # Re-assert foreign keys after executescript() completes.
        conn.execute("PRAGMA foreign_keys = ON;")
    return resolved


def ensure_db_initialized(db_path: str | Path | None = None) -> Path:
    """Initialize the schema if the counterparties table does not yet exist."""
    resolved = get_db_path(db_path)
    with db_session(resolved) as conn:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='counterparties'"
        ).fetchone()
    if exists is None:
        return init_db(resolved)
    return resolved


def seed_db(db_path: str | Path | None = None) -> Path:
    """Initialize schema if needed and load sample counterparties and credit limits."""
    resolved = init_db(db_path)
    seed_sql = SEED_PATH.read_text(encoding="utf-8")
    with db_session(resolved) as conn:
        conn.executescript(seed_sql)
        conn.execute("PRAGMA foreign_keys = ON;")
    return resolved


def create_counterparty(name: str, db_path: str | Path | None = None) -> dict[str, Any]:
    """Insert a new counterparty and return the created row as a dictionary."""
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Counterparty name must not be empty.")
    with db_session(db_path) as conn:
        cursor = conn.execute(
            "INSERT INTO counterparties (name) VALUES (?)",
            (clean_name,),
        )
        row = conn.execute(
            "SELECT id, name, created_at FROM counterparties WHERE id = ?",
            (cursor.lastrowid,),
        ).fetchone()
    return dict(row)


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
    return dict(row)


def get_counterparty(counterparty_id: int, db_path: str | Path | None = None) -> dict[str, Any] | None:
    """Return a single counterparty by id, or None if not found."""
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT id, name, created_at FROM counterparties WHERE id = ?",
            (counterparty_id,),
        ).fetchone()
    return dict(row) if row is not None else None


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
    return [dict(row) for row in rows]


def set_credit_limit(
    counterparty_id: int,
    limit_amount: float,
    current_exposure: float = 0.0,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Insert or update a counterparty's credit limit and current exposure."""
    with db_session(db_path) as conn:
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
        row = conn.execute(
            "SELECT counterparty_id, limit_amount, current_exposure FROM credit_limits WHERE counterparty_id = ?",
            (counterparty_id,),
        ).fetchone()
    return dict(row)


def get_credit_limit(counterparty_id: int, db_path: str | Path | None = None) -> dict[str, Any] | None:
    """Return the credit limit record for a counterparty, or None if unset."""
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT counterparty_id, limit_amount, current_exposure FROM credit_limits WHERE counterparty_id = ?",
            (counterparty_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def record_credit_score(
    counterparty_id: int,
    default_probability: float,
    risk_band: str,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Persist a credit score row for an existing counterparty and return the inserted record."""
    with db_session(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO credit_scores (counterparty_id, default_probability, risk_band)
            VALUES (?, ?, ?)
            """,
            (counterparty_id, default_probability, risk_band),
        )
        row = conn.execute(
            """
            SELECT id, counterparty_id, default_probability, risk_band, scored_at
            FROM credit_scores
            WHERE id = ?
            """,
            (cursor.lastrowid,),
        ).fetchone()
    return dict(row)


def get_latest_score(
    counterparty_id: int, db_path: str | Path | None = None
) -> dict[str, Any] | None:
    """Return the latest credit score row for a counterparty using db/queries.sql."""
    base_query = load_queries()["latest_scores_per_counterparty"]
    with db_session(db_path) as conn:
        row = conn.execute(
            f"SELECT * FROM ({base_query}) WHERE counterparty_id = ?",
            (counterparty_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def get_risk_ranking(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Return counterparties ranked by latest default probability descending."""
    query = load_queries()["risk_ranking"]
    with db_session(db_path) as conn:
        rows = conn.execute(query).fetchall()
    return [dict(row) for row in rows]


def get_portfolio_summary(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Return counterparty count and average default probability grouped by risk band."""
    query = load_queries()["portfolio_summary"]
    with db_session(db_path) as conn:
        rows = conn.execute(query).fetchall()
    return [dict(row) for row in rows]


def update_counterparty_exposure(
    counterparty_id: int,
    current_exposure: float,
    limit_amount: float | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Update current_exposure (and optionally limit_amount) for a counterparty."""
    if limit_amount is not None:
        return set_credit_limit(counterparty_id, limit_amount, current_exposure, db_path=db_path)
    with db_session(db_path) as conn:
        cursor = conn.execute(
            "UPDATE credit_limits SET current_exposure = ? WHERE counterparty_id = ?",
            (current_exposure, counterparty_id),
        )
        if cursor.rowcount == 0:
            return None
        row = conn.execute(
            "SELECT counterparty_id, limit_amount, current_exposure FROM credit_limits WHERE counterparty_id = ?",
            (counterparty_id,),
        ).fetchone()
    return dict(row)


def get_alerts(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Return counterparties flagged for high risk band or credit limit breach."""
    query = load_queries()["alerts"]
    with db_session(db_path) as conn:
        rows = conn.execute(query).fetchall()
    return [dict(row) for row in rows]


def list_counterparties_overview(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Return all counterparties with credit limits and latest score (if scored)."""
    latest_query = load_queries()["latest_scores_per_counterparty"]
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
                ls.scored_at
            FROM counterparties c
            LEFT JOIN credit_limits cl ON cl.counterparty_id = c.id
            LEFT JOIN ({latest_query}) ls ON ls.counterparty_id = c.id
            ORDER BY c.id ASC
            """
        ).fetchall()
    result: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["over_limit"] = bool(item["over_limit"])
        result.append(item)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Initialize and optionally seed the SQLite database.")
    parser.add_argument("--db-path", default=None, help="Override DB_PATH (default: data/credit_risk.db)")
    parser.add_argument("--seed", action="store_true", help="Also load sample data from db/seed.sql")
    args = parser.parse_args()

    target = seed_db(args.db_path) if args.seed else init_db(args.db_path)
    rows = list_counterparties(target)
    print(f"Database ready at {target} ({len(rows)} counterparties)")
    for item in rows:
        print(
            f"  [{item['id']}] {item['name']} | limit={item['limit_amount']} | exposure={item['current_exposure']}"
        )
