PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS counterparties (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS credit_scores (
    id INTEGER PRIMARY KEY,
    counterparty_id INTEGER NOT NULL,
    default_probability REAL NOT NULL CHECK (default_probability >= 0.0 AND default_probability <= 1.0),
    risk_band TEXT NOT NULL CHECK (risk_band IN ('low', 'moderate', 'high')),
    scored_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (counterparty_id) REFERENCES counterparties(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS credit_limits (
    counterparty_id INTEGER PRIMARY KEY,
    limit_amount REAL NOT NULL CHECK (limit_amount >= 0.0),
    current_exposure REAL NOT NULL DEFAULT 0.0 CHECK (current_exposure >= 0.0),
    FOREIGN KEY (counterparty_id) REFERENCES counterparties(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_credit_scores_counterparty_scored_at
    ON credit_scores (counterparty_id, scored_at);
