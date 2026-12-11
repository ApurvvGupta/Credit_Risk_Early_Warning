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
    model_version TEXT NOT NULL DEFAULT 'german:random_forest',
    decision TEXT NOT NULL DEFAULT 'review',
    scored_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (counterparty_id) REFERENCES counterparties(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS credit_limits (
    counterparty_id INTEGER PRIMARY KEY,
    limit_amount REAL NOT NULL CHECK (limit_amount >= 0.0),
    current_exposure REAL NOT NULL DEFAULT 0.0 CHECK (current_exposure >= 0.0),
    FOREIGN KEY (counterparty_id) REFERENCES counterparties(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS exposure_audit_log (
    id INTEGER PRIMARY KEY,
    counterparty_id INTEGER NOT NULL,
    action TEXT NOT NULL,
    previous_limit REAL,
    new_limit REAL,
    previous_exposure REAL,
    new_exposure REAL,
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (counterparty_id) REFERENCES counterparties(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS scored_feature_logs (
    id INTEGER PRIMARY KEY,
    dataset TEXT NOT NULL,
    counterparty_id INTEGER,
    features_json TEXT NOT NULL,
    default_probability REAL NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (counterparty_id) REFERENCES counterparties(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS policy_settings (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    moderate_pd_threshold REAL NOT NULL DEFAULT 0.25 CHECK (moderate_pd_threshold > 0.0 AND moderate_pd_threshold < 1.0),
    high_pd_threshold REAL NOT NULL DEFAULT 0.50 CHECK (high_pd_threshold > 0.0 AND high_pd_threshold < 1.0),
    lgd REAL NOT NULL DEFAULT 0.45 CHECK (lgd > 0.0 AND lgd <= 1.0),
    webhook_url TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS custom_models (
    id INTEGER PRIMARY KEY,
    slug TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL,
    target_column TEXT NOT NULL,
    feature_schema_json TEXT NOT NULL,
    selected_model TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    artifact_dir TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS alert_dispatches (
    id INTEGER PRIMARY KEY,
    webhook_url TEXT NOT NULL,
    alert_count INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL,
    http_status INTEGER,
    response_snippet TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_credit_scores_counterparty_scored_at
    ON credit_scores (counterparty_id, scored_at);

CREATE INDEX IF NOT EXISTS idx_exposure_audit_counterparty_created_at
    ON exposure_audit_log (counterparty_id, created_at);

CREATE INDEX IF NOT EXISTS idx_scored_feature_logs_dataset_created_at
    ON scored_feature_logs (dataset, created_at);
