PRAGMA foreign_keys = ON;

INSERT OR IGNORE INTO counterparties (name) VALUES
    ('Apex Manufacturing Ltd'),
    ('Beacon Retail Group'),
    ('Crestline Logistics Inc'),
    ('Delta Precision Engineering'),
    ('Evergreen Agri Supply'),
    ('Frontier Tech Solutions'),
    ('Granite Construction Co'),
    ('Harbor Marine Exports'),
    ('Ironwood Metals Corp'),
    ('Keystone Energy Partners');

INSERT OR IGNORE INTO credit_limits (counterparty_id, limit_amount, current_exposure)
SELECT c.id, v.limit_amount, v.current_exposure
FROM (
    SELECT 'Apex Manufacturing Ltd' AS name, 250000.0 AS limit_amount, 120000.0 AS current_exposure
    UNION ALL SELECT 'Beacon Retail Group', 150000.0, 95000.0
    UNION ALL SELECT 'Crestline Logistics Inc', 300000.0, 180000.0
    UNION ALL SELECT 'Delta Precision Engineering', 200000.0, 45000.0
    UNION ALL SELECT 'Evergreen Agri Supply', 100000.0, 82000.0
    UNION ALL SELECT 'Frontier Tech Solutions', 500000.0, 310000.0
    UNION ALL SELECT 'Granite Construction Co', 175000.0, 190000.0
    UNION ALL SELECT 'Harbor Marine Exports', 225000.0, 110000.0
    UNION ALL SELECT 'Ironwood Metals Corp', 400000.0, 260000.0
    UNION ALL SELECT 'Keystone Energy Partners', 350000.0, 140000.0
) AS v
JOIN counterparties c ON c.name = v.name;
