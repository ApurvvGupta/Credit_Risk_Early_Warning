-- Reporting queries for the Credit Risk Early Warning System

-- name: latest_scores_per_counterparty
WITH ranked_scores AS (
    SELECT
        c.id AS counterparty_id,
        c.name AS counterparty_name,
        cs.id AS score_id,
        cs.default_probability,
        cs.risk_band,
        cs.model_version,
        cs.decision,
        cs.scored_at,
        ROW_NUMBER() OVER (
            PARTITION BY cs.counterparty_id
            ORDER BY cs.scored_at DESC, cs.id DESC
        ) AS rn
    FROM counterparties c
    JOIN credit_scores cs ON cs.counterparty_id = c.id
)
SELECT
    counterparty_id,
    counterparty_name,
    score_id,
    default_probability,
    risk_band,
    model_version,
    decision,
    scored_at
FROM ranked_scores
WHERE rn = 1
ORDER BY counterparty_id;

-- name: risk_ranking
WITH latest_scores AS (
    SELECT
        c.id AS counterparty_id,
        c.name AS counterparty_name,
        cs.id AS score_id,
        cs.default_probability,
        cs.risk_band,
        cs.model_version,
        cs.decision,
        cs.scored_at,
        ROW_NUMBER() OVER (
            PARTITION BY cs.counterparty_id
            ORDER BY cs.scored_at DESC, cs.id DESC
        ) AS rn
    FROM counterparties c
    JOIN credit_scores cs ON cs.counterparty_id = c.id
)
SELECT
    RANK() OVER (ORDER BY default_probability DESC) AS risk_rank,
    counterparty_id,
    counterparty_name,
    score_id,
    default_probability,
    risk_band,
    model_version,
    decision,
    scored_at
FROM latest_scores
WHERE rn = 1
ORDER BY risk_rank ASC, counterparty_id ASC;

-- name: portfolio_summary
WITH latest_scores AS (
    SELECT
        c.id AS counterparty_id,
        cs.default_probability,
        cs.risk_band,
        ROW_NUMBER() OVER (
            PARTITION BY cs.counterparty_id
            ORDER BY cs.scored_at DESC, cs.id DESC
        ) AS rn
    FROM counterparties c
    JOIN credit_scores cs ON cs.counterparty_id = c.id
)
SELECT
    risk_band,
    COUNT(*) AS count,
    ROUND(CAST(AVG(default_probability) AS NUMERIC), 4) AS average_probability
FROM latest_scores
WHERE rn = 1
GROUP BY risk_band
ORDER BY CASE risk_band
    WHEN 'high' THEN 1
    WHEN 'moderate' THEN 2
    ELSE 3
END;

-- name: alerts
WITH latest_scores AS (
    SELECT
        cs.counterparty_id,
        cs.id AS score_id,
        cs.default_probability,
        cs.risk_band,
        cs.model_version,
        cs.decision,
        cs.scored_at,
        ROW_NUMBER() OVER (
            PARTITION BY cs.counterparty_id
            ORDER BY cs.scored_at DESC, cs.id DESC
        ) AS rn
    FROM credit_scores cs
)
SELECT
    c.id AS counterparty_id,
    c.name AS counterparty_name,
    ls.score_id,
    ls.default_probability,
    ls.risk_band,
    ls.model_version,
    ls.decision,
    ls.scored_at,
    cl.limit_amount,
    cl.current_exposure,
    ROUND(CAST(COALESCE(ls.default_probability, 0.0) * COALESCE(cl.current_exposure, 0.0) * 0.45 AS NUMERIC), 2) AS expected_loss,
    CASE
        WHEN ls.risk_band = 'high'
            AND cl.limit_amount IS NOT NULL
            AND cl.current_exposure > cl.limit_amount
            THEN 'high_risk: latest risk band is high; limit_breach: current_exposure exceeds limit_amount'
        WHEN ls.risk_band = 'high'
            THEN 'high_risk: latest risk band is high'
        ELSE 'limit_breach: current_exposure exceeds limit_amount'
    END AS reason
FROM counterparties c
LEFT JOIN latest_scores ls
    ON ls.counterparty_id = c.id AND ls.rn = 1
LEFT JOIN credit_limits cl
    ON cl.counterparty_id = c.id
WHERE ls.risk_band = 'high'
   OR (cl.limit_amount IS NOT NULL AND cl.current_exposure > cl.limit_amount)
ORDER BY c.id ASC;
