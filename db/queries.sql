-- Reporting queries for the Credit Risk Early Warning System

-- name: latest_scores_per_counterparty
WITH ranked_scores AS (
    SELECT
        c.id AS counterparty_id,
        c.name AS counterparty_name,
        cs.id AS score_id,
        cs.default_probability,
        cs.risk_band,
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
    ROUND(AVG(default_probability), 4) AS average_probability
FROM latest_scores
WHERE rn = 1
GROUP BY risk_band
ORDER BY CASE risk_band
    WHEN 'high' THEN 1
    WHEN 'moderate' THEN 2
    ELSE 3
END;
