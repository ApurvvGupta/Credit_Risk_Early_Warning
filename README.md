# Credit Risk Early Warning System

An end-to-end credit-risk scoring, portfolio monitoring, BYO-CSV Auto-ML, and early-warning platform combining calibrated scikit-learn / XGBoost / LightGBM pipelines (`1k` & `150k` loan benchmarks + custom CSV model training), a FastAPI service backed by dual **SQLite / PostgreSQL** persistence with SQL window-function analytics, Expected Loss ($EL = PD \times EAD \times LGD$) & macro stress-testing, live Population Stability Index (PSI) drift monitoring, SSRF-guarded Slack/webhook alerts, and a .NET 8 C# batch scoring client.

## What It Demonstrates

- **Multi-scale modeling & calibration:** Reproducible ingestion across **UCI German Credit** (`1,000` rows), **Give Me Some Credit** (`150,000` rows via `25k` chunked streaming & `float32` downcasting into `5.87 MB` RAM in `src/datasets.py`), plus **zero-code BYO-CSV Auto-ML** (`src/custom_models.py`). Benchmarks Logistic Regression, Random Forest, XGBoost, and LightGBM with Platt `sigmoid` calibration (`CalibratedClassifierCV`).
- **Credit-industry evaluation:** ROC-AUC, Gini coefficient, Kolmogorov-Smirnov (KS) separation, Brier score, Expected Calibration Error (ECE), 95% bootstrap confidence intervals, asymmetric cost-optimal thresholding ($C_{FN}=5, C_{FP}=1$), decile capture/lift, and subgroup fairness ROC-AUC (`src/evaluation.py`).
- **Explainability & underwriting decisions:** Global permutation importance, per-applicant baseline sensitivity explanations across German, GMSC (with missingness imputation), and arbitrary custom CSV models (`src/explain.py`), plus adverse-action policy recommendations.
- **Dual SQLite / PostgreSQL persistence & auditability:** 8 normalized tables (`counterparties`, `credit_scores`, `credit_limits`, `exposure_audit_log`, `scored_feature_logs`, `policy_settings`, `custom_models`, `alert_dispatches`) with automatic migrations (`db/schema.sql`, `db/schema_postgres.sql`, `src/db.py`).
- **SQL window-function analytics, stress testing & alerts:** `ROW_NUMBER()` latest scores, `RANK()` portfolio risk ranking, Expected Loss ($EL$), macro PD/exposure shock simulations, and SSRF-checked Slack/JSON webhook alerting (`db/queries.sql`).
- **6-view Enterprise Risk Console (`GET /`):** Overview KPIs, Alerts/Stress Testing/Policy Controls, Watchlist Import/Export + PD History Drilldown, Commercial/150k Consumer/Batch CSV Underwriting, **Custom Models Studio & API Snippet Kit**, and SVG Model Governance & Live PSI Drift Monitor (`src/static/index.html`).
- **Cross-platform .NET 8 client, containers & CI:** Async C# batch client (`client-csharp/`, xUnit tests in `client-csharp.Tests/`), Docker, `render.yaml` deployment blueprint, and 4-job GitHub Actions CI (`python-tests`, live `postgres-tests`, `dotnet-tests`, `docker-build`).

## Architecture

```mermaid
flowchart LR
    CSV["applications.csv"] --> Client["C# .NET 8 Client (client-csharp/)"]
    Client -->|"POST /score & GET /alerts"| API["FastAPI Service (src/api.py)"]
    Client --> Output["scored_output.csv & Console Tables"]
    Train["Training Pipeline (src/train.py)"] -->|"writes joblib & metrics"| Model["Random Forest Pipeline (artifacts/)"]
    API -->|"predict_proba"| Model
    API <-->|"CRUD & Window Queries"| DB["SQLite DB (data/credit_risk.db)"]
    SQL["db/schema.sql & db/queries.sql"] --> DB
    Monitor["PSI Drift CLI (src/monitoring.py)"] -->|"reference vs current"| PSI["artifacts/psi_report.json"]
```

## Database Schema

Defined in `db/schema.sql` with `PRAGMA foreign_keys = ON;`:

| Table | Columns | Constraints & Indexes |
| --- | --- | --- |
| `counterparties` | `id INTEGER PRIMARY KEY`, `name TEXT NOT NULL UNIQUE`, `created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP` | Unique counterparty name |
| `credit_scores` | `id INTEGER PRIMARY KEY`, `counterparty_id INTEGER NOT NULL`, `default_probability REAL NOT NULL`, `risk_band TEXT NOT NULL`, `scored_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP` | `FOREIGN KEY (counterparty_id) REFERENCES counterparties(id) ON DELETE CASCADE`, `CHECK (default_probability BETWEEN 0.0 AND 1.0)`, `CHECK (risk_band IN ('low', 'moderate', 'high'))`, index `idx_credit_scores_counterparty_scored_at(counterparty_id, scored_at)` |
| `credit_limits` | `counterparty_id INTEGER PRIMARY KEY`, `limit_amount REAL NOT NULL`, `current_exposure REAL NOT NULL DEFAULT 0.0` | `FOREIGN KEY (counterparty_id) REFERENCES counterparties(id) ON DELETE CASCADE`, non-negative `CHECK` constraints |

Risk bands map default probability $p$ as:
- `high`: $p \ge 0.50$
- `moderate`: $0.25 \le p < 0.50$
- `low`: $p < 0.25$

## API Endpoints & Live Dashboard

### `GET /` (Live Risk Operations Console)
Serves the interactive frontend dashboard (`src/static/index.html`) featuring a live application scorer with per-applicant local explanation waterfall charts, active alert monitoring, interactive exposure stress-testing (`PUT /counterparties/{id}/exposure`), risk ranking (`RANK()`), and global model metrics. Open `http://127.0.0.1:8000` in your browser while the API is running (interactive API docs remain at `/docs`).

### `GET /health`
Returns model readiness (`"ready"` or `"model_not_trained"`).

```bash
curl -s http://127.0.0.1:8000/health
```

### `GET /model-info` & `GET /counterparties`
- `GET /model-info`: Returns saved UCI German Credit model metrics (`artifacts/metrics.json`), top global permutation-importance features, and multi-dataset benchmarks (`benchmarks.german` and optional `benchmarks.gmsc` from `artifacts/gmsc/metrics.json`).
- `GET /counterparties`: Returns all counterparties with credit limits, exposure utilization, and latest score.

### `POST /score`
Scores a 20-feature credit application, optionally linking to `counterparty_id` or creating/reusing `counterparty_name` (defaults to `"Unassigned"` if both are omitted), persists the row in `credit_scores`, and returns `score_id` alongside per-applicant `top_drivers` and `explanation_summary`.

```bash
curl -s -X POST http://127.0.0.1:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "counterparty_name": "Northstar Logistics",
    "checking_status": "A11",
    "duration_months": 24,
    "credit_history": "A34",
    "purpose": "A43",
    "credit_amount": 3500,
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
    "foreign_worker": "A201"
  }'
```

### `GET /counterparties/{id}/latest-score`
Returns the most recent score for a counterparty using `ROW_NUMBER() OVER (PARTITION BY counterparty_id ORDER BY scored_at DESC, id DESC)`. Returns `404` if the counterparty does not exist or has no scores.

```bash
curl -s http://127.0.0.1:8000/counterparties/1/latest-score
```

### `GET /reports/risk-ranking`
Ranks scored counterparties by their latest `default_probability` descending using `RANK() OVER (ORDER BY default_probability DESC)`.

```bash
curl -s http://127.0.0.1:8000/reports/risk-ranking
```

### `GET /reports/portfolio-summary`
Aggregates counterparty counts and average latest default probabilities per `risk_band`.

```bash
curl -s http://127.0.0.1:8000/reports/portfolio-summary
```

### `PUT /counterparties/{id}/exposure`
Updates `current_exposure` (and optionally `limit_amount`) for a counterparty.

```bash
curl -s -X PUT http://127.0.0.1:8000/counterparties/1/exposure \
  -H "Content-Type: application/json" \
  -d '{"current_exposure": 300000}'
```

### `GET /alerts`
Returns all counterparties whose latest `risk_band` is `'high'` **or** whose `current_exposure > limit_amount`, including the explicit `reason` (`high_risk`, `limit_breach`, or both).

```bash
curl -s http://127.0.0.1:8000/alerts
```

## Model Results (`artifacts/metrics.json`)

Evaluated on the UCI German Credit dataset (80/20 stratified split; held-out test set $n = 200$: 140 good credit / 60 default, 30.0% default prevalence):

- **Selected Model:** `random_forest` (highest 5-fold CV ROC-AUC) with 5-fold cross-validated `sigmoid` (Platt) calibration
- **4-Model Benchmark (5-Fold Stratified CV & Calibrated Held-Out Test):**

| Candidate Model | CV ROC-AUC | Test ROC-AUC | Avg Precision | Raw Brier | Calibrated Brier |
| --- | :---: | :---: | :---: | :---: | :---: |
| `random_forest` *(selected)* | **0.7972** | 0.7954 | 0.6443 | 0.1859 | 0.1612 |
| `xgboost` | 0.7906 | 0.8005 | 0.6631 | 0.1680 | 0.1581 |
| `lightgbm` | 0.7852 | 0.7860 | 0.6365 | 0.1861 | 0.1622 |
| `logistic_regression` | 0.7687 | 0.8061 | 0.6329 | 0.1824 | 0.1562 |

- **Held-Out Test Metrics (Calibrated `random_forest`):**
  - **ROC-AUC:** `0.7954` (95% CI `[0.7243, 0.8571]`) | **Gini:** `0.5907` | **KS Statistic:** `0.4881` (cutoff `0.364`)
  - **Average Precision:** `0.6443` | **Cost-Optimal Threshold (`5:1` FN/FP):** `0.2019` (`recall 0.9000`, `f1 0.6034`, expected cost `0.475` per loan)
  - **Calibration:** **Brier `0.1612`** (from `0.1859` raw) | **ECE `0.0554`** (from `0.1432` raw)
  - **Top-Decile Lift:** `2.50x` (`75.0%` default rate in top 10% riskiest loans; `41.67%` cumulative capture in top 20%)
- **Age-Group Fairness Diagnostic (Test Set):**
  - `30_and_over`: default rate `0.2149`, ROC-AUC `0.8328`, TPR `0.4231`, FPR `0.1263`
  - `under_30`: default rate `0.4304`, ROC-AUC `0.7340`, TPR `0.4706`, FPR `0.1333`
- **Top Permutation Importance Drivers (`artifacts/permutation_importance.csv`):** `checking_status` (`0.1360`), `duration_months` (`0.0148`), `credit_amount` (`0.0133`), `purpose` (`0.0127`), `credit_history` (`0.0096`).

### Large-Scale Benchmark: Give Me Some Credit (`artifacts/gmsc/metrics.json`)

Evaluated on 150,000 consumer loans (`6.68%` default prevalence, `33,655` missing income/dependent cells handled via median + missingness indicator inside `ColumnTransformer`) ingested in `25,000`-row chunks (`0.0839s`, `5.87 MB` RAM; 80/20 stratified split: `120,000` train / `30,000` held-out test):

- **Selected Model:** `lightgbm` (highest 3-fold CV ROC-AUC) with 3-fold `sigmoid` calibration
  - **Test ROC-AUC:** `0.8698` (95% CI `[0.8623, 0.8779]`) | **Gini:** `0.7395` | **KS:** `0.5817` (cutoff `0.0724`)
  - **Calibration:** **Brier `0.0486`** (from `0.1402` raw) | **ECE `0.0030`** (slashed 98.8% from `0.2520` raw)
  - **Top-Decile Lift:** **`5.6409x`** (**`56.41%`** of all defaults captured in top 10%; **`73.42%`** captured in top 20%)
- **4-Model Benchmark (150k Rows — Train & Held-Out Test):**

| Candidate Model | CV ROC-AUC | Test ROC-AUC | Gini | KS | Raw Brier | Calibrated Brier | Train + Cal Time |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lightgbm` *(selected)* | **0.8642** | **0.8698** | **0.7395** | **0.5817** | 0.1402 | **0.0486** | **3.087s** |
| `xgboost` | 0.8640 | 0.8691 | 0.7383 | 0.5812 | 0.1402 | 0.0491 | 6.422s |
| `random_forest` | 0.8633 | 0.8671 | 0.7342 | 0.5785 | 0.1312 | 0.0493 | 8.993s |
| `logistic_regression` | 0.7887 | 0.8008 | 0.6016 | 0.4527 | 0.1796 | 0.0618 | 0.906s |

- **Top Permutation Importance Drivers (`artifacts/gmsc/permutation_importance.csv`):** `RevolvingUtilizationOfUnsecuredLines` (`0.0599`), `NumberOfTime30-59DaysPastDueNotWorse` (`0.0379`), `NumberOfTimes90DaysLate` (`0.0312`), `NumberOfTime60-89DaysPastDueNotWorse` (`0.0168`), `age` (`0.0107`).

## Additional Product Endpoints

- **150k Model & Batch CSV Scoring:** `POST /score/gmsc`, `POST /score/batch`, `POST /score/batch-csv`
- **Custom BYO-CSV Studio:** `GET /models/sample-csv`, `POST /models/train-csv` (rate & size guarded), `GET /models`, `POST /models/{slug}/score`, `POST /models/{slug}/score-csv`, `DELETE /models/{slug}`
- **Portfolio Onboarding, Export & Audit:** `POST /counterparties`, `POST /counterparties/import-csv`, `GET /counterparties/{id}`, `GET /reports/portfolio.csv`, `GET /reports/executive-brief`, `GET /audit-log`, `POST /demo/reset`
- **Policy, Stress Testing, Drift & Webhooks:** `GET|PUT /policy`, `POST /reports/stress-test`, `GET /monitoring/drift`, `POST /alerts/dispatch`, `GET /alerts/dispatches`

## How to Run

### 1. Environment & Model Training

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows (use `source .venv/bin/activate` on Linux/macOS)
pip install -r requirements.txt
python -m src.train                  # UCI German Credit (1k rows -> artifacts/)
python -m src.train --dataset gmsc   # Give Me Some Credit (150k rows -> artifacts/gmsc/)
```

### 2. Database Setup (SQLite Local or PostgreSQL Cloud)

```bash
python -m src.db --seed              # Local SQLite (data/credit_risk.db) with WAL
```

To target PostgreSQL instead, set `DATABASE_URL=postgresql://user:pass@host:5432/credit_risk` (see `.env.example` and `db/schema_postgres.sql`). Render one-click cloud blueprint config is included in `render.yaml` (`AUTO_SEED_DB=true`, `AUTO_TRAIN=true`).

### 3. Start the FastAPI Server

```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
```

Or run the full stack via **Docker / Docker Compose** (automatically seeds `data/credit_risk.db` and trains the calibrated pipeline on first launch if `artifacts/` is empty):

```bash
# Start the FastAPI + SQLite API container
docker compose up --build

# In another terminal (or one-shot), run the containerized C# .NET 8 batch client
docker compose --profile client run --rm client
```

Or build and run the API container standalone (mounting local `artifacts/` and `data/`):

```bash
docker build -t credit-risk-api .
docker run --rm -p 8000:8000 -v "$(pwd)/artifacts:/app/artifacts" -v "$(pwd)/data:/app/data" credit-risk-api
```

### 4. Run Tests (Python + C#, No Retraining Required)

```bash
pytest -q
dotnet test client-csharp.Tests/CreditRiskClient.Tests.csproj -c Release
```

Python tests run against temporary per-test SQLite databases (`tmp_path` + `DB_PATH`) and a lightweight predictor stub (alongside synthetic training and PSI drift tests), requiring no pre-trained `artifacts/`. C# xUnit tests verify CSV parsing, escaping, HTTP error propagation, and per-row batch resilience.

### 5. Run the C# .NET 8 Batch Client

With the FastAPI server running:

```bash
cd client-csharp
dotnet run -- --base-url http://127.0.0.1:8000
```

Reads `applications.csv`, calls `POST /score` per row with per-row error resilience (continuing remaining rows if any individual application fails), prints the scored table, writes `scored_output.csv`, and prints active breaches from `GET /alerts`. Optional flags: `--input <csv>`, `--output <csv>`, `--base-url <url>` (or `CREDIT_RISK_API_URL`).

### 6. Monitor Feature Drift (PSI)

```bash
python -m src.monitoring --reference data/reference.csv --current data/current.csv
```

PSI is a screening signal, not a standalone deployment decision. Investigate data quality, population change, model performance, and fairness metrics before retraining or changing credit policy.

## Responsible-Use Disclaimer

This is a portfolio demonstration built on public benchmark datasets (UCI German Credit and Give Me Some Credit). It is not a production credit-decision system and must not be used for real lending decisions without appropriate governance, validation, legal review, and human oversight.
