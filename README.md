# Credit Risk Early Warning System

An end-to-end, explainable credit-risk classification project designed around the practical workflow of a financial-services data-science team.

## What it demonstrates

- Reproducible ingestion of the public UCI German Credit dataset.
- Credit-default classification using Logistic Regression and Random Forest candidates.
- Stratified 5-fold cross-validation, held-out ROC-AUC, average precision, F1 score, and a classification report.
- Global explainability via permutation importance.
- A lightweight age-group fairness diagnostic reporting default rate, true-positive rate, and false-positive rate.
- Population Stability Index (PSI) monitoring for numeric-feature drift.
- FastAPI scoring endpoint for serving the trained pipeline.

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -r requirements.txt
python -m src.train
uvicorn src.api:app --reload
```

The training command downloads the UCI German Credit data only if it is not already present. It writes the trained pipeline, metrics, and permutation-importance results to `artifacts/`.

## Monitor drift

```bash
python -m src.monitoring --reference data/reference.csv --current data/current.csv
```

PSI is a screening signal, not a standalone deployment decision. Investigate data quality, population change, model performance, and fairness metrics before retraining or changing credit policy.

## Responsible-use note

This is a portfolio demonstration built on a small public benchmark dataset. It is not a production credit-decision system and must not be used for real lending decisions without appropriate governance, validation, legal review, and human oversight.
