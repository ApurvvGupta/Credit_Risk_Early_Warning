"""Per-applicant local feature explanations using baseline perturbation sensitivity."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_BASELINE_PATH = Path("artifacts/feature_baseline.json")

DEFAULT_BASELINE: dict[str, Any] = {
    "checking_status": "A14",
    "duration_months": 18.0,
    "credit_history": "A32",
    "purpose": "A43",
    "credit_amount": 2319.5,
    "savings_status": "A61",
    "employment": "A73",
    "installment_rate": 3.0,
    "personal_status_sex": "A93",
    "other_debtors": "A101",
    "residence_since": 3.0,
    "property_magnitude": "A123",
    "age_years": 33.0,
    "other_installment_plans": "A143",
    "housing": "A152",
    "existing_credits": 1.0,
    "job": "A173",
    "num_dependents": 1.0,
    "telephone": "A191",
    "foreign_worker": "A201",
}

FEATURE_LABELS: dict[str, str] = {
    "checking_status": "Checking Account Status",
    "duration_months": "Loan Duration (Months)",
    "credit_history": "Credit History",
    "purpose": "Loan Purpose",
    "credit_amount": "Credit Amount (DM)",
    "savings_status": "Savings Balance",
    "employment": "Employment Tenure",
    "installment_rate": "Installment Rate (% Income)",
    "personal_status_sex": "Personal Status",
    "other_debtors": "Co-Debtors / Guarantors",
    "residence_since": "Years at Residence",
    "property_magnitude": "Collateral / Property",
    "age_years": "Applicant Age (Years)",
    "other_installment_plans": "Other Installment Plans",
    "housing": "Housing Status",
    "existing_credits": "Existing Credits at Bank",
    "job": "Occupation Tier",
    "num_dependents": "Dependents",
    "telephone": "Registered Telephone",
    "foreign_worker": "Foreign Worker",
}

CATEGORY_LABELS: dict[str, dict[str, str]] = {
    "checking_status": {
        "A11": "< 0 DM (overdrawn)",
        "A12": "0 to 200 DM",
        "A13": ">= 200 DM / salary assignment",
        "A14": "No checking account",
    },
    "credit_history": {
        "A30": "No credits taken / all paid duly",
        "A31": "All credits at this bank paid duly",
        "A32": "Existing credits paid duly till now",
        "A33": "Delay in paying off in the past",
        "A34": "Critical account / other credits elsewhere",
    },
    "purpose": {
        "A40": "New car",
        "A41": "Used car",
        "A42": "Furniture / equipment",
        "A43": "Radio / television",
        "A44": "Domestic appliances",
        "A45": "Repairs",
        "A46": "Education",
        "A48": "Retraining",
        "A49": "Business",
        "A410": "Others",
    },
    "savings_status": {
        "A61": "< 100 DM",
        "A62": "100 to 500 DM",
        "A63": "500 to 1000 DM",
        "A64": ">= 1000 DM",
        "A65": "Unknown / no savings account",
    },
    "employment": {
        "A71": "Unemployed",
        "A72": "< 1 year",
        "A73": "1 to 4 years",
        "A74": "4 to 7 years",
        "A75": ">= 7 years",
    },
    "personal_status_sex": {
        "A91": "Male: divorced / separated",
        "A92": "Female: divorced / separated / married",
        "A93": "Male: single",
        "A94": "Male: married / widowed",
        "A95": "Female: single",
    },
    "other_debtors": {
        "A101": "None",
        "A102": "Co-applicant",
        "A103": "Guarantor",
    },
    "property_magnitude": {
        "A121": "Real estate",
        "A122": "Building society savings / life insurance",
        "A123": "Car or other property",
        "A124": "Unknown / no property",
    },
    "other_installment_plans": {
        "A141": "Bank",
        "A142": "Stores",
        "A143": "None",
    },
    "housing": {
        "A151": "Rent",
        "A152": "Own",
        "A153": "For free",
    },
    "job": {
        "A171": "Unemployed / unskilled non-resident",
        "A172": "Unskilled resident",
        "A173": "Skilled employee / official",
        "A174": "Management / self-employed / officer",
    },
    "telephone": {
        "A191": "None",
        "A192": "Yes, registered",
    },
    "foreign_worker": {
        "A201": "Yes",
        "A202": "No",
    },
}

GMSC_DEFAULT_BASELINE: dict[str, Any] = {
    "RevolvingUtilizationOfUnsecuredLines": 0.154,
    "age": 52.0,
    "NumberOfTime30-59DaysPastDueNotWorse": 0.0,
    "DebtRatio": 0.3665,
    "MonthlyIncome": 5400.0,
    "NumberOfOpenCreditLinesAndLoans": 8.0,
    "NumberOfTimes90DaysLate": 0.0,
    "NumberRealEstateLoansOrLines": 1.0,
    "NumberOfTime60-89DaysPastDueNotWorse": 0.0,
    "NumberOfDependents": 0.0,
}

GMSC_FEATURE_LABELS: dict[str, str] = {
    "RevolvingUtilizationOfUnsecuredLines": "Revolving Credit Utilization",
    "age": "Borrower Age (Years)",
    "NumberOfTime30-59DaysPastDueNotWorse": "30-59 Days Past Due Count",
    "DebtRatio": "Debt-to-Income Ratio",
    "MonthlyIncome": "Monthly Gross Income ($)",
    "NumberOfOpenCreditLinesAndLoans": "Open Credit Lines & Loans",
    "NumberOfTimes90DaysLate": "90+ Days Past Due Count",
    "NumberRealEstateLoansOrLines": "Real Estate Loans / Lines",
    "NumberOfTime60-89DaysPastDueNotWorse": "60-89 Days Past Due Count",
    "NumberOfDependents": "Dependents",
}


def compute_baseline_from_frame(features: pd.DataFrame) -> dict[str, Any]:
    """Compute population median/mode reference values from a training feature frame."""
    baseline: dict[str, Any] = {}
    for col in features.columns:
        if pd.api.types.is_numeric_dtype(features[col]):
            baseline[col] = round(float(features[col].median()), 4)
        else:
            baseline[col] = str(features[col].mode().iloc[0])
    return baseline


def load_baseline(
    path: Path = DEFAULT_BASELINE_PATH,
    fallback: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load saved training baseline if present, otherwise return reference defaults."""
    base = dict(DEFAULT_BASELINE if fallback is None else fallback)
    if path.exists():
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return {**base, **loaded}
    return base


def format_feature_value(feature: str, value: Any) -> str:
    """Format a raw feature code or numeric value into a human-readable string."""
    if value is None or pd.isna(value):
        return "Not Reported (Imputed)"
    if feature in CATEGORY_LABELS:
        code = str(value)
        meaning = CATEGORY_LABELS[feature].get(code)
        return f"{meaning} ({code})" if meaning else code
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def normalize_model_for_inference(model: Any) -> Any:
    """Set nested forest estimators to single-thread execution for fast small-batch scoring."""
    if model is None:
        return None
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1
    if hasattr(model, "named_steps"):
        for step in model.named_steps.values():
            normalize_model_for_inference(step)
    if hasattr(model, "calibrated_classifiers_"):
        for calibrated in model.calibrated_classifiers_:
            normalize_model_for_inference(getattr(calibrated, "estimator", None))
    return model


def _is_sklearn_estimator(model: Any) -> bool:
    return type(model).__module__.startswith("sklearn.")


def _values_differ(left: Any, right: Any) -> bool:
    left_na = left is None or pd.isna(left)
    right_na = right is None or pd.isna(right)
    if left_na and right_na:
        return False
    if left_na or right_na:
        return True
    return left != right


def score_with_explanation(
    model: Any,
    features: dict[str, Any],
    baseline: dict[str, Any] | None = None,
    top_k: int = 5,
    feature_labels: dict[str, str] | None = None,
) -> tuple[float, list[dict[str, Any]], str]:
    """Predict default probability and compute per-applicant feature contributions.

    Uses single-feature baseline sensitivity (delta_p = P(applicant) - P(with feature_i at baseline))
    in one batched inference call for scikit-learn estimators, while keeping a single predict_proba
    call for lightweight test stubs so stub iterators are never over-consumed.
    """
    reference = baseline if baseline is not None else load_baseline()
    labels = FEATURE_LABELS if feature_labels is None else feature_labels
    if not _is_sklearn_estimator(model):
        prob = float(model.predict_proba(pd.DataFrame([features]))[:, 1][0])
        return prob, [], ""

    changed_cols = [
        col for col in features if col in reference and _values_differ(features[col], reference[col])
    ]
    batch_rows = [features]
    for col in changed_cols:
        perturbed = dict(features)
        perturbed[col] = reference[col]
        batch_rows.append(perturbed)

    probs = model.predict_proba(pd.DataFrame(batch_rows))[:, 1]
    base_prob = float(probs[0])

    contributions: list[dict[str, Any]] = []
    for col, perturbed_prob in zip(changed_cols, probs[1:]):
        impact = round(base_prob - float(perturbed_prob), 4)
        if impact == 0.0:
            continue
        label = labels.get(col, col)
        display_value = format_feature_value(col, features[col])
        baseline_display = format_feature_value(col, reference[col])
        direction = "increases_risk" if impact > 0 else "decreases_risk"
        verb = "increases" if impact > 0 else "reduces"
        contributions.append(
            {
                "feature": col,
                "label": label,
                "value": None if (features[col] is None or pd.isna(features[col])) else features[col],
                "display_value": display_value,
                "baseline_value": baseline_display,
                "impact": impact,
                "direction": direction,
                "description": f"{label} ({display_value}) {verb} default probability by {abs(impact):.4f} vs baseline",
            }
        )

    contributions.sort(key=lambda item: abs(item["impact"]), reverse=True)
    top_drivers = contributions[:top_k]

    if not top_drivers:
        summary = "Applicant closely matches the training population baseline."
    else:
        up = [f"{d['label']} (+{d['impact']:.3f})" for d in top_drivers if d["impact"] > 0][:3]
        down = [f"{d['label']} ({d['impact']:.3f})" for d in top_drivers if d["impact"] < 0][:2]
        parts = []
        if up:
            parts.append("Risk drivers: " + ", ".join(up))
        if down:
            parts.append("Mitigants: " + ", ".join(down))
        summary = "; ".join(parts)

    return base_prob, top_drivers, summary


def build_policy_decision(
    probability: float,
    top_drivers: list[dict[str, Any]],
    current_exposure: float | None = None,
    limit_amount: float | None = None,
    moderate_threshold: float = 0.25,
    high_threshold: float = 0.5,
) -> tuple[str, list[str]]:
    """Convert calibrated PD and exposure standing into underwriting decision + reason codes."""
    over_limit = (
        limit_amount is not None
        and current_exposure is not None
        and current_exposure > limit_amount
    )
    if probability >= high_threshold:
        decision = "decline"
    elif probability >= moderate_threshold or over_limit:
        decision = "manual_review"
    else:
        decision = "approve"

    reasons = [
        f"{d['label']}: {d['display_value']} (+{d['impact'] * 100:.2f} pp default risk vs baseline)"
        for d in top_drivers
        if d.get("impact", 0.0) > 0
    ]
    if over_limit:
        reasons.insert(0, "Credit limit breach: current exposure exceeds approved facility limit.")
    if not reasons and decision != "approve":
        reasons.append(f"Elevated portfolio default probability ({probability * 100:.2f}%).")
    return decision, reasons[:4]
