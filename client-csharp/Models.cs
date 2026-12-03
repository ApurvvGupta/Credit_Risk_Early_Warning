using System.Text.Json.Serialization;

namespace CreditRiskClient;

public sealed record CreditApplicationRequest(
    [property: JsonPropertyName("counterparty_id"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    int? CounterpartyId,
    [property: JsonPropertyName("counterparty_name"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    string? CounterpartyName,
    [property: JsonPropertyName("checking_status")] string CheckingStatus,
    [property: JsonPropertyName("duration_months")] int DurationMonths,
    [property: JsonPropertyName("credit_history")] string CreditHistory,
    [property: JsonPropertyName("purpose")] string Purpose,
    [property: JsonPropertyName("credit_amount")] double CreditAmount,
    [property: JsonPropertyName("savings_status")] string SavingsStatus,
    [property: JsonPropertyName("employment")] string Employment,
    [property: JsonPropertyName("installment_rate")] int InstallmentRate,
    [property: JsonPropertyName("personal_status_sex")] string PersonalStatusSex,
    [property: JsonPropertyName("other_debtors")] string OtherDebtors,
    [property: JsonPropertyName("residence_since")] int ResidenceSince,
    [property: JsonPropertyName("property_magnitude")] string PropertyMagnitude,
    [property: JsonPropertyName("age_years")] int AgeYears,
    [property: JsonPropertyName("other_installment_plans")] string OtherInstallmentPlans,
    [property: JsonPropertyName("housing")] string Housing,
    [property: JsonPropertyName("existing_credits")] int ExistingCredits,
    [property: JsonPropertyName("job")] string Job,
    [property: JsonPropertyName("num_dependents")] int NumDependents,
    [property: JsonPropertyName("telephone")] string Telephone,
    [property: JsonPropertyName("foreign_worker")] string ForeignWorker
);

public sealed record FeatureContribution(
    [property: JsonPropertyName("feature")] string Feature,
    [property: JsonPropertyName("label")] string Label,
    [property: JsonPropertyName("display_value")] string DisplayValue,
    [property: JsonPropertyName("impact")] double Impact,
    [property: JsonPropertyName("direction")] string Direction,
    [property: JsonPropertyName("description")] string Description
);

public sealed record ScoreResponse(
    [property: JsonPropertyName("score_id")] int ScoreId,
    [property: JsonPropertyName("counterparty_id")] int CounterpartyId,
    [property: JsonPropertyName("counterparty_name")] string CounterpartyName,
    [property: JsonPropertyName("default_probability")] double DefaultProbability,
    [property: JsonPropertyName("risk_band")] string RiskBand,
    [property: JsonPropertyName("top_drivers")] IReadOnlyList<FeatureContribution>? TopDrivers = null,
    [property: JsonPropertyName("explanation_summary")] string? ExplanationSummary = null
);

public sealed record AlertItem(
    [property: JsonPropertyName("counterparty_id")] int CounterpartyId,
    [property: JsonPropertyName("counterparty_name")] string CounterpartyName,
    [property: JsonPropertyName("score_id")] int? ScoreId,
    [property: JsonPropertyName("default_probability")] double? DefaultProbability,
    [property: JsonPropertyName("risk_band")] string? RiskBand,
    [property: JsonPropertyName("scored_at")] string? ScoredAt,
    [property: JsonPropertyName("limit_amount")] double? LimitAmount,
    [property: JsonPropertyName("current_exposure")] double? CurrentExposure,
    [property: JsonPropertyName("reason")] string Reason
);

public sealed record AlertsResponse(
    [property: JsonPropertyName("count")] int Count,
    [property: JsonPropertyName("alerts")] IReadOnlyList<AlertItem> Alerts
);

public sealed record HealthResponse(
    [property: JsonPropertyName("status")] string Status
);
