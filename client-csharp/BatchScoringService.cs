using System.Text.Json;

namespace CreditRiskClient;

public sealed record RowScoringFailure(int RowNumber, string CounterpartyLabel, string ErrorMessage);

public sealed record BatchScoringResult(
    IReadOnlyList<ScoreResponse> Scored,
    IReadOnlyList<RowScoringFailure> Failures,
    AlertsResponse Alerts
);

public sealed class BatchScoringService
{
    private readonly CreditRiskApiClient _apiClient;

    public BatchScoringService(CreditRiskApiClient apiClient)
    {
        _apiClient = apiClient ?? throw new ArgumentNullException(nameof(apiClient));
    }

    public async Task<BatchScoringResult> RunAsync(
        IReadOnlyList<CreditApplicationRequest> applications,
        string outputPath,
        CancellationToken cancellationToken = default)
    {
        await _apiClient.EnsureHealthyAsync(cancellationToken);

        var scoredResults = new List<ScoreResponse>(applications.Count);
        var failures = new List<RowScoringFailure>();

        for (int i = 0; i < applications.Count; i++)
        {
            CreditApplicationRequest application = applications[i];
            string label = application.CounterpartyName
                           ?? (application.CounterpartyId.HasValue
                               ? $"id={application.CounterpartyId.Value}"
                               : "Unassigned");
            try
            {
                ScoreResponse scored = await _apiClient.ScoreApplicationAsync(application, cancellationToken);
                scoredResults.Add(scored);
            }
            catch (Exception ex) when (ex is HttpRequestException or JsonException)
            {
                failures.Add(new RowScoringFailure(i + 1, label, ex.Message));
            }
        }

        CsvApplicationParser.WriteScoredOutput(outputPath, scoredResults);
        AlertsResponse alerts = await _apiClient.GetAlertsAsync(cancellationToken);

        return new BatchScoringResult(scoredResults, failures, alerts);
    }
}
