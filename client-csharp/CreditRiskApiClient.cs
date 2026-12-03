using System.Net.Http.Json;
using System.Text.Json;

namespace CreditRiskClient;

public sealed class CreditRiskApiClient
{
    private readonly HttpClient _httpClient;

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNameCaseInsensitive = true
    };

    public CreditRiskApiClient(HttpClient httpClient)
    {
        _httpClient = httpClient ?? throw new ArgumentNullException(nameof(httpClient));
    }

    public async Task EnsureHealthyAsync(CancellationToken cancellationToken = default)
    {
        using HttpResponseMessage response = await _httpClient.GetAsync("health", cancellationToken);
        await EnsureSuccessWithBodyAsync(response, "GET /health", cancellationToken);

        HealthResponse? health = await response.Content.ReadFromJsonAsync<HealthResponse>(JsonOptions, cancellationToken);
        if (health is null || !string.Equals(health.Status, "ready", StringComparison.OrdinalIgnoreCase))
        {
            string status = health?.Status ?? "unknown";
            throw new InvalidOperationException(
                $"Credit Risk API is not ready (status='{status}'). Run 'python -m src.train' before scoring."
            );
        }
    }

    public async Task<ScoreResponse> ScoreApplicationAsync(
        CreditApplicationRequest application,
        CancellationToken cancellationToken = default)
    {
        using HttpResponseMessage response = await _httpClient.PostAsJsonAsync(
            "score", application, JsonOptions, cancellationToken);
        await EnsureSuccessWithBodyAsync(response, "POST /score", cancellationToken);

        ScoreResponse? result = await response.Content.ReadFromJsonAsync<ScoreResponse>(JsonOptions, cancellationToken);
        return result ?? throw new JsonException("API returned an empty JSON body for POST /score.");
    }

    public async Task<AlertsResponse> GetAlertsAsync(CancellationToken cancellationToken = default)
    {
        using HttpResponseMessage response = await _httpClient.GetAsync("alerts", cancellationToken);
        await EnsureSuccessWithBodyAsync(response, "GET /alerts", cancellationToken);

        AlertsResponse? result = await response.Content.ReadFromJsonAsync<AlertsResponse>(JsonOptions, cancellationToken);
        return result ?? throw new JsonException("API returned an empty JSON body for GET /alerts.");
    }

    private static async Task EnsureSuccessWithBodyAsync(
        HttpResponseMessage response,
        string operation,
        CancellationToken cancellationToken)
    {
        if (response.IsSuccessStatusCode)
        {
            return;
        }

        string body = await response.Content.ReadAsStringAsync(cancellationToken);
        throw new HttpRequestException(
            $"{operation} failed with HTTP {(int)response.StatusCode} ({response.ReasonPhrase}): {body}",
            inner: null,
            statusCode: response.StatusCode);
    }
}
