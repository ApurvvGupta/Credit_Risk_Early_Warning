using System.Net;
using System.Text;
using CreditRiskClient;

namespace CreditRiskClient.Tests;

public sealed class CreditRiskApiClientTests : IDisposable
{
    private readonly string _tempDir = Path.Combine(
        Path.GetTempPath(),
        $"credit_risk_api_tests_{Guid.NewGuid():N}"
    );

    public CreditRiskApiClientTests()
    {
        Directory.CreateDirectory(_tempDir);
    }

    public void Dispose()
    {
        if (Directory.Exists(_tempDir))
        {
            Directory.Delete(_tempDir, recursive: true);
        }
    }

    private static CreditApplicationRequest SampleRequest(string name) => new(
        CounterpartyId: null,
        CounterpartyName: name,
        CheckingStatus: "A14",
        DurationMonths: 12,
        CreditHistory: "A32",
        Purpose: "A40",
        CreditAmount: 1800,
        SavingsStatus: "A65",
        Employment: "A75",
        InstallmentRate: 2,
        PersonalStatusSex: "A93",
        OtherDebtors: "A101",
        ResidenceSince: 4,
        PropertyMagnitude: "A121",
        AgeYears: 44,
        OtherInstallmentPlans: "A143",
        Housing: "A152",
        ExistingCredits: 2,
        Job: "A173",
        NumDependents: 1,
        Telephone: "A192",
        ForeignWorker: "A201"
    );

    [Fact]
    public async Task EnsureHealthyAsync_Throws_WhenModelNotTrained()
    {
        var handler = new StubHttpMessageHandler(_ =>
            JsonResponse(HttpStatusCode.OK, """{"status":"model_not_trained"}"""));
        using var http = new HttpClient(handler) { BaseAddress = new Uri("http://127.0.0.1:8000/") };
        var client = new CreditRiskApiClient(http);

        var ex = await Assert.ThrowsAsync<InvalidOperationException>(() => client.EnsureHealthyAsync());
        Assert.Contains("model_not_trained", ex.Message);
    }

    [Fact]
    public async Task ScoreApplicationAsync_PropagatesApiDetail_OnHttpError()
    {
        var handler = new StubHttpMessageHandler(_ =>
            JsonResponse(HttpStatusCode.UnprocessableEntity, """{"detail":"Invalid duration_months"}"""));
        using var http = new HttpClient(handler) { BaseAddress = new Uri("http://127.0.0.1:8000/") };
        var client = new CreditRiskApiClient(http);

        var ex = await Assert.ThrowsAsync<HttpRequestException>(
            () => client.ScoreApplicationAsync(SampleRequest("Bad Corp")));
        Assert.Equal(HttpStatusCode.UnprocessableEntity, ex.StatusCode);
        Assert.Contains("Invalid duration_months", ex.Message);
    }

    [Fact]
    public async Task BatchScoringService_ContinuesAfterRowFailureAndSavesValidRows()
    {
        int scoreCalls = 0;
        var handler = new StubHttpMessageHandler(req =>
        {
            string path = req.RequestUri!.AbsolutePath;
            if (path.EndsWith("/health"))
            {
                return JsonResponse(HttpStatusCode.OK, """{"status":"ready"}""");
            }
            if (path.EndsWith("/score"))
            {
                scoreCalls++;
                return scoreCalls switch
                {
                    1 => JsonResponse(HttpStatusCode.OK,
                        """{"score_id":1,"counterparty_id":1,"counterparty_name":"Alpha Corp","default_probability":0.15,"risk_band":"low","top_drivers":[{"feature":"checking_status","label":"Checking Account Status","display_value":"No checking account (A14)","impact":-0.08,"direction":"decreases_risk","description":"Checking Account Status reduces risk"}],"explanation_summary":"Mitigants: Checking Account Status (-0.080)"}"""),
                    2 => JsonResponse(HttpStatusCode.UnprocessableEntity,
                        """{"detail":"age_years below 18"}"""),
                    _ => JsonResponse(HttpStatusCode.OK,
                        """{"score_id":2,"counterparty_id":2,"counterparty_name":"Gamma Corp","default_probability":0.72,"risk_band":"high"}""")
                };
            }
            if (path.EndsWith("/alerts"))
            {
                return JsonResponse(HttpStatusCode.OK,
                    """{"count":1,"alerts":[{"counterparty_id":2,"counterparty_name":"Gamma Corp","score_id":2,"default_probability":0.72,"risk_band":"high","scored_at":"2026-12-03 17:00:00","limit_amount":100000,"current_exposure":50000,"reason":"high_risk: latest risk band is high"}]}""");
            }
            return new HttpResponseMessage(HttpStatusCode.NotFound);
        });

        using var http = new HttpClient(handler) { BaseAddress = new Uri("http://127.0.0.1:8000/") };
        var apiClient = new CreditRiskApiClient(http);
        var batchService = new BatchScoringService(apiClient);

        string outCsv = Path.Combine(_tempDir, "scored_output.csv");
        var apps = new[]
        {
            SampleRequest("Alpha Corp"),
            SampleRequest("Invalid Corp"),
            SampleRequest("Gamma Corp")
        };

        BatchScoringResult result = await batchService.RunAsync(apps, outCsv);

        Assert.Equal(2, result.Scored.Count);
        Assert.NotNull(result.Scored[0].TopDrivers);
        Assert.Single(result.Scored[0].TopDrivers!);
        Assert.Equal("Checking Account Status", result.Scored[0].TopDrivers![0].Label);
        Assert.Single(result.Failures);
        Assert.Equal(2, result.Failures[0].RowNumber);
        Assert.Equal("Invalid Corp", result.Failures[0].CounterpartyLabel);
        Assert.Single(result.Alerts.Alerts);
        Assert.True(File.Exists(outCsv));
        Assert.Equal(3, File.ReadAllLines(outCsv).Length);
    }

    private static HttpResponseMessage JsonResponse(HttpStatusCode statusCode, string json)
        => new(statusCode)
        {
            Content = new StringContent(json, Encoding.UTF8, "application/json")
        };

    private sealed class StubHttpMessageHandler(Func<HttpRequestMessage, HttpResponseMessage> responder)
        : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken)
            => Task.FromResult(responder(request));
    }
}
