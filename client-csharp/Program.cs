using System.Globalization;
using System.Text.Json;

namespace CreditRiskClient;

public static class Program
{
    private const string DefaultApiUrl = "http://127.0.0.1:8000";

    public static async Task<int> Main(string[] args)
    {
        if (!TryParseArgs(args, out string? inputArg, out string outputPath, out string baseUrl, out bool showHelp))
        {
            return 1;
        }

        if (showHelp)
        {
            PrintUsage();
            return 0;
        }

        string inputPath = ResolveInputPath(inputArg);
        if (!baseUrl.EndsWith('/'))
        {
            baseUrl += "/";
        }

        try
        {
            IReadOnlyList<CreditApplicationRequest> applications = CsvApplicationParser.ReadApplications(inputPath);

            using var httpClient = new HttpClient
            {
                BaseAddress = new Uri(baseUrl),
                Timeout = TimeSpan.FromSeconds(30)
            };
            var apiClient = new CreditRiskApiClient(httpClient);
            var batchService = new BatchScoringService(apiClient);

            BatchScoringResult result = await batchService.RunAsync(applications, outputPath);

            PrintScoresTable(result.Scored);
            if (result.Failures.Count > 0)
            {
                Console.Error.WriteLine();
                PrintFailures(result.Failures);
            }

            Console.WriteLine();
            Console.WriteLine($"Saved {result.Scored.Count} scored results to {Path.GetFullPath(outputPath)}");

            Console.WriteLine();
            PrintAlertsTable(result.Alerts);

            return result.Failures.Count == 0 ? 0 : 1;
        }
        catch (Exception ex) when (ex is FileNotFoundException
                                      or FormatException
                                      or HttpRequestException
                                      or TaskCanceledException
                                      or JsonException
                                      or InvalidOperationException
                                      or IOException)
        {
            Console.Error.WriteLine($"Error: {ex.Message}");
            return 1;
        }
    }

    private static bool TryParseArgs(
        string[] args,
        out string? inputPath,
        out string outputPath,
        out string baseUrl,
        out bool showHelp)
    {
        inputPath = null;
        outputPath = "scored_output.csv";
        baseUrl = Environment.GetEnvironmentVariable("CREDIT_RISK_API_URL") ?? DefaultApiUrl;
        showHelp = false;

        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "-h":
                case "--help":
                    showHelp = true;
                    return true;
                case "--input":
                    if (i + 1 >= args.Length)
                    {
                        Console.Error.WriteLine("Missing value for --input.");
                        return false;
                    }
                    inputPath = args[++i];
                    break;
                case "--output":
                    if (i + 1 >= args.Length)
                    {
                        Console.Error.WriteLine("Missing value for --output.");
                        return false;
                    }
                    outputPath = args[++i];
                    break;
                case "--base-url":
                    if (i + 1 >= args.Length)
                    {
                        Console.Error.WriteLine("Missing value for --base-url.");
                        return false;
                    }
                    baseUrl = args[++i];
                    break;
                default:
                    Console.Error.WriteLine($"Unknown argument: {args[i]}");
                    PrintUsage();
                    return false;
            }
        }

        return true;
    }

    private static string ResolveInputPath(string? explicitInput)
    {
        if (!string.IsNullOrWhiteSpace(explicitInput))
        {
            return explicitInput;
        }

        string[] candidates =
        [
            "applications.csv",
            Path.Combine("client-csharp", "applications.csv"),
            Path.Combine(AppContext.BaseDirectory, "applications.csv")
        ];

        foreach (string candidate in candidates)
        {
            if (File.Exists(candidate))
            {
                return candidate;
            }
        }

        return "applications.csv";
    }

    private static void PrintScoresTable(IReadOnlyList<ScoreResponse> results)
    {
        const int nameWidth = 28;
        const int probWidth = 11;
        const int bandWidth = 9;

        Console.WriteLine("=== Batch Credit Risk Scores ===");
        Console.WriteLine(
            $"{"Counterparty",-nameWidth} | {"Probability",probWidth} | {"Risk Band",-bandWidth} | {"Score ID",8} | Top Driver"
        );
        Console.WriteLine(new string('-', nameWidth + probWidth + bandWidth + 56));

        foreach (ScoreResponse row in results)
        {
            string probText = row.DefaultProbability.ToString("0.0000", CultureInfo.InvariantCulture);
            string topDriver = "-";
            if (row.TopDrivers is { Count: > 0 })
            {
                FeatureContribution top = row.TopDrivers[0];
                string sign = top.Impact > 0 ? "+" : "";
                topDriver = $"{top.Label} ({sign}{top.Impact.ToString("0.0000", CultureInfo.InvariantCulture)})";
            }
            Console.WriteLine(
                $"{Truncate(row.CounterpartyName, nameWidth),-nameWidth} | {probText,probWidth} | {row.RiskBand,-bandWidth} | {row.ScoreId,8} | {topDriver}"
            );
        }
    }

    private static void PrintAlertsTable(AlertsResponse alertsResponse)
    {
        Console.WriteLine($"=== Active Risk & Limit-Breach Alerts ({alertsResponse.Count}) ===");
        if (alertsResponse.Alerts.Count == 0)
        {
            Console.WriteLine("No active alerts.");
            return;
        }

        const int nameWidth = 28;
        const int bandWidth = 9;
        const int expWidth = 12;
        const int limitWidth = 12;

        Console.WriteLine(
            $"{"Counterparty",-nameWidth} | {"Risk Band",-bandWidth} | {"Exposure",expWidth} | {"Limit",limitWidth} | Reason"
        );
        Console.WriteLine(new string('-', nameWidth + bandWidth + expWidth + limitWidth + 40));

        foreach (AlertItem alert in alertsResponse.Alerts)
        {
            string band = alert.RiskBand ?? "-";
            string exposure = alert.CurrentExposure.HasValue
                ? alert.CurrentExposure.Value.ToString("N0", CultureInfo.InvariantCulture)
                : "-";
            string limit = alert.LimitAmount.HasValue
                ? alert.LimitAmount.Value.ToString("N0", CultureInfo.InvariantCulture)
                : "-";

            Console.WriteLine(
                $"{Truncate(alert.CounterpartyName, nameWidth),-nameWidth} | {band,-bandWidth} | {exposure,expWidth} | {limit,limitWidth} | {alert.Reason}"
            );
        }
    }

    private static string Truncate(string value, int maxLength)
        => value.Length <= maxLength ? value : value[..(maxLength - 3)] + "...";

    private static void PrintFailures(IReadOnlyList<RowScoringFailure> failures)
    {
        Console.Error.WriteLine($"=== Failed Applications ({failures.Count}) ===");
        foreach (RowScoringFailure failure in failures)
        {
            Console.Error.WriteLine(
                $"Row {failure.RowNumber} ({failure.CounterpartyLabel}): {failure.ErrorMessage}"
            );
        }
    }

    private static void PrintUsage()
    {
        Console.WriteLine("Usage: CreditRiskClient [--input <csv>] [--output <csv>] [--base-url <url>]");
    }
}
