using System.Globalization;
using System.Text;

namespace CreditRiskClient;

public static class CsvApplicationParser
{
    private static readonly string[] RequiredColumns =
    [
        "checking_status",
        "duration_months",
        "credit_history",
        "purpose",
        "credit_amount",
        "savings_status",
        "employment",
        "installment_rate",
        "personal_status_sex",
        "other_debtors",
        "residence_since",
        "property_magnitude",
        "age_years",
        "other_installment_plans",
        "housing",
        "existing_credits",
        "job",
        "num_dependents",
        "telephone",
        "foreign_worker"
    ];

    public static IReadOnlyList<CreditApplicationRequest> ReadApplications(string csvPath)
    {
        if (!File.Exists(csvPath))
        {
            throw new FileNotFoundException($"Input CSV file not found: {csvPath}", csvPath);
        }

        string[] lines = File.ReadAllLines(csvPath);
        if (lines.Length < 2)
        {
            throw new FormatException("Input CSV must contain a header row and at least one application row.");
        }

        List<string> headers = ParseCsvLine(lines[0]);
        var columnIndex = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        for (int i = 0; i < headers.Count; i++)
        {
            string header = headers[i].Trim();
            if (!string.IsNullOrEmpty(header))
            {
                columnIndex[header] = i;
            }
        }

        foreach (string required in RequiredColumns)
        {
            if (!columnIndex.ContainsKey(required))
            {
                throw new FormatException($"Missing required CSV column: '{required}'.");
            }
        }

        var applications = new List<CreditApplicationRequest>();
        for (int lineIdx = 1; lineIdx < lines.Length; lineIdx++)
        {
            string rawLine = lines[lineIdx];
            if (string.IsNullOrWhiteSpace(rawLine))
            {
                continue;
            }

            List<string> fields = ParseCsvLine(rawLine);
            if (fields.Count < headers.Count)
            {
                throw new FormatException(
                    $"CSV row {lineIdx + 1} has {fields.Count} columns, expected at least {headers.Count}."
                );
            }

            int rowNumber = lineIdx + 1;
            int? counterpartyId = GetOptionalInt(fields, columnIndex, "counterparty_id", rowNumber);
            string? counterpartyName = GetOptionalString(fields, columnIndex, "counterparty_name");

            applications.Add(new CreditApplicationRequest(
                CounterpartyId: counterpartyId,
                CounterpartyName: counterpartyName,
                CheckingStatus: GetRequiredString(fields, columnIndex, "checking_status", rowNumber),
                DurationMonths: GetRequiredInt(fields, columnIndex, "duration_months", rowNumber),
                CreditHistory: GetRequiredString(fields, columnIndex, "credit_history", rowNumber),
                Purpose: GetRequiredString(fields, columnIndex, "purpose", rowNumber),
                CreditAmount: GetRequiredDouble(fields, columnIndex, "credit_amount", rowNumber),
                SavingsStatus: GetRequiredString(fields, columnIndex, "savings_status", rowNumber),
                Employment: GetRequiredString(fields, columnIndex, "employment", rowNumber),
                InstallmentRate: GetRequiredInt(fields, columnIndex, "installment_rate", rowNumber),
                PersonalStatusSex: GetRequiredString(fields, columnIndex, "personal_status_sex", rowNumber),
                OtherDebtors: GetRequiredString(fields, columnIndex, "other_debtors", rowNumber),
                ResidenceSince: GetRequiredInt(fields, columnIndex, "residence_since", rowNumber),
                PropertyMagnitude: GetRequiredString(fields, columnIndex, "property_magnitude", rowNumber),
                AgeYears: GetRequiredInt(fields, columnIndex, "age_years", rowNumber),
                OtherInstallmentPlans: GetRequiredString(fields, columnIndex, "other_installment_plans", rowNumber),
                Housing: GetRequiredString(fields, columnIndex, "housing", rowNumber),
                ExistingCredits: GetRequiredInt(fields, columnIndex, "existing_credits", rowNumber),
                Job: GetRequiredString(fields, columnIndex, "job", rowNumber),
                NumDependents: GetRequiredInt(fields, columnIndex, "num_dependents", rowNumber),
                Telephone: GetRequiredString(fields, columnIndex, "telephone", rowNumber),
                ForeignWorker: GetRequiredString(fields, columnIndex, "foreign_worker", rowNumber)
            ));
        }

        if (applications.Count == 0)
        {
            throw new FormatException("Input CSV contains no non-empty application rows.");
        }

        return applications;
    }

    public static void WriteScoredOutput(string outputPath, IReadOnlyList<ScoreResponse> results)
    {
        var sb = new StringBuilder();
        sb.AppendLine("score_id,counterparty_id,counterparty_name,default_probability,risk_band");

        foreach (ScoreResponse row in results)
        {
            sb.Append(row.ScoreId.ToString(CultureInfo.InvariantCulture)).Append(',')
              .Append(row.CounterpartyId.ToString(CultureInfo.InvariantCulture)).Append(',')
              .Append(EscapeCsvField(row.CounterpartyName)).Append(',')
              .Append(row.DefaultProbability.ToString("0.0000", CultureInfo.InvariantCulture)).Append(',')
              .AppendLine(EscapeCsvField(row.RiskBand));
        }

        string? directory = Path.GetDirectoryName(Path.GetFullPath(outputPath));
        if (!string.IsNullOrEmpty(directory))
        {
            Directory.CreateDirectory(directory);
        }

        File.WriteAllText(outputPath, sb.ToString(), new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
    }

    private static string? GetOptionalString(
        IReadOnlyList<string> fields,
        IReadOnlyDictionary<string, int> index,
        string column)
    {
        if (!index.TryGetValue(column, out int idx))
        {
            return null;
        }
        string value = fields[idx].Trim();
        return string.IsNullOrEmpty(value) ? null : value;
    }

    private static int? GetOptionalInt(
        IReadOnlyList<string> fields,
        IReadOnlyDictionary<string, int> index,
        string column,
        int rowNumber)
    {
        string? raw = GetOptionalString(fields, index, column);
        if (raw is null)
        {
            return null;
        }
        if (!int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out int parsed))
        {
            throw new FormatException($"Row {rowNumber}, column '{column}': invalid integer '{raw}'.");
        }
        return parsed;
    }

    private static string GetRequiredString(
        IReadOnlyList<string> fields,
        IReadOnlyDictionary<string, int> index,
        string column,
        int rowNumber)
    {
        string value = fields[index[column]].Trim();
        if (string.IsNullOrEmpty(value))
        {
            throw new FormatException($"Row {rowNumber}, column '{column}': value must not be empty.");
        }
        return value;
    }

    private static int GetRequiredInt(
        IReadOnlyList<string> fields,
        IReadOnlyDictionary<string, int> index,
        string column,
        int rowNumber)
    {
        string raw = GetRequiredString(fields, index, column, rowNumber);
        if (!int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out int parsed))
        {
            throw new FormatException($"Row {rowNumber}, column '{column}': invalid integer '{raw}'.");
        }
        return parsed;
    }

    private static double GetRequiredDouble(
        IReadOnlyList<string> fields,
        IReadOnlyDictionary<string, int> index,
        string column,
        int rowNumber)
    {
        string raw = GetRequiredString(fields, index, column, rowNumber);
        if (!double.TryParse(raw, NumberStyles.Float, CultureInfo.InvariantCulture, out double parsed))
        {
            throw new FormatException($"Row {rowNumber}, column '{column}': invalid number '{raw}'.");
        }
        return parsed;
    }

    private static List<string> ParseCsvLine(string line)
    {
        var values = new List<string>();
        var current = new StringBuilder();
        bool inQuotes = false;

        for (int i = 0; i < line.Length; i++)
        {
            char c = line[i];
            if (inQuotes)
            {
                if (c == '"')
                {
                    if (i + 1 < line.Length && line[i + 1] == '"')
                    {
                        current.Append('"');
                        i++;
                    }
                    else
                    {
                        inQuotes = false;
                    }
                }
                else
                {
                    current.Append(c);
                }
            }
            else if (c == '"')
            {
                inQuotes = true;
            }
            else if (c == ',')
            {
                values.Add(current.ToString());
                current.Clear();
            }
            else
            {
                current.Append(c);
            }
        }

        if (inQuotes)
        {
            throw new FormatException($"Unterminated quoted field in CSV line: {line}");
        }

        values.Add(current.ToString());
        return values;
    }

    private static string EscapeCsvField(string value)
    {
        if (value.Contains(',') || value.Contains('"') || value.Contains('\n') || value.Contains('\r'))
        {
            return $"\"{value.Replace("\"", "\"\"")}\"";
        }
        return value;
    }
}
