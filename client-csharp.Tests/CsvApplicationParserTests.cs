using CreditRiskClient;

namespace CreditRiskClient.Tests;

public sealed class CsvApplicationParserTests : IDisposable
{
    private readonly string _tempDir = Path.Combine(
        Path.GetTempPath(),
        $"credit_risk_tests_{Guid.NewGuid():N}"
    );

    public CsvApplicationParserTests()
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

    [Fact]
    public void ReadApplications_ParsesQuotedNamesAndOptionalCounterpartyFields()
    {
        string csvPath = Path.Combine(_tempDir, "apps.csv");
        File.WriteAllText(csvPath, """
            counterparty_id,counterparty_name,checking_status,duration_months,credit_history,purpose,credit_amount,savings_status,employment,installment_rate,personal_status_sex,other_debtors,residence_since,property_magnitude,age_years,other_installment_plans,housing,existing_credits,job,num_dependents,telephone,foreign_worker
            ,"Acme, Inc.",A14,12,A32,A40,1800.5,A65,A75,2,A93,A101,4,A121,44,A143,A152,2,A173,1,A192,A201
            7,,A11,24,A34,A43,3500,A61,A73,3,A93,A101,2,A121,35,A143,A152,1,A173,1,A192,A201
            """);

        IReadOnlyList<CreditApplicationRequest> apps = CsvApplicationParser.ReadApplications(csvPath);

        Assert.Equal(2, apps.Count);
        Assert.Null(apps[0].CounterpartyId);
        Assert.Equal("Acme, Inc.", apps[0].CounterpartyName);
        Assert.Equal(1800.5, apps[0].CreditAmount);
        Assert.Equal(7, apps[1].CounterpartyId);
        Assert.Null(apps[1].CounterpartyName);
    }

    [Fact]
    public void ReadApplications_ThrowsFormatException_WhenRequiredColumnMissing()
    {
        string csvPath = Path.Combine(_tempDir, "missing_col.csv");
        File.WriteAllText(csvPath, "counterparty_name,checking_status\nAcme,A11\n");

        var ex = Assert.Throws<FormatException>(() => CsvApplicationParser.ReadApplications(csvPath));
        Assert.Contains("duration_months", ex.Message);
    }

    [Fact]
    public void ReadApplications_ThrowsFormatException_WhenNumericFieldInvalid()
    {
        string csvPath = Path.Combine(_tempDir, "bad_num.csv");
        File.WriteAllText(csvPath, """
            counterparty_name,checking_status,duration_months,credit_history,purpose,credit_amount,savings_status,employment,installment_rate,personal_status_sex,other_debtors,residence_since,property_magnitude,age_years,other_installment_plans,housing,existing_credits,job,num_dependents,telephone,foreign_worker
            Acme,A14,not_an_int,A32,A40,1800,A65,A75,2,A93,A101,4,A121,44,A143,A152,2,A173,1,A192,A201
            """);

        var ex = Assert.Throws<FormatException>(() => CsvApplicationParser.ReadApplications(csvPath));
        Assert.Contains("duration_months", ex.Message);
    }

    [Fact]
    public void ReadApplications_ThrowsFileNotFoundException_WhenMissingFile()
    {
        string missing = Path.Combine(_tempDir, "does_not_exist.csv");
        Assert.Throws<FileNotFoundException>(() => CsvApplicationParser.ReadApplications(missing));
    }

    [Fact]
    public void WriteScoredOutput_EscapesCommasAndQuotes()
    {
        string outPath = Path.Combine(_tempDir, "scored_output.csv");
        var results = new List<ScoreResponse>
        {
            new(1, 10, "Acme, \"North\" Co", 0.25, "moderate")
        };

        CsvApplicationParser.WriteScoredOutput(outPath, results);

        string[] lines = File.ReadAllLines(outPath);
        Assert.Equal(2, lines.Length);
        Assert.Equal("score_id,counterparty_id,counterparty_name,default_probability,risk_band", lines[0]);
        Assert.Equal("1,10,\"Acme, \"\"North\"\" Co\",0.2500,moderate", lines[1]);
    }
}
