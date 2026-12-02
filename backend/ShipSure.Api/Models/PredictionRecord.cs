namespace ShipSure.Api.Models;

public class PredictionRecord
{
    public Guid Id { get; set; } = Guid.NewGuid();

    public string? OrderReference { get; set; }

    public string ModelVersion { get; set; } = string.Empty;

    public decimal LateDeliveryProbability { get; set; }

    public decimal RiskThreshold { get; set; }

    public string RiskLevel { get; set; } = string.Empty;

    public bool IsHighRisk { get; set; }

    public DateTime CreatedAtUtc { get; set; } = DateTime.UtcNow;
}