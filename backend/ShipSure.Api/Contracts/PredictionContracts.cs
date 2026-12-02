
using System.ComponentModel.DataAnnotations;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace ShipSure.Api.Contracts;

// ============================================================
// EXISTING FEATURE-LEVEL REQUEST
// ============================================================

public sealed class PredictionRequest
{
    public Dictionary<string, JsonElement> Features { get; init; } = new();

    [MaxLength(100)]
    public string? OrderReference { get; init; }
}

public sealed record MlPredictionRequest(
    Dictionary<string, JsonElement> Features);


// ============================================================
// NEW ORDER-LEVEL REQUEST
// ============================================================

public sealed class OrderPredictionRequest
{
    [JsonPropertyName("order")]
    public Dictionary<string, JsonElement> Order { get; init; } = new();

    [JsonPropertyName("items")]
    public List<Dictionary<string, JsonElement>> Items { get; init; } = new();
}

public sealed record MlOrderPredictionRequest(
    [property: JsonPropertyName("order")]
    Dictionary<string, JsonElement> Order,

    [property: JsonPropertyName("items")]
    List<Dictionary<string, JsonElement>> Items);


// ============================================================
// ML SERVICE RESPONSE
// ============================================================

public sealed class MlPredictionResponse
{
    [JsonPropertyName("model_version")]
    public string ModelVersion { get; init; } = string.Empty;

    [JsonPropertyName("late_delivery_probability")]
    public decimal LateDeliveryProbability { get; init; }

    [JsonPropertyName("risk_threshold")]
    public decimal RiskThreshold { get; init; }

    [JsonPropertyName("risk_level")]
    public string RiskLevel { get; init; } = string.Empty;

    [JsonPropertyName("is_high_risk")]
    public bool IsHighRisk { get; init; }
}


// ============================================================
// PUBLIC API RESPONSE
// ============================================================

public sealed record PredictionResponse(
    Guid PredictionId,
    string? OrderReference,
    string ModelVersion,
    decimal LateDeliveryProbability,
    decimal RiskThreshold,
    string RiskLevel,
    bool IsHighRisk,
    DateTime CreatedAtUtc);
