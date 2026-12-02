
using System.Net.Http.Json;
using System.Text.Json;
using Microsoft.AspNetCore.Mvc;
using Microsoft.EntityFrameworkCore;
using ShipSure.Api.Contracts;
using ShipSure.Api.Data;
using ShipSure.Api.Models;

namespace ShipSure.Api.Controllers;

[ApiController]
[Route("api/predictions")]
public class PredictionsController : ControllerBase
{
    private readonly IHttpClientFactory _httpClientFactory;
    private readonly ShipSureDbContext _dbContext;
    private readonly ILogger<PredictionsController> _logger;

    public PredictionsController(
        IHttpClientFactory httpClientFactory,
        ShipSureDbContext dbContext,
        ILogger<PredictionsController> logger)
    {
        _httpClientFactory = httpClientFactory;
        _dbContext = dbContext;
        _logger = logger;
    }

    // ========================================================
    // 1. EXISTING PREDICTION ENDPOINT
    // ========================================================

    // Accepts an already engineered 76-feature payload.
    // Retained for backward compatibility.
    [HttpPost]
    public async Task<IActionResult> Predict(
        [FromBody] PredictionRequest request,
        CancellationToken cancellationToken)
    {
        if (request.Features is null || request.Features.Count == 0)
        {
            return BadRequest(new
            {
                error = "The features object cannot be empty."
            });
        }

        return await ForwardAndPersistPredictionAsync(
            "/predict",
            new MlPredictionRequest(request.Features),
            request.OrderReference,
            cancellationToken);
    }

    // ========================================================
    // 2. NEW ORDER-LEVEL PREDICTION ENDPOINT
    // ========================================================

    // Accepts order information and its items.
    // FastAPI performs the 76-feature engineering internally.
    [HttpPost("order")]
    public async Task<IActionResult> PredictOrder(
        [FromBody] OrderPredictionRequest request,
        CancellationToken cancellationToken)
    {
        if (request.Order is null || request.Order.Count == 0)
        {
            return BadRequest(new
            {
                error = "The order object cannot be empty."
            });
        }

        if (request.Items is null || request.Items.Count == 0)
        {
            return BadRequest(new
            {
                error = "At least one order item is required."
            });
        }

        var orderReference = GetOrderReference(request.Order);

        return await ForwardAndPersistPredictionAsync(
            "/predict-order",
            new MlOrderPredictionRequest(
                request.Order,
                request.Items),
            orderReference,
            cancellationToken);
    }

    // ========================================================
    // 3. SHARED ML PREDICTION AND DATABASE PERSISTENCE
    // ========================================================

    private async Task<IActionResult> ForwardAndPersistPredictionAsync<TRequest>(
        string endpoint,
        TRequest mlRequest,
        string? orderReference,
        CancellationToken cancellationToken)
    {
        try
        {
            var client = _httpClientFactory.CreateClient("MLService");

            using var mlResponse = await client.PostAsJsonAsync(
                endpoint,
                mlRequest,
                cancellationToken);

            var responseBody = await mlResponse.Content.ReadAsStringAsync(
                cancellationToken);

            // Preserve FastAPI validation and error responses.
            if (!mlResponse.IsSuccessStatusCode)
            {
                _logger.LogWarning(
                    "ML service endpoint {Endpoint} returned status code {StatusCode}.",
                    endpoint,
                    (int)mlResponse.StatusCode);

                return new ContentResult
                {
                    Content = responseBody,
                    ContentType = "application/json",
                    StatusCode = (int)mlResponse.StatusCode
                };
            }

            var prediction = JsonSerializer.Deserialize<MlPredictionResponse>(
                responseBody,
                new JsonSerializerOptions(JsonSerializerDefaults.Web));

            if (prediction is null ||
                string.IsNullOrWhiteSpace(prediction.ModelVersion) ||
                string.IsNullOrWhiteSpace(prediction.RiskLevel) ||
                prediction.LateDeliveryProbability is < 0 or > 1 ||
                prediction.RiskThreshold is < 0 or > 1)
            {
                _logger.LogError(
                    "ML service endpoint {Endpoint} returned an invalid prediction response.",
                    endpoint);

                return StatusCode(502, new
                {
                    error = "The ML service returned an invalid prediction."
                });
            }

            // Create the database record.
            var record = new PredictionRecord
            {
                OrderReference = string.IsNullOrWhiteSpace(orderReference)
                    ? null
                    : orderReference.Trim(),

                ModelVersion = prediction.ModelVersion,
                LateDeliveryProbability = prediction.LateDeliveryProbability,
                RiskThreshold = prediction.RiskThreshold,
                RiskLevel = prediction.RiskLevel,
                IsHighRisk = prediction.IsHighRisk,
                CreatedAtUtc = DateTime.UtcNow
            };

            _dbContext.PredictionRecords.Add(record);

            await _dbContext.SaveChangesAsync(cancellationToken);

            _logger.LogInformation(
                "Prediction {PredictionId} saved successfully through {Endpoint}.",
                record.Id,
                endpoint);

            return Ok(ToResponse(record));
        }
        catch (OperationCanceledException)
            when (!cancellationToken.IsCancellationRequested)
        {
            return StatusCode(504, new
            {
                error = "The ML prediction service timed out."
            });
        }
        catch (HttpRequestException exception)
        {
            _logger.LogError(
                exception,
                "Could not connect to the ML service.");

            return StatusCode(503, new
            {
                error = "The ML prediction service is unavailable."
            });
        }
        catch (JsonException exception)
        {
            _logger.LogError(
                exception,
                "Could not deserialize the ML prediction response.");

            return StatusCode(502, new
            {
                error = "Invalid response received from the ML service."
            });
        }
        catch (DbUpdateException exception)
        {
            _logger.LogError(
                exception,
                "Could not save the prediction to Supabase.");

            return StatusCode(503, new
            {
                error = "Prediction was generated, but database storage failed."
            });
        }
    }

    // ========================================================
    // 4. PREDICTION HISTORY
    // ========================================================

    // Retrieve recent prediction history.
    [HttpGet]
    public async Task<IActionResult> GetRecent(
        [FromQuery] int limit = 20,
        CancellationToken cancellationToken = default)
    {
        limit = Math.Clamp(limit, 1, 100);

        var records = await _dbContext.PredictionRecords
            .AsNoTracking()
            .OrderByDescending(x => x.CreatedAtUtc)
            .Take(limit)
            .ToListAsync(cancellationToken);

        return Ok(records.Select(ToResponse));
    }

    // Retrieve one prediction by its database ID.
    [HttpGet("{id:guid}")]
    public async Task<IActionResult> GetById(
        Guid id,
        CancellationToken cancellationToken)
    {
        var record = await _dbContext.PredictionRecords
            .AsNoTracking()
            .FirstOrDefaultAsync(
                x => x.Id == id,
                cancellationToken);

        if (record is null)
        {
            return NotFound(new
            {
                error = "Prediction record not found."
            });
        }

        return Ok(ToResponse(record));
    }

    // ========================================================
    // 5. HELPERS
    // ========================================================

    private static string? GetOrderReference(
        Dictionary<string, JsonElement> order)
    {
        if (!order.TryGetValue("order_id", out var orderId))
        {
            return null;
        }

        if (orderId.ValueKind != JsonValueKind.String)
        {
            return null;
        }

        var value = orderId.GetString();

        return string.IsNullOrWhiteSpace(value)
            ? null
            : value.Trim();
    }

    private static PredictionResponse ToResponse(
        PredictionRecord record)
    {
        return new PredictionResponse(
            record.Id,
            record.OrderReference,
            record.ModelVersion,
            record.LateDeliveryProbability,
            record.RiskThreshold,
            record.RiskLevel,
            record.IsHighRisk,
            record.CreatedAtUtc);
    }
}
