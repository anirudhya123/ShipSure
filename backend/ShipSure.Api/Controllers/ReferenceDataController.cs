
using Microsoft.AspNetCore.Mvc;

namespace ShipSure.Api.Controllers;

[ApiController]
[Route("api/reference")]
public class ReferenceDataController : ControllerBase
{
    private readonly IHttpClientFactory _httpClientFactory;
    private readonly ILogger<ReferenceDataController> _logger;

    public ReferenceDataController(
        IHttpClientFactory httpClientFactory,
        ILogger<ReferenceDataController> logger)
    {
        _httpClientFactory = httpClientFactory;
        _logger = logger;
    }

    [HttpGet("customers")]
    public Task<IActionResult> SearchCustomers(
        [FromQuery] string? q,
        [FromQuery] int limit = 10,
        CancellationToken cancellationToken = default)
    {
        return SearchReferenceAsync(
            "customers",
            q,
            limit,
            cancellationToken);
    }

    [HttpGet("products")]
    public Task<IActionResult> SearchProducts(
        [FromQuery] string? q,
        [FromQuery] int limit = 10,
        CancellationToken cancellationToken = default)
    {
        return SearchReferenceAsync(
            "products",
            q,
            limit,
            cancellationToken);
    }

    [HttpGet("sellers")]
    public Task<IActionResult> SearchSellers(
        [FromQuery] string? q,
        [FromQuery] string? productId = null,
        [FromQuery] int limit = 10,
        CancellationToken cancellationToken = default)
    {
        var endpoint =
            $"sellers?q={Uri.EscapeDataString(q?.Trim() ?? string.Empty)}" +
            $"&limit={Math.Clamp(limit, 1, 20)}";

        if (!string.IsNullOrWhiteSpace(productId))
        {
            endpoint +=
                $"&product_id={Uri.EscapeDataString(productId.Trim())}";
        }

        return ForwardReferenceAsync(
            endpoint,
            cancellationToken);
    }

    [HttpGet("sample-order")]
    public Task<IActionResult> GetSampleOrder(
        CancellationToken cancellationToken)
    {
        return ForwardReferenceAsync(
            "sample-order",
            cancellationToken);
    }

    private Task<IActionResult> SearchReferenceAsync(
        string referenceType,
        string? query,
        int limit,
        CancellationToken cancellationToken)
    {
        if (string.IsNullOrWhiteSpace(query) || query.Trim().Length < 2)
        {
            return Task.FromResult<IActionResult>(
                BadRequest(new
                {
                    error = "Search query must contain at least two characters."
                }));
        }

        var endpoint =
            $"{referenceType}" +
            $"?q={Uri.EscapeDataString(query.Trim())}" +
            $"&limit={Math.Clamp(limit, 1, 20)}";

        return ForwardReferenceAsync(
            endpoint,
            cancellationToken);
    }

    private async Task<IActionResult> ForwardReferenceAsync(
        string endpoint,
        CancellationToken cancellationToken)
    {
        try
        {
            var client = _httpClientFactory.CreateClient("MLService");

            using var response = await client.GetAsync(
                $"/reference/{endpoint}",
                cancellationToken);

            var responseBody = await response.Content.ReadAsStringAsync(
                cancellationToken);

            if (!response.IsSuccessStatusCode)
            {
                _logger.LogWarning(
                    "ML reference endpoint {Endpoint} returned status {StatusCode}.",
                    endpoint,
                    (int)response.StatusCode);
            }

            return new ContentResult
            {
                Content = responseBody,
                ContentType = "application/json",
                StatusCode = (int)response.StatusCode
            };
        }
        catch (OperationCanceledException)
            when (!cancellationToken.IsCancellationRequested)
        {
            return StatusCode(504, new
            {
                error = "Reference data request timed out."
            });
        }
        catch (HttpRequestException exception)
        {
            _logger.LogError(
                exception,
                "Could not connect to the ML reference service.");

            return StatusCode(503, new
            {
                error = "Reference data search is unavailable."
            });
        }
    }
}
