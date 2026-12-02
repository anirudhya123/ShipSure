using Microsoft.AspNetCore.Mvc;
using Microsoft.EntityFrameworkCore;
using ShipSure.Api.Data;

namespace ShipSure.Api.Controllers;

[ApiController]
[Route("api/health")]
public class HealthController : ControllerBase
{
    private readonly IHttpClientFactory _httpClientFactory;
    private readonly ShipSureDbContext _dbContext;
    private readonly ILogger<HealthController> _logger;

    public HealthController(
        IHttpClientFactory httpClientFactory,
        ShipSureDbContext dbContext,
        ILogger<HealthController> logger)
    {
        _httpClientFactory = httpClientFactory;
        _dbContext = dbContext;
        _logger = logger;
    }

    [HttpGet]
    public IActionResult GetHealth()
    {
        return Ok(new
        {
            application = "ShipSure",
            service = "ASP.NET Core API",
            status = "healthy"
        });
    }

    [HttpGet("ml-service")]
    public async Task<IActionResult> GetMlServiceHealth(
        CancellationToken cancellationToken)
    {
        try
        {
            var client = _httpClientFactory.CreateClient("MLService");

            using var response = await client.GetAsync(
                "/health",
                cancellationToken);

            var responseBody = await response.Content.ReadAsStringAsync(
                cancellationToken);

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
            return StatusCode(504, new { status = "timeout" });
        }
        catch (HttpRequestException exception)
        {
            _logger.LogError(exception, "ML service health check failed.");

            return StatusCode(503, new { status = "unavailable" });
        }
    }

    [HttpGet("database")]
    public async Task<IActionResult> GetDatabaseHealth(
        CancellationToken cancellationToken)
    {
        try
        {
            var canConnect = await _dbContext.Database.CanConnectAsync(
                cancellationToken);

            if (!canConnect)
            {
                return StatusCode(503, new
                {
                    database = "Supabase PostgreSQL",
                    status = "unavailable"
                });
            }

            return Ok(new
            {
                database = "Supabase PostgreSQL",
                status = "healthy"
            });
        }
        catch (Exception exception)
            when (exception is not OperationCanceledException)
        {
            _logger.LogError(
                exception,
                "Supabase database health check failed.");

            return StatusCode(503, new
            {
                database = "Supabase PostgreSQL",
                status = "unavailable"
            });
        }
    }
}