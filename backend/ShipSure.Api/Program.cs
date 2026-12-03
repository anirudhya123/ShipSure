using Microsoft.EntityFrameworkCore;
using ShipSure.Api.Data;

var builder = WebApplication.CreateBuilder(args);

builder.Services.AddControllers();
builder.Services.AddOpenApi();

// PostgreSQL connection.
var connectionString =
    builder.Configuration.GetConnectionString("DefaultConnection")
    ?? throw new InvalidOperationException(
        "Database connection string is missing.");

builder.Services.AddDbContext<ShipSureDbContext>(options =>
    options.UseNpgsql(connectionString));

// CORS: local development plus the deployed React dashboard.
var allowedOrigins = new List<string>
{
    "http://localhost:5173",
    "http://127.0.0.1:5173"
};

var frontendOrigin = builder.Configuration["Frontend:Origin"];

if (!string.IsNullOrWhiteSpace(frontendOrigin))
{
    if (!frontendOrigin.StartsWith("http://", StringComparison.OrdinalIgnoreCase)
        && !frontendOrigin.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
    {
        frontendOrigin = $"https://{frontendOrigin}";
    }

    allowedOrigins.Add(frontendOrigin.TrimEnd('/'));
}

builder.Services.AddCors(options =>
{
    options.AddPolicy("ReactDevelopment", policy =>
    {
        policy
            .WithOrigins(allowedOrigins.Distinct(StringComparer.OrdinalIgnoreCase).ToArray())
            .WithMethods("GET", "POST", "PUT", "DELETE", "OPTIONS")
            .WithHeaders("Content-Type", "Authorization");
    });
});

// FastAPI URL. Render supplies its external hostname without a scheme.
var mlServiceBaseUrl =
    builder.Configuration["MLService:BaseUrl"]
    ?? throw new InvalidOperationException(
        "MLService:BaseUrl is missing.");

if (!mlServiceBaseUrl.StartsWith("http://", StringComparison.OrdinalIgnoreCase)
    && !mlServiceBaseUrl.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
{
    mlServiceBaseUrl = $"https://{mlServiceBaseUrl}";
}

var mlTimeoutSeconds =
    builder.Configuration.GetValue<int?>("MLService:TimeoutSeconds") ?? 120;

builder.Services.AddHttpClient("MLService", client =>
{
    client.BaseAddress = new Uri(mlServiceBaseUrl);
    client.Timeout = TimeSpan.FromSeconds(mlTimeoutSeconds);
});

var app = builder.Build();

if (app.Environment.IsDevelopment())
{
    app.MapOpenApi();
}

// Render terminates public HTTPS at its load balancer.
// The application receives HTTP internally.
app.UseCors("ReactDevelopment");
app.UseAuthorization();

app.MapControllers();

app.Run();