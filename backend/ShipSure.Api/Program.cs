using Microsoft.EntityFrameworkCore;
using ShipSure.Api.Data;

var builder = WebApplication.CreateBuilder(args);

builder.Services.AddControllers();

builder.Services.AddOpenApi();

// PostgreSQL database configuration.
var connectionString =
    builder.Configuration.GetConnectionString("DefaultConnection")
    ?? throw new InvalidOperationException(
        "Database connection string is missing.");

builder.Services.AddDbContext<ShipSureDbContext>(options =>
    options.UseNpgsql(connectionString));

// React development CORS policy.
builder.Services.AddCors(options =>
{
    options.AddPolicy("ReactDevelopment", policy =>
    {
        policy
            .WithOrigins(
                "http://localhost:5173",
                "http://127.0.0.1:5173")
            .WithMethods("GET", "POST", "PUT", "DELETE", "OPTIONS")
            .WithHeaders("Content-Type", "Authorization");
    });
});

// Python ML service HTTP client.
builder.Services.AddHttpClient("MLService", client =>
{
    var baseUrl = builder.Configuration["MLService:BaseUrl"]
        ?? throw new InvalidOperationException(
            "MLService:BaseUrl is missing.");

    client.BaseAddress = new Uri(baseUrl);
    client.Timeout = TimeSpan.FromSeconds(30);
});

var app = builder.Build();

if (app.Environment.IsDevelopment())
{
    app.MapOpenApi();
}

app.UseHttpsRedirection();

app.UseCors("ReactDevelopment");

app.UseAuthorization();

app.MapControllers();

app.Run();