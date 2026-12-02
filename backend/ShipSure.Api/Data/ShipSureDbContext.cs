using Microsoft.EntityFrameworkCore;
using ShipSure.Api.Models;

namespace ShipSure.Api.Data;

public class ShipSureDbContext : DbContext
{
    public ShipSureDbContext(
        DbContextOptions<ShipSureDbContext> options)
        : base(options)
    {
    }

    public DbSet<PredictionRecord> PredictionRecords =>
        Set<PredictionRecord>();

    protected override void OnModelCreating(ModelBuilder modelBuilder)
    {
        base.OnModelCreating(modelBuilder);

        modelBuilder.Entity<PredictionRecord>(entity =>
        {
            entity.ToTable("prediction_records");

            entity.HasKey(x => x.Id);

            entity.Property(x => x.Id)
                .HasColumnName("id")
                .ValueGeneratedNever();

            entity.Property(x => x.OrderReference)
                .HasColumnName("order_reference")
                .HasMaxLength(100);

            entity.Property(x => x.ModelVersion)
                .HasColumnName("model_version")
                .HasMaxLength(50)
                .IsRequired();

            entity.Property(x => x.LateDeliveryProbability)
                .HasColumnName("late_delivery_probability")
                .HasPrecision(8, 6);

            entity.Property(x => x.RiskThreshold)
                .HasColumnName("risk_threshold")
                .HasPrecision(8, 6);

            entity.Property(x => x.RiskLevel)
                .HasColumnName("risk_level")
                .HasMaxLength(20)
                .IsRequired();

            entity.Property(x => x.IsHighRisk)
                .HasColumnName("is_high_risk");

            entity.Property(x => x.CreatedAtUtc)
                .HasColumnName("created_at_utc")
                .HasColumnType("timestamp with time zone")
                .HasDefaultValueSql("CURRENT_TIMESTAMP");
        });
    }
}