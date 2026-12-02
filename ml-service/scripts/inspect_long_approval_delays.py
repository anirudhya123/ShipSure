
from pathlib import Path

import pandas as pd


# ------------------------------------------------------------
# SHIPSURE - LONG PURCHASE-TO-APPROVAL DELAY INVESTIGATION
# Uses the established conservative modeling cohort.
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ORDERS_FILE = PROJECT_ROOT / "data" / "raw" / "olist_orders_dataset.csv"

EXPECTED_CANDIDATES = 96_394
EXPECTED_LATE_ORDERS = 6_532

print("=" * 75)
print("SHIPSURE - LONG PURCHASE-TO-APPROVAL DELAY INVESTIGATION")
print("=" * 75)

print("\nLoading orders dataset...")

orders = pd.read_csv(ORDERS_FILE)

required_columns = [
    "order_id",
    "order_status",
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]

missing_columns = [
    column for column in required_columns
    if column not in orders.columns
]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

datetime_columns = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]

for column in datetime_columns:
    orders[column] = pd.to_datetime(
        orders[column],
        errors="coerce",
    )

# ------------------------------------------------------------
# RECONSTRUCT THE ESTABLISHED CONSERVATIVE COHORT
# ------------------------------------------------------------

delivered = orders[
    orders["order_status"] == "delivered"
].copy()

delivered["is_late"] = (
    delivered["order_delivered_customer_date"].dt.normalize()
    > delivered["order_estimated_delivery_date"].dt.normalize()
)

eligible = delivered[
    delivered["order_purchase_timestamp"].notna()
    & delivered["order_approved_at"].notna()
    & delivered["order_delivered_customer_date"].notna()
    & delivered["order_estimated_delivery_date"].notna()
].copy()

# Chronology rule 1:
# Purchase must not occur after approval.
purchase_before_approval = (
    eligible["order_purchase_timestamp"]
    <= eligible["order_approved_at"]
)

# Chronology rule 2:
# Actual delivery must not occur before approval.
# This was missing from the previous version of this audit.
approval_before_delivery = (
    eligible["order_delivered_customer_date"]
    >= eligible["order_approved_at"]
)

# Chronology rule 3:
# The estimated delivery calendar date must not precede
# the approval calendar date.
approval_before_estimate = (
    eligible["order_estimated_delivery_date"].dt.normalize()
    >= eligible["order_approved_at"].dt.normalize()
)

eligible = eligible[
    purchase_before_approval
    & approval_before_delivery
    & approval_before_estimate
].copy()

eligible["purchase_to_approval_hours"] = (
    eligible["order_approved_at"]
    - eligible["order_purchase_timestamp"]
).dt.total_seconds() / 3600

print("\nConservative cohort validation:")
print("-" * 75)
print(f"Candidate orders: {len(eligible):,}")
print(f"Late orders:      {int(eligible['is_late'].sum()):,}")
print(f"On-time orders:   {int((~eligible['is_late']).sum()):,}")
print(
    f"Late rate:        "
    f"{eligible['is_late'].mean() * 100:.2f}%"
)

if len(eligible) != EXPECTED_CANDIDATES:
    raise ValueError(
        f"Cohort mismatch: expected {EXPECTED_CANDIDATES:,}, "
        f"found {len(eligible):,}. Stop and investigate."
    )

if int(eligible["is_late"].sum()) != EXPECTED_LATE_ORDERS:
    raise ValueError(
        f"Target mismatch: expected {EXPECTED_LATE_ORDERS:,} late orders, "
        f"found {int(eligible['is_late'].sum()):,}. Stop and investigate."
    )

print("\nCohort and target counts match the established baseline.")

# ------------------------------------------------------------
# DELAY DISTRIBUTION
# ------------------------------------------------------------

delays = eligible["purchase_to_approval_hours"]

print("\nPurchase-to-approval delay distribution:")
print("-" * 75)

print(
    delays.describe(
        percentiles=[0.50, 0.75, 0.90, 0.95, 0.99, 0.999]
    ).round(2).to_string()
)

print("\nThreshold counts:")
print("-" * 75)

for threshold in [24, 48, 72, 168, 336, 504]:
    count = int((delays > threshold).sum())
    percentage = count / len(eligible) * 100

    print(
        f"More than {threshold:>3} hours "
        f"({threshold / 24:>5.1f} days): "
        f"{count:>6,} orders ({percentage:.3f}%)"
    )

# ------------------------------------------------------------
# LONG-DELAY ORDER INSPECTION
# ------------------------------------------------------------

long_delays = eligible[
    eligible["purchase_to_approval_hours"] > 168
].copy()

long_delays = long_delays.sort_values(
    "purchase_to_approval_hours",
    ascending=False,
)

print("\nOrders with approval delays exceeding 7 days:")
print("-" * 75)
print(f"Total affected orders: {len(long_delays):,}")

display_columns = [
    "order_id",
    "order_purchase_timestamp",
    "order_approved_at",
    "purchase_to_approval_hours",
    "order_estimated_delivery_date",
    "order_delivered_customer_date",
    "is_late",
]

if long_delays.empty:
    print("No orders found above the threshold.")
else:
    print(
        long_delays[display_columns]
        .head(30)
        .to_string(index=False)
    )

# ------------------------------------------------------------
# CHECK WHETHER LONG DELAYS CLUSTER ON APPROVAL DATES
# ------------------------------------------------------------

print("\nLong-delay cases grouped by approval date:")
print("-" * 75)

if long_delays.empty:
    print("No long-delay cases to group.")
else:
    long_delays["approval_date"] = (
        long_delays["order_approved_at"].dt.date
    )

    approval_date_summary = (
        long_delays.groupby("approval_date")
        .agg(
            order_count=("order_id", "count"),
            late_orders=("is_late", "sum"),
        )
    )

    approval_date_summary["late_rate_pct"] = (
        approval_date_summary["late_orders"]
        / approval_date_summary["order_count"]
        * 100
    )

    approval_date_summary = approval_date_summary.sort_values(
        ["order_count", "late_rate_pct"],
        ascending=[False, False],
    )

    print(approval_date_summary.head(15).round(2).to_string())

print("\nLong-delay cases grouped by purchase date:")
print("-" * 75)

if not long_delays.empty:
    long_delays["purchase_date"] = (
        long_delays["order_purchase_timestamp"].dt.date
    )

    purchase_date_summary = (
        long_delays.groupby("purchase_date")
        .agg(
            order_count=("order_id", "count"),
            late_orders=("is_late", "sum"),
        )
    )

    purchase_date_summary["late_rate_pct"] = (
        purchase_date_summary["late_orders"]
        / purchase_date_summary["order_count"]
        * 100
    )

    purchase_date_summary = purchase_date_summary.sort_values(
        ["order_count", "late_rate_pct"],
        ascending=[False, False],
    )

    print(purchase_date_summary.head(15).round(2).to_string())

# ------------------------------------------------------------
# DELAY-BAND COMPARISON
# ------------------------------------------------------------

print("\nDelay-band comparison:")
print("-" * 75)

eligible["approval_delay_band"] = pd.cut(
    eligible["purchase_to_approval_hours"],
    bins=[-1, 24, 48, 72, 168, float("inf")],
    labels=[
        "0-24 hours",
        "24-48 hours",
        "48-72 hours",
        "3-7 days",
        "Over 7 days",
    ],
)

summary = (
    eligible.groupby(
        "approval_delay_band",
        observed=False,
    )
    .agg(
        order_count=("order_id", "count"),
        late_orders=("is_late", "sum"),
        average_delay_hours=("purchase_to_approval_hours", "mean"),
    )
)

summary["late_rate_pct"] = (
    summary["late_orders"] / summary["order_count"] * 100
)

print(summary.round(2).to_string())

print("\n" + "=" * 75)
print("INVESTIGATION COMPLETED")
print("=" * 75)
