
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


# ---------------------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------------------

def load_orders() -> pd.DataFrame:
    """Load the original orders dataset."""

    file_path = RAW_DATA_DIR / "olist_orders_dataset.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Orders dataset not found: {file_path}"
        )

    return pd.read_csv(file_path)


# ---------------------------------------------------------------------
# CANDIDATE POPULATION
# ---------------------------------------------------------------------

def prepare_candidate_orders(
    orders: pd.DataFrame
) -> pd.DataFrame:
    """
    Recreate the conservative approval-time candidate population.

    Keep target-only timestamps separate from feature candidates.
    """

    data = orders.copy()

    timestamp_columns = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]

    for column in timestamp_columns:
        data[column] = pd.to_datetime(
            data[column],
            errors="coerce"
        )

    approved = data["order_approved_at"]
    actual = data["order_delivered_customer_date"]
    estimated = data["order_estimated_delivery_date"]

    delivered = data["order_status"].eq("delivered")

    label_eligible = (
        delivered
        & actual.notna()
        & estimated.notna()
    )

    approval_eligible = (
        label_eligible
        & approved.notna()
    )

    actual_before_approval = (
        actual.notna()
        & approved.notna()
        & (actual < approved)
    )

    estimated_before_approval = (
        estimated.notna()
        & approved.notna()
        & (
            estimated.dt.normalize()
            < approved.dt.normalize()
        )
    )

    candidate_mask = (
        approval_eligible
        & ~actual_before_approval
        & ~estimated_before_approval
    )

    candidates = data.loc[candidate_mask].copy()

    # Target definition: actual calendar delivery date is later
    # than the estimated calendar delivery date.
    candidates["is_late"] = (
        candidates["order_delivered_customer_date"].dt.normalize()
        > candidates["order_estimated_delivery_date"].dt.normalize()
    ).astype("int8")

    return candidates


# ---------------------------------------------------------------------
# FEATURE CANDIDATE PREPARATION
# ---------------------------------------------------------------------

def build_timing_analysis(
    candidates: pd.DataFrame
) -> pd.DataFrame:
    """
    Derive timing fields available at the approval-time prediction point.

    Actual delivery is used only for the target and never as a feature.
    """

    data = candidates.copy()

    purchase = data["order_purchase_timestamp"]
    approved = data["order_approved_at"]
    estimated = data["order_estimated_delivery_date"]

    data["purchase_hour"] = purchase.dt.hour

    data["purchase_day_of_week"] = (
        purchase.dt.dayofweek
    )

    data["purchase_day_name"] = (
        purchase.dt.day_name()
    )

    data["purchase_month"] = (
        purchase.dt.month
    )

    data["purchase_year_month"] = (
        purchase.dt.to_period("M").astype(str)
    )

    data["purchase_is_weekend"] = (
        purchase.dt.dayofweek >= 5
    )

    data["approval_hour"] = approved.dt.hour

    data["approval_day_of_week"] = (
        approved.dt.dayofweek
    )

    data["approval_day_name"] = (
        approved.dt.day_name()
    )

    data["approval_month"] = (
        approved.dt.month
    )

    data["approval_year_month"] = (
        approved.dt.to_period("M").astype(str)
    )

    data["approval_is_weekend"] = (
        approved.dt.dayofweek >= 5
    )

    # Elapsed time from order placement to payment approval.
    data["purchase_to_approval_hours"] = (
        approved - purchase
    ).dt.total_seconds() / 3600

    # Estimated delivery lead times use calendar-day differences.
    # These are candidate features, pending confirmation that the
    # customer-facing estimate was available by order approval.
    data["estimated_lead_days_from_purchase"] = (
        estimated.dt.normalize()
        - purchase.dt.normalize()
    ).dt.days

    data["estimated_lead_days_from_approval"] = (
        estimated.dt.normalize()
        - approved.dt.normalize()
    ).dt.days

    return data


# ---------------------------------------------------------------------
# SUMMARY HELPERS
# ---------------------------------------------------------------------

def print_numeric_distribution(
    series: pd.Series,
    metric_name: str
) -> None:
    """Print descriptive statistics for a numeric metric."""

    print(f"\n{metric_name}")
    print("-" * 65)

    values = pd.to_numeric(
        series,
        errors="coerce"
    ).dropna()

    if values.empty:
        print("No valid values available.")
        return

    print(
        values.describe(
            percentiles=[
                0.50,
                0.75,
                0.90,
                0.95,
                0.99,
            ]
        ).round(2).to_string()
    )


def print_frequency_distribution(
    series: pd.Series,
    metric_name: str
) -> None:
    """Print a categorical or discrete frequency distribution."""

    print(f"\n{metric_name}")
    print("-" * 65)

    print(
        series.value_counts(
            dropna=False
        ).sort_index().to_string()
    )


# ---------------------------------------------------------------------
# TIMESTAMP VALIDATION
# ---------------------------------------------------------------------

def analyze_timestamp_validity(
    data: pd.DataFrame
) -> None:
    """Inspect timestamp availability and chronology."""

    print("\n" + "=" * 75)
    print("1. TIMESTAMP AVAILABILITY AND VALIDITY")
    print("=" * 75)

    timestamp_columns = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_estimated_delivery_date",
    ]

    for column in timestamp_columns:

        missing_count = int(
            data[column].isna().sum()
        )

        print(
            f"{column} missing: {missing_count:,}"
        )

    purchase = data["order_purchase_timestamp"]
    approved = data["order_approved_at"]
    estimated = data["order_estimated_delivery_date"]

    purchase_after_approval = (
        purchase > approved
    )

    print(
        "\nPurchase timestamp after approval timestamp: "
        f"{int(purchase_after_approval.sum()):,}"
    )

    negative_purchase_approval = (
        (approved - purchase).dt.total_seconds() < 0
    )

    print(
        "Negative purchase-to-approval durations: "
        f"{int(negative_purchase_approval.sum()):,}"
    )

    estimated_before_approval = (
        estimated.dt.normalize()
        < approved.dt.normalize()
    )

    print(
        "Estimated calendar date before approval date: "
        f"{int(estimated_before_approval.sum()):,}"
    )


# ---------------------------------------------------------------------
# TARGET DISTRIBUTION
# ---------------------------------------------------------------------

def analyze_target_distribution(
    data: pd.DataFrame
) -> None:
    """Report the corrected late-delivery class distribution."""

    print("\n" + "=" * 75)
    print("2. DELIVERY TARGET DISTRIBUTION")
    print("=" * 75)

    total = len(data)

    late_count = int(
        data["is_late"].sum()
    )

    on_time_count = total - late_count

    print(f"\nCandidate orders: {total:,}")

    print(f"Late deliveries: {late_count:,}")

    print(
        f"On-time or early deliveries: "
        f"{on_time_count:,}"
    )

    print(
        f"Late delivery rate: "
        f"{late_count / total * 100:.2f}%"
    )

    print(
        f"On-time/early rate: "
        f"{on_time_count / total * 100:.2f}%"
    )


# ---------------------------------------------------------------------
# PURCHASE AND APPROVAL TIMING
# ---------------------------------------------------------------------

def analyze_purchase_and_approval_times(
    data: pd.DataFrame
) -> None:
    """Analyze purchase and approval time distributions."""

    print("\n" + "=" * 75)
    print("3. PURCHASE AND APPROVAL TIMING")
    print("=" * 75)

    print_frequency_distribution(
        data["purchase_hour"],
        "Orders by purchase hour"
    )

    print_frequency_distribution(
        data["purchase_day_name"],
        "Orders by purchase weekday"
    )

    print_frequency_distribution(
        data["approval_hour"],
        "Orders by approval hour"
    )

    print_frequency_distribution(
        data["approval_day_name"],
        "Orders by approval weekday"
    )

    print_frequency_distribution(
        data["purchase_month"],
        "Orders by purchase month number"
    )

    print_frequency_distribution(
        data["purchase_year_month"],
        "Orders by purchase year and month"
    )

    print_frequency_distribution(
        data["purchase_is_weekend"],
        "Purchase weekday/weekend distribution"
    )

    print_frequency_distribution(
        data["approval_is_weekend"],
        "Approval weekday/weekend distribution"
    )


# ---------------------------------------------------------------------
# ELAPSED TIME ANALYSIS
# ---------------------------------------------------------------------

def analyze_elapsed_times(
    data: pd.DataFrame
) -> None:
    """Analyze approval delay and promised delivery lead time."""

    print("\n" + "=" * 75)
    print("4. ELAPSED TIME AND ESTIMATED DELIVERY LEAD TIME")
    print("=" * 75)

    print_numeric_distribution(
        data["purchase_to_approval_hours"],
        "Purchase-to-approval duration (hours)"
    )

    print_numeric_distribution(
        data["estimated_lead_days_from_purchase"],
        "Estimated delivery lead time from purchase (days)"
    )

    print_numeric_distribution(
        data["estimated_lead_days_from_approval"],
        "Estimated delivery lead time from approval (days)"
    )

    print("\nLongest purchase-to-approval delays:")

    longest_delays = data.nlargest(
        10,
        "purchase_to_approval_hours"
    )[
        [
            "order_id",
            "order_purchase_timestamp",
            "order_approved_at",
            "purchase_to_approval_hours",
        ]
    ].copy()

    longest_delays["purchase_to_approval_hours"] = (
        longest_delays["purchase_to_approval_hours"].round(2)
    )

    print(
        longest_delays.to_string(index=False)
    )


# ---------------------------------------------------------------------
# EXPLORATORY TARGET ANALYSIS
# ---------------------------------------------------------------------

def analyze_late_rate_by_calendar_features(
    data: pd.DataFrame
) -> None:
    """
    Explore late-delivery rate against purchase-time features.

    These are descriptive statistics, not evidence of causation
    or confirmation that a variable will improve model performance.
    """

    print("\n" + "=" * 75)
    print("5. EXPLORATORY LATE RATE BY PURCHASE TIMING")
    print("=" * 75)

    weekday_summary = (
        data.groupby("purchase_day_of_week")
        .agg(
            orders=("order_id", "size"),
            late_orders=("is_late", "sum"),
            late_rate=("is_late", "mean"),
        )
    )

    weekday_names = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]

    weekday_summary.index = [
        weekday_names[index]
        for index in weekday_summary.index
    ]

    weekday_summary["late_rate"] *= 100

    print("\nLate-delivery rate by purchase weekday:")

    print(
        weekday_summary.round(2).to_string()
    )

    hour_summary = (
        data.groupby("purchase_hour")
        .agg(
            orders=("order_id", "size"),
            late_orders=("is_late", "sum"),
            late_rate=("is_late", "mean"),
        )
    )

    hour_summary["late_rate"] *= 100

    print("\nLate-delivery rate by purchase hour:")

    print(
        hour_summary.round(2).to_string()
    )

    weekend_summary = (
        data.groupby("purchase_is_weekend")
        .agg(
            orders=("order_id", "size"),
            late_orders=("is_late", "sum"),
            late_rate=("is_late", "mean"),
        )
    )

    weekend_summary["late_rate"] *= 100

    print("\nLate-delivery rate: weekday vs weekend purchase")

    print(
        weekend_summary.round(2).to_string()
    )

    month_summary = (
        data.groupby("purchase_year_month")
        .agg(
            orders=("order_id", "size"),
            late_orders=("is_late", "sum"),
            late_rate=("is_late", "mean"),
        )
    )

    month_summary["late_rate"] *= 100

    print("\nLate-delivery rate by purchase month:")

    print(
        month_summary.round(2).to_string()
    )


# ---------------------------------------------------------------------
# FEATURE AVAILABILITY SUMMARY
# ---------------------------------------------------------------------

def summarize_candidate_features(
    data: pd.DataFrame
) -> None:
    """
    Summarize candidate features that are derived from information
    available at or before order approval.

    The estimated delivery lead-time features require confirmation
    of their point-in-time availability before final approval.
    """

    print("\n" + "=" * 75)
    print("6. APPROVAL-TIME FEATURE CANDIDATES")
    print("=" * 75)

    feature_columns = [
        "purchase_hour",
        "purchase_day_of_week",
        "purchase_month",
        "purchase_is_weekend",
        "approval_hour",
        "approval_day_of_week",
        "approval_month",
        "approval_is_weekend",
        "purchase_to_approval_hours",
        "estimated_lead_days_from_purchase",
        "estimated_lead_days_from_approval",
    ]

    print("\nCandidate feature names:")

    for column in feature_columns:
        missing = int(
            data[column].isna().sum()
        )

        print(
            f"- {column}: {missing:,} missing values"
        )

    print(
        "\nNote: Actual delivery timestamps are used only to derive "
        "the target. They are not included in this feature list."
    )

    print(
        "\nNote: Estimated delivery lead-time features remain "
        "provisional until we establish that the customer-facing "
        "estimate is available by the approval-time prediction point."
    )


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main() -> None:
    """Run order timing and temporal feature analysis."""

    print("=" * 75)
    print("SHIPSURE - ORDER TIMING ANALYSIS")
    print("=" * 75)

    print("\nLoading orders dataset...")

    orders = load_orders()

    print(
        f"Orders loaded: {len(orders):,}"
    )

    candidates = prepare_candidate_orders(
        orders
    )

    print(
        f"Conservative candidate orders: "
        f"{len(candidates):,}"
    )

    timing_data = build_timing_analysis(
        candidates
    )

    analyze_timestamp_validity(
        timing_data
    )

    analyze_target_distribution(
        timing_data
    )

    analyze_purchase_and_approval_times(
        timing_data
    )

    analyze_elapsed_times(
        timing_data
    )

    analyze_late_rate_by_calendar_features(
        timing_data
    )

    summarize_candidate_features(
        timing_data
    )

    print("\n" + "=" * 75)
    print("ORDER TIMING ANALYSIS COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
