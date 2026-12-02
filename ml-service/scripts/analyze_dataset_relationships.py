from pathlib import Path

import pandas as pd


# Locate the project root directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Location of the original CSV datasets.
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


TIMESTAMP_COLUMNS = [
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]


def load_dataset(file_name: str) -> pd.DataFrame:
    """Load a CSV file from the raw dataset directory."""

    file_path = RAW_DATA_DIR / file_name

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    return pd.read_csv(file_path)


def parse_timestamps(
    dataframe: pd.DataFrame,
    columns: list[str]
) -> pd.DataFrame:
    """Convert selected timestamp columns into datetime values."""

    parsed = pd.DataFrame(index=dataframe.index)

    for column in columns:
        parsed[column] = pd.to_datetime(
            dataframe[column],
            errors="coerce"
        )

    return parsed


def calculate_late_target(
    actual: pd.Series,
    estimated: pd.Series
) -> pd.Series:
    """
    Calculate the late-delivery target using calendar dates.

    A delivery is late only when its actual delivery date is
    strictly later than its estimated delivery date.

    Delivery time on the estimated date is considered on time.
    """

    return (
        actual.dt.normalize() > estimated.dt.normalize()
    ).astype("int8")


def print_target_distribution(
    population_name: str,
    actual: pd.Series,
    estimated: pd.Series
) -> None:
    """Print the late and on-time distribution for a population."""

    target = calculate_late_target(actual, estimated)

    total = len(target)
    late_count = int(target.sum())
    on_time_count = total - late_count

    print(f"\n{population_name}")
    print("-" * 75)

    print(f"Total orders: {total:,}")
    print(f"Late deliveries: {late_count:,}")
    print(f"On-time or early deliveries: {on_time_count:,}")

    if total > 0:
        print(
            f"Late delivery percentage: "
            f"{late_count / total * 100:.2f}%"
        )

        print(
            f"On-time/early percentage: "
            f"{on_time_count / total * 100:.2f}%"
        )


def analyze_order_statuses(orders: pd.DataFrame) -> None:
    """Analyze order statuses and missing delivery timestamps."""

    print("\n" + "=" * 75)
    print("1. ORDER STATUS DISTRIBUTION")
    print("=" * 75)

    status_counts = orders["order_status"].value_counts()

    print("\nOrder counts by status:")
    print(status_counts.to_string())

    status_percentages = (
        orders["order_status"].value_counts(normalize=True) * 100
    )

    print("\nPercentage distribution:")
    print(status_percentages.round(2).to_string())

    print("\n" + "=" * 75)
    print("2. MISSING DELIVERY TIMESTAMPS BY STATUS")
    print("=" * 75)

    missing_by_status = (
        orders.groupby("order_status")[TIMESTAMP_COLUMNS]
        .apply(lambda group: group.isna().sum())
    )

    print("\nMissing timestamp counts:")
    print(missing_by_status.to_string())


def analyze_delivery_outcomes(orders: pd.DataFrame) -> None:
    """
    Calculate delivery outcomes for all delivered orders
    with valid actual and estimated delivery dates.
    """

    print("\n" + "=" * 75)
    print("3. DELIVERY OUTCOME ANALYSIS")
    print("=" * 75)

    delivered = orders[
        orders["order_status"] == "delivered"
    ].copy()

    timestamps = parse_timestamps(delivered, TIMESTAMP_COLUMNS)

    actual = timestamps["order_delivered_customer_date"]
    estimated = timestamps["order_estimated_delivery_date"]

    # Both dates are required to calculate the target.
    label_eligible = actual.notna() & estimated.notna()

    eligible_actual = actual.loc[label_eligible]
    eligible_estimated = estimated.loc[label_eligible]

    total_delivered = len(delivered)
    total_eligible = int(label_eligible.sum())

    print(f"\nTotal delivered orders: {total_delivered:,}")

    print(
        "Missing or invalid actual delivery timestamps: "
        f"{int(actual.isna().sum()):,}"
    )

    print(
        "Missing or invalid estimated delivery timestamps: "
        f"{int(estimated.isna().sum()):,}"
    )

    print(f"Label-eligible orders: {total_eligible:,}")

    print_target_distribution(
        "Delivery target distribution across all label-eligible orders",
        eligible_actual,
        eligible_estimated
    )


def analyze_key_uniqueness(
    dataframes: dict[str, pd.DataFrame]
) -> None:
    """Check uniqueness of important dataset identifiers."""

    print("\n" + "=" * 75)
    print("4. PRIMARY AND COMPOSITE KEY UNIQUENESS")
    print("=" * 75)

    key_checks = [
        ("Orders", dataframes["orders"], ["order_id"]),
        ("Customers", dataframes["customers"], ["customer_id"]),
        ("Products", dataframes["products"], ["product_id"]),
        ("Sellers", dataframes["sellers"], ["seller_id"]),
        (
            "Order Items",
            dataframes["order_items"],
            ["order_id", "order_item_id"]
        ),
    ]

    for dataset_name, dataframe, key_columns in key_checks:

        duplicate_count = dataframe.duplicated(
            subset=key_columns
        ).sum()

        unique_key_count = (
            dataframe[key_columns].drop_duplicates().shape[0]
        )

        key_name = " + ".join(key_columns)

        print(f"\nDataset: {dataset_name}")
        print(f"Key: {key_name}")
        print(f"Total rows: {len(dataframe):,}")
        print(f"Unique keys: {unique_key_count:,}")
        print(f"Duplicate key rows: {duplicate_count:,}")


def check_relationship(
    child_dataframe: pd.DataFrame,
    child_column: str,
    parent_dataframe: pd.DataFrame,
    parent_column: str,
    relationship_name: str
) -> None:
    """Check whether child records reference existing parent records."""

    child_keys = child_dataframe[child_column]
    parent_keys = parent_dataframe[parent_column].dropna()

    missing_key_count = int(child_keys.isna().sum())
    valid_child_keys = child_keys.dropna()

    matched_mask = valid_child_keys.isin(parent_keys)

    matched_count = int(matched_mask.sum())
    unmatched_count = int((~matched_mask).sum())

    distinct_unmatched_count = (
        valid_child_keys.loc[~matched_mask].nunique()
    )

    total_valid_keys = len(valid_child_keys)

    coverage_percentage = (
        matched_count / total_valid_keys * 100
        if total_valid_keys > 0
        else 0
    )

    print(f"\nRelationship: {relationship_name}")
    print(f"Matched records: {matched_count:,}")
    print(f"Unmatched records: {unmatched_count:,}")
    print(f"Distinct unmatched IDs: {distinct_unmatched_count:,}")
    print(f"Missing child IDs: {missing_key_count:,}")
    print(f"Relationship coverage: {coverage_percentage:.2f}%")


def analyze_relationship_coverage(
    dataframes: dict[str, pd.DataFrame]
) -> None:
    """Check foreign-key relationships across the datasets."""

    print("\n" + "=" * 75)
    print("5. DATASET RELATIONSHIP COVERAGE")
    print("=" * 75)

    check_relationship(
        dataframes["orders"],
        "customer_id",
        dataframes["customers"],
        "customer_id",
        "Orders -> Customers"
    )

    check_relationship(
        dataframes["order_items"],
        "order_id",
        dataframes["orders"],
        "order_id",
        "Order Items -> Orders"
    )

    check_relationship(
        dataframes["order_items"],
        "product_id",
        dataframes["products"],
        "product_id",
        "Order Items -> Products"
    )

    check_relationship(
        dataframes["order_items"],
        "seller_id",
        dataframes["sellers"],
        "seller_id",
        "Order Items -> Sellers"
    )


def analyze_prediction_eligibility(
    orders: pd.DataFrame
) -> None:
    """
    Audit timestamp validity and identify candidate records
    for an approval-time delivery-risk prediction.
    """

    print("\n" + "=" * 75)
    print("6. PREDICTION ELIGIBILITY AND TIMESTAMP VALIDATION")
    print("=" * 75)

    delivered = orders[
        orders["order_status"] == "delivered"
    ].copy()

    timestamps = parse_timestamps(delivered, TIMESTAMP_COLUMNS)

    # Check whether non-empty source values failed datetime parsing.
    print("\nInvalid non-empty timestamp values:")

    for column in TIMESTAMP_COLUMNS:

        invalid_mask = (
            delivered[column].notna()
            & timestamps[column].isna()
        )

        print(f"{column}: {int(invalid_mask.sum()):,}")

    actual = timestamps["order_delivered_customer_date"]
    estimated = timestamps["order_estimated_delivery_date"]
    approved = timestamps["order_approved_at"]
    carrier = timestamps["order_delivered_carrier_date"]

    # Both actual and estimated dates are needed for the target.
    label_eligible = actual.notna() & estimated.notna()

    # Approval timestamp is also required for an approval-time
    # prediction population.
    approval_eligible = (
        label_eligible
        & approved.notna()
    )

    # ---------------------------------------------------------------
    # Chronological consistency checks
    # ---------------------------------------------------------------

    # Both fields are full timestamps, so compare exact timestamps.
    actual_before_approval = (
        actual.notna()
        & approved.notna()
        & (actual < approved)
    )

    # Estimated delivery is date-only.
    # Compare calendar dates, not the date-only value against
    # the approval timestamp's time component.
    estimated_before_approval = (
        estimated.notna()
        & approved.notna()
        & (
            estimated.dt.normalize()
            < approved.dt.normalize()
        )
    )

    # Both fields are full timestamps.
    carrier_before_approval = (
        carrier.notna()
        & approved.notna()
        & (carrier < approved)
    )

    actual_before_carrier = (
        actual.notna()
        & carrier.notna()
        & (actual < carrier)
    )

    anomaly_checks = {
        "Actual delivery before approval": actual_before_approval,
        "Estimated calendar date before approval date":
            estimated_before_approval,
        "Carrier handover before approval": carrier_before_approval,
        "Actual delivery before carrier handover": actual_before_carrier,
    }

    # ---------------------------------------------------------------
    # Basic population counts
    # ---------------------------------------------------------------

    print("\nTimestamp availability:")

    print(f"Delivered orders: {len(delivered):,}")
    print(f"Label-eligible orders: {int(label_eligible.sum()):,}")

    print(
        "Orders missing approval timestamp: "
        f"{int(approved.isna().sum()):,}"
    )

    print(
        "Approval-time eligible orders: "
        f"{int(approval_eligible.sum()):,}"
    )

    # ---------------------------------------------------------------
    # Chronological anomaly counts
    # ---------------------------------------------------------------

    print("\nChronological consistency checks:")

    for description, anomaly_mask in anomaly_checks.items():

        print(
            f"{description}: "
            f"{int(anomaly_mask.sum()):,}"
        )

    # ---------------------------------------------------------------
    # Conservative candidate population
    # ---------------------------------------------------------------

    # These two checks directly concern whether the order timeline
    # is coherent at the intended prediction point:
    #
    # 1. Actual delivery must not precede approval.
    # 2. Estimated delivery date must not precede approval date.
    #
    # Carrier timestamp anomalies are reported separately. We do not
    # automatically exclude those rows because carrier timestamps
    # are not intended to be approval-time model features.

    approval_actual_anomaly = (
        approval_eligible
        & actual_before_approval
    )

    approval_estimated_anomaly = (
        approval_eligible
        & estimated_before_approval
    )

    approval_screening_anomaly = (
        approval_actual_anomaly
        | approval_estimated_anomaly
    )

    conservative_candidate_mask = (
        approval_eligible
        & ~approval_screening_anomaly
    )

    actual_anomaly_count = int(
        approval_actual_anomaly.sum()
    )

    estimated_anomaly_count = int(
        approval_estimated_anomaly.sum()
    )

    unique_excluded_count = int(
        approval_screening_anomaly.sum()
    )

    candidate_count = int(
        conservative_candidate_mask.sum()
    )

    print("\n" + "=" * 75)
    print("7. APPROVAL-TIME CANDIDATE POPULATION")
    print("=" * 75)

    print(
        "Approval-time eligible orders: "
        f"{int(approval_eligible.sum()):,}"
    )

    print(
        "Excluded: actual delivery before approval: "
        f"{actual_anomaly_count:,}"
    )

    print(
        "Excluded: estimated date before approval date: "
        f"{estimated_anomaly_count:,}"
    )

    print(
        "Unique orders excluded by either screening rule: "
        f"{unique_excluded_count:,}"
    )

    print(
        "Conservative approval-time candidate orders: "
        f"{candidate_count:,}"
    )

    print(
        "\nNote: The two individual exclusion counts can overlap. "
        "The unique exclusion count accounts for that overlap."
    )

    print(
        "\nCarrier-related chronology anomalies are reported above "
        "but are not used as exclusion rules in this candidate "
        "population."
    )

    # ---------------------------------------------------------------
    # Corrected target distributions
    # ---------------------------------------------------------------

    print("\n" + "=" * 75)
    print("8. CORRECTED TARGET DISTRIBUTIONS")
    print("=" * 75)

    # Population A: all orders with valid labels and approval timestamps.
    approval_actual = actual.loc[approval_eligible]
    approval_estimated = estimated.loc[approval_eligible]

    print_target_distribution(
        "A. All approval-time eligible orders",
        approval_actual,
        approval_estimated
    )

    # Population B: conservative population after the two screening rules.
    candidate_actual = actual.loc[conservative_candidate_mask]
    candidate_estimated = estimated.loc[conservative_candidate_mask]

    print_target_distribution(
        "B. Conservative approval-time candidate orders",
        candidate_actual,
        candidate_estimated
    )


def main() -> None:
    """Run the complete dataset relationship analysis."""

    print("=" * 75)
    print("SHIPSURE - DATASET RELATIONSHIP ANALYSIS")
    print("=" * 75)

    print("\nLoading datasets...")

    dataframes = {
        "orders": load_dataset("olist_orders_dataset.csv"),
        "customers": load_dataset("olist_customers_dataset.csv"),
        "order_items": load_dataset("olist_order_items_dataset.csv"),
        "products": load_dataset("olist_products_dataset.csv"),
        "sellers": load_dataset("olist_sellers_dataset.csv"),
    }

    print("All required datasets loaded successfully.")

    analyze_order_statuses(dataframes["orders"])

    analyze_delivery_outcomes(dataframes["orders"])

    analyze_key_uniqueness(dataframes)

    analyze_relationship_coverage(dataframes)

    analyze_prediction_eligibility(dataframes["orders"])

    print("\n" + "=" * 75)
    print("DATASET RELATIONSHIP ANALYSIS COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()