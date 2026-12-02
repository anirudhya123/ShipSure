
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

RECONCILIATION_TOLERANCE = 0.01


# ---------------------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------------------

def load_dataset(file_name: str) -> pd.DataFrame:
    """Load a CSV file from the raw dataset directory."""

    file_path = RAW_DATA_DIR / file_name

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    return pd.read_csv(file_path)


def load_datasets() -> dict[str, pd.DataFrame]:
    """Load datasets required for financial reconciliation."""

    return {
        "orders": load_dataset("olist_orders_dataset.csv"),
        "order_items": load_dataset("olist_order_items_dataset.csv"),
        "payments": load_dataset("olist_order_payments_dataset.csv"),
    }


# ---------------------------------------------------------------------
# PREDICTION COHORT
# ---------------------------------------------------------------------

def identify_candidate_orders(
    orders: pd.DataFrame
) -> pd.Series:
    """
    Recreate the conservative approval-time candidate population.

    Excludes orders with:
    - Missing actual delivery date.
    - Missing estimated delivery date.
    - Missing approval timestamp.
    - Actual delivery before approval.
    - Estimated calendar date before approval date.
    """

    approved = pd.to_datetime(
        orders["order_approved_at"],
        errors="coerce"
    )

    actual = pd.to_datetime(
        orders["order_delivered_customer_date"],
        errors="coerce"
    )

    estimated = pd.to_datetime(
        orders["order_estimated_delivery_date"],
        errors="coerce"
    )

    delivered = orders["order_status"].eq("delivered")

    eligible = (
        delivered
        & approved.notna()
        & actual.notna()
        & estimated.notna()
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

    return (
        eligible
        & ~actual_before_approval
        & ~estimated_before_approval
    )


# ---------------------------------------------------------------------
# ITEM AGGREGATION
# ---------------------------------------------------------------------

def aggregate_order_items(
    order_items: pd.DataFrame
) -> pd.DataFrame:
    """Aggregate merchandise and freight values per order."""

    items = order_items.copy()

    items["price"] = pd.to_numeric(
        items["price"],
        errors="coerce"
    )

    items["freight_value"] = pd.to_numeric(
        items["freight_value"],
        errors="coerce"
    )

    aggregated = (
        items.groupby("order_id")
        .agg(
            item_records=("order_id", "size"),
            merchandise_value=("price", "sum"),
            freight_value=("freight_value", "sum"),
            valid_price_records=("price", "count"),
            valid_freight_records=("freight_value", "count"),
        )
        .reset_index()
    )

    return aggregated


# ---------------------------------------------------------------------
# PAYMENT AGGREGATION
# ---------------------------------------------------------------------

def aggregate_payments(
    payments: pd.DataFrame
) -> pd.DataFrame:
    """Aggregate payment values and record counts per order."""

    payment_data = payments.copy()

    payment_data["payment_value"] = pd.to_numeric(
        payment_data["payment_value"],
        errors="coerce"
    )

    aggregated = (
        payment_data.groupby("order_id")
        .agg(
            payment_records=("order_id", "size"),
            total_payment_value=(
                "payment_value",
                lambda values: values.sum(min_count=1)
            ),
            valid_payment_records=("payment_value", "count"),
        )
        .reset_index()
    )

    return aggregated


# ---------------------------------------------------------------------
# COMBINE ORDER-LEVEL INFORMATION
# ---------------------------------------------------------------------

def build_order_level_dataset(
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    payments: pd.DataFrame
) -> pd.DataFrame:
    """Combine pre-aggregated tables without multiplying order rows."""

    item_aggregates = aggregate_order_items(order_items)
    payment_aggregates = aggregate_payments(payments)

    order_level = orders[
        ["order_id", "order_status"]
    ].copy()

    order_level["is_candidate"] = identify_candidate_orders(orders)

    order_level = order_level.merge(
        item_aggregates,
        on="order_id",
        how="left",
        validate="one_to_one"
    )

    order_level = order_level.merge(
        payment_aggregates,
        on="order_id",
        how="left",
        validate="one_to_one"
    )

    count_columns = [
        "item_records",
        "valid_price_records",
        "valid_freight_records",
        "payment_records",
        "valid_payment_records",
    ]

    order_level[count_columns] = (
        order_level[count_columns]
        .fillna(0)
        .astype(int)
    )

    return order_level


# ---------------------------------------------------------------------
# DATA COVERAGE ANALYSIS
# ---------------------------------------------------------------------

def analyze_data_coverage(
    order_level: pd.DataFrame
) -> None:
    """Check missing item and payment records by order status."""

    print("\n" + "=" * 75)
    print("1. ITEM AND PAYMENT COVERAGE BY ORDER STATUS")
    print("=" * 75)

    coverage = order_level.assign(
        missing_items=order_level["item_records"].eq(0),
        missing_payments=order_level["payment_records"].eq(0),
    )

    summary = (
        coverage.groupby("order_status")
        .agg(
            orders=("order_id", "size"),
            orders_without_items=("missing_items", "sum"),
            orders_without_payments=("missing_payments", "sum"),
        )
        .sort_values("orders", ascending=False)
    )

    print(summary.to_string())


def analyze_candidate_coverage(
    order_level: pd.DataFrame
) -> None:
    """Evaluate item and payment coverage in the candidate population."""

    print("\n" + "=" * 75)
    print("2. CONSERVATIVE CANDIDATE DATA COVERAGE")
    print("=" * 75)

    candidates = order_level[
        order_level["is_candidate"]
    ]

    total = len(candidates)

    print(f"\nCandidate orders: {total:,}")

    print(
        "Orders without item records: "
        f"{int(candidates['item_records'].eq(0).sum()):,}"
    )

    print(
        "Orders without payment records: "
        f"{int(candidates['payment_records'].eq(0).sum()):,}"
    )

    incomplete_item_amounts = (
        (candidates["item_records"] > 0)
        & (
            (candidates["valid_price_records"]
             != candidates["item_records"])
            | (candidates["valid_freight_records"]
               != candidates["item_records"])
        )
    )

    incomplete_payment_amounts = (
        (candidates["payment_records"] > 0)
        & (
            candidates["valid_payment_records"]
            != candidates["payment_records"]
        )
    )

    print(
        "Orders with incomplete item monetary data: "
        f"{int(incomplete_item_amounts.sum()):,}"
    )

    print(
        "Orders with incomplete payment monetary data: "
        f"{int(incomplete_payment_amounts.sum()):,}"
    )


# ---------------------------------------------------------------------
# FINANCIAL RECONCILIATION
# ---------------------------------------------------------------------

def analyze_financial_reconciliation(
    order_level: pd.DataFrame,
    population_name: str,
    population_mask: pd.Series
) -> None:
    """
    Compare merchandise + freight against total payment value.

    Difference is calculated as:

        Total payment value - (Merchandise value + Freight value)

    Positive difference means payment value is higher.
    Negative difference means payment value is lower.
    """

    print("\n" + "=" * 75)
    print(f"FINANCIAL RECONCILIATION: {population_name}")
    print("=" * 75)

    population = order_level.loc[population_mask].copy()

    population["expected_order_value"] = (
        population["merchandise_value"]
        + population["freight_value"]
    )

    # Only compare orders with complete monetary information.
    comparable_mask = (
        population["item_records"].gt(0)
        & population["payment_records"].gt(0)
        & (
            population["valid_price_records"]
            == population["item_records"]
        )
        & (
            population["valid_freight_records"]
            == population["item_records"]
        )
        & (
            population["valid_payment_records"]
            == population["payment_records"]
        )
        & population["expected_order_value"].notna()
        & population["total_payment_value"].notna()
    )

    comparable = population.loc[comparable_mask].copy()

    comparable["value_difference"] = (
        comparable["total_payment_value"]
        - comparable["expected_order_value"]
    )

    comparable["absolute_difference"] = (
        comparable["value_difference"].abs()
    )

    tolerance = RECONCILIATION_TOLERANCE

    matches = comparable["absolute_difference"] <= tolerance

    payment_higher = comparable["value_difference"] > tolerance

    payment_lower = comparable["value_difference"] < -tolerance

    total_population = len(population)
    comparable_count = len(comparable)

    print(f"\nOrders in population: {total_population:,}")

    print(
        "Orders with complete comparable monetary data: "
        f"{comparable_count:,}"
    )

    print(
        "Orders excluded from reconciliation: "
        f"{total_population - comparable_count:,}"
    )

    print(
        f"\nMatching within {tolerance:.2f}: "
        f"{int(matches.sum()):,}"
    )

    print(
        "Payment total higher than item + freight total: "
        f"{int(payment_higher.sum()):,}"
    )

    print(
        "Payment total lower than item + freight total: "
        f"{int(payment_lower.sum()):,}"
    )

    if comparable_count == 0:
        print("\nNo comparable orders available.")
        return

    print(
        "\nPercentage matching within tolerance: "
        f"{matches.mean() * 100:.2f}%"
    )

    print("\nAbsolute difference distribution:")

    print(
        comparable["absolute_difference"]
        .describe(
            percentiles=[0.50, 0.75, 0.90, 0.95, 0.99]
        )
        .round(4)
        .to_string()
    )

    print("\nLargest reconciliation differences:")

    largest_differences = (
        comparable.nlargest(
            10,
            "absolute_difference"
        )[
            [
                "order_id",
                "merchandise_value",
                "freight_value",
                "expected_order_value",
                "total_payment_value",
                "value_difference",
            ]
        ]
        .round(2)
    )

    print(largest_differences.to_string(index=False))


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main() -> None:
    """Run order-level data coverage and financial reconciliation."""

    print("=" * 75)
    print("SHIPSURE - ORDER VALUE CONSISTENCY ANALYSIS")
    print("=" * 75)

    print("\nLoading datasets...")

    datasets = load_datasets()

    print("All required datasets loaded successfully.")

    orders = datasets["orders"]
    order_items = datasets["order_items"]
    payments = datasets["payments"]

    order_level = build_order_level_dataset(
        orders,
        order_items,
        payments
    )

    print("\nOrder-level aggregation validation:")

    print(f"Total orders: {len(order_level):,}")

    print(
        "Unique order IDs: "
        f"{order_level['order_id'].nunique():,}"
    )

    print(
        "Duplicate order IDs: "
        f"{int(order_level['order_id'].duplicated().sum()):,}"
    )

    analyze_data_coverage(order_level)

    analyze_candidate_coverage(order_level)

    all_orders_mask = pd.Series(
        True,
        index=order_level.index
    )

    analyze_financial_reconciliation(
        order_level,
        "ALL ORDERS",
        all_orders_mask
    )

    analyze_financial_reconciliation(
        order_level,
        "CONSERVATIVE CANDIDATE POPULATION",
        order_level["is_candidate"]
    )

    print("\n" + "=" * 75)
    print("ORDER VALUE CONSISTENCY ANALYSIS COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
