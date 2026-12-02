
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

TOLERANCE = 0.01
TOP_MISMATCHES = 10


# ---------------------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------------------

def load_dataset(file_name: str) -> pd.DataFrame:
    """Load a raw CSV dataset."""

    file_path = RAW_DATA_DIR / file_name

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    return pd.read_csv(file_path)


# ---------------------------------------------------------------------
# CANDIDATE POPULATION
# ---------------------------------------------------------------------

def identify_candidate_orders(
    orders: pd.DataFrame
) -> pd.DataFrame:
    """Recreate the conservative approval-time candidate population."""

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

    candidate_mask = (
        eligible
        & ~actual_before_approval
        & ~estimated_before_approval
    )

    return orders.loc[
        candidate_mask,
        ["order_id"]
    ].copy()


# ---------------------------------------------------------------------
# ORDER-LEVEL FINANCIAL AGGREGATION
# ---------------------------------------------------------------------

def aggregate_order_items(
    order_items: pd.DataFrame
) -> pd.DataFrame:
    """Calculate item and freight totals per order."""

    items = order_items.copy()

    items["price"] = pd.to_numeric(
        items["price"],
        errors="coerce"
    )

    items["freight_value"] = pd.to_numeric(
        items["freight_value"],
        errors="coerce"
    )

    return (
        items.groupby("order_id")
        .agg(
            item_records=("order_item_id", "count"),
            merchandise_value=("price", "sum"),
            freight_value=("freight_value", "sum"),
            valid_price_records=("price", "count"),
            valid_freight_records=("freight_value", "count"),
        )
        .reset_index()
    )


def aggregate_payments(
    payments: pd.DataFrame
) -> pd.DataFrame:
    """Calculate payment totals and record counts per order."""

    payment_data = payments.copy()

    payment_data["payment_value"] = pd.to_numeric(
        payment_data["payment_value"],
        errors="coerce"
    )

    return (
        payment_data.groupby("order_id")
        .agg(
            payment_records=("payment_sequential", "size"),
            total_payment_value=(
                "payment_value",
                lambda values: values.sum(min_count=1)
            ),
            valid_payment_records=("payment_value", "count"),
        )
        .reset_index()
    )


def build_reconciliation_table(
    candidates: pd.DataFrame,
    order_items: pd.DataFrame,
    payments: pd.DataFrame
) -> pd.DataFrame:
    """Create one financial reconciliation record per candidate order."""

    item_aggregates = aggregate_order_items(order_items)
    payment_aggregates = aggregate_payments(payments)

    reconciliation = candidates.merge(
        item_aggregates,
        on="order_id",
        how="left",
        validate="one_to_one"
    )

    reconciliation = reconciliation.merge(
        payment_aggregates,
        on="order_id",
        how="left",
        validate="one_to_one"
    )

    reconciliation["expected_order_value"] = (
        reconciliation["merchandise_value"]
        + reconciliation["freight_value"]
    )

    reconciliation["value_difference"] = (
        reconciliation["total_payment_value"]
        - reconciliation["expected_order_value"]
    )

    reconciliation["absolute_difference"] = (
        reconciliation["value_difference"].abs()
    )

    return reconciliation


# ---------------------------------------------------------------------
# SUMMARY
# ---------------------------------------------------------------------

def analyze_mismatch_summary(
    reconciliation: pd.DataFrame
) -> pd.DataFrame:
    """Summarize matching and mismatching candidate orders."""

    print("\n" + "=" * 75)
    print("1. FINANCIAL MISMATCH SUMMARY")
    print("=" * 75)

    complete = (
        reconciliation["item_records"].gt(0)
        & reconciliation["payment_records"].gt(0)
        & (
            reconciliation["valid_price_records"]
            == reconciliation["item_records"]
        )
        & (
            reconciliation["valid_freight_records"]
            == reconciliation["item_records"]
        )
        & (
            reconciliation["valid_payment_records"]
            == reconciliation["payment_records"]
        )
        & reconciliation["expected_order_value"].notna()
        & reconciliation["total_payment_value"].notna()
    )

    comparable = reconciliation.loc[complete].copy()

    matching = (
        comparable["absolute_difference"] <= TOLERANCE
    )

    mismatched = comparable.loc[~matching].copy()

    print(f"\nCandidate orders: {len(reconciliation):,}")
    print(f"Comparable orders: {len(comparable):,}")

    print(
        "Orders without payment records: "
        f"{int(reconciliation['payment_records'].isna().sum()):,}"
    )

    print(f"Matching orders: {int(matching.sum()):,}")
    print(f"Mismatched orders: {len(mismatched):,}")

    print(
        "Payment higher than item + freight: "
        f"{int((mismatched['value_difference'] > TOLERANCE).sum()):,}"
    )

    print(
        "Payment lower than item + freight: "
        f"{int((mismatched['value_difference'] < -TOLERANCE).sum()):,}"
    )

    if len(comparable) > 0:
        print(
            "\nMatching percentage: "
            f"{matching.mean() * 100:.2f}%"
        )

    print("\nMismatch counts by payment record count:")

    print(
        mismatched["payment_records"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    return mismatched


# ---------------------------------------------------------------------
# MISSING PAYMENT INVESTIGATION
# ---------------------------------------------------------------------

def inspect_missing_payment_orders(
    reconciliation: pd.DataFrame
) -> None:
    """Print candidate orders without payment records."""

    missing = reconciliation[
        reconciliation["payment_records"].isna()
    ]

    print("\n" + "=" * 75)
    print("2. CANDIDATE ORDERS WITHOUT PAYMENT RECORDS")
    print("=" * 75)

    if missing.empty:
        print("\nNo candidate orders are missing payment records.")
        return

    columns = [
        "order_id",
        "item_records",
        "merchandise_value",
        "freight_value",
        "expected_order_value",
    ]

    print(missing[columns].to_string(index=False))


# ---------------------------------------------------------------------
# PAYMENT TYPE ANALYSIS
# ---------------------------------------------------------------------

def analyze_mismatch_payment_types(
    mismatched: pd.DataFrame,
    payments: pd.DataFrame
) -> None:
    """Check payment methods used in mismatched orders."""

    print("\n" + "=" * 75)
    print("3. PAYMENT METHODS IN MISMATCHED ORDERS")
    print("=" * 75)

    if mismatched.empty:
        print("\nNo mismatched orders to analyze.")
        return

    mismatch_ids = set(mismatched["order_id"])

    mismatch_payments = payments[
        payments["order_id"].isin(mismatch_ids)
    ].copy()

    print("\nPayment records by payment type:")

    print(
        mismatch_payments["payment_type"]
        .value_counts(dropna=False)
        .to_string()
    )

    payment_type_combinations = (
        mismatch_payments.groupby("order_id")["payment_type"]
        .agg(
            lambda values: ", ".join(
                sorted(values.dropna().unique())
            )
        )
        .rename("payment_types")
        .reset_index()
    )

    mismatch_with_types = mismatched.merge(
        payment_type_combinations,
        on="order_id",
        how="left",
        validate="one_to_one"
    )

    print("\nMismatch counts by payment type combination:")

    print(
        mismatch_with_types["payment_types"]
        .fillna("Unknown")
        .value_counts()
        .to_string()
    )


# ---------------------------------------------------------------------
# DETAIL INSPECTION
# ---------------------------------------------------------------------

def inspect_largest_mismatches(
    mismatched: pd.DataFrame,
    order_items: pd.DataFrame,
    payments: pd.DataFrame
) -> None:
    """Print the original item and payment records for the largest mismatches."""

    print("\n" + "=" * 75)
    print(f"4. TOP {TOP_MISMATCHES} FINANCIAL DISCREPANCIES")
    print("=" * 75)

    if mismatched.empty:
        print("\nNo mismatched orders to inspect.")
        return

    largest = mismatched.nlargest(
        TOP_MISMATCHES,
        "absolute_difference"
    )

    for _, order in largest.iterrows():

        order_id = order["order_id"]

        print("\n" + "-" * 75)
        print(f"ORDER ID: {order_id}")
        print("-" * 75)

        print(f"Item records: {int(order['item_records'])}")
        print(f"Payment records: {int(order['payment_records'])}")

        print(
            f"Merchandise value: "
            f"{order['merchandise_value']:.2f}"
        )

        print(
            f"Freight value: "
            f"{order['freight_value']:.2f}"
        )

        print(
            f"Expected order value: "
            f"{order['expected_order_value']:.2f}"
        )

        print(
            f"Total payment value: "
            f"{order['total_payment_value']:.2f}"
        )

        print(
            f"Difference (payment - expected): "
            f"{order['value_difference']:.2f}"
        )

        print("\nOriginal order item records:")

        item_rows = order_items[
            order_items["order_id"] == order_id
        ][
            [
                "order_item_id",
                "product_id",
                "seller_id",
                "price",
                "freight_value",
            ]
        ]

        print(
            item_rows.to_string(index=False)
            if not item_rows.empty
            else "No item records found."
        )

        print("\nOriginal payment records:")

        payment_rows = payments[
            payments["order_id"] == order_id
        ][
            [
                "payment_sequential",
                "payment_type",
                "payment_installments",
                "payment_value",
            ]
        ]

        print(
            payment_rows.to_string(index=False)
            if not payment_rows.empty
            else "No payment records found."
        )


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main() -> None:
    """Run the financial mismatch investigation."""

    print("=" * 75)
    print("SHIPSURE - FINANCIAL MISMATCH INVESTIGATION")
    print("=" * 75)

    print("\nLoading datasets...")

    orders = load_dataset("olist_orders_dataset.csv")
    order_items = load_dataset("olist_order_items_dataset.csv")
    payments = load_dataset("olist_order_payments_dataset.csv")

    print("All required datasets loaded successfully.")

    candidates = identify_candidate_orders(orders)

    print(
        f"\nConservative candidate population: "
        f"{len(candidates):,}"
    )

    reconciliation = build_reconciliation_table(
        candidates,
        order_items,
        payments
    )

    mismatched = analyze_mismatch_summary(
        reconciliation
    )

    inspect_missing_payment_orders(
        reconciliation
    )

    analyze_mismatch_payment_types(
        mismatched,
        payments
    )

    inspect_largest_mismatches(
        mismatched,
        order_items,
        payments
    )

    print("\n" + "=" * 75)
    print("FINANCIAL MISMATCH INVESTIGATION COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
