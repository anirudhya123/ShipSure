
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

TIMESTAMP_COLUMNS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]


def load_delivered_orders() -> pd.DataFrame:
    """Load delivered orders and parse their timestamps."""

    file_path = RAW_DATA_DIR / "olist_orders_dataset.csv"

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    orders = pd.read_csv(file_path)

    delivered = orders[
        orders["order_status"] == "delivered"
    ].copy()

    for column in TIMESTAMP_COLUMNS:
        delivered[column] = pd.to_datetime(
            delivered[column],
            errors="coerce"
        )

    return delivered


def inspect_anomalies(orders: pd.DataFrame) -> None:
    """Inspect chronological inconsistencies using appropriate comparisons."""

    purchase = orders["order_purchase_timestamp"]
    approved = orders["order_approved_at"]
    carrier = orders["order_delivered_carrier_date"]
    actual = orders["order_delivered_customer_date"]
    estimated = orders["order_estimated_delivery_date"]

    anomaly_conditions = {
        "Actual delivery before approval": (
            actual.notna()
            & approved.notna()
            & (actual < approved)
        ),
        "Estimated calendar date before approval date": (
            estimated.notna()
            & approved.notna()
            & (estimated.dt.normalize() < approved.dt.normalize())
        ),
        "Carrier handover before approval": (
            carrier.notna()
            & approved.notna()
            & (carrier < approved)
        ),
        "Actual delivery before carrier handover": (
            actual.notna()
            & carrier.notna()
            & (actual < carrier)
        ),
        "Approval before purchase": (
            approved.notna()
            & purchase.notna()
            & (approved < purchase)
        ),
    }

    print("\n" + "=" * 75)
    print("SHIPSURE - REFINED TIMESTAMP ANOMALY INSPECTION")
    print("=" * 75)

    print("\nANOMALY COUNTS")

    for description, condition in anomaly_conditions.items():
        print(f"{description}: {int(condition.sum()):,}")

    # Combine all conditions to find unique affected orders.
    any_anomaly = pd.Series(
        False,
        index=orders.index
    )

    for condition in anomaly_conditions.values():
        any_anomaly = any_anomaly | condition

    anomalous_orders = orders.loc[any_anomaly].copy()

    print("\n" + "=" * 75)
    print("OVERALL ANOMALY SUMMARY")
    print("=" * 75)

    print(f"Total delivered orders: {len(orders):,}")
    print(
        "Orders with at least one detected anomaly: "
        f"{len(anomalous_orders):,}"
    )

    # Show how many records violate multiple conditions.
    condition_matrix = pd.DataFrame(
        anomaly_conditions,
        index=orders.index
    )

    violations_per_order = condition_matrix.sum(axis=1)

    print("\nAnomaly overlap:")
    print(
        violations_per_order.value_counts()
        .sort_index()
        .to_string()
    )

    display_columns = [
        "order_id",
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]

    print("\n" + "=" * 75)
    print("SAMPLE ANOMALOUS RECORDS")
    print("=" * 75)

    for description, condition in anomaly_conditions.items():

        matching_orders = orders.loc[
            condition,
            display_columns
        ]

        print("\n" + "-" * 75)
        print(description)
        print("-" * 75)

        print(f"Total matching orders: {len(matching_orders):,}")

        if matching_orders.empty:
            print("No records found.")
        else:
            print(
                matching_orders.head(10).to_string(index=False)
            )


def main() -> None:
    """Run refined timestamp anomaly inspection."""

    print("Loading delivered orders...")

    orders = load_delivered_orders()

    print(f"Loaded {len(orders):,} delivered orders.")

    inspect_anomalies(orders)

    print("\nRefined timestamp anomaly inspection completed.")


if __name__ == "__main__":
    main()
