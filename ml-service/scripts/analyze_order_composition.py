
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

REQUIRED_COLUMNS = {
    "orders": [
        "order_id",
    ],
    "order_items": [
        "order_id",
        "order_item_id",
        "product_id",
        "seller_id",
        "price",
        "freight_value",
    ],
    "products": [
        "product_id",
        "product_category_name",
    ],
    "payments": [
        "order_id",
        "payment_sequential",
        "payment_type",
        "payment_installments",
        "payment_value",
    ],
}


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


def validate_columns(
    dataframe: pd.DataFrame,
    required_columns: list[str],
    dataset_name: str
) -> None:
    """Verify that all required columns exist."""

    missing_columns = set(required_columns) - set(dataframe.columns)

    if missing_columns:
        raise ValueError(
            f"{dataset_name} is missing columns: "
            f"{sorted(missing_columns)}"
        )


def load_datasets() -> dict[str, pd.DataFrame]:
    """Load and validate all datasets required for this analysis."""

    datasets = {
        "orders": load_dataset("olist_orders_dataset.csv"),
        "order_items": load_dataset("olist_order_items_dataset.csv"),
        "products": load_dataset("olist_products_dataset.csv"),
        "payments": load_dataset("olist_order_payments_dataset.csv"),
    }

    for dataset_name, required_columns in REQUIRED_COLUMNS.items():
        validate_columns(
            datasets[dataset_name],
            required_columns,
            dataset_name
        )

    return datasets


# ---------------------------------------------------------------------
# SUMMARY HELPERS
# ---------------------------------------------------------------------

def summarize_numeric_distribution(
    series: pd.Series,
    metric_name: str
) -> None:
    """Print descriptive statistics for a numeric metric."""

    print(f"\n{metric_name}")
    print("-" * 65)

    values = pd.to_numeric(series, errors="coerce").dropna()

    if values.empty:
        print("No valid values available.")
        return

    statistics = values.describe(
        percentiles=[
            0.50,
            0.75,
            0.90,
            0.95,
            0.99,
        ]
    ).round(2)

    print(statistics.to_string())


def print_frequency_distribution(
    series: pd.Series,
    metric_name: str,
    maximum_rows: int = 20
) -> None:
    """Print the frequency distribution of a metric."""

    print(f"\n{metric_name}")
    print("-" * 65)

    distribution = series.value_counts().sort_index()

    if distribution.empty:
        print("No values available.")
        return

    if len(distribution) <= maximum_rows:
        print(distribution.to_string())
    else:
        print(distribution.head(15).to_string())
        print("...")
        print(distribution.tail(5).to_string())


def print_multiple_record_counts(
    dataframe: pd.DataFrame,
    count_column: str,
    label: str
) -> None:
    """Print how many orders have multiple related records."""

    total_orders = len(dataframe)

    multiple_orders = int(
        (dataframe[count_column] > 1).sum()
    )

    percentage = (
        multiple_orders / total_orders * 100
        if total_orders > 0
        else 0
    )

    print(
        f"{label}: {multiple_orders:,} "
        f"({percentage:.2f}% of all orders)"
    )


# ---------------------------------------------------------------------
# ORDER ITEM AGGREGATION
# ---------------------------------------------------------------------

def analyze_order_items(
    orders: pd.DataFrame,
    order_items: pd.DataFrame
) -> pd.DataFrame:
    """
    Aggregate item-level information into one row per order.

    Calculates:
    - Number of items
    - Number of distinct products
    - Number of distinct sellers
    - Total merchandise value
    - Total freight value
    """

    print("\n" + "=" * 75)
    print("1. ORDER ITEM COMPOSITION")
    print("=" * 75)

    order_items = order_items.copy()

    # Ensure financial columns are numeric.
    order_items["price"] = pd.to_numeric(
        order_items["price"],
        errors="coerce"
    )

    order_items["freight_value"] = pd.to_numeric(
        order_items["freight_value"],
        errors="coerce"
    )

    item_aggregates = (
        order_items.groupby("order_id")
        .agg(
            item_count=("order_item_id", "count"),
            unique_products=("product_id", "nunique"),
            unique_sellers=("seller_id", "nunique"),
            merchandise_value=("price", "sum"),
            freight_value=("freight_value", "sum"),
        )
        .reset_index()
    )

    # Preserve every order, including orders with no item records.
    order_level = orders[["order_id"]].merge(
        item_aggregates,
        on="order_id",
        how="left",
        validate="one_to_one"
    )

    count_columns = [
        "item_count",
        "unique_products",
        "unique_sellers",
    ]

    order_level[count_columns] = (
        order_level[count_columns].fillna(0).astype(int)
    )

    financial_columns = [
        "merchandise_value",
        "freight_value",
    ]

    order_level[financial_columns] = (
        order_level[financial_columns].fillna(0)
    )

    print(f"\nTotal orders: {len(order_level):,}")
    print(f"Total order-item records: {len(order_items):,}")

    print(
        "Orders without item records: "
        f"{int((order_level['item_count'] == 0).sum()):,}"
    )

    print(
        "Order-item aggregation reconciliation: "
        f"{int(order_level['item_count'].sum()):,} "
        f"/ {len(order_items):,} records"
    )

    print_multiple_record_counts(
        order_level,
        "item_count",
        "Orders containing multiple items"
    )

    print_multiple_record_counts(
        order_level,
        "unique_sellers",
        "Orders containing multiple sellers"
    )

    summarize_numeric_distribution(
        order_level["item_count"],
        "Items per order"
    )

    print_frequency_distribution(
        order_level["item_count"],
        "Item count frequency"
    )

    summarize_numeric_distribution(
        order_level["unique_sellers"],
        "Distinct sellers per order"
    )

    summarize_numeric_distribution(
        order_level["merchandise_value"],
        "Merchandise value per order"
    )

    summarize_numeric_distribution(
        order_level["freight_value"],
        "Freight value per order"
    )

    return order_level


# ---------------------------------------------------------------------
# PRODUCT CATEGORY AGGREGATION
# ---------------------------------------------------------------------

def analyze_product_categories(
    order_items: pd.DataFrame,
    products: pd.DataFrame
) -> pd.DataFrame:
    """
    Determine how many distinct product categories
    are represented in each order.
    """

    print("\n" + "=" * 75)
    print("2. PRODUCT CATEGORY COMPOSITION")
    print("=" * 75)

    item_categories = order_items[
        ["order_id", "product_id"]
    ].merge(
        products[
            ["product_id", "product_category_name"]
        ],
        on="product_id",
        how="left",
        validate="many_to_one",
        indicator=True
    )

    unmatched_product_rows = int(
        (item_categories["_merge"] == "left_only").sum()
    )

    missing_category_rows = int(
        item_categories["product_category_name"].isna().sum()
    )

    print(
        f"\nOrder-item records: {len(item_categories):,}"
    )

    print(
        "Items without a matching product record: "
        f"{unmatched_product_rows:,}"
    )

    print(
        "Items with missing product category: "
        f"{missing_category_rows:,}"
    )

    category_aggregates = (
        item_categories.groupby("order_id")
        .agg(
            unique_categories=(
                "product_category_name",
                "nunique"
            ),
            items_missing_category=(
                "product_category_name",
                lambda values: int(values.isna().sum())
            ),
        )
        .reset_index()
    )

    summarize_numeric_distribution(
        category_aggregates["unique_categories"],
        "Distinct product categories per order"
    )

    print_frequency_distribution(
        category_aggregates["unique_categories"],
        "Category count frequency"
    )

    return category_aggregates


# ---------------------------------------------------------------------
# PAYMENT AGGREGATION
# ---------------------------------------------------------------------

def analyze_payments(
    orders: pd.DataFrame,
    payments: pd.DataFrame
) -> pd.DataFrame:
    """
    Aggregate payment-level information into one row per order.

    Calculates:
    - Number of payment records
    - Number of distinct payment types
    - Total payment value
    - Maximum installment count
    """

    print("\n" + "=" * 75)
    print("3. PAYMENT COMPOSITION")
    print("=" * 75)

    payments = payments.copy()

    payments["payment_value"] = pd.to_numeric(
        payments["payment_value"],
        errors="coerce"
    )

    payments["payment_installments"] = pd.to_numeric(
        payments["payment_installments"],
        errors="coerce"
    )

    payment_aggregates = (
        payments.groupby("order_id")
        .agg(
            payment_records=("payment_sequential", "size"),
            unique_payment_types=("payment_type", "nunique"),
            total_payment_value=("payment_value", "sum"),
            max_installments=("payment_installments", "max"),
        )
        .reset_index()
    )

    order_level = orders[["order_id"]].merge(
        payment_aggregates,
        on="order_id",
        how="left",
        validate="one_to_one"
    )

    count_columns = [
        "payment_records",
        "unique_payment_types",
        "max_installments",
    ]

    order_level[count_columns] = (
        order_level[count_columns].fillna(0).astype(int)
    )

    order_level["total_payment_value"] = (
        order_level["total_payment_value"].fillna(0)
    )

    print(f"\nTotal payment records: {len(payments):,}")

    print(
        "Orders without payment records: "
        f"{int((order_level['payment_records'] == 0).sum()):,}"
    )

    print(
        "Payment aggregation reconciliation: "
        f"{int(order_level['payment_records'].sum()):,} "
        f"/ {len(payments):,} records"
    )

    print_multiple_record_counts(
        order_level,
        "payment_records",
        "Orders containing multiple payment records"
    )

    print_multiple_record_counts(
        order_level,
        "unique_payment_types",
        "Orders containing multiple payment types"
    )

    summarize_numeric_distribution(
        order_level["payment_records"],
        "Payment records per order"
    )

    print_frequency_distribution(
        order_level["payment_records"],
        "Payment record count frequency"
    )

    summarize_numeric_distribution(
        order_level["unique_payment_types"],
        "Distinct payment types per order"
    )

    summarize_numeric_distribution(
        order_level["total_payment_value"],
        "Total payment value per order"
    )

    summarize_numeric_distribution(
        order_level["max_installments"],
        "Maximum installments per order"
    )

    print("\nPayment type record distribution:")
    print(
        payments["payment_type"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nPayment value by payment type:")

    payment_type_values = (
        payments.groupby("payment_type", dropna=False)
        ["payment_value"]
        .agg(["count", "sum", "mean"])
        .round(2)
        .sort_values("sum", ascending=False)
    )

    print(payment_type_values.to_string())

    return order_level


# ---------------------------------------------------------------------
# FINAL ORDER-LEVEL SUMMARY
# ---------------------------------------------------------------------

def build_order_level_summary(
    orders: pd.DataFrame,
    item_aggregates: pd.DataFrame,
    category_aggregates: pd.DataFrame,
    payment_aggregates: pd.DataFrame
) -> pd.DataFrame:
    """Combine the separate aggregations into one row per order."""

    print("\n" + "=" * 75)
    print("4. ORDER-LEVEL AGGREGATION")
    print("=" * 75)

    order_level = orders[["order_id"]].copy()

    order_level = order_level.merge(
        item_aggregates,
        on="order_id",
        how="left",
        validate="one_to_one"
    )

    order_level = order_level.merge(
        category_aggregates,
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
        "unique_categories",
        "items_missing_category",
    ]

    order_level[count_columns] = (
        order_level[count_columns].fillna(0).astype(int)
    )

    print(f"\nFinal order-level rows: {len(order_level):,}")
    print(
        "Unique order IDs: "
        f"{order_level['order_id'].nunique():,}"
    )

    print(
        "Duplicate order IDs: "
        f"{int(order_level['order_id'].duplicated().sum()):,}"
    )

    print(
        "Final aggregated columns: "
        f"{len(order_level.columns):,}"
    )

    print("\nFinal order-level column names:")

    for column in order_level.columns:
        print(f"- {column}")

    print(
        "\nAggregation validation: "
        + (
            "PASSED"
            if len(order_level) == orders["order_id"].nunique()
            and order_level["order_id"].is_unique
            else "FAILED"
        )
    )

    return order_level


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main() -> None:
    """Run the order composition analysis."""

    print("=" * 75)
    print("SHIPSURE - ORDER COMPOSITION ANALYSIS")
    print("=" * 75)

    print("\nLoading datasets...")

    datasets = load_datasets()

    print("All required datasets loaded successfully.")

    orders = datasets["orders"]
    order_items = datasets["order_items"]
    products = datasets["products"]
    payments = datasets["payments"]

    print("\nDataset dimensions:")

    for name, dataframe in datasets.items():
        print(
            f"{name}: "
            f"{len(dataframe):,} rows x "
            f"{len(dataframe.columns):,} columns"
        )

    item_aggregates = analyze_order_items(
        orders,
        order_items
    )

    category_aggregates = analyze_product_categories(
        order_items,
        products
    )

    payment_aggregates = analyze_payments(
        orders,
        payments
    )

    build_order_level_summary(
        orders,
        item_aggregates,
        category_aggregates,
        payment_aggregates
    )

    print("\n" + "=" * 75)
    print("ORDER COMPOSITION ANALYSIS COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
