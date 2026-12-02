
from pathlib import Path

import numpy as np
import pandas as pd


# ------------------------------------------------------------
# SHIPSURE - ORDER COMPOSITION FEATURE ENGINEERING
#
# Builds order-level features from:
# - Order items
# - Product catalogue
#
# Output:
# data/processed/order_composition_features.csv
#
# The target is included for later modelling, but must never
# be used as a predictor.
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

ORDERS_FILE = RAW_DIR / "olist_orders_dataset.csv"
ITEMS_FILE = RAW_DIR / "olist_order_items_dataset.csv"
PRODUCTS_FILE = RAW_DIR / "olist_products_dataset.csv"

OUTPUT_FILE = (
    PROCESSED_DIR / "order_composition_features.csv"
)

EXPECTED_CANDIDATES = 96_394
EXPECTED_LATE_ORDERS = 6_532


def load_csv(file_path: Path) -> pd.DataFrame:
    """Load a CSV and fail clearly if the file is unavailable."""
    if not file_path.exists():
        raise FileNotFoundError(
            f"Required dataset not found: {file_path}"
        )

    return pd.read_csv(file_path)


def build_candidate_cohort(
    orders: pd.DataFrame,
) -> pd.DataFrame:
    """
    Reconstruct the established conservative modelling cohort
    and its corrected late-delivery target.
    """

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

    purchase_before_approval = (
        eligible["order_purchase_timestamp"]
        <= eligible["order_approved_at"]
    )

    approval_before_delivery = (
        eligible["order_delivered_customer_date"]
        >= eligible["order_approved_at"]
    )

    approval_before_estimate = (
        eligible["order_estimated_delivery_date"].dt.normalize()
        >= eligible["order_approved_at"].dt.normalize()
    )

    eligible = eligible[
        purchase_before_approval
        & approval_before_delivery
        & approval_before_estimate
    ].copy()

    return eligible[["order_id", "is_late"]]


def main() -> None:
    print("=" * 75)
    print("SHIPSURE - ORDER COMPOSITION FEATURE ENGINEERING")
    print("=" * 75)

    # --------------------------------------------------------
    # 1. LOAD DATASETS
    # --------------------------------------------------------

    print("\nLoading datasets...")

    orders = load_csv(ORDERS_FILE)
    items = load_csv(ITEMS_FILE)
    products = load_csv(PRODUCTS_FILE)

    print(f"Orders:   {len(orders):,}")
    print(f"Items:    {len(items):,}")
    print(f"Products: {len(products):,}")

    # --------------------------------------------------------
    # 2. VALIDATE REQUIRED COLUMNS
    # --------------------------------------------------------

    required_item_columns = [
        "order_id",
        "order_item_id",
        "product_id",
        "seller_id",
        "price",
        "freight_value",
    ]

    required_product_columns = [
        "product_id",
        "product_category_name",
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm",
    ]

    for column in required_item_columns:
        if column not in items.columns:
            raise ValueError(
                f"Missing column in order items dataset: {column}"
            )

    for column in required_product_columns:
        if column not in products.columns:
            raise ValueError(
                f"Missing column in products dataset: {column}"
            )

    # --------------------------------------------------------
    # 3. RECONSTRUCT THE CANDIDATE COHORT
    # --------------------------------------------------------

    print("\nReconstructing conservative candidate cohort...")

    candidates = build_candidate_cohort(orders)

    candidate_count = len(candidates)
    late_count = int(candidates["is_late"].sum())

    print(f"Candidate orders: {candidate_count:,}")
    print(f"Late orders:      {late_count:,}")
    print(
        f"On-time orders:   "
        f"{candidate_count - late_count:,}"
    )

    if candidate_count != EXPECTED_CANDIDATES:
        raise ValueError(
            f"Expected {EXPECTED_CANDIDATES:,} candidates, "
            f"found {candidate_count:,}."
        )

    if late_count != EXPECTED_LATE_ORDERS:
        raise ValueError(
            f"Expected {EXPECTED_LATE_ORDERS:,} late orders, "
            f"found {late_count:,}."
        )

    print("Candidate cohort and target validation passed.")

    candidate_ids = set(candidates["order_id"])

    # --------------------------------------------------------
    # 4. FILTER ITEM ROWS TO CANDIDATE ORDERS
    # --------------------------------------------------------

    print("\nFiltering order items...")

    candidate_items = items[
        items["order_id"].isin(candidate_ids)
    ].copy()

    print(
        f"Candidate order-item rows: "
        f"{len(candidate_items):,}"
    )

    # Each order item should have a valid order, product,
    # seller, price and freight value.

    required_item_data = [
        "order_id",
        "order_item_id",
        "product_id",
        "seller_id",
        "price",
        "freight_value",
    ]

    if candidate_items[required_item_data].isna().any().any():
        raise ValueError(
            "Missing values detected in required order-item fields."
        )

    for column in ["price", "freight_value"]:
        candidate_items[column] = pd.to_numeric(
            candidate_items[column],
            errors="coerce",
        )

        if candidate_items[column].isna().any():
            raise ValueError(
                f"Invalid numeric values found in {column}."
            )

        if (candidate_items[column] < 0).any():
            raise ValueError(
                f"Negative values found in {column}."
            )

    # Verify that every candidate order has at least one item.
    item_order_counts = (
        candidate_items.groupby("order_id")
        .size()
    )

    missing_item_orders = (
        candidate_ids - set(item_order_counts.index)
    )

    if missing_item_orders:
        raise ValueError(
            f"{len(missing_item_orders):,} candidate orders "
            "have no corresponding item rows."
        )

    # --------------------------------------------------------
    # 5. JOIN PRODUCT CATALOGUE
    # --------------------------------------------------------

    print("\nJoining product catalogue...")

    product_columns = [
        "product_id",
        "product_category_name",
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm",
    ]

    candidate_items = candidate_items.merge(
        products[product_columns],
        on="product_id",
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    unmatched_products = int(
        (candidate_items["_merge"] != "both").sum()
    )

    if unmatched_products:
        raise ValueError(
            f"{unmatched_products:,} candidate item rows "
            "could not be matched to the product catalogue."
        )

    candidate_items.drop(
        columns=["_merge"],
        inplace=True,
    )

    print("All candidate item rows matched to products.")

    # --------------------------------------------------------
    # 6. PREPARE PHYSICAL PRODUCT MEASUREMENTS
    # --------------------------------------------------------

    print("\nPreparing product measurements...")

    physical_columns = [
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm",
    ]

    for column in physical_columns:
        candidate_items[column] = pd.to_numeric(
            candidate_items[column],
            errors="coerce",
        )

    # Weight: retain valid non-negative observations.
    valid_weight = (
        candidate_items["product_weight_g"].notna()
        & (candidate_items["product_weight_g"] >= 0)
    )

    candidate_items["observed_product_weight_g"] = (
        candidate_items["product_weight_g"]
        .where(valid_weight)
    )

    # Volume: require all three dimensions to be present
    # and strictly positive.
    dimension_columns = [
        "product_length_cm",
        "product_height_cm",
        "product_width_cm",
    ]

    valid_dimensions = (
        candidate_items[dimension_columns].notna().all(axis=1)
        & (candidate_items[dimension_columns] > 0).all(axis=1)
    )

    candidate_items["observed_product_volume_cm3"] = np.nan

    candidate_items.loc[
        valid_dimensions,
        "observed_product_volume_cm3",
    ] = (
        candidate_items.loc[
            valid_dimensions,
            "product_length_cm",
        ]
        * candidate_items.loc[
            valid_dimensions,
            "product_height_cm",
        ]
        * candidate_items.loc[
            valid_dimensions,
            "product_width_cm",
        ]
    )

    # --------------------------------------------------------
    # 7. BUILD ORDER-LEVEL COMMERCIAL AND COMPOSITION FEATURES
    # --------------------------------------------------------

    print("\nAggregating order composition features...")

    candidate_items["missing_category_flag"] = (
        candidate_items["product_category_name"]
        .isna()
        .astype(int)
    )

    order_features = (
        candidate_items.groupby("order_id")
        .agg(
            item_count=("order_item_id", "count"),
            distinct_product_count=("product_id", "nunique"),
            distinct_seller_count=("seller_id", "nunique"),

            total_merchandise_value=("price", "sum"),
            average_item_price=("price", "mean"),
            median_item_price=("price", "median"),
            maximum_item_price=("price", "max"),

            total_freight_value=("freight_value", "sum"),
            average_item_freight=("freight_value", "mean"),
            maximum_item_freight=("freight_value", "max"),

            product_category_count=(
                "product_category_name",
                "nunique",
            ),

            missing_category_item_count=(
                "missing_category_flag",
                "sum",
            ),
        )
        .reset_index()
    )

    order_features["freight_to_merchandise_ratio"] = (
        order_features["total_freight_value"]
        / order_features["total_merchandise_value"].replace(
            0,
            np.nan,
        )
    )

    # --------------------------------------------------------
    # 8. AGGREGATE OBSERVED PHYSICAL MEASUREMENTS
    # --------------------------------------------------------

    print("\nAggregating physical product measurements...")

    physical_features = (
        candidate_items.groupby("order_id")
        .agg(
            weight_known_item_count=(
                "observed_product_weight_g",
                "count",
            ),

            observed_product_weight_total_g=(
                "observed_product_weight_g",
                lambda values: values.sum(min_count=1),
            ),

            average_observed_product_weight_g=(
                "observed_product_weight_g",
                "mean",
            ),

            maximum_observed_product_weight_g=(
                "observed_product_weight_g",
                "max",
            ),

            volume_known_item_count=(
                "observed_product_volume_cm3",
                "count",
            ),

            observed_product_volume_total_cm3=(
                "observed_product_volume_cm3",
                lambda values: values.sum(min_count=1),
            ),

            average_observed_product_volume_cm3=(
                "observed_product_volume_cm3",
                "mean",
            ),

            maximum_observed_product_volume_cm3=(
                "observed_product_volume_cm3",
                "max",
            ),
        )
        .reset_index()
    )

    # --------------------------------------------------------
    # 9. COMBINE FEATURES AND TARGET
    # --------------------------------------------------------

    print("\nCombining order features and target...")

    features = candidates.merge(
        order_features,
        on="order_id",
        how="left",
        validate="one_to_one",
    )

    features = features.merge(
        physical_features,
        on="order_id",
        how="left",
        validate="one_to_one",
    )

    if len(features) != EXPECTED_CANDIDATES:
        raise ValueError(
            f"Final row count mismatch: {len(features):,}"
        )

    if features["order_id"].duplicated().any():
        raise ValueError(
            "Duplicate order IDs found in final feature dataset."
        )

    if features[
        ["item_count", "distinct_seller_count"]
    ].isna().any().any():
        raise ValueError(
            "Missing item or seller counts found after aggregation."
        )

    # Coverage expresses how many item rows have usable
    # physical catalogue measurements.
    features["product_weight_coverage"] = (
        features["weight_known_item_count"]
        / features["item_count"]
    )

    features["product_volume_coverage"] = (
        features["volume_known_item_count"]
        / features["item_count"]
    )

    features["all_product_weights_available"] = (
        features["weight_known_item_count"]
        == features["item_count"]
    )

    features["all_product_volumes_available"] = (
        features["volume_known_item_count"]
        == features["item_count"]
    )

    features = features.sort_values(
        "order_id"
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # 10. VALIDATE AND SAVE
    # --------------------------------------------------------

    print("\nValidating final feature dataset...")

    if not features["is_late"].isin([True, False]).all():
        raise ValueError("Invalid target values detected.")

    if (features["item_count"] <= 0).any():
        raise ValueError("Non-positive item counts detected.")

    if (features["distinct_seller_count"] <= 0).any():
        raise ValueError("Non-positive seller counts detected.")

    if (
        features["total_merchandise_value"] < 0
    ).any() or (
        features["total_freight_value"] < 0
    ).any():
        raise ValueError("Negative commercial values detected.")

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    features.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # --------------------------------------------------------
    # 11. REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("ORDER COMPOSITION FEATURE SUMMARY")
    print("=" * 75)

    print(f"\nOrders in output: {len(features):,}")
    print(f"Feature columns:  {len(features.columns) - 1:,}")
    print(f"Target late rate: {features['is_late'].mean() * 100:.2f}%")

    print("\nItem count distribution:")
    print(
        features["item_count"]
        .describe()
        .round(2)
        .to_string()
    )

    multi_item_orders = int(
        (features["item_count"] > 1).sum()
    )

    multi_seller_orders = int(
        (features["distinct_seller_count"] > 1).sum()
    )

    print("\nOrder complexity:")
    print(f"Multi-item orders:  {multi_item_orders:,}")
    print(f"Multi-seller orders: {multi_seller_orders:,}")

    print("\nCommercial value summary:")
    print(
        features[
            [
                "total_merchandise_value",
                "total_freight_value",
                "freight_to_merchandise_ratio",
            ]
        ]
        .describe()
        .round(2)
        .to_string()
    )

    print("\nProduct catalogue coverage:")
    print(
        f"All item weights available: "
        f"{int(features['all_product_weights_available'].sum()):,}"
    )
    print(
        f"All item volumes available: "
        f"{int(features['all_product_volumes_available'].sum()):,}"
    )
    print(
        f"Orders with at least one missing category: "
        f"{int((features['missing_category_item_count'] > 0).sum()):,}"
    )

    print("\nFinal validation:")
    print(f"Unique order IDs: {features['order_id'].nunique():,}")
    print(f"Duplicate order IDs: {features['order_id'].duplicated().sum()}")
    print(f"Output rows: {len(features):,}")
    print(f"Output columns: {len(features.columns):,}")

    print("\nSaved feature dataset:")
    print(OUTPUT_FILE)

    print("\n" + "=" * 75)
    print("ORDER COMPOSITION FEATURE ENGINEERING COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
