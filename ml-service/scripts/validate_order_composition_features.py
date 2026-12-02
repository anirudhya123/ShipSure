
from pathlib import Path

import numpy as np
import pandas as pd


# ------------------------------------------------------------
# SHIPSURE - INDEPENDENT ORDER COMPOSITION FEATURE VALIDATION
#
# Recalculates expected features from the raw datasets and
# compares them against the saved feature CSV.
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

ORDERS_FILE = RAW_DIR / "olist_orders_dataset.csv"
ITEMS_FILE = RAW_DIR / "olist_order_items_dataset.csv"
PRODUCTS_FILE = RAW_DIR / "olist_products_dataset.csv"

FEATURES_FILE = (
    PROCESSED_DIR / "order_composition_features.csv"
)

EXPECTED_CANDIDATES = 96_394
EXPECTED_LATE_ORDERS = 6_532

NUMERIC_TOLERANCE = 1e-8


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    return pd.read_csv(path)


def build_candidate_cohort(orders: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct the established conservative candidate cohort."""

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


def compare_numeric_column(
    column_name: str,
    actual: pd.DataFrame,
    expected: pd.DataFrame,
) -> bool:
    """Compare numeric columns while allowing CSV float precision."""

    actual_values = pd.to_numeric(
        actual[column_name],
        errors="coerce",
    ).to_numpy(dtype=float)

    expected_values = pd.to_numeric(
        expected[column_name],
        errors="coerce",
    ).to_numpy(dtype=float)

    matches = np.isclose(
        actual_values,
        expected_values,
        rtol=1e-10,
        atol=NUMERIC_TOLERANCE,
        equal_nan=True,
    )

    mismatch_count = int((~matches).sum())

    if mismatch_count == 0:
        print(f"PASS  {column_name}")
        return True

    print(
        f"FAIL  {column_name}: "
        f"{mismatch_count:,} mismatched rows"
    )

    mismatch_positions = np.flatnonzero(~matches)[:5]

    for position in mismatch_positions:
        order_id = actual.index[position]

        print(
            f"      order_id={order_id}, "
            f"saved={actual_values[position]}, "
            f"expected={expected_values[position]}"
        )

    return False


def compare_boolean_column(
    column_name: str,
    actual: pd.DataFrame,
    expected: pd.DataFrame,
) -> bool:
    """Compare boolean columns exactly."""

    actual_values = actual[column_name].astype(bool)
    expected_values = expected[column_name].astype(bool)

    matches = actual_values.eq(expected_values)
    mismatch_count = int((~matches).sum())

    if mismatch_count == 0:
        print(f"PASS  {column_name}")
        return True

    print(
        f"FAIL  {column_name}: "
        f"{mismatch_count:,} mismatched rows"
    )

    mismatch_ids = actual.index[~matches][:5]

    for order_id in mismatch_ids:
        print(
            f"      order_id={order_id}, "
            f"saved={actual.loc[order_id, column_name]}, "
            f"expected={expected.loc[order_id, column_name]}"
        )

    return False


def main() -> None:
    print("=" * 75)
    print("SHIPSURE - ORDER COMPOSITION FEATURE VALIDATION")
    print("=" * 75)

    # --------------------------------------------------------
    # 1. LOAD SOURCE AND OUTPUT FILES
    # --------------------------------------------------------

    print("\nLoading source datasets and generated features...")

    orders = load_csv(ORDERS_FILE)
    items = load_csv(ITEMS_FILE)
    products = load_csv(PRODUCTS_FILE)
    saved = load_csv(FEATURES_FILE)

    print(f"Orders:            {len(orders):,}")
    print(f"Raw item rows:     {len(items):,}")
    print(f"Products:          {len(products):,}")
    print(f"Saved feature rows:{len(saved):,}")

    # --------------------------------------------------------
    # 2. VALIDATE OUTPUT STRUCTURE
    # --------------------------------------------------------

    print("\nChecking output structure...")
    print("-" * 75)

    structure_passed = True

    if saved["order_id"].isna().any():
        print("FAIL  Null order IDs found.")
        structure_passed = False
    else:
        print("PASS  No null order IDs.")

    duplicate_count = int(saved["order_id"].duplicated().sum())

    if duplicate_count:
        print(f"FAIL  Duplicate order IDs: {duplicate_count:,}")
        structure_passed = False
    else:
        print("PASS  No duplicate order IDs.")

    if len(saved) != EXPECTED_CANDIDATES:
        print(
            f"FAIL  Expected {EXPECTED_CANDIDATES:,} rows, "
            f"found {len(saved):,}."
        )
        structure_passed = False
    else:
        print(f"PASS  Expected row count: {EXPECTED_CANDIDATES:,}")

    if len(saved.columns) != 27:
        print(
            f"FAIL  Expected 27 columns, found {len(saved.columns)}."
        )
        structure_passed = False
    else:
        print("PASS  Expected 27 columns.")

    required_output_columns = [
        "order_id",
        "is_late",
        "item_count",
        "distinct_product_count",
        "distinct_seller_count",
        "total_merchandise_value",
        "average_item_price",
        "median_item_price",
        "maximum_item_price",
        "total_freight_value",
        "average_item_freight",
        "maximum_item_freight",
        "product_category_count",
        "missing_category_item_count",
        "weight_known_item_count",
        "observed_product_weight_total_g",
        "average_observed_product_weight_g",
        "maximum_observed_product_weight_g",
        "volume_known_item_count",
        "observed_product_volume_total_cm3",
        "average_observed_product_volume_cm3",
        "maximum_observed_product_volume_cm3",
        "freight_to_merchandise_ratio",
        "product_weight_coverage",
        "product_volume_coverage",
        "all_product_weights_available",
        "all_product_volumes_available",
    ]

    missing_columns = [
        column for column in required_output_columns
        if column not in saved.columns
    ]

    unexpected_columns = [
        column for column in saved.columns
        if column not in required_output_columns
    ]

    if missing_columns:
        print(f"FAIL  Missing columns: {missing_columns}")
        structure_passed = False
    else:
        print("PASS  All expected columns are present.")

    if unexpected_columns:
        print(f"INFO  Additional columns: {unexpected_columns}")

    if not structure_passed:
        raise ValueError(
            "Output structure validation failed. "
            "Fix this before comparing feature values."
        )

    # --------------------------------------------------------
    # 3. RECONSTRUCT CANDIDATE COHORT
    # --------------------------------------------------------

    print("\nReconstructing candidate cohort...")

    candidates = build_candidate_cohort(orders)

    candidate_count = len(candidates)
    late_count = int(candidates["is_late"].sum())

    print(f"Candidate orders: {candidate_count:,}")
    print(f"Late orders:      {late_count:,}")

    if candidate_count != EXPECTED_CANDIDATES:
        raise ValueError(
            f"Candidate count mismatch: {candidate_count:,}"
        )

    if late_count != EXPECTED_LATE_ORDERS:
        raise ValueError(
            f"Late target count mismatch: {late_count:,}"
        )

    candidates = candidates.set_index("order_id").sort_index()

    saved_indexed = (
        saved.set_index("order_id")
        .sort_index()
    )

    if not candidates.index.equals(saved_indexed.index):
        missing_in_output = candidates.index.difference(
            saved_indexed.index
        )

        extra_in_output = saved_indexed.index.difference(
            candidates.index
        )

        raise ValueError(
            "Order ID membership mismatch. "
            f"Missing from output: {len(missing_in_output):,}; "
            f"unexpected in output: {len(extra_in_output):,}."
        )

    print("PASS  Saved output contains exactly the candidate order IDs.")

    # --------------------------------------------------------
    # 4. FILTER AND JOIN RAW ITEM DATA
    # --------------------------------------------------------

    print("\nRecalculating expected features from raw data...")

    candidate_ids = set(candidates.index)

    candidate_items = items[
        items["order_id"].isin(candidate_ids)
    ].copy()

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

    unmatched_count = int(
        (candidate_items["_merge"] != "both").sum()
    )

    if unmatched_count:
        raise ValueError(
            f"Unmatched product rows found: {unmatched_count:,}"
        )

    candidate_items = candidate_items.drop(
        columns=["_merge"]
    )

    # --------------------------------------------------------
    # 5. REBUILD COMMERCIAL AND COMPOSITION FEATURES
    # --------------------------------------------------------

    candidate_items["price"] = pd.to_numeric(
        candidate_items["price"],
        errors="coerce",
    )

    candidate_items["freight_value"] = pd.to_numeric(
        candidate_items["freight_value"],
        errors="coerce",
    )

    candidate_items["missing_category_flag"] = (
        candidate_items["product_category_name"]
        .isna()
        .astype(int)
    )

    expected_order = (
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
    )

    # --------------------------------------------------------
    # 6. REBUILD PHYSICAL MEASUREMENT FEATURES
    # --------------------------------------------------------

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

    valid_weight = (
        candidate_items["product_weight_g"].notna()
        & (candidate_items["product_weight_g"] >= 0)
    )

    candidate_items["observed_product_weight_g"] = (
        candidate_items["product_weight_g"]
        .where(valid_weight)
    )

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
        candidate_items.loc[valid_dimensions, "product_length_cm"]
        * candidate_items.loc[valid_dimensions, "product_height_cm"]
        * candidate_items.loc[valid_dimensions, "product_width_cm"]
    )

    expected_physical = (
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
    )

    # --------------------------------------------------------
    # 7. REBUILD DERIVED FEATURES
    # --------------------------------------------------------

    expected = candidates.join(
        expected_order,
        how="left",
        validate="one_to_one",
    )

    expected = expected.join(
        expected_physical,
        how="left",
        validate="one_to_one",
    )

    expected["freight_to_merchandise_ratio"] = (
        expected["total_freight_value"]
        / expected["total_merchandise_value"].replace(0, np.nan)
    )

    expected["product_weight_coverage"] = (
        expected["weight_known_item_count"]
        / expected["item_count"]
    )

    expected["product_volume_coverage"] = (
        expected["volume_known_item_count"]
        / expected["item_count"]
    )

    expected["all_product_weights_available"] = (
        expected["weight_known_item_count"]
        == expected["item_count"]
    )

    expected["all_product_volumes_available"] = (
        expected["volume_known_item_count"]
        == expected["item_count"]
    )

    expected = expected.sort_index()

    # --------------------------------------------------------
    # 8. COMPARE SAVED VALUES WITH INDEPENDENTLY RECALCULATED
    # --------------------------------------------------------

    print("\nComparing saved values with recalculated values...")
    print("-" * 75)

    comparison_columns = [
        column for column in required_output_columns
        if column not in ["order_id"]
    ]

    passed = 0
    failed = 0

    boolean_columns = [
        "is_late",
        "all_product_weights_available",
        "all_product_volumes_available",
    ]

    for column in comparison_columns:
        if column in boolean_columns:
            result = compare_boolean_column(
                column,
                saved_indexed,
                expected,
            )
        else:
            result = compare_numeric_column(
                column,
                saved_indexed,
                expected,
            )

        if result:
            passed += 1
        else:
            failed += 1

    # --------------------------------------------------------
    # 9. ADDITIONAL BUSINESS RULE CHECKS
    # --------------------------------------------------------

    print("\nAdditional business rule checks:")
    print("-" * 75)

    business_checks = {
        "No order has zero items": (
            saved_indexed["item_count"] > 0
        ).all(),

        "No order has zero sellers": (
            saved_indexed["distinct_seller_count"] > 0
        ).all(),

        "Weight coverage is between 0 and 1": (
            saved_indexed["product_weight_coverage"].between(0, 1)
        ).all(),

        "Volume coverage is between 0 and 1": (
            saved_indexed["product_volume_coverage"].between(0, 1)
        ).all(),

        "Weight coverage flags are consistent": (
            saved_indexed["all_product_weights_available"]
            == (
                saved_indexed["product_weight_coverage"] == 1
            )
        ).all(),

        "Volume coverage flags are consistent": (
            saved_indexed["all_product_volumes_available"]
            == (
                saved_indexed["product_volume_coverage"] == 1
            )
        ).all(),

        "Merchandise values are non-negative": (
            saved_indexed["total_merchandise_value"] >= 0
        ).all(),

        "Freight values are non-negative": (
            saved_indexed["total_freight_value"] >= 0
        ).all(),
    }

    for description, result in business_checks.items():
        if result:
            print(f"PASS  {description}")
            passed += 1
        else:
            print(f"FAIL  {description}")
            failed += 1

    # --------------------------------------------------------
    # 10. SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("VALIDATION SUMMARY")
    print("=" * 75)

    print(f"Candidate orders:       {len(saved_indexed):,}")
    print(f"Output columns:         {len(saved.columns):,}")
    print(f"Compared columns:       {len(comparison_columns):,}")
    print(f"Passed checks:          {passed:,}")
    print(f"Failed checks:          {failed:,}")

    print("\nPhysical measurement coverage:")
    print(
        f"Complete weight data: "
        f"{int(saved_indexed['all_product_weights_available'].sum()):,}"
    )
    print(
        f"Complete volume data: "
        f"{int(saved_indexed['all_product_volumes_available'].sum()):,}"
    )

    if failed:
        raise ValueError(
            f"Validation failed: {failed} check(s) did not pass."
        )

    print("\nALL ORDER COMPOSITION FEATURE VALIDATIONS PASSED.")

    print("\n" + "=" * 75)
    print("VALIDATION COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
