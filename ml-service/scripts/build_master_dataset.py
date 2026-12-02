
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# SHIPSURE - MASTER MODELLING DATASET BUILDER
#
# Feature groups:
# 1. Order composition
# 2. Geographic delivery distances
# 3. Seller historical performance
# 4. Purchase and approval timing
# 5. Customer delivery-promise lead time
#
# Prediction point: After order approval.
# Target: is_late
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

ORDERS_FILE = RAW_DIR / "olist_orders_dataset.csv"

GEOGRAPHIC_FILE = (
    PROCESSED_DIR / "geographic_order_features.csv"
)

COMPOSITION_FILE = (
    PROCESSED_DIR / "order_composition_features.csv"
)

SELLER_HISTORY_FILE = (
    PROCESSED_DIR / "seller_history_features.csv"
)

OUTPUT_FILE = (
    PROCESSED_DIR / "shipsure_master_dataset.csv"
)

EXPECTED_ROWS = 96_394
EXPECTED_LATE = 6_532


# ------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------

def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    return pd.read_csv(path)


def normalize_boolean(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)

    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
    }

    result = (
        series.astype("string")
        .str.strip()
        .str.lower()
        .map(mapping)
    )

    if result.isna().any():
        raise ValueError(
            f"Invalid boolean values in {series.name}."
        )

    return result.astype(bool)


def validate_order_ids(
    dataframe: pd.DataFrame,
    source_name: str,
    expected_ids: set,
) -> None:

    if "order_id" not in dataframe.columns:
        raise ValueError(
            f"{source_name} has no order_id column."
        )

    if dataframe["order_id"].isna().any():
        raise ValueError(
            f"{source_name} has null order IDs."
        )

    if dataframe["order_id"].duplicated().any():
        raise ValueError(
            f"{source_name} has duplicate order IDs."
        )

    actual_ids = set(dataframe["order_id"])

    if actual_ids != expected_ids:
        raise ValueError(
            f"{source_name} order IDs do not match candidates. "
            f"Missing: {len(expected_ids - actual_ids):,}; "
            f"extra: {len(actual_ids - expected_ids):,}."
        )

    print(
        f"PASS  {source_name}: "
        f"{len(actual_ids):,} matching unique orders."
    )


def check_column_collisions(
    left: pd.DataFrame,
    right: pd.DataFrame,
    source_name: str,
) -> None:

    overlapping = (
        set(left.columns) & set(right.columns)
    ) - {"order_id"}

    if overlapping:
        raise ValueError(
            f"Column collisions with {source_name}: "
            f"{sorted(overlapping)}"
        )


# ------------------------------------------------------------
# 1. RECONSTRUCT THE CONSERVATIVE CANDIDATE COHORT
# ------------------------------------------------------------

def build_candidate_cohort(
    orders: pd.DataFrame,
) -> pd.DataFrame:

    print("\nReconstructing conservative candidate cohort...")

    date_columns = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]

    for column in date_columns:
        orders[column] = pd.to_datetime(
            orders[column],
            errors="coerce",
        )

    delivered = orders[
        orders["order_status"] == "delivered"
    ].copy()

    # Compare calendar dates because the estimate is date-only.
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

    eligible = eligible[
        (
            eligible["order_purchase_timestamp"]
            <= eligible["order_approved_at"]
        )
        & (
            eligible["order_approved_at"]
            <= eligible["order_delivered_customer_date"]
        )
        & (
            eligible["order_estimated_delivery_date"].dt.normalize()
            >= eligible["order_approved_at"].dt.normalize()
        )
    ].copy()

    candidates = eligible[
        [
            "order_id",
            "order_purchase_timestamp",
            "order_approved_at",
            "order_estimated_delivery_date",
            "is_late",
        ]
    ].copy()

    late_count = int(candidates["is_late"].sum())

    print(f"Candidate orders: {len(candidates):,}")
    print(f"Late orders:      {late_count:,}")
    print(
        f"On-time orders:   "
        f"{len(candidates) - late_count:,}"
    )

    if len(candidates) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS:,} candidates, "
            f"found {len(candidates):,}."
        )

    if late_count != EXPECTED_LATE:
        raise ValueError(
            f"Expected {EXPECTED_LATE:,} late orders, "
            f"found {late_count:,}."
        )

    print("PASS  Candidate cohort and corrected target.")

    return candidates


# ------------------------------------------------------------
# 2. BUILD PURCHASE, APPROVAL AND DELIVERY-PROMISE FEATURES
# ------------------------------------------------------------

def build_timing_features(
    candidates: pd.DataFrame,
) -> pd.DataFrame:

    print("\nCreating timing and delivery-promise features...")

    features = candidates[
        [
            "order_id",
            "order_purchase_timestamp",
            "order_approved_at",
            "order_estimated_delivery_date",
        ]
    ].copy()

    purchase = features["order_purchase_timestamp"]
    approval = features["order_approved_at"]

    estimated = (
        features["order_estimated_delivery_date"].dt.normalize()
    )

    # Purchase timing.
    features["purchase_year"] = (
        purchase.dt.year.astype("int16")
    )

    features["purchase_month"] = (
        purchase.dt.month.astype("int8")
    )

    features["purchase_day_of_week"] = (
        purchase.dt.day_of_week.astype("int8")
    )

    features["purchase_hour"] = (
        purchase.dt.hour.astype("int8")
    )

    features["purchase_is_weekend"] = (
        features["purchase_day_of_week"] >= 5
    )

    # Approval timing.
    features["approval_year"] = (
        approval.dt.year.astype("int16")
    )

    features["approval_month"] = (
        approval.dt.month.astype("int8")
    )

    features["approval_day_of_week"] = (
        approval.dt.day_of_week.astype("int8")
    )

    features["approval_hour"] = (
        approval.dt.hour.astype("int8")
    )

    features["approval_is_weekend"] = (
        features["approval_day_of_week"] >= 5
    )

    # Payment-approval duration.
    features["purchase_to_approval_hours"] = (
        approval - purchase
    ).dt.total_seconds() / 3600

    # Delivery-promise lead time.
    # The promised date is recorded as a date, so use
    # calendar-day differences rather than exact hours.
    purchase_date = purchase.dt.normalize()
    approval_date = approval.dt.normalize()

    features["estimated_lead_days_from_purchase"] = (
        estimated - purchase_date
    ).dt.days

    features["estimated_lead_days_from_approval"] = (
        estimated - approval_date
    ).dt.days

    lead_columns = [
        "estimated_lead_days_from_purchase",
        "estimated_lead_days_from_approval",
    ]

    if (features["purchase_to_approval_hours"] < 0).any():
        raise ValueError(
            "Negative purchase-to-approval duration detected."
        )

    for column in lead_columns:
        if (features[column] < 0).any():
            raise ValueError(
                f"Negative delivery lead time in {column}."
            )

    if features.isna().any().any():
        raise ValueError(
            "Missing values found in timing features."
        )

    features = features.drop(
        columns=[
            "order_purchase_timestamp",
            "order_approved_at",
            "order_estimated_delivery_date",
        ]
    )

    print(
        f"Created {len(features.columns) - 1} timing features."
    )

    print("Delivery-promise features:")
    print("  - estimated_lead_days_from_purchase")
    print("  - estimated_lead_days_from_approval")

    return features


# ------------------------------------------------------------
# 3. MAIN MASTER DATASET PIPELINE
# ------------------------------------------------------------

def main() -> None:

    print("=" * 75)
    print("SHIPSURE - MASTER MODELLING DATASET BUILDER")
    print("=" * 75)

    # Load raw and processed datasets.
    print("\nLoading datasets...")

    orders = load_csv(ORDERS_FILE)
    geographic = load_csv(GEOGRAPHIC_FILE)
    composition = load_csv(COMPOSITION_FILE)
    seller_history = load_csv(SELLER_HISTORY_FILE)

    for dataframe in [
        orders,
        geographic,
        composition,
        seller_history,
    ]:
        dataframe["order_id"] = (
            dataframe["order_id"].astype("string")
        )

    print(f"Raw orders:                  {len(orders):,}")
    print(f"Geographic features:         {len(geographic):,}")
    print(f"Composition features:        {len(composition):,}")
    print(f"Seller history features:     {len(seller_history):,}")

    # Reconstruct candidates.
    candidates = build_candidate_cohort(orders)

    expected_ids = set(candidates["order_id"])

    # --------------------------------------------------------
    # Validate candidate membership
    # --------------------------------------------------------

    print("\nValidating feature dataset order IDs...")
    print("-" * 75)

    validate_order_ids(
        geographic,
        "Geographic features",
        expected_ids,
    )

    validate_order_ids(
        composition,
        "Order composition features",
        expected_ids,
    )

    validate_order_ids(
        seller_history,
        "Seller history features",
        expected_ids,
    )

    # --------------------------------------------------------
    # Validate target labels
    # --------------------------------------------------------

    print("\nChecking target label consistency...")
    print("-" * 75)

    composition["is_late"] = normalize_boolean(
        composition["is_late"]
    )

    seller_history["is_late"] = normalize_boolean(
        seller_history["is_late"]
    )

    raw_target = (
        candidates.set_index("order_id")["is_late"].sort_index()
    )

    composition_target = (
        composition.set_index("order_id")["is_late"].sort_index()
    )

    seller_target = (
        seller_history.set_index("order_id")["is_late"].sort_index()
    )

    if not raw_target.equals(composition_target):
        raise ValueError(
            "Composition target does not match raw target."
        )

    if not raw_target.equals(seller_target):
        raise ValueError(
            "Seller-history target does not match raw target."
        )

    print("PASS  Composition target matches raw orders.")
    print("PASS  Seller-history target matches raw orders.")

    # --------------------------------------------------------
    # Validate seller counts
    # --------------------------------------------------------

    print("\nChecking seller-count consistency...")

    geographic_counts = (
        geographic.set_index("order_id")["seller_count"]
        .sort_index()
    )

    seller_counts = (
        seller_history.set_index("order_id")["seller_count"]
        .sort_index()
    )

    if not np.array_equal(
        geographic_counts.to_numpy(),
        seller_counts.to_numpy(),
    ):
        raise ValueError(
            "Geographic and seller-history seller counts disagree."
        )

    print("PASS  Geographic and seller-history seller counts match.")

    # Remove duplicate seller count from geographic data.
    geographic = geographic.drop(
        columns=["seller_count"]
    )

    # Remove duplicate target from seller-history data.
    seller_history = seller_history.drop(
        columns=["is_late"]
    )

    # --------------------------------------------------------
    # Build timing features
    # --------------------------------------------------------

    timing = build_timing_features(candidates)

    # --------------------------------------------------------
    # Assemble master dataset
    # --------------------------------------------------------

    print("\nJoining feature datasets...")

    master = composition.copy()

    check_column_collisions(
        master,
        geographic,
        "geographic features",
    )

    master = master.merge(
        geographic,
        on="order_id",
        how="left",
        validate="one_to_one",
    )

    print(f"After geographic join: {len(master):,} rows")

    check_column_collisions(
        master,
        seller_history,
        "seller history features",
    )

    master = master.merge(
        seller_history,
        on="order_id",
        how="left",
        validate="one_to_one",
    )

    print(f"After seller history join: {len(master):,} rows")

    check_column_collisions(
        master,
        timing,
        "timing features",
    )

    master = master.merge(
        timing,
        on="order_id",
        how="left",
        validate="one_to_one",
    )

    print(f"After timing join: {len(master):,} rows")

    # --------------------------------------------------------
    # Final validation
    # --------------------------------------------------------

    print("\nRunning final master dataset checks...")
    print("-" * 75)

    if len(master) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS:,} rows, "
            f"found {len(master):,}."
        )

    if master["order_id"].isna().any():
        raise ValueError("Null order IDs found.")

    if master["order_id"].duplicated().any():
        raise ValueError("Duplicate order IDs found.")

    if set(master["order_id"]) != expected_ids:
        raise ValueError(
            "Master dataset order IDs do not match candidate cohort."
        )

    if master["is_late"].isna().any():
        raise ValueError("Missing target labels found.")

    if int(master["is_late"].sum()) != EXPECTED_LATE:
        raise ValueError("Incorrect target count.")

    numeric_columns = master.select_dtypes(
        include=["number"]
    ).columns

    if np.isinf(
        master[numeric_columns].to_numpy(dtype=float)
    ).any():
        raise ValueError(
            "Infinite numeric values found."
        )

    print("PASS  Expected row count.")
    print("PASS  Unique and non-null order IDs.")
    print("PASS  Exact candidate membership.")
    print("PASS  Correct target labels.")
    print("PASS  No infinite numeric values.")

    # Missing values are deliberately preserved.
    missing_summary = (
        master.drop(
            columns=["order_id", "is_late"]
        )
        .isna()
        .sum()
    )

    missing_summary = missing_summary[
        missing_summary > 0
    ].sort_values(ascending=False)

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    master = master.sort_values(
        "order_id"
    ).reset_index(drop=True)

    output_columns = (
        ["order_id"]
        + [
            column
            for column in master.columns
            if column not in ["order_id", "is_late"]
        ]
        + ["is_late"]
    )

    master = master[output_columns]

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    master.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("SHIPSURE MASTER DATASET SUMMARY")
    print("=" * 75)

    print(f"\nOutput rows:       {len(master):,}")
    print(f"Output columns:    {len(master.columns):,}")
    print(f"Predictor columns: {len(master.columns) - 2:,}")

    print(f"\nLate orders:       {int(master['is_late'].sum()):,}")
    print(f"On-time orders:    {int((~master['is_late']).sum()):,}")
    print(f"Late rate:         {master['is_late'].mean() * 100:.2f}%")

    print("\nFeature groups:")
    print("  - Order composition")
    print("  - Geographic delivery distances")
    print("  - Seller historical performance")
    print("  - Purchase and approval timing")
    print("  - Customer delivery-promise lead time")

    print("\nMissing predictor values:")

    if missing_summary.empty:
        print("None.")
    else:
        print(missing_summary.to_string())

    print("\nTarget: is_late")
    print("Do not include the target among model predictors.")

    print("\nSaved master dataset:")
    print(OUTPUT_FILE)

    print("\n" + "=" * 75)
    print("MASTER DATASET BUILD COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
