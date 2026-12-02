
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

EARTH_RADIUS_KM = 6371.0088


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
    """Load datasets needed for geographic spread analysis."""

    return {
        "orders": load_dataset("olist_orders_dataset.csv"),
        "customers": load_dataset("olist_customers_dataset.csv"),
        "sellers": load_dataset("olist_sellers_dataset.csv"),
        "order_items": load_dataset("olist_order_items_dataset.csv"),
        "geolocation": load_dataset("olist_geolocation_dataset.csv"),
    }


# ---------------------------------------------------------------------
# POSTAL-CODE NORMALIZATION
# ---------------------------------------------------------------------

def normalize_zip_prefix(series: pd.Series) -> pd.Series:
    """Normalize postal-code prefixes to five-character strings."""

    normalized = (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(5)
    )

    return normalized.mask(
        normalized.isna() | normalized.eq("")
    )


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
        ["order_id", "customer_id"]
    ].copy()


# ---------------------------------------------------------------------
# HAVERSINE DISTANCE
# ---------------------------------------------------------------------

def calculate_haversine_distance(
    latitude_1: np.ndarray,
    longitude_1: np.ndarray,
    latitude_2: np.ndarray,
    longitude_2: np.ndarray
) -> np.ndarray:
    """
    Calculate great-circle distance between coordinate pairs.

    All input arrays must contain decimal degrees.
    Returns distances in kilometres.
    """

    latitude_1 = np.radians(latitude_1)
    longitude_1 = np.radians(longitude_1)

    latitude_2 = np.radians(latitude_2)
    longitude_2 = np.radians(longitude_2)

    delta_latitude = latitude_2 - latitude_1
    delta_longitude = longitude_2 - longitude_1

    haversine_value = (
        np.sin(delta_latitude / 2) ** 2
        + np.cos(latitude_1)
        * np.cos(latitude_2)
        * np.sin(delta_longitude / 2) ** 2
    )

    # Protect against floating-point rounding outside [0, 1].
    haversine_value = np.clip(
        haversine_value,
        0.0,
        1.0
    )

    angular_distance = 2 * np.arcsin(
        np.sqrt(haversine_value)
    )

    return EARTH_RADIUS_KM * angular_distance


# ---------------------------------------------------------------------
# BUILD GEOLOCATION REFERENCE AND SPREAD METRICS
# ---------------------------------------------------------------------

def build_geolocation_reference(
    geolocation: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build one median coordinate per postal-code prefix.

    Exact duplicate rows are removed for coordinate analysis.
    Distinct coordinate pairs are retained.

    Also calculate how far each coordinate lies from its
    prefix's median coordinate.
    """

    print("\n" + "=" * 75)
    print("1. GEOLOCATION COORDINATE SPREAD")
    print("=" * 75)

    geo = geolocation.copy()

    geo["_zip_prefix"] = normalize_zip_prefix(
        geo["geolocation_zip_code_prefix"]
    )

    geo["_latitude"] = pd.to_numeric(
        geo["geolocation_lat"],
        errors="coerce"
    )

    geo["_longitude"] = pd.to_numeric(
        geo["geolocation_lng"],
        errors="coerce"
    )

    valid_mask = (
        geo["_zip_prefix"].notna()
        & geo["_latitude"].between(-90, 90)
        & geo["_longitude"].between(-180, 180)
    )

    valid_geo = geo.loc[valid_mask].copy()

    # One observation per distinct coordinate pair per prefix.
    unique_coordinates = valid_geo.drop_duplicates(
        subset=[
            "_zip_prefix",
            "_latitude",
            "_longitude",
        ]
    ).copy()

    # One median reference coordinate per prefix.
    reference = (
        unique_coordinates.groupby("_zip_prefix")
        .agg(
            median_latitude=("_latitude", "median"),
            median_longitude=("_longitude", "median"),
            coordinate_pair_count=("_latitude", "size"),
        )
        .reset_index()
    )

    # Count metadata variation using the original valid rows.
    metadata = (
        valid_geo.groupby("_zip_prefix")
        .agg(
            distinct_cities=(
                "geolocation_city",
                "nunique"
            ),
            distinct_states=(
                "geolocation_state",
                "nunique"
            ),
        )
        .reset_index()
    )

    reference = reference.merge(
        metadata,
        on="_zip_prefix",
        how="left",
        validate="one_to_one"
    )

    # Attach each unique point to its prefix's median coordinate.
    points = unique_coordinates.merge(
        reference[
            [
                "_zip_prefix",
                "median_latitude",
                "median_longitude",
            ]
        ],
        on="_zip_prefix",
        how="left",
        validate="many_to_one"
    )

    points["distance_from_median_km"] = (
        calculate_haversine_distance(
            points["_latitude"].to_numpy(dtype=float),
            points["_longitude"].to_numpy(dtype=float),
            points["median_latitude"].to_numpy(dtype=float),
            points["median_longitude"].to_numpy(dtype=float),
        )
    )

    # Summarize geographic spread per postal-code prefix.
    spread = (
        points.groupby("_zip_prefix")
        .agg(
            median_radius_km=(
                "distance_from_median_km",
                "median"
            ),
            p90_radius_km=(
                "distance_from_median_km",
                lambda values: values.quantile(0.90)
            ),
            max_radius_km=(
                "distance_from_median_km",
                "max"
            ),
        )
        .reset_index()
    )

    reference = reference.merge(
        spread,
        on="_zip_prefix",
        how="left",
        validate="one_to_one"
    )

    print(f"\nRaw geolocation rows: {len(geo):,}")

    print(
        "Distinct coordinate pairs: "
        f"{len(unique_coordinates):,}"
    )

    print(
        "Postal-code reference prefixes: "
        f"{len(reference):,}"
    )

    print(
        "Prefixes with multiple states: "
        f"{int((reference['distinct_states'] > 1).sum()):,}"
    )

    return reference, points


# ---------------------------------------------------------------------
# SPREAD DISTRIBUTION
# ---------------------------------------------------------------------

def print_numeric_distribution(
    series: pd.Series,
    metric_name: str
) -> None:
    """Print descriptive statistics for a numeric metric."""

    print(f"\n{metric_name}")
    print("-" * 65)

    print(
        series.describe(
            percentiles=[
                0.50,
                0.75,
                0.90,
                0.95,
                0.99,
            ]
        ).round(2).to_string()
    )


def analyze_spread_distribution(
    reference: pd.DataFrame
) -> None:
    """Inspect coordinate spread across all postal-code prefixes."""

    print("\n" + "=" * 75)
    print("2. POSTAL-CODE PREFIX SPREAD DISTRIBUTION")
    print("=" * 75)

    print_numeric_distribution(
        reference["coordinate_pair_count"],
        "Distinct coordinate pairs per prefix"
    )

    print_numeric_distribution(
        reference["median_radius_km"],
        "Median distance from median coordinate (km)"
    )

    print_numeric_distribution(
        reference["p90_radius_km"],
        "90th-percentile distance from median coordinate (km)"
    )

    print_numeric_distribution(
        reference["max_radius_km"],
        "Maximum distance from median coordinate (km)"
    )

    # Show the widest prefixes using the 90th percentile.
    widest = reference.nlargest(
        20,
        "p90_radius_km"
    )[
        [
            "_zip_prefix",
            "coordinate_pair_count",
            "distinct_cities",
            "distinct_states",
            "median_radius_km",
            "p90_radius_km",
            "max_radius_km",
        ]
    ].round(2)

    print("\n20 prefixes with the widest coordinate spread:")

    print(widest.to_string(index=False))

    # Show prefixes with conflicting state metadata.
    ambiguous = reference[
        reference["distinct_states"] > 1
    ]

    if not ambiguous.empty:
        print("\nPrefixes associated with multiple states:")

        print(
            ambiguous[
                [
                    "_zip_prefix",
                    "distinct_cities",
                    "distinct_states",
                    "p90_radius_km",
                    "max_radius_km",
                ]
            ].round(2).to_string(index=False)
        )


# ---------------------------------------------------------------------
# CANDIDATE CUSTOMER COVERAGE
# ---------------------------------------------------------------------

def analyze_candidate_customer_coverage(
    candidate_orders: pd.DataFrame,
    customers: pd.DataFrame,
    reference: pd.DataFrame
) -> None:
    """Measure customer geographic coverage in candidate orders."""

    print("\n" + "=" * 75)
    print("3. CANDIDATE CUSTOMER GEOLOCATION COVERAGE")
    print("=" * 75)

    candidate_customers = candidate_orders.merge(
        customers[
            [
                "customer_id",
                "customer_zip_code_prefix",
                "customer_state",
            ]
        ],
        on="customer_id",
        how="left",
        validate="many_to_one"
    )

    candidate_customers["_zip_prefix"] = normalize_zip_prefix(
        candidate_customers["customer_zip_code_prefix"]
    )

    available_prefixes = set(
        reference["_zip_prefix"]
    )

    candidate_customers["has_geolocation"] = (
        candidate_customers["_zip_prefix"].isin(
            available_prefixes
        )
    )

    matched_count = int(
        candidate_customers["has_geolocation"].sum()
    )

    total_count = len(candidate_customers)

    print(f"\nCandidate orders: {total_count:,}")

    print(
        "Orders with a customer geolocation match: "
        f"{matched_count:,}"
    )

    print(
        "Orders without a customer geolocation match: "
        f"{total_count - matched_count:,}"
    )

    print(
        "Customer geolocation coverage: "
        f"{matched_count / total_count * 100:.2f}%"
    )

    matched_customers = candidate_customers[
        candidate_customers["has_geolocation"]
    ].merge(
        reference[
            [
                "_zip_prefix",
                "p90_radius_km",
                "distinct_states",
            ]
        ],
        on="_zip_prefix",
        how="left",
        validate="many_to_one"
    )

    if not matched_customers.empty:
        print("\nCustomer prefix spread weighted by candidate orders:")

        print_numeric_distribution(
            matched_customers["p90_radius_km"],
            "Customer prefix p90 spread (km)"
        )


# ---------------------------------------------------------------------
# CANDIDATE SELLER COVERAGE
# ---------------------------------------------------------------------

def analyze_candidate_seller_coverage(
    candidate_orders: pd.DataFrame,
    order_items: pd.DataFrame,
    sellers: pd.DataFrame,
    reference: pd.DataFrame
) -> None:
    """Measure seller geographic coverage across candidate order items."""

    print("\n" + "=" * 75)
    print("4. CANDIDATE SELLER GEOLOCATION COVERAGE")
    print("=" * 75)

    candidate_seller_items = candidate_orders[
        ["order_id"]
    ].merge(
        order_items[
            [
                "order_id",
                "seller_id",
            ]
        ],
        on="order_id",
        how="inner",
        validate="one_to_many"
    ).merge(
        sellers[
            [
                "seller_id",
                "seller_zip_code_prefix",
                "seller_state",
            ]
        ],
        on="seller_id",
        how="left",
        validate="many_to_one"
    )

    candidate_seller_items["_zip_prefix"] = (
        normalize_zip_prefix(
            candidate_seller_items["seller_zip_code_prefix"]
        )
    )

    available_prefixes = set(
        reference["_zip_prefix"]
    )

    candidate_seller_items["has_geolocation"] = (
        candidate_seller_items["_zip_prefix"].isin(
            available_prefixes
        )
    )

    total_item_seller_rows = len(candidate_seller_items)

    matched_rows = int(
        candidate_seller_items["has_geolocation"].sum()
    )

    unmatched_rows = (
        total_item_seller_rows - matched_rows
    )

    print(
        f"\nCandidate order-item seller records: "
        f"{total_item_seller_rows:,}"
    )

    print(
        "Records with a seller geolocation match: "
        f"{matched_rows:,}"
    )

    print(
        "Records without a seller geolocation match: "
        f"{unmatched_rows:,}"
    )

    coverage = (
        matched_rows / total_item_seller_rows * 100
        if total_item_seller_rows > 0
        else 0
    )

    print(
        f"Seller item-level geolocation coverage: {coverage:.2f}%"
    )

    # An order may contain multiple sellers.
    # Check whether every seller item in each order has a location.
    order_coverage = (
        candidate_seller_items.groupby("order_id")
        ["has_geolocation"]
        .all()
    )

    fully_matched_orders = int(order_coverage.sum())

    print(
        "\nOrders where all seller locations are available: "
        f"{fully_matched_orders:,}"
    )

    print(
        "Orders with at least one missing seller location: "
        f"{int((~order_coverage).sum()):,}"
    )

    matched_seller_items = candidate_seller_items[
        candidate_seller_items["has_geolocation"]
    ].merge(
        reference[
            [
                "_zip_prefix",
                "p90_radius_km",
                "distinct_states",
            ]
        ],
        on="_zip_prefix",
        how="left",
        validate="many_to_one"
    )

    if not matched_seller_items.empty:
        print("\nSeller prefix spread weighted by candidate items:")

        print_numeric_distribution(
            matched_seller_items["p90_radius_km"],
            "Seller prefix p90 spread (km)"
        )


# ---------------------------------------------------------------------
# REFERENCE VALIDATION
# ---------------------------------------------------------------------

def validate_reference(
    reference: pd.DataFrame
) -> None:
    """Confirm one complete coordinate reference per prefix."""

    print("\n" + "=" * 75)
    print("5. GEOLOCATION REFERENCE VALIDATION")
    print("=" * 75)

    duplicate_prefixes = int(
        reference["_zip_prefix"].duplicated().sum()
    )

    missing_coordinates = int(
        (
            reference["median_latitude"].isna()
            | reference["median_longitude"].isna()
        ).sum()
    )

    invalid_coordinates = int(
        (
            ~reference["median_latitude"].between(-90, 90)
            | ~reference["median_longitude"].between(-180, 180)
        ).sum()
    )

    print(f"\nReference rows: {len(reference):,}")

    print(
        "Unique postal-code prefixes: "
        f"{reference['_zip_prefix'].nunique():,}"
    )

    print(
        f"Duplicate prefixes: {duplicate_prefixes:,}"
    )

    print(
        f"Missing coordinates: {missing_coordinates:,}"
    )

    print(
        f"Invalid coordinates: {invalid_coordinates:,}"
    )

    passed = (
        duplicate_prefixes == 0
        and missing_coordinates == 0
        and invalid_coordinates == 0
    )

    print(
        "\nReference validation: "
        + ("PASSED" if passed else "FAILED")
    )


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main() -> None:
    """Run geographic spread and candidate coverage analysis."""

    print("=" * 75)
    print("SHIPSURE - GEOLOCATION SPREAD ANALYSIS")
    print("=" * 75)

    print("\nLoading datasets...")

    datasets = load_datasets()

    print("All required datasets loaded successfully.")

    candidate_orders = identify_candidate_orders(
        datasets["orders"]
    )

    print(
        f"\nConservative candidate orders: "
        f"{len(candidate_orders):,}"
    )

    reference, _ = build_geolocation_reference(
        datasets["geolocation"]
    )

    analyze_spread_distribution(reference)

    analyze_candidate_customer_coverage(
        candidate_orders,
        datasets["customers"],
        reference
    )

    analyze_candidate_seller_coverage(
        candidate_orders,
        datasets["order_items"],
        datasets["sellers"],
        reference
    )

    validate_reference(reference)

    print("\n" + "=" * 75)
    print("GEOLOCATION SPREAD ANALYSIS COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
