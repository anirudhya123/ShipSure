
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

EARTH_RADIUS_KM = 6371.0088


# ---------------------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------------------

def load_dataset(file_name: str) -> pd.DataFrame:
    """Load a CSV dataset."""

    file_path = RAW_DATA_DIR / file_name

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    return pd.read_csv(file_path)


def load_datasets() -> dict[str, pd.DataFrame]:
    """Load all datasets required for state consistency analysis."""

    return {
        "orders": load_dataset("olist_orders_dataset.csv"),
        "customers": load_dataset("olist_customers_dataset.csv"),
        "sellers": load_dataset("olist_sellers_dataset.csv"),
        "order_items": load_dataset("olist_order_items_dataset.csv"),
        "geolocation": load_dataset("olist_geolocation_dataset.csv"),
    }


# ---------------------------------------------------------------------
# NORMALIZATION
# ---------------------------------------------------------------------

def normalize_zip_prefix(series: pd.Series) -> pd.Series:
    """Normalize postal-code prefixes as five-character strings."""

    normalized = (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(5)
    )

    return normalized.mask(
        normalized.isna() | normalized.eq("")
    )


def normalize_state(series: pd.Series) -> pd.Series:
    """Normalize Brazilian state abbreviations."""

    normalized = (
        series.astype("string")
        .str.strip()
        .str.upper()
    )

    return normalized.mask(
        normalized.isna() | normalized.eq("")
    )


# ---------------------------------------------------------------------
# HAVERSINE DISTANCE
# ---------------------------------------------------------------------

def calculate_haversine_distance(
    latitude_1: np.ndarray,
    longitude_1: np.ndarray,
    latitude_2: np.ndarray,
    longitude_2: np.ndarray
) -> np.ndarray:
    """Calculate great-circle distances in kilometres."""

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
# CANDIDATE ORDERS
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
# STATE-AWARE GEOLOCATION REFERENCE
# ---------------------------------------------------------------------

def build_state_aware_reference(
    geolocation: pd.DataFrame
) -> pd.DataFrame:
    """
    Build one reference coordinate for each postal-prefix/state pair.

    Coordinates with conflicting state labels are kept in separate
    groups rather than being combined into one prefix-level median.
    """

    print("\n" + "=" * 75)
    print("1. BUILDING POSTAL-PREFIX AND STATE REFERENCE")
    print("=" * 75)

    geo = geolocation.copy()

    geo["_zip_prefix"] = normalize_zip_prefix(
        geo["geolocation_zip_code_prefix"]
    )

    geo["_geo_state"] = normalize_state(
        geo["geolocation_state"]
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
        & geo["_geo_state"].notna()
        & geo["_latitude"].between(-90, 90)
        & geo["_longitude"].between(-180, 180)
    )

    valid_geo = geo.loc[valid_mask].copy()

    # Remove duplicate coordinates within the same prefix/state pair.
    coordinate_points = valid_geo.drop_duplicates(
        subset=[
            "_zip_prefix",
            "_geo_state",
            "_latitude",
            "_longitude",
        ]
    ).copy()

    print(f"\nRaw geolocation rows: {len(geo):,}")

    print(
        "Valid geolocation rows: "
        f"{len(valid_geo):,}"
    )

    print(
        "Distinct prefix/state/coordinate combinations: "
        f"{len(coordinate_points):,}"
    )

    # Create a separate median coordinate per prefix and state.
    reference = (
        coordinate_points.groupby(
            ["_zip_prefix", "_geo_state"]
        )
        .agg(
            median_latitude=("_latitude", "median"),
            median_longitude=("_longitude", "median"),
            coordinate_pair_count=("_latitude", "size"),
        )
        .reset_index()
    )

    metadata = (
        valid_geo.groupby(
            ["_zip_prefix", "_geo_state"]
        )
        .agg(
            distinct_cities=("geolocation_city", "nunique")
        )
        .reset_index()
    )

    reference = reference.merge(
        metadata,
        on=["_zip_prefix", "_geo_state"],
        how="left",
        validate="one_to_one"
    )

    # Calculate the spread of distinct coordinates around the
    # reference coordinate within each prefix/state group.
    points = coordinate_points.merge(
        reference[
            [
                "_zip_prefix",
                "_geo_state",
                "median_latitude",
                "median_longitude",
            ]
        ],
        on=["_zip_prefix", "_geo_state"],
        how="left",
        validate="many_to_one"
    )

    points["distance_from_reference_km"] = (
        calculate_haversine_distance(
            points["_latitude"].to_numpy(dtype=float),
            points["_longitude"].to_numpy(dtype=float),
            points["median_latitude"].to_numpy(dtype=float),
            points["median_longitude"].to_numpy(dtype=float),
        )
    )

    spread = (
        points.groupby(
            ["_zip_prefix", "_geo_state"]
        )
        .agg(
            median_radius_km=(
                "distance_from_reference_km",
                "median"
            ),
            p90_radius_km=(
                "distance_from_reference_km",
                lambda values: values.quantile(0.90)
            ),
            max_radius_km=(
                "distance_from_reference_km",
                "max"
            ),
        )
        .reset_index()
    )

    reference = reference.merge(
        spread,
        on=["_zip_prefix", "_geo_state"],
        how="left",
        validate="one_to_one"
    )

    print(
        "\nUnique postal-prefix/state groups: "
        f"{len(reference):,}"
    )

    print(
        "Prefixes appearing in multiple states: "
        f"{int(reference['_zip_prefix'].duplicated(keep=False).groupby(reference['_zip_prefix']).any().sum()):,}"
    )

    print(
        "Reference groups with missing coordinates: "
        f"{int((reference['median_latitude'].isna() | reference['median_longitude'].isna()).sum()):,}"
    )

    return reference


# ---------------------------------------------------------------------
# CANDIDATE CUSTOMER USAGE
# ---------------------------------------------------------------------

def build_customer_usage(
    candidate_orders: pd.DataFrame,
    customers: pd.DataFrame
) -> pd.DataFrame:
    """Create candidate customer usage grouped by postal prefix/state."""

    customer_orders = candidate_orders.merge(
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

    customer_orders["_zip_prefix"] = (
        normalize_zip_prefix(
            customer_orders["customer_zip_code_prefix"]
        )
    )

    customer_orders["_entity_state"] = normalize_state(
        customer_orders["customer_state"]
    )

    usage = (
        customer_orders.dropna(
            subset=["_zip_prefix", "_entity_state"]
        )
        .groupby(["_zip_prefix", "_entity_state"])
        .agg(
            candidate_customer_orders=("order_id", "size"),
            distinct_customers=("customer_id", "nunique"),
        )
        .reset_index()
    )

    return usage


# ---------------------------------------------------------------------
# CANDIDATE SELLER USAGE
# ---------------------------------------------------------------------

def build_seller_usage(
    candidate_orders: pd.DataFrame,
    order_items: pd.DataFrame,
    sellers: pd.DataFrame
) -> pd.DataFrame:
    """Create candidate seller usage grouped by postal prefix/state."""

    candidate_items = candidate_orders[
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
    )

    candidate_items = candidate_items.merge(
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

    candidate_items["_zip_prefix"] = (
        normalize_zip_prefix(
            candidate_items["seller_zip_code_prefix"]
        )
    )

    candidate_items["_entity_state"] = normalize_state(
        candidate_items["seller_state"]
    )

    usage = (
        candidate_items.dropna(
            subset=["_zip_prefix", "_entity_state"]
        )
        .groupby(["_zip_prefix", "_entity_state"])
        .agg(
            candidate_seller_item_rows=("order_id", "size"),
            candidate_seller_orders=("order_id", "nunique"),
            distinct_sellers=("seller_id", "nunique"),
        )
        .reset_index()
    )

    return usage


# ---------------------------------------------------------------------
# STATE-AWARE COVERAGE
# ---------------------------------------------------------------------

def analyze_state_aware_coverage(
    usage: pd.DataFrame,
    reference: pd.DataFrame,
    entity_name: str,
    usage_column: str,
) -> pd.DataFrame:
    """Measure coverage after matching both prefix and state."""

    print("\n" + "=" * 75)
    print(f"{entity_name.upper()} STATE-AWARE GEOLOCATION COVERAGE")
    print("=" * 75)

    matched = usage.merge(
        reference,
        left_on=["_zip_prefix", "_entity_state"],
        right_on=["_zip_prefix", "_geo_state"],
        how="left",
        validate="many_to_one",
        indicator=True
    )

    has_reference = matched["_merge"].eq("both")

    total_records = int(matched[usage_column].sum())

    matched_records = int(
        matched.loc[has_reference, usage_column].sum()
    )

    unmatched_records = total_records - matched_records

    coverage = (
        matched_records / total_records * 100
        if total_records > 0
        else 0
    )

    print(
        f"\nCandidate {entity_name} records: "
        f"{total_records:,}"
    )

    print(
        f"Records with matching prefix and state: "
        f"{matched_records:,}"
    )

    print(
        f"Records without matching prefix/state reference: "
        f"{unmatched_records:,}"
    )

    print(
        f"State-aware {entity_name} coverage: {coverage:.2f}%"
    )

    print(
        "\nDistinct candidate prefix/state pairs: "
        f"{len(usage):,}"
    )

    print(
        "Pairs with a matching geographic reference: "
        f"{int(has_reference.sum()):,}"
    )

    print(
        "Pairs without a matching geographic reference: "
        f"{int((~has_reference).sum()):,}"
    )

    unmatched_pairs = matched.loc[
        ~has_reference,
        ["_zip_prefix", "_entity_state", usage_column]
    ]

    if not unmatched_pairs.empty:
        print("\nUnmatched candidate prefix/state pairs:")

        print(
            unmatched_pairs.to_string(index=False)
        )

    return matched.loc[has_reference].copy()


# ---------------------------------------------------------------------
# STATE-AWARE SPREAD
# ---------------------------------------------------------------------

def analyze_candidate_spread(
    matched_customers: pd.DataFrame,
    matched_sellers: pd.DataFrame
) -> None:
    """Inspect geographic spread only for prefix/state pairs used by candidates."""

    print("\n" + "=" * 75)
    print("4. CANDIDATE-USED STATE-AWARE COORDINATE SPREAD")
    print("=" * 75)

    columns = [
        "_zip_prefix",
        "_entity_state",
        "coordinate_pair_count",
        "median_radius_km",
        "p90_radius_km",
        "max_radius_km",
    ]

    customer_spread = matched_customers[columns].copy()
    customer_spread["usage_count"] = (
        matched_customers["candidate_customer_orders"]
    )
    customer_spread["entity_type"] = "customer"

    seller_spread = matched_sellers[columns].copy()
    seller_spread["usage_count"] = (
        matched_sellers["candidate_seller_item_rows"]
    )
    seller_spread["entity_type"] = "seller"

    combined = pd.concat(
        [
            customer_spread,
            seller_spread,
        ],
        ignore_index=True
    )

    if combined.empty:
        print("\nNo candidate geographic references matched.")
        return

    print(
        "\nCandidate-used prefix/state references: "
        f"{len(combined):,}"
    )

    print("\nP90 spread distribution (km):")

    print(
        combined["p90_radius_km"]
        .describe(
            percentiles=[
                0.50,
                0.75,
                0.90,
                0.95,
                0.99,
            ]
        )
        .round(2)
        .to_string()
    )

    print("\nMaximum spread distribution (km):")

    print(
        combined["max_radius_km"]
        .describe(
            percentiles=[
                0.50,
                0.75,
                0.90,
                0.95,
                0.99,
            ]
        )
        .round(2)
        .to_string()
    )

    print("\nTop 20 candidate-used references by P90 spread:")

    print(
        combined.nlargest(
            20,
            "p90_radius_km"
        )[
            [
                "entity_type",
                "_zip_prefix",
                "_entity_state",
                "usage_count",
                "coordinate_pair_count",
                "p90_radius_km",
                "max_radius_km",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main() -> None:
    """Run state-aware geolocation validation."""

    print("=" * 75)
    print("SHIPSURE - GEOLOCATION STATE CONSISTENCY ANALYSIS")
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

    reference = build_state_aware_reference(
        datasets["geolocation"]
    )

    customer_usage = build_customer_usage(
        candidate_orders,
        datasets["customers"]
    )

    seller_usage = build_seller_usage(
        candidate_orders,
        datasets["order_items"],
        datasets["sellers"]
    )

    matched_customers = analyze_state_aware_coverage(
        customer_usage,
        reference,
        "customer",
        "candidate_customer_orders"
    )

    matched_sellers = analyze_state_aware_coverage(
        seller_usage,
        reference,
        "seller",
        "candidate_seller_item_rows"
    )

    analyze_candidate_spread(
        matched_customers,
        matched_sellers
    )

    print("\n" + "=" * 75)
    print("GEOLOCATION STATE CONSISTENCY ANALYSIS COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
