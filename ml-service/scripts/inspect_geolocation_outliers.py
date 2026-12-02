
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

EARTH_RADIUS_KM = 6371.0088
MAX_COORDINATES_TO_DISPLAY = 10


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
    """Load datasets required for geographic outlier inspection."""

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
    """Normalize postal-code prefixes into five-character strings."""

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
    """Calculate great-circle distances between coordinate pairs in km."""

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
# GEOLOCATION REFERENCE
# ---------------------------------------------------------------------

def join_unique_labels(values: pd.Series) -> str:
    """Join distinct non-empty metadata labels."""

    labels = sorted(
        values.dropna().astype(str).unique()
    )

    return ", ".join(labels)


def build_coordinate_analysis(
    geolocation: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build distinct coordinate observations and calculate their
    distances from the median coordinate of each postal prefix.
    """

    print("\n" + "=" * 75)
    print("1. BUILDING GEOLOCATION COORDINATE ANALYSIS")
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

    if valid_geo.empty:
        raise ValueError(
            "No valid geolocation records found."
        )

    # Collapse duplicate coordinate pairs while retaining all
    # available city and state labels for each pair.
    coordinate_points = (
        valid_geo.groupby(
            [
                "_zip_prefix",
                "_latitude",
                "_longitude",
            ],
            as_index=False
        )
        .agg(
            city_labels=(
                "geolocation_city",
                join_unique_labels
            ),
            state_labels=(
                "geolocation_state",
                join_unique_labels
            ),
        )
    )

    # Build one median coordinate per prefix.
    reference = (
        coordinate_points.groupby("_zip_prefix")
        .agg(
            median_latitude=("_latitude", "median"),
            median_longitude=("_longitude", "median"),
            coordinate_pair_count=("_latitude", "size"),
        )
        .reset_index()
    )

    # Metadata variation is calculated from all valid source rows.
    metadata = (
        valid_geo.groupby("_zip_prefix")
        .agg(
            distinct_cities=("geolocation_city", "nunique"),
            distinct_states=("geolocation_state", "nunique"),
            city_labels=("geolocation_city", join_unique_labels),
            state_labels=("geolocation_state", join_unique_labels),
        )
        .reset_index()
    )

    reference = reference.merge(
        metadata,
        on="_zip_prefix",
        how="left",
        validate="one_to_one"
    )

    points = coordinate_points.merge(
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

    points = points.sort_values(
        "distance_from_median_km",
        ascending=False
    )

    print(f"\nValid raw records: {len(valid_geo):,}")

    print(
        "Distinct coordinate observations: "
        f"{len(coordinate_points):,}"
    )

    print(
        "Unique postal-code prefixes: "
        f"{len(reference):,}"
    )

    print("Coordinate analysis completed.")

    return reference, points


# ---------------------------------------------------------------------
# CANDIDATE GEOGRAPHIC USAGE
# ---------------------------------------------------------------------

def calculate_candidate_prefix_usage(
    candidate_orders: pd.DataFrame,
    customers: pd.DataFrame,
    sellers: pd.DataFrame,
    order_items: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate how frequently candidate orders use each prefix."""

    print("\n" + "=" * 75)
    print("2. CANDIDATE POPULATION PREFIX USAGE")
    print("=" * 75)

    # Customer postal-code usage.
    candidate_customers = candidate_orders.merge(
        customers[
            [
                "customer_id",
                "customer_zip_code_prefix",
            ]
        ],
        on="customer_id",
        how="left",
        validate="many_to_one"
    )

    candidate_customers["_zip_prefix"] = (
        normalize_zip_prefix(
            candidate_customers["customer_zip_code_prefix"]
        )
    )

    customer_usage = (
        candidate_customers.dropna(
            subset=["_zip_prefix"]
        )
        .groupby("_zip_prefix")
        .agg(
            candidate_customer_orders=("order_id", "size")
        )
        .reset_index()
    )

    # Seller postal-code usage through candidate order items.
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

    seller_usage = (
        candidate_seller_items.dropna(
            subset=["_zip_prefix"]
        )
        .groupby("_zip_prefix")
        .agg(
            candidate_seller_item_rows=("order_id", "size"),
            candidate_seller_orders=("order_id", "nunique"),
        )
        .reset_index()
    )

    print(
        f"\nCandidate orders: {len(candidate_orders):,}"
    )

    print(
        "Distinct customer prefixes used: "
        f"{customer_usage['_zip_prefix'].nunique():,}"
    )

    print(
        "Distinct seller prefixes used: "
        f"{seller_usage['_zip_prefix'].nunique():,}"
    )

    print(
        "Candidate order-item seller records: "
        f"{len(candidate_seller_items):,}"
    )

    return customer_usage, seller_usage


# ---------------------------------------------------------------------
# OUTLIER RANKING
# ---------------------------------------------------------------------

def rank_suspicious_prefixes(
    reference: pd.DataFrame,
    customer_usage: pd.DataFrame,
    seller_usage: pd.DataFrame
) -> pd.DataFrame:
    """Rank prefixes by coordinate spread and candidate population use."""

    print("\n" + "=" * 75)
    print("3. RANKING SUSPICIOUS POSTAL-CODE PREFIXES")
    print("=" * 75)

    ranked = reference.merge(
        customer_usage,
        on="_zip_prefix",
        how="left",
        validate="one_to_one"
    ).merge(
        seller_usage,
        on="_zip_prefix",
        how="left",
        validate="one_to_one"
    )

    usage_columns = [
        "candidate_customer_orders",
        "candidate_seller_item_rows",
        "candidate_seller_orders",
    ]

    ranked[usage_columns] = (
        ranked[usage_columns].fillna(0).astype(int)
    )

    ranked["candidate_total_usage"] = (
        ranked["candidate_customer_orders"]
        + ranked["candidate_seller_item_rows"]
    )

    used = ranked[
        ranked["candidate_total_usage"] > 0
    ].copy()

    print(
        f"\nPrefixes used by candidate orders: {len(used):,}"
    )

    print("\nTop 20 prefixes ranked by p90 geographic spread:")

    columns = [
        "_zip_prefix",
        "coordinate_pair_count",
        "distinct_cities",
        "distinct_states",
        "p90_radius_km",
        "max_radius_km",
        "candidate_customer_orders",
        "candidate_seller_item_rows",
    ]

    print(
        used.nlargest(20, "p90_radius_km")[columns]
        .round(2)
        .to_string(index=False)
    )

    print("\nTop 15 prefixes ranked by maximum geographic spread:")

    print(
        used.nlargest(15, "max_radius_km")[columns]
        .round(2)
        .to_string(index=False)
    )

    return ranked


# ---------------------------------------------------------------------
# SELECT PREFIXES FOR DETAILED INSPECTION
# ---------------------------------------------------------------------

def select_prefixes_for_inspection(
    ranked: pd.DataFrame
) -> list[str]:
    """Select a manageable set of high-priority prefixes."""

    used = ranked[
        ranked["candidate_total_usage"] > 0
    ].copy()

    selected: list[str] = []

    # Prefixes with the widest p90 spread among those used by candidates.
    selected.extend(
        used.nlargest(6, "p90_radius_km")["_zip_prefix"].tolist()
    )

    # Prefixes with the largest individual outlier distances.
    selected.extend(
        used.nlargest(4, "max_radius_km")["_zip_prefix"].tolist()
    )

    # Always inspect prefixes associated with multiple states.
    selected.extend(
        ranked.loc[
            ranked["distinct_states"] > 1,
            "_zip_prefix"
        ].tolist()
    )

    # Remove duplicates while preserving order.
    return list(dict.fromkeys(selected))


# ---------------------------------------------------------------------
# DETAIL INSPECTION
# ---------------------------------------------------------------------

def inspect_prefix_details(
    selected_prefixes: list[str],
    reference: pd.DataFrame,
    points: pd.DataFrame,
    ranked: pd.DataFrame
) -> None:
    """Print individual coordinate observations for selected prefixes."""

    print("\n" + "=" * 75)
    print("4. DETAILED COORDINATE OUTLIER INSPECTION")
    print("=" * 75)

    ranked_lookup = ranked.set_index("_zip_prefix")

    reference_lookup = reference.set_index("_zip_prefix")

    for prefix in selected_prefixes:

        summary = ranked_lookup.loc[prefix]

        print("\n" + "-" * 75)
        print(f"POSTAL-CODE PREFIX: {prefix}")
        print("-" * 75)

        print(
            f"Distinct coordinate pairs: "
            f"{int(summary['coordinate_pair_count']):,}"
        )

        print(
            f"Distinct cities: "
            f"{int(summary['distinct_cities']):,}"
        )

        print(
            f"Distinct states: "
            f"{int(summary['distinct_states']):,}"
        )

        print(
            f"City labels: {summary['city_labels']}"
        )

        print(
            f"State labels: {summary['state_labels']}"
        )

        print(
            f"Median radius: "
            f"{summary['median_radius_km']:.2f} km"
        )

        print(
            f"P90 radius: "
            f"{summary['p90_radius_km']:.2f} km"
        )

        print(
            f"Maximum radius: "
            f"{summary['max_radius_km']:.2f} km"
        )

        print(
            f"Candidate customer orders: "
            f"{int(summary['candidate_customer_orders']):,}"
        )

        print(
            f"Candidate seller item records: "
            f"{int(summary['candidate_seller_item_rows']):,}"
        )

        print("\nMedian reference coordinate:")

        center = reference_lookup.loc[prefix]

        print(
            f"Latitude: {center['median_latitude']:.6f}"
        )

        print(
            f"Longitude: {center['median_longitude']:.6f}"
        )

        prefix_points = points[
            points["_zip_prefix"] == prefix
        ].copy()

        print("\nFarthest original coordinate observations:")

        detail_columns = [
            "_latitude",
            "_longitude",
            "distance_from_median_km",
            "city_labels",
            "state_labels",
        ]

        displayed = prefix_points[
            detail_columns
        ].head(MAX_COORDINATES_TO_DISPLAY).copy()

        displayed["distance_from_median_km"] = (
            displayed["distance_from_median_km"].round(2)
        )

        print(displayed.to_string(index=False))

        if len(prefix_points) > MAX_COORDINATES_TO_DISPLAY:
            print(
                f"... {len(prefix_points) - MAX_COORDINATES_TO_DISPLAY:,} "
                "additional coordinate observations not displayed."
            )


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main() -> None:
    """Run the detailed geographic outlier investigation."""

    print("=" * 75)
    print("SHIPSURE - GEOLOCATION OUTLIER INVESTIGATION")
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

    reference, points = build_coordinate_analysis(
        datasets["geolocation"]
    )

    customer_usage, seller_usage = (
        calculate_candidate_prefix_usage(
            candidate_orders,
            datasets["customers"],
            datasets["sellers"],
            datasets["order_items"],
        )
    )

    ranked = rank_suspicious_prefixes(
        reference,
        customer_usage,
        seller_usage
    )

    selected_prefixes = select_prefixes_for_inspection(
        ranked
    )

    print(
        f"\nSelected prefixes for detailed inspection: "
        f"{len(selected_prefixes):,}"
    )

    inspect_prefix_details(
        selected_prefixes,
        reference,
        points,
        ranked
    )

    print("\n" + "=" * 75)
    print("GEOLOCATION OUTLIER INVESTIGATION COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
