
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN


# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

EARTH_RADIUS_KM = 6371.0088

DBSCAN_RADIUS_KM = 25
DOMINANT_CLUSTER_THRESHOLD = 0.90

# Broad mainland Brazil screening rectangle.
# This is a screening envelope, not a precise national boundary.
LAT_MIN = -34.001111
LAT_MAX = 5.521944
LON_MIN = -74.236944
LON_MAX = -34.543056

# Preserve this Brazilian island territory outside the
# mainland screening rectangle.
ISLAND_EXCEPTION_PREFIX = "53990"
ISLAND_EXCEPTION_STATE = "PE"

REFERENCE_OUTPUT = (
    PROCESSED_DATA_DIR / "geolocation_reference.csv"
)

FEATURE_OUTPUT = (
    PROCESSED_DATA_DIR / "geographic_order_features.csv"
)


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
    """Load all datasets needed for geographic feature generation."""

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


def normalize_state(series: pd.Series) -> pd.Series:
    """Normalize state abbreviations."""

    normalized = (
        series.astype("string")
        .str.strip()
        .str.upper()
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

    candidates = orders.loc[
        candidate_mask,
        ["order_id", "customer_id"]
    ].copy()

    return candidates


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
    Calculate great-circle distance between two coordinate arrays.

    Inputs are decimal degrees.
    Outputs are kilometres.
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
# GEOLOCATION PREPARATION
# ---------------------------------------------------------------------

def prepare_geolocation_points(
    geolocation: pd.DataFrame
) -> pd.DataFrame:
    """
    Prepare unique coordinates grouped by postal prefix and state.

    Apply broad geographic screening and preserve the known
    Fernando de Noronha prefix/state exception.
    """

    print("\n" + "=" * 75)
    print("1. GEOLOCATION REFERENCE PREPARATION")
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

    inside_mainland_bounds = (
        valid_geo["_latitude"].between(LAT_MIN, LAT_MAX)
        & valid_geo["_longitude"].between(LON_MIN, LON_MAX)
    )

    island_exception = (
        valid_geo["_zip_prefix"].eq(ISLAND_EXCEPTION_PREFIX)
        & valid_geo["_geo_state"].eq(ISLAND_EXCEPTION_STATE)
    )

    valid_geo["_usable"] = (
        inside_mainland_bounds | island_exception
    )

    usable_geo = valid_geo[
        valid_geo["_usable"]
    ].copy()

    # Deduplicate identical coordinates but preserve raw record count.
    points = (
        usable_geo.groupby(
            [
                "_zip_prefix",
                "_geo_state",
                "_latitude",
                "_longitude",
            ],
            as_index=False
        )
        .agg(
            raw_record_count=("_zip_prefix", "size")
        )
    )

    print(f"\nValid raw records: {len(valid_geo):,}")

    print(
        "Records used in geographic reference: "
        f"{len(usable_geo):,}"
    )

    print(
        "Distinct coordinate observations retained: "
        f"{len(points):,}"
    )

    print(
        "Raw records represented by retained coordinates: "
        f"{int(points['raw_record_count'].sum()):,}"
    )

    return points


# ---------------------------------------------------------------------
# SPATIAL CLUSTERING
# ---------------------------------------------------------------------

def cluster_coordinate_group(
    group: pd.DataFrame
) -> np.ndarray:
    """Assign DBSCAN spatial cluster labels to a coordinate group."""

    if len(group) == 1:
        return np.array([0], dtype=int)

    coordinates_radians = np.radians(
        group[
            [
                "_latitude",
                "_longitude",
            ]
        ].to_numpy(dtype=float)
    )

    epsilon_radians = (
        DBSCAN_RADIUS_KM / EARTH_RADIUS_KM
    )

    clustering = DBSCAN(
        eps=epsilon_radians,
        min_samples=2,
        metric="haversine",
        algorithm="ball_tree",
    )

    return clustering.fit_predict(
        coordinates_radians
    )


# ---------------------------------------------------------------------
# DOMINANT CLUSTER REFERENCE
# ---------------------------------------------------------------------

def build_geolocation_reference(
    points: pd.DataFrame
) -> pd.DataFrame:
    """
    Construct one geographic reference per postal-prefix/state pair.

    The reference is accepted only when the dominant DBSCAN cluster
    contains at least 90% of the distinct coordinate observations.

    The representative coordinate is the coordinate-wise median
    of the dominant cluster only.
    """

    print("\n" + "=" * 75)
    print("2. BUILDING DOMINANT CLUSTER REFERENCES")
    print("=" * 75)

    reference_rows = []

    grouping_columns = [
        "_zip_prefix",
        "_geo_state",
    ]

    for (prefix, state), group in points.groupby(
        grouping_columns,
        sort=False
    ):

        group = group.reset_index(drop=True)

        labels = cluster_coordinate_group(group)

        group["_cluster_label"] = labels

        total_coordinate_count = len(group)

        total_raw_support = int(
            group["raw_record_count"].sum()
        )

        noise_count = int(
            (labels == -1).sum()
        )

        supported = group[
            group["_cluster_label"] != -1
        ].copy()

        cluster_count = int(
            supported["_cluster_label"].nunique()
        )

        # Default values for groups without supported clusters.
        reference_latitude = np.nan
        reference_longitude = np.nan

        dominant_cluster = -1
        dominant_coordinate_count = 0
        dominant_raw_support = 0

        dominant_coordinate_share = 0.0
        dominant_raw_share = 0.0

        dominant_p90_radius = np.nan
        dominant_max_radius = np.nan

        reference_available = False

        if not supported.empty:

            cluster_sizes = (
                supported.groupby("_cluster_label")
                .agg(
                    coordinate_count=("_latitude", "size"),
                    raw_support=("raw_record_count", "sum"),
                )
                .reset_index()
                .sort_values(
                    [
                        "coordinate_count",
                        "raw_support",
                        "_cluster_label",
                    ],
                    ascending=[
                        False,
                        False,
                        True,
                    ]
                )
            )

            dominant_cluster = int(
                cluster_sizes.iloc[0]["_cluster_label"]
            )

            dominant_points = supported[
                supported["_cluster_label"] == dominant_cluster
            ].copy()

            dominant_coordinate_count = len(dominant_points)

            dominant_raw_support = int(
                dominant_points["raw_record_count"].sum()
            )

            dominant_coordinate_share = (
                dominant_coordinate_count / total_coordinate_count
            )

            dominant_raw_share = (
                dominant_raw_support / total_raw_support
                if total_raw_support > 0
                else 0
            )

            # Keep only references satisfying the quality threshold.
            reference_available = (
                dominant_coordinate_share
                >= DOMINANT_CLUSTER_THRESHOLD
            )

            if reference_available:

                reference_latitude = float(
                    dominant_points["_latitude"].median()
                )

                reference_longitude = float(
                    dominant_points["_longitude"].median()
                )

                distances = calculate_haversine_distance(
                    dominant_points["_latitude"].to_numpy(dtype=float),
                    dominant_points["_longitude"].to_numpy(dtype=float),
                    np.full(
                        dominant_coordinate_count,
                        reference_latitude
                    ),
                    np.full(
                        dominant_coordinate_count,
                        reference_longitude
                    ),
                )

                dominant_p90_radius = float(
                    np.quantile(distances, 0.90)
                )

                dominant_max_radius = float(
                    distances.max()
                )

        reference_rows.append({
            "_zip_prefix": prefix,
            "_geo_state": state,
            "coordinate_pair_count": total_coordinate_count,
            "total_raw_support": total_raw_support,
            "cluster_count": cluster_count,
            "noise_coordinate_count": noise_count,
            "dominant_cluster": dominant_cluster,
            "dominant_coordinate_count": dominant_coordinate_count,
            "dominant_raw_support": dominant_raw_support,
            "dominant_coordinate_share": dominant_coordinate_share,
            "dominant_raw_share": dominant_raw_share,
            "reference_latitude": reference_latitude,
            "reference_longitude": reference_longitude,
            "dominant_cluster_p90_radius_km": dominant_p90_radius,
            "dominant_cluster_max_radius_km": dominant_max_radius,
            "reference_available": reference_available,
        })

    reference = pd.DataFrame(reference_rows)

    accepted = reference[
        reference["reference_available"]
    ]

    print(f"\nPrefix/state groups: {len(reference):,}")

    print(
        "Accepted geographic references: "
        f"{len(accepted):,}"
    )

    print(
        "Rejected geographic references: "
        f"{int((~reference['reference_available']).sum()):,}"
    )

    print(
        "Accepted reference groups with multiple clusters: "
        f"{int((accepted['cluster_count'] > 1).sum()):,}"
    )

    print(
        "Accepted reference groups with noise coordinates: "
        f"{int((accepted['noise_coordinate_count'] > 0).sum()):,}"
    )

    print(
        "Dominant cluster threshold: "
        f"{DOMINANT_CLUSTER_THRESHOLD * 100:.0f}%"
    )

    print(
        "DBSCAN radius: "
        f"{DBSCAN_RADIUS_KM} km"
    )

    return reference


# ---------------------------------------------------------------------
# CUSTOMER GEOGRAPHIC MAPPING
# ---------------------------------------------------------------------

def build_customer_locations(
    candidate_orders: pd.DataFrame,
    customers: pd.DataFrame,
    reference: pd.DataFrame
) -> pd.DataFrame:
    """Attach an accepted geographic reference to each candidate order."""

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

    candidate_customers["_geo_state"] = normalize_state(
        candidate_customers["customer_state"]
    )

    customer_reference = reference.rename(
        columns={
            "reference_latitude": "customer_latitude",
            "reference_longitude": "customer_longitude",
            "reference_available": "customer_geo_available",
            "dominant_coordinate_share":
                "customer_reference_dominant_share",
        }
    )

    customer_locations = candidate_customers.merge(
        customer_reference[
            [
                "_zip_prefix",
                "_geo_state",
                "customer_latitude",
                "customer_longitude",
                "customer_geo_available",
                "customer_reference_dominant_share",
            ]
        ],
        on=[
            "_zip_prefix",
            "_geo_state",
        ],
        how="left",
        validate="many_to_one"
    )

    customer_locations["customer_geo_available"] = (
        customer_locations["customer_geo_available"]
        .fillna(False)
        .astype(bool)
    )

    print("\n" + "=" * 75)
    print("3. CUSTOMER GEOGRAPHIC COVERAGE")
    print("=" * 75)

    matched = int(
        customer_locations["customer_geo_available"].sum()
    )

    total = len(customer_locations)

    print(f"\nCandidate orders: {total:,}")

    print(
        f"Orders with accepted customer coordinates: "
        f"{matched:,}"
    )

    print(
        f"Orders without accepted customer coordinates: "
        f"{total - matched:,}"
    )

    print(
        f"Customer geographic coverage: "
        f"{matched / total * 100:.2f}%"
    )

    return customer_locations


# ---------------------------------------------------------------------
# SELLER GEOGRAPHIC MAPPING
# ---------------------------------------------------------------------

def build_seller_locations(
    candidate_orders: pd.DataFrame,
    order_items: pd.DataFrame,
    sellers: pd.DataFrame,
    reference: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Attach geographic references to candidate seller records.

    Return:
    - All candidate order-item seller rows with reference coverage.
    - One row per unique order/seller pair.
    """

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

    candidate_seller_items["_geo_state"] = normalize_state(
        candidate_seller_items["seller_state"]
    )

    seller_reference = reference.rename(
        columns={
            "reference_latitude": "seller_latitude",
            "reference_longitude": "seller_longitude",
            "reference_available": "seller_geo_available",
            "dominant_coordinate_share":
                "seller_reference_dominant_share",
        }
    )

    candidate_seller_items = candidate_seller_items.merge(
        seller_reference[
            [
                "_zip_prefix",
                "_geo_state",
                "seller_latitude",
                "seller_longitude",
                "seller_geo_available",
                "seller_reference_dominant_share",
            ]
        ],
        on=[
            "_zip_prefix",
            "_geo_state",
        ],
        how="left",
        validate="many_to_one"
    )

    candidate_seller_items["seller_geo_available"] = (
        candidate_seller_items["seller_geo_available"]
        .fillna(False)
        .astype(bool)
    )

    # Report item-level coverage before removing repeated
    # order/seller pairs.
    matched_items = int(
        candidate_seller_items["seller_geo_available"].sum()
    )

    total_items = len(candidate_seller_items)

    print("\n" + "=" * 75)
    print("4. SELLER GEOGRAPHIC COVERAGE")
    print("=" * 75)

    print(f"\nCandidate order-item seller records: {total_items:,}")

    print(
        f"Records with accepted seller coordinates: "
        f"{matched_items:,}"
    )

    print(
        f"Records without accepted seller coordinates: "
        f"{total_items - matched_items:,}"
    )

    if total_items > 0:
        print(
            f"Seller item-level coverage: "
            f"{matched_items / total_items * 100:.2f}%"
        )

    # One seller may supply multiple items in the same order.
    # For geographic distance aggregation, one row per order/seller
    # prevents sellers with more items from receiving extra weight.
    seller_pairs = candidate_seller_items.drop_duplicates(
        subset=[
            "order_id",
            "seller_id",
        ]
    ).copy()

    print(
        "\nUnique order/seller pairs: "
        f"{len(seller_pairs):,}"
    )

    print(
        "Unique order/seller pairs with accepted coordinates: "
        f"{int(seller_pairs['seller_geo_available'].sum()):,}"
    )

    return candidate_seller_items, seller_pairs


# ---------------------------------------------------------------------
# ORDER-LEVEL DISTANCE FEATURES
# ---------------------------------------------------------------------

def build_order_geographic_features(
    candidate_orders: pd.DataFrame,
    customer_locations: pd.DataFrame,
    seller_pairs: pd.DataFrame
) -> pd.DataFrame:
    """
    Calculate distance features and aggregate to one row per order.

    For multi-seller orders, each distinct seller has equal weight
    in the mean distance.

    Distance metrics are only retained when the customer location
    and every seller location for the order are available.
    """

    print("\n" + "=" * 75)
    print("5. BUILDING ORDER-LEVEL DISTANCE FEATURES")
    print("=" * 75)

    customer_coordinates = customer_locations[
        [
            "order_id",
            "customer_geo_available",
            "customer_latitude",
            "customer_longitude",
            "customer_reference_dominant_share",
        ]
    ].copy()

    seller_distance_rows = seller_pairs.merge(
        customer_coordinates,
        on="order_id",
        how="left",
        validate="many_to_one"
    )

    seller_distance_rows["distance_km"] = np.nan

    distance_available = (
        seller_distance_rows["seller_geo_available"]
        & seller_distance_rows["customer_geo_available"]
        & seller_distance_rows["seller_latitude"].notna()
        & seller_distance_rows["seller_longitude"].notna()
        & seller_distance_rows["customer_latitude"].notna()
        & seller_distance_rows["customer_longitude"].notna()
    )

    if distance_available.any():

        seller_distance_rows.loc[
            distance_available,
            "distance_km"
        ] = calculate_haversine_distance(
            seller_distance_rows.loc[
                distance_available,
                "seller_latitude"
            ].to_numpy(dtype=float),
            seller_distance_rows.loc[
                distance_available,
                "seller_longitude"
            ].to_numpy(dtype=float),
            seller_distance_rows.loc[
                distance_available,
                "customer_latitude"
            ].to_numpy(dtype=float),
            seller_distance_rows.loc[
                distance_available,
                "customer_longitude"
            ].to_numpy(dtype=float),
        )

    # Aggregate across unique sellers, not raw items.
    order_distances = (
        seller_distance_rows.groupby("order_id")
        .agg(
            seller_count=("seller_id", "nunique"),
            seller_geo_available_count=(
                "seller_geo_available",
                "sum"
            ),
            seller_distance_available_count=(
                "distance_km",
                "count"
            ),
            seller_to_customer_distance_min_km=(
                "distance_km",
                "min"
            ),
            seller_to_customer_distance_mean_km=(
                "distance_km",
                "mean"
            ),
            seller_to_customer_distance_max_km=(
                "distance_km",
                "max"
            ),
        )
        .reset_index()
    )

    features = candidate_orders[
        ["order_id"]
    ].merge(
        customer_coordinates[
            [
                "order_id",
                "customer_geo_available",
                "customer_reference_dominant_share",
            ]
        ],
        on="order_id",
        how="left",
        validate="one_to_one"
    )

    features = features.merge(
        order_distances,
        on="order_id",
        how="left",
        validate="one_to_one"
    )

    count_columns = [
        "seller_count",
        "seller_geo_available_count",
        "seller_distance_available_count",
    ]

    features[count_columns] = (
        features[count_columns].fillna(0).astype(int)
    )

    features["customer_geo_available"] = (
        features["customer_geo_available"]
        .fillna(False)
        .astype(bool)
    )

    features["seller_geo_missing_count"] = (
        features["seller_count"]
        - features["seller_geo_available_count"]
    )

    features["all_seller_locations_available"] = (
        features["customer_geo_available"]
        & features["seller_count"].gt(0)
        & features["seller_geo_missing_count"].eq(0)
        & (
            features["seller_distance_available_count"]
            == features["seller_count"]
        )
    )

    # Conservative approach: incomplete geographic information
    # means all three distance features are missing for that order.
    distance_columns = [
        "seller_to_customer_distance_min_km",
        "seller_to_customer_distance_mean_km",
        "seller_to_customer_distance_max_km",
    ]

    features.loc[
        ~features["all_seller_locations_available"],
        distance_columns
    ] = np.nan

    print(f"\nCandidate orders: {len(features):,}")

    print(
        "Orders with complete geographic distances: "
        f"{int(features['all_seller_locations_available'].sum()):,}"
    )

    print(
        "Orders without complete geographic distances: "
        f"{int((~features['all_seller_locations_available']).sum()):,}"
    )

    print(
        "Complete distance coverage: "
        f"{features['all_seller_locations_available'].mean() * 100:.2f}%"
    )

    print(
        "Orders with multiple distinct sellers: "
        f"{int((features['seller_count'] > 1).sum()):,}"
    )

    print(
        "Orders with at least one missing seller reference: "
        f"{int((features['seller_geo_missing_count'] > 0).sum()):,}"
    )

    available_distances = features.loc[
        features["all_seller_locations_available"],
        "seller_to_customer_distance_mean_km"
    ]

    if not available_distances.empty:

        print("\nMean seller-to-customer distance distribution (km):")

        print(
            available_distances.describe(
                percentiles=[
                    0.50,
                    0.75,
                    0.90,
                    0.95,
                    0.99,
                ]
            ).round(2).to_string()
        )

    return features


# ---------------------------------------------------------------------
# SAVE AND VALIDATE OUTPUTS
# ---------------------------------------------------------------------

def save_and_validate_outputs(
    reference: pd.DataFrame,
    features: pd.DataFrame,
    candidate_orders: pd.DataFrame,
) -> None:
    """Save processed geographic data and validate row-level structure."""

    print("\n" + "=" * 75)
    print("6. SAVING AND VALIDATING PROCESSED DATA")
    print("=" * 75)

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    reference.to_csv(
        REFERENCE_OUTPUT,
        index=False
    )

    features.to_csv(
        FEATURE_OUTPUT,
        index=False
    )

    print(f"\nGeolocation reference saved: {REFERENCE_OUTPUT}")

    print(f"Geographic features saved: {FEATURE_OUTPUT}")

    duplicate_reference_keys = int(
        reference.duplicated(
            subset=[
                "_zip_prefix",
                "_geo_state",
            ]
        ).sum()
    )

    duplicate_feature_orders = int(
        features["order_id"].duplicated().sum()
    )

    missing_candidate_orders = (
        set(candidate_orders["order_id"])
        - set(features["order_id"])
    )

    extra_feature_orders = (
        set(features["order_id"])
        - set(candidate_orders["order_id"])
    )

    print("\nOutput validation:")

    print(f"Reference rows: {len(reference):,}")

    print(
        f"Duplicate reference keys: "
        f"{duplicate_reference_keys:,}"
    )

    print(f"Geographic feature rows: {len(features):,}")

    print(
        f"Unique feature order IDs: "
        f"{features['order_id'].nunique():,}"
    )

    print(
        f"Duplicate feature order IDs: "
        f"{duplicate_feature_orders:,}"
    )

    print(
        f"Candidate orders missing from feature output: "
        f"{len(missing_candidate_orders):,}"
    )

    print(
        f"Unexpected orders in feature output: "
        f"{len(extra_feature_orders):,}"
    )

    passed = (
        duplicate_reference_keys == 0
        and duplicate_feature_orders == 0
        and len(missing_candidate_orders) == 0
        and len(extra_feature_orders) == 0
        and len(features) == len(candidate_orders)
    )

    print(
        "\nGeographic feature validation: "
        + ("PASSED" if passed else "FAILED")
    )

    if not passed:
        raise RuntimeError(
            "Geographic feature output validation failed."
        )


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main() -> None:
    """Build and save geographic features for candidate orders."""

    print("=" * 75)
    print("SHIPSURE - GEOGRAPHIC FEATURE ENGINEERING")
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

    points = prepare_geolocation_points(
        datasets["geolocation"]
    )

    reference = build_geolocation_reference(
        points
    )

    customer_locations = build_customer_locations(
        candidate_orders,
        datasets["customers"],
        reference
    )

    _, seller_pairs = build_seller_locations(
        candidate_orders,
        datasets["order_items"],
        datasets["sellers"],
        reference
    )

    features = build_order_geographic_features(
        candidate_orders,
        customer_locations,
        seller_pairs
    )

    save_and_validate_outputs(
        reference,
        features,
        candidate_orders
    )

    print("\n" + "=" * 75)
    print("GEOGRAPHIC FEATURE ENGINEERING COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
