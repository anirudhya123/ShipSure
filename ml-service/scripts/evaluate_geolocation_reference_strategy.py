
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN


# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

EARTH_RADIUS_KM = 6371.0088

DBSCAN_RADIUS_KM = 25

DOMINANCE_THRESHOLDS = [0.80, 0.90, 0.95]

# Approximate mainland Brazil screening rectangle.
# This is a screening envelope, not a precise country polygon.
LAT_MIN = -34.001111
LAT_MAX = 5.521944
LON_MIN = -74.236944
LON_MAX = -34.543056

# Preserve this Brazilian island territory despite being outside
# the mainland screening rectangle.
ISLAND_EXCEPTION_PREFIX = "53990"
ISLAND_EXCEPTION_STATE = "PE"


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
    """Load datasets required for geographic-reference evaluation."""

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
    """Calculate great-circle distances between coordinates in km."""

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
# COORDINATE PREPARATION AND COUNTRY SCREENING
# ---------------------------------------------------------------------

def prepare_geolocation_points(
    geolocation: pd.DataFrame
) -> pd.DataFrame:
    """
    Create distinct coordinate observations per postal prefix/state.

    Apply the broad mainland screening rectangle while preserving
    the known Fernando de Noronha prefix/state exception.

    Original CSV rows are not modified.
    """

    print("\n" + "=" * 75)
    print("1. GEOLOCATION PREPARATION")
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

    valid_geo["usable_for_reference"] = (
        inside_mainland_bounds | island_exception
    )

    print(f"\nValid source rows: {len(valid_geo):,}")

    print(
        "Rows outside mainland rectangle: "
        f"{int((~inside_mainland_bounds).sum()):,}"
    )

    print(
        "Rows preserved through island exception: "
        f"{int((island_exception & ~inside_mainland_bounds).sum()):,}"
    )

    print(
        "Rows usable for reference construction: "
        f"{int(valid_geo['usable_for_reference'].sum()):,}"
    )

    coordinate_points = (
        valid_geo.groupby(
            [
                "_zip_prefix",
                "_geo_state",
                "_latitude",
                "_longitude",
            ],
            as_index=False
        )
        .agg(
            raw_record_count=("_zip_prefix", "size"),
            usable_for_reference=(
                "usable_for_reference",
                "max"
            ),
            city_labels=(
                "geolocation_city",
                lambda values: ", ".join(
                    sorted(
                        values.dropna()
                        .astype(str)
                        .unique()
                    )
                )
            ),
        )
    )

    usable_points = coordinate_points[
        coordinate_points["usable_for_reference"]
    ].copy()

    print(
        "\nDistinct coordinate observations: "
        f"{len(coordinate_points):,}"
    )

    print(
        "Distinct coordinate observations retained: "
        f"{len(usable_points):,}"
    )

    print(
        "Distinct coordinate observations excluded: "
        f"{len(coordinate_points) - len(usable_points):,}"
    )

    return usable_points


# ---------------------------------------------------------------------
# CANDIDATE CUSTOMER AND SELLER USAGE
# ---------------------------------------------------------------------

def build_customer_usage(
    candidate_orders: pd.DataFrame,
    customers: pd.DataFrame
) -> pd.DataFrame:
    """Count candidate customer orders by postal prefix and state."""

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

    return (
        candidate_customers.dropna(
            subset=[
                "_zip_prefix",
                "_geo_state",
            ]
        )
        .groupby(
            [
                "_zip_prefix",
                "_geo_state",
            ]
        )
        .agg(
            candidate_customer_orders=("order_id", "size")
        )
        .reset_index()
    )


def build_seller_usage(
    candidate_orders: pd.DataFrame,
    order_items: pd.DataFrame,
    sellers: pd.DataFrame
) -> pd.DataFrame:
    """Count candidate seller item records by postal prefix and state."""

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

    candidate_items["_zip_prefix"] = normalize_zip_prefix(
        candidate_items["seller_zip_code_prefix"]
    )

    candidate_items["_geo_state"] = normalize_state(
        candidate_items["seller_state"]
    )

    return (
        candidate_items.dropna(
            subset=[
                "_zip_prefix",
                "_geo_state",
            ]
        )
        .groupby(
            [
                "_zip_prefix",
                "_geo_state",
            ]
        )
        .agg(
            candidate_seller_item_rows=("order_id", "size"),
            candidate_seller_orders=("order_id", "nunique"),
        )
        .reset_index()
    )


def build_candidate_usage(
    customer_usage: pd.DataFrame,
    seller_usage: pd.DataFrame
) -> pd.DataFrame:
    """Combine customer and seller usage by postal prefix and state."""

    usage = customer_usage.merge(
        seller_usage,
        on=[
            "_zip_prefix",
            "_geo_state",
        ],
        how="outer",
        validate="one_to_one"
    )

    count_columns = [
        "candidate_customer_orders",
        "candidate_seller_item_rows",
        "candidate_seller_orders",
    ]

    usage[count_columns] = (
        usage[count_columns].fillna(0).astype(int)
    )

    usage["candidate_total_usage"] = (
        usage["candidate_customer_orders"]
        + usage["candidate_seller_item_rows"]
    )

    return usage


# ---------------------------------------------------------------------
# DBSCAN CLUSTERING
# ---------------------------------------------------------------------

def cluster_coordinate_group(
    group: pd.DataFrame
) -> np.ndarray:
    """Cluster distinct geographic points using the Haversine metric."""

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


def build_dominant_cluster_reference(
    usable_points: pd.DataFrame
) -> pd.DataFrame:
    """
    Calculate the dominant spatial cluster per prefix/state.

    Reference coordinates are coordinate-wise medians of the
    dominant cluster, not medians across every observation.

    Groups containing only noise points receive no reference.
    """

    print("\n" + "=" * 75)
    print("2. DOMINANT CLUSTER REFERENCE CONSTRUCTION")
    print("=" * 75)

    reference_rows = []

    for (prefix, state), group in usable_points.groupby(
        [
            "_zip_prefix",
            "_geo_state",
        ],
        sort=False
    ):

        group = group.reset_index(drop=True)

        labels = cluster_coordinate_group(group)

        group["_cluster_label"] = labels

        supported = group[
            group["_cluster_label"] != -1
        ].copy()

        cluster_count = int(
            supported["_cluster_label"].nunique()
        )

        noise_mask = labels == -1

        noise_count = int(noise_mask.sum())

        total_coordinate_count = len(group)

        total_raw_support = int(
            group["raw_record_count"].sum()
        )

        if supported.empty:

            reference_rows.append({
                "_zip_prefix": prefix,
                "_geo_state": state,
                "coordinate_pair_count": total_coordinate_count,
                "total_raw_support": total_raw_support,
                "cluster_count": 0,
                "noise_coordinate_count": noise_count,
                "dominant_coordinate_count": 0,
                "dominant_raw_support": 0,
                "dominant_coordinate_share": 0.0,
                "dominant_raw_share": 0.0,
                "reference_latitude": np.nan,
                "reference_longitude": np.nan,
                "dominant_cluster_p90_radius_km": np.nan,
                "dominant_cluster_max_radius_km": np.nan,
                "reference_available": False,
            })

            continue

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

        reference_latitude = float(
            dominant_points["_latitude"].median()
        )

        reference_longitude = float(
            dominant_points["_longitude"].median()
        )

        distances = calculate_haversine_distance(
            dominant_points["_latitude"].to_numpy(dtype=float),
            dominant_points["_longitude"].to_numpy(dtype=float),
            np.full(dominant_coordinate_count, reference_latitude),
            np.full(dominant_coordinate_count, reference_longitude),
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
            "dominant_cluster_p90_radius_km": float(
                np.quantile(distances, 0.90)
            ),
            "dominant_cluster_max_radius_km": float(
                distances.max()
            ),
            "reference_available": True,
        })

    reference = pd.DataFrame(reference_rows)

    print(f"\nPrefix/state groups analysed: {len(reference):,}")

    print(
        "Groups with a supported cluster: "
        f"{int(reference['reference_available'].sum()):,}"
    )

    print(
        "Groups without a supported cluster: "
        f"{int((~reference['reference_available']).sum()):,}"
    )

    print(
        "Groups containing multiple supported clusters: "
        f"{int((reference['cluster_count'] > 1).sum()):,}"
    )

    return reference


# ---------------------------------------------------------------------
# DOMINANCE THRESHOLD SENSITIVITY
# ---------------------------------------------------------------------

def evaluate_dominance_thresholds(
    reference: pd.DataFrame,
    candidate_usage: pd.DataFrame,
) -> None:
    """
    Compare reference coverage at 80%, 90%, and 95% dominant
    coordinate shares.
    """

    print("\n" + "=" * 75)
    print("3. DOMINANT CLUSTER THRESHOLD COMPARISON")
    print("=" * 75)

    total_customer_orders = int(
        candidate_usage["candidate_customer_orders"].sum()
    )

    total_seller_items = int(
        candidate_usage["candidate_seller_item_rows"].sum()
    )

    total_candidate_groups = len(candidate_usage)

    joined = candidate_usage.merge(
        reference,
        on=[
            "_zip_prefix",
            "_geo_state",
        ],
        how="left",
        validate="one_to_one"
    )

    joined["reference_available"] = (
        joined["reference_available"].fillna(False)
    )

    for threshold in DOMINANCE_THRESHOLDS:

        selected = (
            joined["reference_available"]
            & (
                joined["dominant_coordinate_share"]
                >= threshold
            )
        )

        selected_rows = joined.loc[selected]

        customer_covered = int(
            selected_rows["candidate_customer_orders"].sum()
        )

        seller_covered = int(
            selected_rows["candidate_seller_item_rows"].sum()
        )

        customer_coverage = (
            customer_covered / total_customer_orders * 100
            if total_customer_orders
            else 0
        )

        seller_coverage = (
            seller_covered / total_seller_items * 100
            if total_seller_items
            else 0
        )

        selected_group_count = len(selected_rows)

        unresolved = joined.loc[~selected].copy()

        print("\n" + "-" * 75)
        print(
            f"DOMINANT CLUSTER SHARE THRESHOLD: "
            f"{threshold * 100:.0f}%"
        )
        print("-" * 75)

        print(
            f"\nCandidate prefix/state groups: "
            f"{total_candidate_groups:,}"
        )

        print(
            f"Groups with accepted references: "
            f"{selected_group_count:,}"
        )

        print(
            f"Groups without accepted references: "
            f"{len(unresolved):,}"
        )

        print(
            f"\nCustomer coverage: "
            f"{customer_covered:,} / "
            f"{total_customer_orders:,} "
            f"({customer_coverage:.2f}%)"
        )

        print(
            f"Seller item coverage: "
            f"{seller_covered:,} / "
            f"{total_seller_items:,} "
            f"({seller_coverage:.2f}%)"
        )

        print(
            "\nAccepted groups containing multiple clusters: "
            f"{int((selected_rows['cluster_count'] > 1).sum()):,}"
        )

        print(
            "Accepted groups containing noise points: "
            f"{int((selected_rows['noise_coordinate_count'] > 0).sum()):,}"
        )

        if not selected_rows.empty:

            print("\nAccepted reference P90 spread (km):")

            print(
                selected_rows[
                    "dominant_cluster_p90_radius_km"
                ]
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

        if not unresolved.empty:

            unresolved = unresolved.sort_values(
                "candidate_total_usage",
                ascending=False
            )

            print("\nTop unresolved candidate groups:")

            columns = [
                "_zip_prefix",
                "_geo_state",
                "candidate_customer_orders",
                "candidate_seller_item_rows",
                "coordinate_pair_count",
                "cluster_count",
                "noise_coordinate_count",
                "dominant_coordinate_share",
            ]

            print(
                unresolved.head(10)[columns]
                .round(3)
                .to_string(index=False)
            )


# ---------------------------------------------------------------------
# REFERENCE QUALITY VALIDATION
# ---------------------------------------------------------------------

def validate_reference(
    reference: pd.DataFrame
) -> None:
    """Validate the generated coordinate reference."""

    print("\n" + "=" * 75)
    print("4. REFERENCE QUALITY VALIDATION")
    print("=" * 75)

    duplicate_keys = int(
        reference.duplicated(
            subset=[
                "_zip_prefix",
                "_geo_state",
            ]
        ).sum()
    )

    available = reference[
        reference["reference_available"]
    ]

    missing_coordinates = int(
        (
            available["reference_latitude"].isna()
            | available["reference_longitude"].isna()
        ).sum()
    )

    invalid_latitudes = int(
        (~available["reference_latitude"].between(-90, 90)).sum()
    )

    invalid_longitudes = int(
        (~available["reference_longitude"].between(-180, 180)).sum()
    )

    print(f"\nReference group rows: {len(reference):,}")

    print(f"Duplicate prefix/state groups: {duplicate_keys:,}")

    print(
        "Accepted references: "
        f"{len(available):,}"
    )

    print(
        "Accepted references with missing coordinates: "
        f"{missing_coordinates:,}"
    )

    print(
        "Accepted references with invalid latitudes: "
        f"{invalid_latitudes:,}"
    )

    print(
        "Accepted references with invalid longitudes: "
        f"{invalid_longitudes:,}"
    )

    passed = (
        duplicate_keys == 0
        and missing_coordinates == 0
        and invalid_latitudes == 0
        and invalid_longitudes == 0
    )

    print(
        "\nReference structural validation: "
        + ("PASSED" if passed else "FAILED")
    )


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main() -> None:
    """Evaluate geographic reference construction and coverage."""

    print("=" * 75)
    print("SHIPSURE - GEOLOCATION REFERENCE STRATEGY EVALUATION")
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

    usable_points = prepare_geolocation_points(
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

    candidate_usage = build_candidate_usage(
        customer_usage,
        seller_usage
    )

    print(
        "\nCandidate customer orders: "
        f"{int(candidate_usage['candidate_customer_orders'].sum()):,}"
    )

    print(
        "Candidate seller item records: "
        f"{int(candidate_usage['candidate_seller_item_rows'].sum()):,}"
    )

    reference = build_dominant_cluster_reference(
        usable_points
    )

    evaluate_dominance_thresholds(
        reference,
        candidate_usage
    )

    validate_reference(reference)

    print("\n" + "=" * 75)
    print("GEOLOCATION REFERENCE STRATEGY EVALUATION COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
