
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

CLUSTER_THRESHOLDS_KM = [10, 25, 50]
DEFAULT_THRESHOLD_KM = 25

MAX_DETAIL_PREFIXES = 12
MAX_COORDINATES_PER_PREFIX = 12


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
    """Load datasets required for spatial clustering."""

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
# GEOLOCATION COORDINATE PREPARATION
# ---------------------------------------------------------------------

def prepare_coordinate_points(
    geolocation: pd.DataFrame
) -> pd.DataFrame:
    """
    Create one row per distinct coordinate pair, postal prefix,
    and state.

    Keep source-row counts to distinguish unique coordinates
    from repeated observations.
    """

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

    points = (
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

    print("\n" + "=" * 75)
    print("1. GEOLOCATION COORDINATE PREPARATION")
    print("=" * 75)

    print(f"\nValid source records: {len(valid_geo):,}")

    print(
        "Distinct prefix/state/coordinate combinations: "
        f"{len(points):,}"
    )

    print(
        "Total source records represented by coordinate points: "
        f"{int(points['raw_record_count'].sum()):,}"
    )

    return points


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
# REFERENCE CENTRES AND RAW SPREAD
# ---------------------------------------------------------------------

def add_prefix_spread(
    points: pd.DataFrame
) -> pd.DataFrame:
    """Calculate coordinate spread for each prefix/state group."""

    centers = (
        points.groupby(
            ["_zip_prefix", "_geo_state"]
        )
        .agg(
            median_latitude=("_latitude", "median"),
            median_longitude=("_longitude", "median"),
            coordinate_pair_count=("_latitude", "size"),
        )
        .reset_index()
    )

    result = points.merge(
        centers,
        on=["_zip_prefix", "_geo_state"],
        how="left",
        validate="many_to_one"
    )

    result["distance_from_median_km"] = (
        calculate_haversine_distance(
            result["_latitude"].to_numpy(dtype=float),
            result["_longitude"].to_numpy(dtype=float),
            result["median_latitude"].to_numpy(dtype=float),
            result["median_longitude"].to_numpy(dtype=float),
        )
    )

    return result


# ---------------------------------------------------------------------
# CANDIDATE GEOGRAPHIC USAGE
# ---------------------------------------------------------------------

def build_customer_usage(
    candidate_orders: pd.DataFrame,
    customers: pd.DataFrame
) -> pd.DataFrame:
    """Count candidate customer orders by postal prefix and state."""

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

    customer_orders["_zip_prefix"] = normalize_zip_prefix(
        customer_orders["customer_zip_code_prefix"]
    )

    customer_orders["_geo_state"] = normalize_state(
        customer_orders["customer_state"]
    )

    return (
        customer_orders.dropna(
            subset=["_zip_prefix", "_geo_state"]
        )
        .groupby(["_zip_prefix", "_geo_state"])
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
            subset=["_zip_prefix", "_geo_state"]
        )
        .groupby(["_zip_prefix", "_geo_state"])
        .agg(
            candidate_seller_item_rows=("order_id", "size"),
            candidate_seller_orders=("order_id", "nunique"),
        )
        .reset_index()
    )


# ---------------------------------------------------------------------
# DBSCAN CLUSTERING
# ---------------------------------------------------------------------

def cluster_coordinate_group(
    group: pd.DataFrame,
    threshold_km: float
) -> np.ndarray:
    """
    Cluster coordinates using the Haversine distance metric.

    Coordinates must be converted to radians.

    A group with only one coordinate is treated as a singleton
    cluster rather than a noise point.
    """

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
        threshold_km / EARTH_RADIUS_KM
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


def analyze_cluster_group(
    group: pd.DataFrame,
    labels: np.ndarray
) -> dict:
    """Calculate cluster, noise, and coordinate support statistics."""

    result = group.copy()
    result["_cluster_label"] = labels

    cluster_labels = sorted(
        label
        for label in np.unique(labels)
        if label != -1
    )

    noise_mask = labels == -1

    cluster_count = len(cluster_labels)

    if cluster_count > 0:

        cluster_sizes = (
            result.loc[~noise_mask, "_cluster_label"]
            .value_counts()
        )

        dominant_cluster = int(
            cluster_sizes.idxmax()
        )

        dominant_mask = (
            result["_cluster_label"]
            == dominant_cluster
        )

        dominant_coordinate_count = int(
            dominant_mask.sum()
        )

        dominant_raw_support = int(
            result.loc[
                dominant_mask,
                "raw_record_count"
            ].sum()
        )

    else:

        dominant_cluster = -1
        dominant_coordinate_count = 0
        dominant_raw_support = 0

    # Number of distinct coordinate pairs in this group.
    coordinate_pair_count = len(result)

    # Total original records represented by the coordinate pairs.
    total_raw_support = int(
        result["raw_record_count"].sum()
    )

    noise_coordinate_count = int(
        noise_mask.sum()
    )

    noise_raw_support = int(
        result.loc[
            noise_mask,
            "raw_record_count"
        ].sum()
    )

    dominant_coordinate_share = (
        dominant_coordinate_count / coordinate_pair_count
        if coordinate_pair_count > 0
        else 0
    )

    dominant_raw_share = (
        dominant_raw_support / total_raw_support
        if total_raw_support > 0
        else 0
    )

    median_spread = float(
        result["distance_from_median_km"].median()
    )

    p90_spread = float(
        result["distance_from_median_km"].quantile(0.90)
    )

    max_spread = float(
        result["distance_from_median_km"].max()
    )

    return {
        "coordinate_pair_count": coordinate_pair_count,
        "total_raw_support": total_raw_support,
        "cluster_count": cluster_count,
        "noise_coordinate_count": noise_coordinate_count,
        "noise_raw_support": noise_raw_support,
        "dominant_cluster": dominant_cluster,
        "dominant_coordinate_count": dominant_coordinate_count,
        "dominant_raw_support": dominant_raw_support,
        "dominant_coordinate_share": dominant_coordinate_share,
        "dominant_raw_share": dominant_raw_share,
        "median_radius_km": median_spread,
        "p90_radius_km": p90_spread,
        "max_radius_km": max_spread,
        "has_noise": noise_coordinate_count > 0,
        "has_multiple_clusters": cluster_count > 1,
        "has_supported_cluster": cluster_count > 0,
    }


# ---------------------------------------------------------------------
# RUN CLUSTERING AT MULTIPLE THRESHOLDS
# ---------------------------------------------------------------------

def run_spatial_clustering(
    points: pd.DataFrame,
    customer_usage: pd.DataFrame,
    seller_usage: pd.DataFrame,
    threshold_km: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Cluster prefix/state groups at a specified threshold.

    Return:
    - One summary row per prefix/state group.
    - Coordinate-level cluster labels for the default threshold.
    """

    summary_rows = []
    detail_frames = []

    grouping_columns = [
        "_zip_prefix",
        "_geo_state",
    ]

    for (prefix, state), group in points.groupby(
        grouping_columns,
        sort=False
    ):

        group = group.reset_index(drop=True)

        labels = cluster_coordinate_group(
            group,
            threshold_km
        )

        statistics = analyze_cluster_group(
            group,
            labels
        )

        statistics["_zip_prefix"] = prefix
        statistics["_geo_state"] = state

        summary_rows.append(statistics)

        if threshold_km == DEFAULT_THRESHOLD_KM:

            detail = group.copy()
            detail["_cluster_label"] = labels

            detail_frames.append(detail)

    summaries = pd.DataFrame(summary_rows)

    summaries = summaries.merge(
        customer_usage,
        on=grouping_columns,
        how="left",
        validate="one_to_one"
    )

    summaries = summaries.merge(
        seller_usage,
        on=grouping_columns,
        how="left",
        validate="one_to_one"
    )

    usage_columns = [
        "candidate_customer_orders",
        "candidate_seller_item_rows",
        "candidate_seller_orders",
    ]

    for column in usage_columns:

        if column not in summaries.columns:
            summaries[column] = 0

        summaries[column] = (
            summaries[column].fillna(0).astype(int)
        )

    summaries["candidate_total_usage"] = (
        summaries["candidate_customer_orders"]
        + summaries["candidate_seller_item_rows"]
    )

    details = (
        pd.concat(detail_frames, ignore_index=True)
        if detail_frames
        else pd.DataFrame()
    )

    return summaries, details


# ---------------------------------------------------------------------
# THRESHOLD COMPARISON
# ---------------------------------------------------------------------

def summarize_threshold(
    summaries: pd.DataFrame,
    threshold_km: float
) -> None:
    """Print clustering and candidate exposure statistics."""

    print("\n" + "-" * 75)
    print(f"CLUSTERING THRESHOLD: {threshold_km:.0f} KM")
    print("-" * 75)

    total_groups = len(summaries)

    groups_with_noise = int(
        summaries["has_noise"].sum()
    )

    groups_with_multiple_clusters = int(
        summaries["has_multiple_clusters"].sum()
    )

    groups_without_cluster = int(
        (~summaries["has_supported_cluster"]).sum()
    )

    suspicious = (
        summaries["has_noise"]
        | summaries["has_multiple_clusters"]
    )

    flagged_groups = summaries.loc[suspicious]

    affected_customer_orders = int(
        flagged_groups["candidate_customer_orders"].sum()
    )

    affected_seller_items = int(
        flagged_groups["candidate_seller_item_rows"].sum()
    )

    print(f"\nPrefix/state groups: {total_groups:,}")

    print(
        "Groups containing at least one noise coordinate: "
        f"{groups_with_noise:,}"
    )

    print(
        "Groups containing multiple supported clusters: "
        f"{groups_with_multiple_clusters:,}"
    )

    print(
        "Groups without any supported cluster: "
        f"{groups_without_cluster:,}"
    )

    print(
        "Groups flagged for review: "
        f"{int(suspicious.sum()):,}"
    )

    print(
        "Candidate customer orders in flagged groups: "
        f"{affected_customer_orders:,}"
    )

    print(
        "Candidate seller item records in flagged groups: "
        f"{affected_seller_items:,}"
    )

    print("\nDominant cluster coordinate-share distribution:")

    print(
        summaries["dominant_coordinate_share"]
        .describe(
            percentiles=[
                0.50,
                0.75,
                0.90,
                0.95,
                0.99,
            ]
        )
        .round(3)
        .to_string()
    )

    print("\nNoise coordinate distribution:")

    print(
        summaries["noise_coordinate_count"]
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


# ---------------------------------------------------------------------
# DEFAULT-THRESHOLD REVIEW
# ---------------------------------------------------------------------

def inspect_candidate_groups(
    summaries: pd.DataFrame,
    details: pd.DataFrame
) -> None:
    """Show candidate-used prefix/state groups flagged for review."""

    print("\n" + "=" * 75)
    print(
        f"DETAILED SPATIAL GROUP INSPECTION "
        f"({DEFAULT_THRESHOLD_KM} KM)"
    )
    print("=" * 75)

    suspicious_mask = (
        summaries["has_noise"]
        | summaries["has_multiple_clusters"]
    )

    suspicious = summaries[
        suspicious_mask
        & (summaries["candidate_total_usage"] > 0)
    ].copy()

    suspicious = suspicious.sort_values(
        [
            "candidate_total_usage",
            "noise_raw_support",
            "p90_radius_km",
        ],
        ascending=False
    )

    print(
        "\nCandidate-used prefix/state groups flagged for review: "
        f"{len(suspicious):,}"
    )

    # coordinate_pair_count is now explicitly part of the summary.
    table_columns = [
        "_zip_prefix",
        "_geo_state",
        "candidate_customer_orders",
        "candidate_seller_item_rows",
        "coordinate_pair_count",
        "cluster_count",
        "noise_coordinate_count",
        "dominant_coordinate_share",
        "p90_radius_km",
        "max_radius_km",
    ]

    print("\nTop candidate-used groups flagged for review:")

    if suspicious.empty:
        print("No candidate-used groups were flagged.")
        return

    print(
        suspicious.head(20)[table_columns]
        .round(3)
        .to_string(index=False)
    )

    selected = suspicious.head(
        MAX_DETAIL_PREFIXES
    )

    detail_lookup = details.set_index(
        [
            "_zip_prefix",
            "_geo_state",
        ]
    )

    for _, summary in selected.iterrows():

        prefix = summary["_zip_prefix"]
        state = summary["_geo_state"]

        print("\n" + "-" * 75)
        print(f"PREFIX: {prefix} | STATE: {state}")
        print("-" * 75)

        print(
            f"Candidate customer orders: "
            f"{int(summary['candidate_customer_orders']):,}"
        )

        print(
            f"Candidate seller item records: "
            f"{int(summary['candidate_seller_item_rows']):,}"
        )

        print(
            f"Distinct coordinate pairs: "
            f"{int(summary['coordinate_pair_count']):,}"
        )

        print(
            f"Supported clusters: "
            f"{int(summary['cluster_count'])}"
        )

        print(
            f"Noise coordinate points: "
            f"{int(summary['noise_coordinate_count'])}"
        )

        print(
            f"Dominant cluster coordinate share: "
            f"{summary['dominant_coordinate_share'] * 100:.2f}%"
        )

        try:
            group_details = detail_lookup.loc[
                (prefix, state)
            ].reset_index(drop=True)

        except KeyError:
            print("No coordinate details found.")
            continue

        group_details = group_details.sort_values(
            "distance_from_median_km",
            ascending=False
        )

        output_columns = [
            "_latitude",
            "_longitude",
            "raw_record_count",
            "_cluster_label",
            "distance_from_median_km",
            "city_labels",
        ]

        print("\nCoordinate observations and cluster assignments:")

        print(
            group_details.head(
                MAX_COORDINATES_PER_PREFIX
            )[output_columns]
            .round(4)
            .to_string(index=False)
        )

        remaining = (
            len(group_details) - MAX_COORDINATES_PER_PREFIX
        )

        if remaining > 0:
            print(
                f"... {remaining:,} additional coordinate observations "
                "not displayed."
            )

        print("\nCluster label interpretation:")
        print("-1 = noise / not assigned to a supported cluster")
        print("0, 1, 2, ... = supported spatial cluster")


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main() -> None:
    """Run spatial cluster analysis at multiple proximity thresholds."""

    print("=" * 75)
    print("SHIPSURE - GEOLOCATION SPATIAL CLUSTER ANALYSIS")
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

    points = prepare_coordinate_points(
        datasets["geolocation"]
    )

    points = add_prefix_spread(points)

    customer_usage = build_customer_usage(
        candidate_orders,
        datasets["customers"]
    )

    seller_usage = build_seller_usage(
        candidate_orders,
        datasets["order_items"],
        datasets["sellers"]
    )

    print("\n" + "=" * 75)
    print("2. DBSCAN THRESHOLD COMPARISON")
    print("=" * 75)

    default_summaries = None
    default_details = None

    for threshold_km in CLUSTER_THRESHOLDS_KM:

        print(
            f"\nRunning spatial clustering at "
            f"{threshold_km} km..."
        )

        summaries, details = run_spatial_clustering(
            points,
            customer_usage,
            seller_usage,
            threshold_km
        )

        summarize_threshold(
            summaries,
            threshold_km
        )

        if threshold_km == DEFAULT_THRESHOLD_KM:
            default_summaries = summaries
            default_details = details

    if default_summaries is None or default_details is None:
        raise RuntimeError(
            "Default clustering results were not generated."
        )

    inspect_candidate_groups(
        default_summaries,
        default_details
    )

    print("\n" + "=" * 75)
    print("GEOLOCATION SPATIAL CLUSTER ANALYSIS COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
