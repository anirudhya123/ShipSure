from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN


# ============================================================================
# CONFIGURATION
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

MASTER_DATASET = PROCESSED_DATA_DIR / "shipsure_master_dataset.csv"
REFERENCE_DATASET = PROCESSED_DATA_DIR / "geolocation_reference.csv"
GEOGRAPHIC_FEATURES = PROCESSED_DATA_DIR / "geographic_order_features.csv"

EARTH_RADIUS_KM = 6371.0088
DBSCAN_RADIUS_KM = 25
DOMINANT_CLUSTER_THRESHOLD = 0.90

# Same broad geographic screening used by build_geographic_features.py.
LAT_MIN = -34.001111
LAT_MAX = 5.521944
LON_MIN = -74.236944
LON_MAX = -34.543056
ISLAND_EXCEPTION_PREFIX = "53990"
ISLAND_EXCEPTION_STATE = "PE"

NUMERIC_TOLERANCE = 1e-6
TOP_DISTANCE_ORDERS = 20
TOP_DISTANCE_SELLER_DETAILS = 10


# ============================================================================
# LOADING, NORMALIZATION AND SHARED CALCULATIONS
# ============================================================================

def load_raw_dataset(file_name: str) -> pd.DataFrame:
    path = RAW_DATA_DIR / file_name
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_csv(path)


def normalize_zip_prefix(series: pd.Series) -> pd.Series:
    normalized = (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(5)
    )
    return normalized.mask(normalized.isna() | normalized.eq(""))


def normalize_state(series: pd.Series) -> pd.Series:
    normalized = series.astype("string").str.strip().str.upper()
    return normalized.mask(normalized.isna() | normalized.eq(""))


def to_boolean(series: pd.Series) -> pd.Series:
    """Safely normalize booleans read from CSV files."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).ne(0)

    normalized = series.astype("string").str.strip().str.lower()
    return normalized.map(
        {"true": True, "1": True, "yes": True,
         "false": False, "0": False, "no": False}
    ).fillna(False).astype(bool)


def calculate_haversine_distance(
    latitude_1: np.ndarray,
    longitude_1: np.ndarray,
    latitude_2: np.ndarray,
    longitude_2: np.ndarray,
) -> np.ndarray:
    """Calculate great-circle distance in kilometres from decimal degrees."""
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
    haversine_value = np.clip(haversine_value, 0.0, 1.0)
    angular_distance = 2 * np.arcsin(np.sqrt(haversine_value))
    return EARTH_RADIUS_KM * angular_distance


def compare_numeric_columns(
    comparison: pd.DataFrame,
    columns: list[str],
    suffix_saved: str = "_saved",
    suffix_rebuilt: str = "_rebuilt",
) -> tuple[int, list[tuple[str, int]]]:
    """Compare paired numeric columns, treating matching NaNs as equal."""
    total_mismatches = 0
    mismatch_details = []

    for column in columns:
        saved = pd.to_numeric(
            comparison[f"{column}{suffix_saved}"], errors="coerce"
        ).to_numpy(dtype=float)
        rebuilt = pd.to_numeric(
            comparison[f"{column}{suffix_rebuilt}"], errors="coerce"
        ).to_numpy(dtype=float)

        mismatches = ~np.isclose(
            saved,
            rebuilt,
            rtol=1e-9,
            atol=NUMERIC_TOLERANCE,
            equal_nan=True,
        )
        count = int(mismatches.sum())
        total_mismatches += count
        if count:
            mismatch_details.append((column, count))

        finite = np.isfinite(saved) & np.isfinite(rebuilt)
        max_difference = (
            float(np.max(np.abs(saved[finite] - rebuilt[finite])))
            if finite.any()
            else 0.0
        )
        print(
            f"{column}: {count:,} mismatches "
            f"(maximum absolute difference: {max_difference:.12g})"
        )

    return total_mismatches, mismatch_details


# ============================================================================
# 1. CANDIDATE POPULATION MEMBERSHIP
# ============================================================================

def reconstruct_candidate_populations(
    orders: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recreate geographic-builder and stricter master-builder cohorts."""
    purchase = pd.to_datetime(
        orders["order_purchase_timestamp"], errors="coerce"
    )
    approved = pd.to_datetime(
        orders["order_approved_at"], errors="coerce"
    )
    actual = pd.to_datetime(
        orders["order_delivered_customer_date"], errors="coerce"
    )
    estimated = pd.to_datetime(
        orders["order_estimated_delivery_date"], errors="coerce"
    )

    common_eligibility = (
        orders["order_status"].eq("delivered")
        & approved.notna()
        & actual.notna()
        & estimated.notna()
        & (actual >= approved)
        & (estimated.dt.normalize() >= approved.dt.normalize())
    )

    geographic_candidates = orders.loc[
        common_eligibility, ["order_id", "customer_id"]
    ].copy()

    master_mask = (
        common_eligibility
        & purchase.notna()
        & (purchase <= approved)
    )
    master_candidates = orders.loc[
        master_mask, ["order_id", "customer_id"]
    ].copy()

    return geographic_candidates, master_candidates


def print_population_comparison(
    geographic_candidates: pd.DataFrame,
    master_candidates: pd.DataFrame,
    master_dataset: pd.DataFrame,
    geographic_features: pd.DataFrame,
) -> bool:
    print("\n" + "=" * 75)
    print("1. CANDIDATE POPULATION MEMBERSHIP")
    print("=" * 75)

    geographic_ids = set(geographic_candidates["order_id"].dropna())
    reconstructed_master_ids = set(master_candidates["order_id"].dropna())
    saved_master_ids = set(master_dataset["order_id"].dropna())
    feature_ids = set(geographic_features["order_id"].dropna())

    print(f"\nGeographic builder candidate orders: {len(geographic_ids):,}")
    print(f"Reconstructed master candidate orders: {len(reconstructed_master_ids):,}")
    print(f"Saved master dataset unique order IDs: {len(saved_master_ids):,}")
    print(f"Saved geographic feature unique order IDs: {len(feature_ids):,}")
    print(
        "Duplicate IDs — geographic candidates / master candidates / "
        "master dataset / geographic features: "
        f"{geographic_candidates['order_id'].duplicated().sum():,} / "
        f"{master_candidates['order_id'].duplicated().sum():,} / "
        f"{master_dataset['order_id'].duplicated().sum():,} / "
        f"{geographic_features['order_id'].duplicated().sum():,}"
    )

    geographic_only = geographic_ids - reconstructed_master_ids
    master_only = reconstructed_master_ids - geographic_ids
    expected_missing = reconstructed_master_ids - saved_master_ids
    unexpected_master = saved_master_ids - reconstructed_master_ids
    feature_only = feature_ids - saved_master_ids
    feature_missing = saved_master_ids - feature_ids
    feature_vs_geo_missing = geographic_ids - feature_ids
    feature_vs_geo_extra = feature_ids - geographic_ids

    print("\nGeographic builder versus reconstructed master cohort:")
    print(f"Geographic-only orders: {len(geographic_only):,}")
    print(f"Master-only orders: {len(master_only):,}")

    print("\nReconstructed master cohort versus saved master dataset:")
    print(f"Expected master orders missing from dataset: {len(expected_missing):,}")
    print(f"Unexpected orders in master dataset: {len(unexpected_master):,}")

    print("\nSaved geographic features versus geographic builder cohort:")
    print(f"Candidate orders missing from feature output: {len(feature_vs_geo_missing):,}")
    print(f"Unexpected feature orders: {len(feature_vs_geo_extra):,}")

    print("\nSaved geographic features versus saved master dataset:")
    print(f"Geographic-only feature orders: {len(feature_only):,}")
    print(f"Master-only feature orders: {len(feature_missing):,}")

    if geographic_only:
        print("\nExamples of geographic-only candidates:")
        print(sorted(geographic_only)[:10])
    if master_only:
        print("\nExamples of master-only candidates:")
        print(sorted(master_only)[:10])

    passed = (
        len(geographic_only) == 0
        and len(master_only) == 0
        and len(expected_missing) == 0
        and len(unexpected_master) == 0
        and len(feature_vs_geo_missing) == 0
        and len(feature_vs_geo_extra) == 0
        and len(feature_only) == 0
        and len(feature_missing) == 0
        and geographic_candidates["order_id"].duplicated().sum() == 0
        and master_candidates["order_id"].duplicated().sum() == 0
        and master_dataset["order_id"].duplicated().sum() == 0
        and geographic_features["order_id"].duplicated().sum() == 0
    )

    print(
        "\nExact candidate membership: "
        + ("PASSED" if passed else "REVIEW REQUIRED")
    )
    return passed


# ============================================================================
# 2. RAW GEOLOCATION PREPARATION AND REFERENCE RECONSTRUCTION
# ============================================================================

def prepare_raw_coordinate_points(
    geolocation: pd.DataFrame,
) -> pd.DataFrame:
    """Apply the same geographic screen and coordinate deduplication."""
    geo = geolocation.copy()
    geo["_zip_prefix"] = normalize_zip_prefix(
        geo["geolocation_zip_code_prefix"]
    )
    geo["_geo_state"] = normalize_state(geo["geolocation_state"])
    geo["_latitude"] = pd.to_numeric(
        geo["geolocation_lat"], errors="coerce"
    )
    geo["_longitude"] = pd.to_numeric(
        geo["geolocation_lng"], errors="coerce"
    )

    valid = (
        geo["_zip_prefix"].notna()
        & geo["_geo_state"].notna()
        & geo["_latitude"].between(-90, 90)
        & geo["_longitude"].between(-180, 180)
    )
    valid_geo = geo.loc[valid].copy()

    mainland = (
        valid_geo["_latitude"].between(LAT_MIN, LAT_MAX)
        & valid_geo["_longitude"].between(LON_MIN, LON_MAX)
    )
    island_exception = (
        valid_geo["_zip_prefix"].eq(ISLAND_EXCEPTION_PREFIX)
        & valid_geo["_geo_state"].eq(ISLAND_EXCEPTION_STATE)
    )
    usable_geo = valid_geo.loc[mainland | island_exception].copy()

    points = (
        usable_geo.groupby(
            ["_zip_prefix", "_geo_state", "_latitude", "_longitude"],
            as_index=False,
        )
        .agg(raw_record_count=("_zip_prefix", "size"))
    )

    print("\n" + "=" * 75)
    print("2. RAW GEOLOCATION RECONSTRUCTION")
    print("=" * 75)
    print(f"\nValid raw coordinate records: {len(valid_geo):,}")
    print(f"Records retained after geographic screening: {len(usable_geo):,}")
    print(f"Distinct coordinate observations: {len(points):,}")
    print(
        "Source records represented by retained observations: "
        f"{int(points['raw_record_count'].sum()):,}"
    )
    return points


def cluster_coordinate_group(group: pd.DataFrame) -> np.ndarray:
    if len(group) == 1:
        return np.array([0], dtype=int)

    coordinates_radians = np.radians(
        group[["_latitude", "_longitude"]].to_numpy(dtype=float)
    )
    epsilon_radians = DBSCAN_RADIUS_KM / EARTH_RADIUS_KM
    clustering = DBSCAN(
        eps=epsilon_radians,
        min_samples=2,
        metric="haversine",
        algorithm="ball_tree",
    )
    return clustering.fit_predict(coordinates_radians)


def independently_rebuild_references(points: pd.DataFrame) -> pd.DataFrame:
    """Rebuild accepted postal-code references from raw coordinate data."""
    print("\nRebuilding accepted postal-code references from raw coordinates...")
    rows = []

    for (prefix, state), group in points.groupby(
        ["_zip_prefix", "_geo_state"], sort=False
    ):
        group = group.reset_index(drop=True)
        labels = cluster_coordinate_group(group)
        group["_cluster_label"] = labels

        coordinate_count = len(group)
        total_raw_support = int(group["raw_record_count"].sum())
        noise_count = int((labels == -1).sum())
        supported = group.loc[group["_cluster_label"] != -1].copy()
        cluster_count = int(supported["_cluster_label"].nunique())

        dominant_cluster = -1
        dominant_coordinate_count = 0
        dominant_raw_support = 0
        dominant_coordinate_share = 0.0
        dominant_raw_share = 0.0
        reference_latitude = np.nan
        reference_longitude = np.nan
        p90_radius = np.nan
        max_radius = np.nan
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
                    ["coordinate_count", "raw_support", "_cluster_label"],
                    ascending=[False, False, True],
                )
            )
            dominant_cluster = int(cluster_sizes.iloc[0]["_cluster_label"])
            dominant_points = supported.loc[
                supported["_cluster_label"] == dominant_cluster
            ].copy()

            dominant_coordinate_count = len(dominant_points)
            dominant_raw_support = int(
                dominant_points["raw_record_count"].sum()
            )
            dominant_coordinate_share = (
                dominant_coordinate_count / coordinate_count
            )
            dominant_raw_share = (
                dominant_raw_support / total_raw_support
                if total_raw_support > 0
                else 0.0
            )
            reference_available = (
                dominant_coordinate_share >= DOMINANT_CLUSTER_THRESHOLD
            )

            if reference_available:
                reference_latitude = float(
                    dominant_points["_latitude"].median()
                )
                reference_longitude = float(
                    dominant_points["_longitude"].median()
                )
                radii = calculate_haversine_distance(
                    dominant_points["_latitude"].to_numpy(dtype=float),
                    dominant_points["_longitude"].to_numpy(dtype=float),
                    np.full(dominant_coordinate_count, reference_latitude),
                    np.full(dominant_coordinate_count, reference_longitude),
                )
                p90_radius = float(np.quantile(radii, 0.90))
                max_radius = float(radii.max())

        rows.append({
            "_zip_prefix": prefix,
            "_geo_state": state,
            "coordinate_pair_count": coordinate_count,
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
            "dominant_cluster_p90_radius_km": p90_radius,
            "dominant_cluster_max_radius_km": max_radius,
            "reference_available": reference_available,
        })

    rebuilt = pd.DataFrame(rows)
    print(f"Reconstructed prefix/state groups: {len(rebuilt):,}")
    print(
        "Reconstructed accepted references: "
        f"{int(rebuilt['reference_available'].sum()):,}"
    )
    print(
        "Reconstructed rejected references: "
        f"{int((~rebuilt['reference_available']).sum()):,}"
    )
    return rebuilt


def compare_reference_datasets(
    saved: pd.DataFrame,
    rebuilt: pd.DataFrame,
) -> bool:
    print("\n" + "=" * 75)
    print("3. SAVED VERSUS REBUILT GEOLOCATION REFERENCES")
    print("=" * 75)

    keys = ["_zip_prefix", "_geo_state"]
    if saved.duplicated(keys).any() or rebuilt.duplicated(keys).any():
        print("ERROR: Duplicate postal-prefix/state keys found.")
        return False

    comparison = saved.merge(
        rebuilt,
        on=keys,
        how="outer",
        suffixes=("_saved", "_rebuilt"),
        indicator=True,
        validate="one_to_one",
    )

    saved_only = int((comparison["_merge"] == "left_only").sum())
    rebuilt_only = int((comparison["_merge"] == "right_only").sum())
    matched = comparison.loc[comparison["_merge"] == "both"].copy()

    print(f"\nSaved reference rows: {len(saved):,}")
    print(f"Rebuilt reference rows: {len(rebuilt):,}")
    print(f"Matching keys: {len(matched):,}")
    print(f"Saved-only keys: {saved_only:,}")
    print(f"Rebuilt-only keys: {rebuilt_only:,}")

    numeric_columns = [
        "coordinate_pair_count",
        "total_raw_support",
        "cluster_count",
        "noise_coordinate_count",
        "dominant_cluster",
        "dominant_coordinate_count",
        "dominant_raw_support",
        "dominant_coordinate_share",
        "dominant_raw_share",
        "reference_latitude",
        "reference_longitude",
        "dominant_cluster_p90_radius_km",
        "dominant_cluster_max_radius_km",
    ]
    mismatches = 0
    if not matched.empty:
        mismatches, _ = compare_numeric_columns(matched, numeric_columns)
        saved_available = to_boolean(matched["reference_available_saved"])
        rebuilt_available = to_boolean(matched["reference_available_rebuilt"])
        availability_mismatches = int(
            (saved_available != rebuilt_available).sum()
        )
    else:
        availability_mismatches = 0

    print(
        f"reference_available mismatches: {availability_mismatches:,}"
    )

    passed = (
        saved_only == 0
        and rebuilt_only == 0
        and mismatches == 0
        and availability_mismatches == 0
    )
    print(
        "\nGeolocation reference reproducibility: "
        + ("PASSED" if passed else "REVIEW REQUIRED")
    )
    return passed


# ============================================================================
# 3. REBUILD CUSTOMER/SELLER MAPPINGS AND ORDER DISTANCES
# ============================================================================

def build_reference_mappings(
    reference: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    customer_reference = reference.rename(columns={
        "reference_latitude": "customer_latitude",
        "reference_longitude": "customer_longitude",
        "reference_available": "customer_geo_available",
        "dominant_coordinate_share": "customer_reference_dominant_share",
        "total_raw_support": "customer_reference_raw_support",
        "coordinate_pair_count": "customer_reference_coordinate_pair_count",
    })
    seller_reference = reference.rename(columns={
        "reference_latitude": "seller_latitude",
        "reference_longitude": "seller_longitude",
        "reference_available": "seller_geo_available",
        "dominant_coordinate_share": "seller_reference_dominant_share",
        "total_raw_support": "seller_reference_raw_support",
        "coordinate_pair_count": "seller_reference_coordinate_pair_count",
    })
    return customer_reference, seller_reference


def independently_rebuild_order_distances(
    candidate_orders: pd.DataFrame,
    customers: pd.DataFrame,
    sellers: pd.DataFrame,
    order_items: pd.DataFrame,
    rebuilt_reference: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Rebuild order-level distances and retain both item and seller-pair rows."""
    print("\n" + "=" * 75)
    print("4. INDEPENDENT ORDER DISTANCE RECONSTRUCTION")
    print("=" * 75)

    customer_reference, seller_reference = build_reference_mappings(
        rebuilt_reference
    )

    # Customer postcode -> independently rebuilt reference.
    customer_locations = candidate_orders[
        ["order_id", "customer_id"]
    ].merge(
        customers[[
            "customer_id",
            "customer_zip_code_prefix",
            "customer_state",
        ]],
        on="customer_id",
        how="left",
        validate="many_to_one",
    )
    customer_locations["_zip_prefix"] = normalize_zip_prefix(
        customer_locations["customer_zip_code_prefix"]
    )
    customer_locations["_geo_state"] = normalize_state(
        customer_locations["customer_state"]
    )
    customer_locations = customer_locations.merge(
        customer_reference[[
            "_zip_prefix",
            "_geo_state",
            "customer_latitude",
            "customer_longitude",
            "customer_geo_available",
            "customer_reference_dominant_share",
            "customer_reference_raw_support",
            "customer_reference_coordinate_pair_count",
        ]],
        on=["_zip_prefix", "_geo_state"],
        how="left",
        validate="many_to_one",
    )
    customer_locations["customer_geo_available"] = to_boolean(
        customer_locations["customer_geo_available"]
    )

    # Candidate order items -> seller postcode -> rebuilt reference.
    candidate_seller_items = candidate_orders[["order_id"]].merge(
        order_items[["order_id", "seller_id"]],
        on="order_id",
        how="inner",
        validate="one_to_many",
    ).merge(
        sellers[[
            "seller_id",
            "seller_zip_code_prefix",
            "seller_state",
        ]],
        on="seller_id",
        how="left",
        validate="many_to_one",
    )
    candidate_seller_items["_zip_prefix"] = normalize_zip_prefix(
        candidate_seller_items["seller_zip_code_prefix"]
    )
    candidate_seller_items["_geo_state"] = normalize_state(
        candidate_seller_items["seller_state"]
    )
    candidate_seller_items = candidate_seller_items.merge(
        seller_reference[[
            "_zip_prefix",
            "_geo_state",
            "seller_latitude",
            "seller_longitude",
            "seller_geo_available",
            "seller_reference_dominant_share",
            "seller_reference_raw_support",
            "seller_reference_coordinate_pair_count",
        ]],
        on=["_zip_prefix", "_geo_state"],
        how="left",
        validate="many_to_one",
    )
    candidate_seller_items["seller_geo_available"] = to_boolean(
        candidate_seller_items["seller_geo_available"]
    )

    # Preserve the item-level rows for the exposure analysis, then deduplicate
    # to one row per order/seller pair for distance aggregation.
    seller_pairs = candidate_seller_items.drop_duplicates(
        subset=["order_id", "seller_id"]
    ).copy()

    customer_coordinates = customer_locations[[
        "order_id",
        "customer_geo_available",
        "customer_latitude",
        "customer_longitude",
        "customer_reference_raw_support",
        "customer_reference_dominant_share",
    ]].copy()

    distance_rows = seller_pairs.merge(
        customer_coordinates,
        on="order_id",
        how="left",
        validate="many_to_one",
    )
    distance_rows["distance_km"] = np.nan

    valid_distance = (
        distance_rows["seller_geo_available"]
        & distance_rows["customer_geo_available"]
        & distance_rows["seller_latitude"].notna()
        & distance_rows["seller_longitude"].notna()
        & distance_rows["customer_latitude"].notna()
        & distance_rows["customer_longitude"].notna()
    )

    if valid_distance.any():
        distance_rows.loc[valid_distance, "distance_km"] = (
            calculate_haversine_distance(
                distance_rows.loc[valid_distance, "seller_latitude"].to_numpy(dtype=float),
                distance_rows.loc[valid_distance, "seller_longitude"].to_numpy(dtype=float),
                distance_rows.loc[valid_distance, "customer_latitude"].to_numpy(dtype=float),
                distance_rows.loc[valid_distance, "customer_longitude"].to_numpy(dtype=float),
            )
        )

    order_distances = (
        distance_rows.groupby("order_id")
        .agg(
            seller_count=("seller_id", "nunique"),
            seller_geo_available_count=("seller_geo_available", "sum"),
            seller_distance_available_count=("distance_km", "count"),
            seller_to_customer_distance_min_km=("distance_km", "min"),
            seller_to_customer_distance_mean_km=("distance_km", "mean"),
            seller_to_customer_distance_max_km=("distance_km", "max"),
        )
        .reset_index()
    )

    features = candidate_orders[["order_id"]].merge(
        customer_coordinates[[
            "order_id",
            "customer_geo_available",
            "customer_reference_dominant_share",
        ]],
        on="order_id",
        how="left",
        validate="one_to_one",
    ).merge(
        order_distances,
        on="order_id",
        how="left",
        validate="one_to_one",
    )

    count_columns = [
        "seller_count",
        "seller_geo_available_count",
        "seller_distance_available_count",
    ]
    features[count_columns] = features[count_columns].fillna(0).astype(int)
    features["customer_geo_available"] = to_boolean(
        features["customer_geo_available"]
    )
    features["seller_geo_missing_count"] = (
        features["seller_count"] - features["seller_geo_available_count"]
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

    distance_columns = [
        "seller_to_customer_distance_min_km",
        "seller_to_customer_distance_mean_km",
        "seller_to_customer_distance_max_km",
    ]
    features.loc[
        ~features["all_seller_locations_available"], distance_columns
    ] = np.nan

    print(f"\nReconstructed order feature rows: {len(features):,}")
    print(
        "Orders with complete reconstructed distances: "
        f"{int(features['all_seller_locations_available'].sum()):,}"
    )
    print(f"Candidate seller item rows retained for audit: {len(candidate_seller_items):,}")
    print(f"Unique order/seller pairs: {len(seller_pairs):,}")

    return features, customer_locations, distance_rows, candidate_seller_items


# ============================================================================
# 4. SAVED VERSUS REBUILT DISTANCE COMPARISON
# ============================================================================

def compare_distance_features(
    saved: pd.DataFrame,
    rebuilt: pd.DataFrame,
) -> bool:
    print("\n" + "=" * 75)
    print("5. SAVED VERSUS REBUILT DISTANCE FEATURES")
    print("=" * 75)

    saved_ids = set(saved["order_id"].dropna())
    rebuilt_ids = set(rebuilt["order_id"].dropna())
    saved_only = saved_ids - rebuilt_ids
    rebuilt_only = rebuilt_ids - saved_ids

    print(f"\nSaved feature rows: {len(saved):,}")
    print(f"Rebuilt feature rows: {len(rebuilt):,}")
    print(f"Saved-only order IDs: {len(saved_only):,}")
    print(f"Rebuilt-only order IDs: {len(rebuilt_only):,}")

    comparison = saved.merge(
        rebuilt,
        on="order_id",
        how="inner",
        suffixes=("_saved", "_rebuilt"),
        validate="one_to_one",
    )

    numeric_columns = [
        "customer_reference_dominant_share",
        "seller_count",
        "seller_geo_available_count",
        "seller_distance_available_count",
        "seller_to_customer_distance_min_km",
        "seller_to_customer_distance_mean_km",
        "seller_to_customer_distance_max_km",
        "seller_geo_missing_count",
    ]
    numeric_mismatches, _ = compare_numeric_columns(
        comparison, numeric_columns
    )

    boolean_columns = [
        "customer_geo_available",
        "all_seller_locations_available",
    ]
    boolean_mismatches = 0
    for column in boolean_columns:
        saved_values = to_boolean(comparison[f"{column}_saved"])
        rebuilt_values = to_boolean(comparison[f"{column}_rebuilt"])
        count = int((saved_values != rebuilt_values).sum())
        boolean_mismatches += count
        print(f"{column}: {count:,} mismatches")

    passed = (
        len(saved_only) == 0
        and len(rebuilt_only) == 0
        and numeric_mismatches == 0
        and boolean_mismatches == 0
    )
    print(
        "\nIndependent distance reconstruction: "
        + ("PASSED" if passed else "REVIEW REQUIRED")
    )
    return passed


# ============================================================================
# 5. SINGLE-RECORD REFERENCE EXPOSURE
# ============================================================================

def analyze_single_record_reference_exposure(
    rebuilt_reference: pd.DataFrame,
    customer_locations: pd.DataFrame,
    distance_rows: pd.DataFrame,
    candidate_seller_items: pd.DataFrame,
) -> None:
    print("\n" + "=" * 75)
    print("6. SINGLE-RECORD GEOGRAPHIC REFERENCE EXPOSURE")
    print("=" * 75)

    accepted = rebuilt_reference.loc[
        to_boolean(rebuilt_reference["reference_available"])
    ].copy()
    single_record_references = accepted.loc[
        accepted["total_raw_support"].eq(1)
    ]

    print(f"\nAccepted references: {len(accepted):,}")
    print(
        "Accepted references with one raw source record: "
        f"{len(single_record_references):,}"
    )
    print(
        "Accepted references with more than one raw source record: "
        f"{len(accepted) - len(single_record_references):,}"
    )

    customer_single = (
        customer_locations["customer_geo_available"]
        & customer_locations["customer_reference_raw_support"].eq(1)
    )
    seller_pair_single = (
        distance_rows["seller_geo_available"]
        & distance_rows["seller_reference_raw_support"].eq(1)
    )
    seller_item_single = (
        candidate_seller_items["seller_geo_available"]
        & candidate_seller_items["seller_reference_raw_support"].eq(1)
    )

    print(
        "\nCandidate customer orders using an accepted single-record reference: "
        f"{int(customer_single.sum()):,}"
    )
    print(
        "Unique order/seller pairs using an accepted single-record reference: "
        f"{int(seller_pair_single.sum()):,}"
    )
    print(
        "Candidate seller item rows using an accepted single-record reference: "
        f"{int(seller_item_single.sum()):,}"
    )

    customer_order_ids = set(
        customer_locations.loc[customer_single, "order_id"]
    )
    seller_order_ids = set(
        distance_rows.loc[seller_pair_single, "order_id"]
    )
    print(
        "Distinct orders with at least one customer or seller "
        "single-record reference: "
        f"{len(customer_order_ids | seller_order_ids):,}"
    )
    print(
        "Note: one raw record means the reference has no independent "
        "repeated coordinate observation."
    )


# ============================================================================
# 6. LONG-DISTANCE ORDER INSPECTION
# ============================================================================

def inspect_long_distance_orders(
    rebuilt_features: pd.DataFrame,
    customer_locations: pd.DataFrame,
    distance_rows: pd.DataFrame,
) -> None:
    print("\n" + "=" * 75)
    print("7. LONG-DISTANCE ORDER INSPECTION")
    print("=" * 75)

    mean_column = "seller_to_customer_distance_mean_km"
    complete = rebuilt_features.loc[
        rebuilt_features[mean_column].notna()
    ].copy()

    if complete.empty:
        print("\nNo complete distances available.")
        return

    print(f"\nOrders with complete distances: {len(complete):,}")
    print(
        "Orders above 2,500 km: "
        f"{int(complete[mean_column].gt(2500).sum()):,}"
    )
    print(
        "Orders above 3,000 km: "
        f"{int(complete[mean_column].gt(3000).sum()):,}"
    )

    top_orders = complete.nlargest(
        TOP_DISTANCE_ORDERS, mean_column
    )

    # customer_reference_dominant_share is already present in
    # rebuilt_features. Keep it out of this merge to avoid pandas
    # adding _x/_y suffixes and removing the unsuffixed column.
    customer_details = customer_locations[[
        "order_id",
        "_zip_prefix",
        "_geo_state",
        "customer_reference_raw_support",
    ]].rename(columns={
        "_zip_prefix": "customer_zip_prefix",
        "_geo_state": "customer_state",
    })

    seller_support = (
        distance_rows.groupby("order_id")
        .agg(
            sellers_with_single_record_reference=(
                "seller_reference_raw_support",
                lambda values: int(values.eq(1).sum()),
            ),
            sellers_with_unavailable_reference=(
                "seller_geo_available",
                lambda values: int((~values).sum()),
            ),
        )
        .reset_index()
    )

    report = top_orders.merge(
        customer_details,
        on="order_id",
        how="left",
        validate="one_to_one",
    ).merge(
        seller_support,
        on="order_id",
        how="left",
        validate="one_to_one",
    )

    display_columns = [
        "order_id",
        "customer_zip_prefix",
        "customer_state",
        "customer_reference_raw_support",
        "customer_reference_dominant_share",
        "seller_count",
        "seller_to_customer_distance_min_km",
        "seller_to_customer_distance_mean_km",
        "seller_to_customer_distance_max_km",
        "sellers_with_single_record_reference",
        "sellers_with_unavailable_reference",
    ]
    print("\nTop longest-distance orders:")
    print(report[display_columns].round(4).to_string(index=False))

    selected_ids = top_orders.head(
        TOP_DISTANCE_SELLER_DETAILS
    )["order_id"]

    seller_detail_columns = [
        "order_id",
        "seller_id",
        "_zip_prefix",
        "_geo_state",
        "seller_reference_raw_support",
        "seller_reference_dominant_share",
        "distance_km",
    ]
    detail = distance_rows.loc[
        distance_rows["order_id"].isin(selected_ids),
        seller_detail_columns,
    ].rename(columns={
        "_zip_prefix": "seller_zip_prefix",
        "_geo_state": "seller_state",
    })
    detail = detail.sort_values(
        ["order_id", "distance_km"], ascending=[True, False]
    )

    print(
        "\nIndividual seller distances for the "
        f"{len(selected_ids):,} longest orders:"
    )
    print(detail.round(4).to_string(index=False))


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    print("=" * 75)
    print("SHIPSURE - GEOGRAPHIC DISTANCE INTEGRITY AUDIT")
    print("=" * 75)

    required_paths = [
        MASTER_DATASET,
        REFERENCE_DATASET,
        GEOGRAPHIC_FEATURES,
    ]
    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(f"Required processed dataset not found: {path}")

    print("\nLoading raw and processed datasets...")
    orders = load_raw_dataset("olist_orders_dataset.csv")
    customers = load_raw_dataset("olist_customers_dataset.csv")
    sellers = load_raw_dataset("olist_sellers_dataset.csv")
    order_items = load_raw_dataset("olist_order_items_dataset.csv")
    geolocation = load_raw_dataset("olist_geolocation_dataset.csv")

    master_dataset = pd.read_csv(MASTER_DATASET, usecols=["order_id"])
    saved_reference = pd.read_csv(
        REFERENCE_DATASET,
        dtype={"_zip_prefix": "string", "_geo_state": "string"},
    )
    saved_features = pd.read_csv(GEOGRAPHIC_FEATURES)
    print("All datasets loaded successfully.")

    geographic_candidates, master_candidates = (
        reconstruct_candidate_populations(orders)
    )
    population_passed = print_population_comparison(
        geographic_candidates,
        master_candidates,
        master_dataset,
        saved_features,
    )

    points = prepare_raw_coordinate_points(geolocation)
    rebuilt_reference = independently_rebuild_references(points)
    reference_passed = compare_reference_datasets(
        saved_reference,
        rebuilt_reference,
    )

    (
        rebuilt_features,
        customer_locations,
        distance_rows,
        candidate_seller_items,
    ) = independently_rebuild_order_distances(
        geographic_candidates,
        customers,
        sellers,
        order_items,
        rebuilt_reference,
    )

    distance_passed = compare_distance_features(
        saved_features,
        rebuilt_features,
    )

    analyze_single_record_reference_exposure(
        rebuilt_reference,
        customer_locations,
        distance_rows,
        candidate_seller_items,
    )

    inspect_long_distance_orders(
        rebuilt_features,
        customer_locations,
        distance_rows,
    )

    print("\n" + "=" * 75)
    print("GEOGRAPHIC DISTANCE INTEGRITY AUDIT SUMMARY")
    print("=" * 75)
    print(
        "Candidate population membership: "
        + ("PASSED" if population_passed else "REVIEW REQUIRED")
    )
    print(
        "Geolocation reference reproducibility: "
        + ("PASSED" if reference_passed else "REVIEW REQUIRED")
    )
    print(
        "Distance feature reconstruction: "
        + ("PASSED" if distance_passed else "REVIEW REQUIRED")
    )
    print("\nThe script is read-only. No datasets or model artifacts were modified.")
    print("Audit completed.")


if __name__ == "__main__":
    main()
