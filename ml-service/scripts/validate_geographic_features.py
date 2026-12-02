
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

REFERENCE_FILE = (
    PROCESSED_DATA_DIR / "geolocation_reference.csv"
)

FEATURE_FILE = (
    PROCESSED_DATA_DIR / "geographic_order_features.csv"
)

DOMINANT_CLUSTER_THRESHOLD = 0.90


# ---------------------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------------------

def load_processed_file(file_path: Path) -> pd.DataFrame:
    """Load a processed CSV file."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"Processed file not found: {file_path}"
        )

    return pd.read_csv(file_path)


def load_outputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load geographic reference and order-level features."""

    reference = load_processed_file(REFERENCE_FILE)
    features = load_processed_file(FEATURE_FILE)

    return reference, features


# ---------------------------------------------------------------------
# BOOLEAN NORMALIZATION
# ---------------------------------------------------------------------

def normalize_boolean(series: pd.Series) -> pd.Series:
    """Normalize CSV boolean values."""

    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)

    normalized = (
        series.astype("string")
        .str.strip()
        .str.lower()
    )

    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
    }

    result = normalized.map(mapping)

    if result.isna().any():
        raise ValueError(
            "Unexpected or missing boolean values found."
        )

    return result.astype(bool)


# ---------------------------------------------------------------------
# REFERENCE VALIDATION
# ---------------------------------------------------------------------

def validate_geolocation_reference(
    reference: pd.DataFrame
) -> None:
    """Validate the saved geographic reference."""

    print("\n" + "=" * 75)
    print("1. GEOLOCATION REFERENCE VALIDATION")
    print("=" * 75)

    required_columns = [
        "_zip_prefix",
        "_geo_state",
        "coordinate_pair_count",
        "total_raw_support",
        "dominant_coordinate_share",
        "reference_latitude",
        "reference_longitude",
        "reference_available",
    ]

    missing_columns = (
        set(required_columns) - set(reference.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Reference is missing columns: "
            f"{sorted(missing_columns)}"
        )

    reference = reference.copy()

    reference["reference_available"] = normalize_boolean(
        reference["reference_available"]
    )

    accepted = reference[
        reference["reference_available"]
    ]

    rejected = reference[
        ~reference["reference_available"]
    ]

    duplicate_keys = int(
        reference.duplicated(
            subset=[
                "_zip_prefix",
                "_geo_state",
            ]
        ).sum()
    )

    accepted_missing_coordinates = int(
        (
            accepted["reference_latitude"].isna()
            | accepted["reference_longitude"].isna()
        ).sum()
    )

    invalid_latitude = int(
        (
            ~accepted["reference_latitude"].between(-90, 90)
        ).sum()
    )

    invalid_longitude = int(
        (
            ~accepted["reference_longitude"].between(-180, 180)
        ).sum()
    )

    invalid_dominance = int(
        (
            accepted["dominant_coordinate_share"]
            < DOMINANT_CLUSTER_THRESHOLD
        ).sum()
    )

    print(f"\nReference rows: {len(reference):,}")

    print(
        f"Unique prefix/state groups: "
        f"{reference.groupby(['_zip_prefix', '_geo_state']).ngroups:,}"
    )

    print(f"Accepted references: {len(accepted):,}")
    print(f"Rejected references: {len(rejected):,}")

    print(f"Duplicate reference keys: {duplicate_keys:,}")

    print(
        "Accepted references with missing coordinates: "
        f"{accepted_missing_coordinates:,}"
    )

    print(
        f"Invalid latitude values: {invalid_latitude:,}"
    )

    print(
        f"Invalid longitude values: {invalid_longitude:,}"
    )

    print(
        "Accepted references below dominance threshold: "
        f"{invalid_dominance:,}"
    )

    # A single distinct coordinate pair can technically form
    # a 100% dominant cluster. We report these separately because
    # they have less independent geographic evidence.
    singleton_references = accepted[
        accepted["coordinate_pair_count"] == 1
    ]

    print(
        "\nAccepted references with one distinct coordinate pair: "
        f"{len(singleton_references):,}"
    )

    if not singleton_references.empty:

        print(
            "Original source records represented by these references: "
            f"{int(singleton_references['total_raw_support'].sum()):,}"
        )

        print(
            "Singleton references with only one raw source record: "
            f"{int((singleton_references['total_raw_support'] == 1).sum()):,}"
        )

    print(
        "\nAccepted reference spread distribution (P90, km):"
    )

    print(
        accepted["dominant_cluster_p90_radius_km"]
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

    passed = (
        duplicate_keys == 0
        and accepted_missing_coordinates == 0
        and invalid_latitude == 0
        and invalid_longitude == 0
        and invalid_dominance == 0
    )

    print(
        "\nReference structural validation: "
        + ("PASSED" if passed else "FAILED")
    )

    if not passed:
        raise ValueError(
            "Geolocation reference validation failed."
        )


# ---------------------------------------------------------------------
# ORDER-LEVEL STRUCTURAL VALIDATION
# ---------------------------------------------------------------------

def validate_order_structure(
    features: pd.DataFrame
) -> pd.Series:
    """Validate unique order IDs and required feature columns."""

    print("\n" + "=" * 75)
    print("2. ORDER-LEVEL FEATURE STRUCTURE")
    print("=" * 75)

    required_columns = [
        "order_id",
        "customer_geo_available",
        "seller_count",
        "seller_geo_available_count",
        "seller_distance_available_count",
        "seller_geo_missing_count",
        "all_seller_locations_available",
        "seller_to_customer_distance_min_km",
        "seller_to_customer_distance_mean_km",
        "seller_to_customer_distance_max_km",
    ]

    missing_columns = (
        set(required_columns) - set(features.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Feature file is missing columns: "
            f"{sorted(missing_columns)}"
        )

    if features["order_id"].isna().any():
        raise ValueError(
            "Missing order IDs found in feature output."
        )

    duplicate_orders = int(
        features["order_id"].duplicated().sum()
    )

    print(f"\nFeature rows: {len(features):,}")

    print(
        f"Unique order IDs: "
        f"{features['order_id'].nunique():,}"
    )

    print(
        f"Duplicate order IDs: {duplicate_orders:,}"
    )

    if duplicate_orders > 0:
        raise ValueError(
            "Duplicate order IDs found."
        )

    return features["order_id"]


# ---------------------------------------------------------------------
# GEOGRAPHIC COMPLETENESS VALIDATION
# ---------------------------------------------------------------------

def validate_geographic_completeness(
    features: pd.DataFrame
) -> None:
    """Check whether geographic availability flags are consistent."""

    print("\n" + "=" * 75)
    print("3. GEOGRAPHIC COMPLETENESS VALIDATION")
    print("=" * 75)

    data = features.copy()

    boolean_columns = [
        "customer_geo_available",
        "all_seller_locations_available",
    ]

    for column in boolean_columns:
        data[column] = normalize_boolean(data[column])

    count_columns = [
        "seller_count",
        "seller_geo_available_count",
        "seller_distance_available_count",
        "seller_geo_missing_count",
    ]

    for column in count_columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    negative_counts = int(
        (
            data[count_columns] < 0
        ).any(axis=1).sum()
    )

    invalid_available_counts = int(
        (
            data["seller_geo_available_count"]
            > data["seller_count"]
        ).sum()
    )

    invalid_distance_counts = int(
        (
            data["seller_distance_available_count"]
            > data["seller_count"]
        ).sum()
    )

    expected_missing_count = (
        data["seller_count"]
        - data["seller_geo_available_count"]
    )

    missing_count_mismatches = int(
        (
            data["seller_geo_missing_count"]
            != expected_missing_count
        ).sum()
    )

    expected_completeness = (
        data["customer_geo_available"]
        & data["seller_count"].gt(0)
        & data["seller_geo_missing_count"].eq(0)
        & (
            data["seller_distance_available_count"]
            == data["seller_count"]
        )
    )

    completeness_mismatches = int(
        (
            data["all_seller_locations_available"]
            != expected_completeness
        ).sum()
    )

    print(
        f"\nOrders with negative counts: {negative_counts:,}"
    )

    print(
        "Orders with invalid seller reference counts: "
        f"{invalid_available_counts:,}"
    )

    print(
        "Orders with invalid distance counts: "
        f"{invalid_distance_counts:,}"
    )

    print(
        "Orders with inconsistent missing-seller counts: "
        f"{missing_count_mismatches:,}"
    )

    print(
        "Orders with inconsistent completeness flags: "
        f"{completeness_mismatches:,}"
    )

    if negative_counts > 0:
        raise ValueError("Negative geographic counts found.")

    if (
        invalid_available_counts > 0
        or invalid_distance_counts > 0
        or missing_count_mismatches > 0
        or completeness_mismatches > 0
    ):
        raise ValueError(
            "Geographic completeness validation failed."
        )

    print("\nGeographic completeness validation: PASSED")


# ---------------------------------------------------------------------
# DISTANCE FEATURE VALIDATION
# ---------------------------------------------------------------------

def analyze_distance_features(
    features: pd.DataFrame
) -> None:
    """Validate distance columns and analyze their distributions."""

    print("\n" + "=" * 75)
    print("4. DISTANCE FEATURE VALIDATION")
    print("=" * 75)

    distance_columns = [
        "seller_to_customer_distance_min_km",
        "seller_to_customer_distance_mean_km",
        "seller_to_customer_distance_max_km",
    ]

    data = features.copy()

    for column in distance_columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    data["all_seller_locations_available"] = (
        normalize_boolean(
            data["all_seller_locations_available"]
        )
    )

    all_present = data[distance_columns].notna().all(axis=1)

    all_missing = data[distance_columns].isna().all(axis=1)

    partial_missing = ~(all_present | all_missing)

    completeness_flag = (
        data["all_seller_locations_available"]
    )

    flag_mismatches = int(
        (all_present != completeness_flag).sum()
    )

    print(f"\nRows with all three distances: {int(all_present.sum()):,}")

    print(f"Rows with all three distances missing: {int(all_missing.sum()):,}")

    print(
        f"Rows with partially missing distances: "
        f"{int(partial_missing.sum()):,}"
    )

    print(
        "Rows where distance availability disagrees with completeness flag: "
        f"{flag_mismatches:,}"
    )

    if partial_missing.any():
        raise ValueError(
            "Some orders contain partially missing distance features."
        )

    if flag_mismatches > 0:
        raise ValueError(
            "Distance availability and completeness flags disagree."
        )

    complete = data.loc[
        all_present,
        distance_columns
    ].copy()

    if complete.empty:
        print("\nNo complete distance records available.")
        return

    finite_mask = np.isfinite(
        complete.to_numpy(dtype=float)
    ).all(axis=1)

    invalid_finite_count = int(
        (~finite_mask).sum()
    )

    negative_distance_count = int(
        (complete < 0).any(axis=1).sum()
    )

    ordering_valid = (
        complete[
            "seller_to_customer_distance_min_km"
        ]
        <= complete[
            "seller_to_customer_distance_mean_km"
        ] + 1e-8
    ) & (
        complete[
            "seller_to_customer_distance_mean_km"
        ]
        <= complete[
            "seller_to_customer_distance_max_km"
        ] + 1e-8
    )

    ordering_violations = int(
        (~ordering_valid).sum()
    )

    zero_distance_count = int(
        (
            complete[
                "seller_to_customer_distance_mean_km"
            ] == 0
        ).sum()
    )

    print(
        f"\nRows containing non-finite distances: "
        f"{invalid_finite_count:,}"
    )

    print(
        f"Rows containing negative distances: "
        f"{negative_distance_count:,}"
    )

    print(
        f"Rows violating min <= mean <= max: "
        f"{ordering_violations:,}"
    )

    print(
        f"Orders with zero mean distance: "
        f"{zero_distance_count:,}"
    )

    if (
        invalid_finite_count > 0
        or negative_distance_count > 0
        or ordering_violations > 0
    ):
        raise ValueError(
            "Distance validation failed."
        )

    print("\nMean distance distribution (km):")

    print(
        complete[
            "seller_to_customer_distance_mean_km"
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

    print("\nMinimum distance distribution (km):")

    print(
        complete[
            "seller_to_customer_distance_min_km"
        ]
        .describe(
            percentiles=[
                0.50,
                0.90,
                0.95,
                0.99,
            ]
        )
        .round(2)
        .to_string()
    )

    print("\nMaximum distance distribution (km):")

    print(
        complete[
            "seller_to_customer_distance_max_km"
        ]
        .describe(
            percentiles=[
                0.50,
                0.90,
                0.95,
                0.99,
            ]
        )
        .round(2)
        .to_string()
    )

    high_distance_count = int(
        (
            complete[
                "seller_to_customer_distance_mean_km"
            ] > 2500
        ).sum()
    )

    very_high_distance_count = int(
        (
            complete[
                "seller_to_customer_distance_mean_km"
            ] > 3000
        ).sum()
    )

    print(
        "\nOrders with mean distance above 2,500 km: "
        f"{high_distance_count:,}"
    )

    print(
        "Orders with mean distance above 3,000 km: "
        f"{very_high_distance_count:,}"
    )

    print("\nTop 20 largest mean-distance orders:")

    largest = (
        data.loc[all_present]
        .nlargest(
            20,
            "seller_to_customer_distance_mean_km"
        )[
            [
                "order_id",
                "seller_count",
                "seller_to_customer_distance_min_km",
                "seller_to_customer_distance_mean_km",
                "seller_to_customer_distance_max_km",
            ]
        ]
        .round(2)
    )

    print(largest.to_string(index=False))


# ---------------------------------------------------------------------
# SELLER COUNT ANALYSIS
# ---------------------------------------------------------------------

def analyze_single_and_multiple_sellers(
    features: pd.DataFrame
) -> None:
    """Compare geographic distance features by seller count."""

    print("\n" + "=" * 75)
    print("5. SINGLE-SELLER AND MULTI-SELLER ANALYSIS")
    print("=" * 75)

    data = features.copy()

    data["seller_count"] = pd.to_numeric(
        data["seller_count"],
        errors="coerce"
    )

    data["all_seller_locations_available"] = (
        normalize_boolean(
            data["all_seller_locations_available"]
        )
    )

    distance_column = (
        "seller_to_customer_distance_mean_km"
    )

    for label, mask in [
        (
            "Single-seller orders",
            data["seller_count"] == 1
        ),
        (
            "Multiple-seller orders",
            data["seller_count"] > 1
        ),
    ]:

        subset = data.loc[
            mask
            & data["all_seller_locations_available"]
        ]

        print(f"\n{label}")
        print("-" * 65)

        print(f"Orders with complete distances: {len(subset):,}")

        if subset.empty:
            continue

        print(
            subset[distance_column]
            .describe(
                percentiles=[
                    0.50,
                    0.75,
                    0.90,
                    0.95,
                ]
            )
            .round(2)
            .to_string()
        )

    single_seller = data[
        (data["seller_count"] == 1)
        & data["all_seller_locations_available"]
    ]

    single_seller_equal = (
        (
            single_seller[
                "seller_to_customer_distance_min_km"
            ]
            - single_seller[
                "seller_to_customer_distance_mean_km"
            ]
        ).abs() <= 1e-8
    ) & (
        (
            single_seller[
                "seller_to_customer_distance_mean_km"
            ]
            - single_seller[
                "seller_to_customer_distance_max_km"
            ]
        ).abs() <= 1e-8
    )

    violations = int(
        (~single_seller_equal).sum()
    )

    print(
        "\nSingle-seller orders where min, mean and max differ: "
        f"{violations:,}"
    )

    if violations > 0:
        raise ValueError(
            "Single-seller distance aggregation validation failed."
        )

    print(
        "\nSeller aggregation validation: PASSED"
    )


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main() -> None:
    """Validate generated geographic output files."""

    print("=" * 75)
    print("SHIPSURE - GEOGRAPHIC FEATURE VALIDATION")
    print("=" * 75)

    print("\nLoading processed datasets...")

    reference, features = load_outputs()

    print("Both processed datasets loaded successfully.")

    print("\nDataset dimensions:")

    print(
        f"Geolocation reference: "
        f"{len(reference):,} rows x {len(reference.columns):,} columns"
    )

    print(
        f"Geographic features: "
        f"{len(features):,} rows x {len(features.columns):,} columns"
    )

    validate_geolocation_reference(reference)

    validate_order_structure(features)

    validate_geographic_completeness(features)

    analyze_distance_features(features)

    analyze_single_and_multiple_sellers(features)

    print("\n" + "=" * 75)
    print("GEOGRAPHIC FEATURE VALIDATION COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
