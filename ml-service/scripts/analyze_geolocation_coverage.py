
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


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


def validate_columns(
    dataframe: pd.DataFrame,
    required_columns: list[str],
    dataset_name: str
) -> None:
    """Validate the required columns."""

    missing_columns = (
        set(required_columns) - set(dataframe.columns)
    )

    if missing_columns:
        raise ValueError(
            f"{dataset_name} is missing columns: "
            f"{sorted(missing_columns)}"
        )


def load_datasets() -> dict[str, pd.DataFrame]:
    """Load all datasets needed for geographic analysis."""

    datasets = {
        "customers": load_dataset(
            "olist_customers_dataset.csv"
        ),
        "sellers": load_dataset(
            "olist_sellers_dataset.csv"
        ),
        "geolocation": load_dataset(
            "olist_geolocation_dataset.csv"
        ),
    }

    required_columns = {
        "customers": [
            "customer_zip_code_prefix",
            "customer_city",
            "customer_state",
        ],
        "sellers": [
            "seller_zip_code_prefix",
            "seller_city",
            "seller_state",
        ],
        "geolocation": [
            "geolocation_zip_code_prefix",
            "geolocation_lat",
            "geolocation_lng",
            "geolocation_city",
            "geolocation_state",
        ],
    }

    for name, columns in required_columns.items():
        validate_columns(
            datasets[name],
            columns,
            name
        )

    return datasets


# ---------------------------------------------------------------------
# POSTAL-CODE NORMALIZATION
# ---------------------------------------------------------------------

def normalize_zip_prefix(
    series: pd.Series
) -> pd.Series:
    """
    Standardize postal-code prefixes as five-character strings.

    Padding is important because numeric CSV loading can remove
    leading zeroes from postal-code prefixes.
    """

    normalized = (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(5)
    )

    return normalized.mask(normalized.eq(""))


# ---------------------------------------------------------------------
# GEOLOCATION QUALITY
# ---------------------------------------------------------------------

def inspect_geolocation_quality(
    geolocation: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Inspect raw geolocation quality and build a deduplicated
    coordinate reference using median coordinates per prefix.

    Exact duplicate coordinate pairs are removed before calculating
    medians so repeated raw rows do not receive extra weight.
    """

    print("\n" + "=" * 75)
    print("1. GEOLOCATION DATA QUALITY")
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

    print(f"\nRaw geolocation rows: {len(geo):,}")

    print(
        "Exact duplicate rows: "
        f"{int(geo.duplicated().sum()):,}"
    )

    print(
        "Missing postal-code prefixes: "
        f"{int(geo['_zip_prefix'].isna().sum()):,}"
    )

    print(
        "Missing latitude values: "
        f"{int(geo['_latitude'].isna().sum()):,}"
    )

    print(
        "Missing longitude values: "
        f"{int(geo['_longitude'].isna().sum()):,}"
    )

    valid_coordinates = (
        geo["_latitude"].between(-90, 90)
        & geo["_longitude"].between(-180, 180)
    )

    complete_coordinates = (
        geo["_latitude"].notna()
        & geo["_longitude"].notna()
    )

    invalid_coordinate_mask = (
        complete_coordinates
        & ~valid_coordinates
    )

    print(
        "Out-of-range coordinate rows: "
        f"{int(invalid_coordinate_mask.sum()):,}"
    )

    valid_geo = geo[
        geo["_zip_prefix"].notna()
        & valid_coordinates
    ].copy()

    print(
        "\nRows with valid postal-code prefix and coordinates: "
        f"{len(valid_geo):,}"
    )

    # Count distinct postal-code prefixes in the raw dataset.
    raw_prefix_count = geo["_zip_prefix"].nunique()

    print(
        "Distinct raw postal-code prefixes: "
        f"{raw_prefix_count:,}"
    )

    # Count raw geolocation rows per prefix.
    raw_prefix_counts = (
        geo.dropna(subset=["_zip_prefix"])
        .groupby("_zip_prefix")
        .size()
    )

    print("\nRaw rows per postal-code prefix:")

    print(
        raw_prefix_counts.describe(
            percentiles=[0.50, 0.75, 0.90, 0.95, 0.99]
        ).round(2).to_string()
    )

    # Keep distinct coordinate pairs only.
    unique_coordinates = valid_geo.drop_duplicates(
        subset=[
            "_zip_prefix",
            "_latitude",
            "_longitude",
        ]
    )

    print(
        "\nDistinct valid coordinate pairs: "
        f"{len(unique_coordinates):,}"
    )

    # Count unique coordinate pairs per prefix.
    coordinate_counts = (
        unique_coordinates.groupby("_zip_prefix")
        .size()
        .rename("unique_coordinate_pairs")
    )

    print(
        "Prefixes with multiple distinct coordinate pairs: "
        f"{int((coordinate_counts > 1).sum()):,}"
    )

    print("\nDistinct coordinate pairs per prefix:")

    print(
        coordinate_counts.describe(
            percentiles=[0.50, 0.75, 0.90, 0.95, 0.99]
        ).round(2).to_string()
    )

    # Build one reference row per prefix.
    # Median coordinates reduce sensitivity to unusual points.
    coordinate_reference = (
        unique_coordinates.groupby("_zip_prefix")
        .agg(
            median_latitude=("_latitude", "median"),
            median_longitude=("_longitude", "median"),
            unique_coordinate_pairs=("_latitude", "size"),
        )
    )

    # Preserve raw row counts and metadata variation.
    metadata_summary = (
        geo.dropna(subset=["_zip_prefix"])
        .groupby("_zip_prefix")
        .agg(
            raw_geolocation_rows=("_zip_prefix", "size"),
            distinct_cities=("geolocation_city", "nunique"),
            distinct_states=("geolocation_state", "nunique"),
        )
    )

    coordinate_reference = coordinate_reference.join(
        metadata_summary,
        how="left"
    ).reset_index()

    multi_state_prefixes = coordinate_reference[
        coordinate_reference["distinct_states"] > 1
    ]

    multi_city_prefixes = coordinate_reference[
        coordinate_reference["distinct_cities"] > 1
    ]

    print(
        "\nPrefixes associated with multiple states: "
        f"{len(multi_state_prefixes):,}"
    )

    print(
        "Prefixes associated with multiple cities: "
        f"{len(multi_city_prefixes):,}"
    )

    if not multi_state_prefixes.empty:
        print("\nSample prefixes associated with multiple states:")

        print(
            multi_state_prefixes[
                [
                    "_zip_prefix",
                    "distinct_cities",
                    "distinct_states",
                ]
            ].head(10).to_string(index=False)
        )

    print(
        "\nFinal geographic reference prefixes: "
        f"{len(coordinate_reference):,}"
    )

    return geo, coordinate_reference


# ---------------------------------------------------------------------
# CUSTOMER AND SELLER COVERAGE
# ---------------------------------------------------------------------

def analyze_location_coverage(
    dataframe: pd.DataFrame,
    zip_column: str,
    entity_name: str,
    geolocation_prefixes: set[str],
) -> None:
    """
    Measure row-level and distinct-prefix coverage against
    the usable geolocation reference.
    """

    print("\n" + "=" * 75)
    print(f"{entity_name.upper()} GEOLOCATION COVERAGE")
    print("=" * 75)

    normalized_prefixes = normalize_zip_prefix(
        dataframe[zip_column]
    )

    has_prefix = normalized_prefixes.notna()

    matched = (
        has_prefix
        & normalized_prefixes.isin(geolocation_prefixes)
    )

    unmatched = has_prefix & ~matched

    total_rows = len(dataframe)
    valid_prefix_rows = int(has_prefix.sum())
    matched_rows = int(matched.sum())

    row_coverage = (
        matched_rows / valid_prefix_rows * 100
        if valid_prefix_rows > 0
        else 0
    )

    source_prefixes = set(
        normalized_prefixes.dropna().unique()
    )

    matched_prefixes = (
        source_prefixes & geolocation_prefixes
    )

    unmatched_prefixes = sorted(
        source_prefixes - geolocation_prefixes
    )

    prefix_coverage = (
        len(matched_prefixes) / len(source_prefixes) * 100
        if source_prefixes
        else 0
    )

    print(f"\nTotal {entity_name} records: {total_rows:,}")

    print(
        "Records with missing postal-code prefix: "
        f"{int((~has_prefix).sum()):,}"
    )

    print(
        "Records with a usable geolocation match: "
        f"{matched_rows:,}"
    )

    print(
        "Records with no usable geolocation match: "
        f"{int(unmatched.sum()):,}"
    )

    print(
        f"Row-level geolocation coverage: "
        f"{row_coverage:.2f}%"
    )

    print(
        f"\nDistinct {entity_name} postal-code prefixes: "
        f"{len(source_prefixes):,}"
    )

    print(
        "Distinct prefixes with a geolocation match: "
        f"{len(matched_prefixes):,}"
    )

    print(
        "Distinct unmatched prefixes: "
        f"{len(unmatched_prefixes):,}"
    )

    print(
        f"Distinct-prefix coverage: {prefix_coverage:.2f}%"
    )

    if unmatched_prefixes:
        print("\nSample unmatched postal-code prefixes:")

        for prefix in unmatched_prefixes[:20]:
            print(f"- {prefix}")


# ---------------------------------------------------------------------
# FINAL REFERENCE VALIDATION
# ---------------------------------------------------------------------

def validate_geolocation_reference(
    coordinate_reference: pd.DataFrame
) -> None:
    """Validate that the reference has one usable row per prefix."""

    print("\n" + "=" * 75)
    print("4. GEOLOCATION REFERENCE VALIDATION")
    print("=" * 75)

    print(
        f"\nReference rows: {len(coordinate_reference):,}"
    )

    print(
        "Unique postal-code prefixes: "
        f"{coordinate_reference['_zip_prefix'].nunique():,}"
    )

    print(
        "Duplicate reference prefixes: "
        f"{int(coordinate_reference['_zip_prefix'].duplicated().sum()):,}"
    )

    missing_coordinates = (
        coordinate_reference["median_latitude"].isna()
        | coordinate_reference["median_longitude"].isna()
    )

    print(
        "Reference rows with missing coordinates: "
        f"{int(missing_coordinates.sum()):,}"
    )

    is_valid = (
        coordinate_reference["_zip_prefix"].is_unique
        and not missing_coordinates.any()
    )

    print(
        "\nReference validation: "
        + ("PASSED" if is_valid else "FAILED")
    )


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main() -> None:
    """Run the complete geographic data-quality analysis."""

    print("=" * 75)
    print("SHIPSURE - GEOLOCATION COVERAGE ANALYSIS")
    print("=" * 75)

    print("\nLoading datasets...")

    datasets = load_datasets()

    print("All required datasets loaded successfully.")

    customers = datasets["customers"]
    sellers = datasets["sellers"]
    geolocation = datasets["geolocation"]

    geo, coordinate_reference = inspect_geolocation_quality(
        geolocation
    )

    usable_prefixes = set(
        coordinate_reference["_zip_prefix"]
    )

    analyze_location_coverage(
        customers,
        "customer_zip_code_prefix",
        "customer",
        usable_prefixes
    )

    analyze_location_coverage(
        sellers,
        "seller_zip_code_prefix",
        "seller",
        usable_prefixes
    )

    validate_geolocation_reference(
        coordinate_reference
    )

    print("\n" + "=" * 75)
    print("GEOLOCATION COVERAGE ANALYSIS COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
