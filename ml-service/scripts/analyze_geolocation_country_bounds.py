
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

# Approximate extreme mainland coordinates published by IBGE.
# These define a rectangular screening envelope, not a country polygon.
BRAZIL_LAT_MIN = -33.751111
BRAZIL_LAT_MAX = 5.271944
BRAZIL_LON_MIN = -73.986944
BRAZIL_LON_MAX = -34.793056

# Allow a small tolerance outside the extreme points.
BBOX_PADDING_DEGREES = 0.25

SCREEN_LAT_MIN = BRAZIL_LAT_MIN - BBOX_PADDING_DEGREES
SCREEN_LAT_MAX = BRAZIL_LAT_MAX + BBOX_PADDING_DEGREES
SCREEN_LON_MIN = BRAZIL_LON_MIN - BBOX_PADDING_DEGREES
SCREEN_LON_MAX = BRAZIL_LON_MAX + BBOX_PADDING_DEGREES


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
    """Load all datasets required for country-boundary screening."""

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
# GEOLOCATION PREPARATION
# ---------------------------------------------------------------------

def prepare_geolocation(
    geolocation: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Normalize geographic values and identify coordinates inside
    or outside the approximate Brazilian screening rectangle.

    Returns:
    - All valid coordinate observations.
    - One row per distinct prefix/state/coordinate combination.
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

    inside_mask = (
        valid_geo["_latitude"].between(
            SCREEN_LAT_MIN,
            SCREEN_LAT_MAX
        )
        & valid_geo["_longitude"].between(
            SCREEN_LON_MIN,
            SCREEN_LON_MAX
        )
    )

    valid_geo["inside_screening_bounds"] = inside_mask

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
            inside_screening_bounds=(
                "inside_screening_bounds",
                "first"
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

    return valid_geo, coordinate_points


# ---------------------------------------------------------------------
# CANDIDATE CUSTOMER USAGE
# ---------------------------------------------------------------------

def build_customer_usage(
    candidate_orders: pd.DataFrame,
    customers: pd.DataFrame
) -> pd.DataFrame:
    """Count candidate customer orders per postal-prefix/state pair."""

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

    candidate_customers["_zip_prefix"] = (
        normalize_zip_prefix(
            candidate_customers["customer_zip_code_prefix"]
        )
    )

    candidate_customers["_geo_state"] = normalize_state(
        candidate_customers["customer_state"]
    )

    return (
        candidate_customers.dropna(
            subset=["_zip_prefix", "_geo_state"]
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


# ---------------------------------------------------------------------
# CANDIDATE SELLER USAGE
# ---------------------------------------------------------------------

def build_seller_usage(
    candidate_orders: pd.DataFrame,
    order_items: pd.DataFrame,
    sellers: pd.DataFrame
) -> pd.DataFrame:
    """Count candidate seller item records per postal-prefix/state pair."""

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

    candidate_items["_zip_prefix"] = (
        normalize_zip_prefix(
            candidate_items["seller_zip_code_prefix"]
        )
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


# ---------------------------------------------------------------------
# COUNTRY-BOUNDARY SUMMARY
# ---------------------------------------------------------------------

def analyze_boundary_summary(
    valid_geo: pd.DataFrame,
    coordinate_points: pd.DataFrame
) -> None:
    """Report the number of observations inside and outside the bounds."""

    print("\n" + "=" * 75)
    print("1. COUNTRY-BOUNDARY SCREENING SUMMARY")
    print("=" * 75)

    outside_rows = valid_geo[
        ~valid_geo["inside_screening_bounds"]
    ]

    outside_points = coordinate_points[
        ~coordinate_points["inside_screening_bounds"]
    ]

    print(f"\nValid raw geolocation rows: {len(valid_geo):,}")

    print(
        "Raw records inside screening bounds: "
        f"{int(valid_geo['inside_screening_bounds'].sum()):,}"
    )

    print(
        "Raw records outside screening bounds: "
        f"{len(outside_rows):,}"
    )

    print(
        "\nDistinct coordinate observations: "
        f"{len(coordinate_points):,}"
    )

    print(
        "Distinct coordinate observations outside bounds: "
        f"{len(outside_points):,}"
    )

    print(
        "Raw records represented by outside coordinates: "
        f"{int(outside_points['raw_record_count'].sum()):,}"
    )

    print(
        "\nDistinct affected postal-prefix/state pairs: "
        f"{outside_points.groupby(['_zip_prefix', '_geo_state']).ngroups:,}"
    )

    print("\nScreening rectangle:")

    print(
        f"Latitude: {SCREEN_LAT_MIN:.6f} to "
        f"{SCREEN_LAT_MAX:.6f}"
    )

    print(
        f"Longitude: {SCREEN_LON_MIN:.6f} to "
        f"{SCREEN_LON_MAX:.6f}"
    )

    print(
        f"Padding: {BBOX_PADDING_DEGREES:.2f} degrees"
    )


# ---------------------------------------------------------------------
# CANDIDATE GROUP USAGE
# ---------------------------------------------------------------------

def build_candidate_group_usage(
    customer_usage: pd.DataFrame,
    seller_usage: pd.DataFrame
) -> pd.DataFrame:
    """Combine customer and seller usage at postal-prefix/state level."""

    usage = customer_usage.merge(
        seller_usage,
        on=[
            "_zip_prefix",
            "_geo_state",
        ],
        how="outer",
        validate="one_to_one"
    )

    usage_columns = [
        "candidate_customer_orders",
        "candidate_seller_item_rows",
        "candidate_seller_orders",
    ]

    usage[usage_columns] = (
        usage[usage_columns].fillna(0).astype(int)
    )

    usage["candidate_total_usage"] = (
        usage["candidate_customer_orders"]
        + usage["candidate_seller_item_rows"]
    )

    return usage


# ---------------------------------------------------------------------
# OUT-OF-BOUNDS GROUP ANALYSIS
# ---------------------------------------------------------------------

def analyze_out_of_bounds_groups(
    coordinate_points: pd.DataFrame,
    candidate_usage: pd.DataFrame
) -> pd.DataFrame:
    """Identify out-of-bounds observations in candidate-used groups."""

    print("\n" + "=" * 75)
    print("2. OUT-OF-BOUNDS OBSERVATIONS BY POSTAL PREFIX")
    print("=" * 75)

    outside = coordinate_points[
        ~coordinate_points["inside_screening_bounds"]
    ].copy()

    if outside.empty:
        print("\nNo out-of-bounds coordinate observations found.")
        return outside

    outside_groups = (
        outside.groupby(
            [
                "_zip_prefix",
                "_geo_state",
            ]
        )
        .agg(
            outside_coordinate_pairs=("_latitude", "size"),
            outside_raw_records=("raw_record_count", "sum"),
            outside_city_labels=(
                "city_labels",
                lambda values: ", ".join(
                    sorted(set(values))
                )
            ),
        )
        .reset_index()
    )

    outside_groups = outside_groups.merge(
        candidate_usage,
        on=[
            "_zip_prefix",
            "_geo_state",
        ],
        how="left",
        validate="one_to_one"
    )

    usage_columns = [
        "candidate_customer_orders",
        "candidate_seller_item_rows",
        "candidate_seller_orders",
        "candidate_total_usage",
    ]

    outside_groups[usage_columns] = (
        outside_groups[usage_columns]
        .fillna(0)
        .astype(int)
    )

    print(
        "\nOut-of-bounds prefix/state groups: "
        f"{len(outside_groups):,}"
    )

    candidate_used = outside_groups[
        outside_groups["candidate_total_usage"] > 0
    ]

    print(
        "Out-of-bounds groups used by candidate orders: "
        f"{len(candidate_used):,}"
    )

    print(
        "Candidate customer orders in these groups: "
        f"{int(candidate_used['candidate_customer_orders'].sum()):,}"
    )

    print(
        "Candidate seller item records in these groups: "
        f"{int(candidate_used['candidate_seller_item_rows'].sum()):,}"
    )

    print("\nTop 25 out-of-bounds groups by candidate usage:")

    columns = [
        "_zip_prefix",
        "_geo_state",
        "outside_coordinate_pairs",
        "outside_raw_records",
        "candidate_customer_orders",
        "candidate_seller_item_rows",
        "outside_city_labels",
    ]

    print(
        outside_groups.nlargest(
            25,
            "candidate_total_usage"
        )[columns].to_string(index=False)
    )

    # Attach candidate usage to individual outside coordinates.
    outside_points = outside.merge(
        candidate_usage,
        on=[
            "_zip_prefix",
            "_geo_state",
        ],
        how="left",
        validate="many_to_one"
    )

    outside_points[usage_columns] = (
        outside_points[usage_columns]
        .fillna(0)
        .astype(int)
    )

    print("\nTop 25 individual outside coordinate observations:")

    point_columns = [
        "_zip_prefix",
        "_geo_state",
        "_latitude",
        "_longitude",
        "raw_record_count",
        "candidate_customer_orders",
        "candidate_seller_item_rows",
        "city_labels",
    ]

    print(
        outside_points.sort_values(
            "candidate_total_usage",
            ascending=False
        ).head(25)[point_columns].to_string(index=False)
    )

    return outside_groups


# ---------------------------------------------------------------------
# COVERAGE AFTER SCREENING
# ---------------------------------------------------------------------

def analyze_filtered_reference_coverage(
    coordinate_points: pd.DataFrame,
    candidate_usage: pd.DataFrame
) -> None:
    """
    Compare prefix/state reference coverage before and after
    applying the broad geographic screening rectangle.

    This does not delete any source records.
    """

    print("\n" + "=" * 75)
    print("3. CANDIDATE COVERAGE AFTER BOUNDARY SCREENING")
    print("=" * 75)

    all_reference_keys = (
        coordinate_points[
            [
                "_zip_prefix",
                "_geo_state",
            ]
        ]
        .drop_duplicates()
        .assign(has_reference=True)
    )

    filtered_reference_keys = (
        coordinate_points[
            coordinate_points["inside_screening_bounds"]
        ][
            [
                "_zip_prefix",
                "_geo_state",
            ]
        ]
        .drop_duplicates()
        .assign(has_reference=True)
    )

    def print_coverage(
        reference_keys: pd.DataFrame,
        label: str
    ) -> None:

        matched = candidate_usage.merge(
            reference_keys,
            on=[
                "_zip_prefix",
                "_geo_state",
            ],
            how="left",
            validate="many_to_one"
        )

        has_reference = matched["has_reference"].fillna(False)

        total_customer_orders = int(
            matched["candidate_customer_orders"].sum()
        )

        matched_customer_orders = int(
            matched.loc[
                has_reference,
                "candidate_customer_orders"
            ].sum()
        )

        total_seller_items = int(
            matched["candidate_seller_item_rows"].sum()
        )

        matched_seller_items = int(
            matched.loc[
                has_reference,
                "candidate_seller_item_rows"
            ].sum()
        )

        customer_coverage = (
            matched_customer_orders / total_customer_orders * 100
            if total_customer_orders
            else 0
        )

        seller_coverage = (
            matched_seller_items / total_seller_items * 100
            if total_seller_items
            else 0
        )

        print(f"\n{label}")
        print("-" * 65)

        print(
            f"Customer geolocation coverage: "
            f"{matched_customer_orders:,} / "
            f"{total_customer_orders:,} "
            f"({customer_coverage:.2f}%)"
        )

        print(
            f"Seller item geolocation coverage: "
            f"{matched_seller_items:,} / "
            f"{total_seller_items:,} "
            f"({seller_coverage:.2f}%)"
        )

    print_coverage(
        all_reference_keys,
        "A. BEFORE COUNTRY-BOUNDARY SCREENING"
    )

    print_coverage(
        filtered_reference_keys,
        "B. AFTER COUNTRY-BOUNDARY SCREENING"
    )


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main() -> None:
    """Run broad country-boundary screening."""

    print("=" * 75)
    print("SHIPSURE - GEOLOCATION COUNTRY-BOUNDARY ANALYSIS")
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

    valid_geo, coordinate_points = prepare_geolocation(
        datasets["geolocation"]
    )

    candidate_customer_usage = build_customer_usage(
        candidate_orders,
        datasets["customers"]
    )

    candidate_seller_usage = build_seller_usage(
        candidate_orders,
        datasets["order_items"],
        datasets["sellers"]
    )

    candidate_usage = build_candidate_group_usage(
        candidate_customer_usage,
        candidate_seller_usage
    )

    print(
        "\nCandidate customer orders: "
        f"{int(candidate_usage['candidate_customer_orders'].sum()):,}"
    )

    print(
        "Candidate seller item records: "
        f"{int(candidate_usage['candidate_seller_item_rows'].sum()):,}"
    )

    print(
        "\nNote: Country-boundary screening is an audit only. "
        "No rows are deleted."
    )

    analyze_boundary_summary(
        valid_geo,
        coordinate_points
    )

    analyze_out_of_bounds_groups(
        coordinate_points,
        candidate_usage
    )

    analyze_filtered_reference_coverage(
        coordinate_points,
        candidate_usage
    )

    print("\n" + "=" * 75)
    print("GEOLOCATION COUNTRY-BOUNDARY ANALYSIS COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
