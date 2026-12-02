
from pathlib import Path

import numpy as np
import pandas as pd


# ------------------------------------------------------------
# SHIPSURE - SELLER HISTORY FEATURE ENGINEERING
#
# Prediction point:
# Current order approval timestamp.
#
# Historical event rule:
# A seller delivery can contribute to the current order's
# history only when its actual delivery timestamp is on or
# before the current order's approval timestamp.
#
# Current order is explicitly excluded from its own history.
#
# Historical event pool:
# - Valid delivered orders from the full dataset.
# - Missing approval timestamp is allowed for historical events.
# - Invalid purchase/delivery chronology is excluded.
# - Invalid estimated-date chronology is excluded.
#
# Output:
# data/processed/seller_history_features.csv
#
# is_late is a label only, never a predictor.
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

ORDERS_FILE = RAW_DIR / "olist_orders_dataset.csv"
ITEMS_FILE = RAW_DIR / "olist_order_items_dataset.csv"

OUTPUT_FILE = (
    PROCESSED_DIR / "seller_history_features.csv"
)

EXPECTED_CANDIDATES = 96_394
EXPECTED_LATE_ORDERS = 6_532
EXPECTED_HISTORY_EVENTS = 96_408
EXPECTED_CURRENT_SELLER_PAIRS = 97_733
EXPECTED_HISTORY_SELLER_PAIRS = 97_747


# ------------------------------------------------------------
# DATA LOADING
# ------------------------------------------------------------

def load_csv(path: Path) -> pd.DataFrame:
    """Load a CSV and fail clearly if it is unavailable."""

    if not path.exists():
        raise FileNotFoundError(
            f"Required dataset not found: {path}"
        )

    return pd.read_csv(path)


def parse_order_dates(orders: pd.DataFrame) -> pd.DataFrame:
    """Parse the order timestamps used by this pipeline."""

    orders = orders.copy()

    datetime_columns = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]

    for column in datetime_columns:
        orders[column] = pd.to_datetime(
            orders[column],
            errors="coerce",
        )

    return orders


# ------------------------------------------------------------
# CONSERVATIVE MODELLING COHORT
# ------------------------------------------------------------

def build_candidate_cohort(
    orders: pd.DataFrame,
) -> pd.DataFrame:
    """
    Reconstruct the established modelling cohort.

    Late means actual and estimated delivery calendar dates differ,
    with actual delivery calendar date later than estimated date.
    """

    delivered = orders[
        orders["order_status"] == "delivered"
    ].copy()

    delivered["is_late"] = (
        delivered["order_delivered_customer_date"].dt.normalize()
        > delivered["order_estimated_delivery_date"].dt.normalize()
    )

    eligible = delivered[
        delivered["order_purchase_timestamp"].notna()
        & delivered["order_approved_at"].notna()
        & delivered["order_delivered_customer_date"].notna()
        & delivered["order_estimated_delivery_date"].notna()
    ].copy()

    purchase_before_approval = (
        eligible["order_purchase_timestamp"]
        <= eligible["order_approved_at"]
    )

    approval_before_delivery = (
        eligible["order_approved_at"]
        <= eligible["order_delivered_customer_date"]
    )

    approval_before_estimate = (
        eligible["order_estimated_delivery_date"].dt.normalize()
        >= eligible["order_approved_at"].dt.normalize()
    )

    eligible = eligible[
        purchase_before_approval
        & approval_before_delivery
        & approval_before_estimate
    ].copy()

    return eligible[
        [
            "order_id",
            "order_approved_at",
            "order_delivered_customer_date",
            "is_late",
        ]
    ].copy()


# ------------------------------------------------------------
# BROADER HISTORICAL EVENT POOL
# ------------------------------------------------------------

def build_historical_event_pool(
    orders: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Construct valid completed delivery events.

    Missing approval timestamp is allowed because actual delivery
    establishes when the outcome became observable.

    An available approval timestamp must not be after actual delivery.

    Estimated calendar date must not precede:
    - purchase calendar date
    - approval calendar date, when approval exists
    """

    delivered = orders[
        orders["order_status"] == "delivered"
    ].copy()

    has_purchase = (
        delivered["order_purchase_timestamp"].notna()
    )

    has_delivery = (
        delivered["order_delivered_customer_date"].notna()
    )

    has_estimate = (
        delivered["order_estimated_delivery_date"].notna()
    )

    purchase_before_delivery = (
        has_purchase
        & has_delivery
        & (
            delivered["order_purchase_timestamp"]
            <= delivered["order_delivered_customer_date"]
        )
    )

    approval_valid = (
        delivered["order_approved_at"].isna()
        | (
            delivered["order_approved_at"]
            <= delivered["order_delivered_customer_date"]
        )
    )

    estimate_after_purchase = (
        has_purchase
        & has_estimate
        & (
            delivered["order_estimated_delivery_date"].dt.normalize()
            >= delivered["order_purchase_timestamp"].dt.normalize()
        )
    )

    estimate_after_approval = (
        delivered["order_approved_at"].isna()
        | (
            delivered["order_estimated_delivery_date"].dt.normalize()
            >= delivered["order_approved_at"].dt.normalize()
        )
    )

    valid_mask = (
        has_purchase
        & has_delivery
        & has_estimate
        & purchase_before_delivery
        & approval_valid
        & estimate_after_purchase
        & estimate_after_approval
    )

    valid_events = delivered[valid_mask].copy()

    valid_events["is_late"] = (
        valid_events["order_delivered_customer_date"].dt.normalize()
        > valid_events["order_estimated_delivery_date"].dt.normalize()
    )

    diagnostics = {
        "delivered_orders": len(delivered),
        "missing_purchase_timestamp": int((~has_purchase).sum()),
        "missing_delivery_timestamp": int((~has_delivery).sum()),
        "missing_estimated_date": int((~has_estimate).sum()),
        "purchase_after_delivery": int(
            (
                has_purchase
                & has_delivery
                & ~purchase_before_delivery
            ).sum()
        ),
        "approval_after_delivery": int(
            (~approval_valid).sum()
        ),
        "estimate_before_purchase": int(
            (
                has_purchase
                & has_estimate
                & ~estimate_after_purchase
            ).sum()
        ),
        "estimate_before_approval": int(
            (
                delivered["order_approved_at"].notna()
                & ~estimate_after_approval
            ).sum()
        ),
        "valid_history_events": len(valid_events),
    }

    return (
        valid_events[
            [
                "order_id",
                "order_delivered_customer_date",
                "is_late",
            ]
        ].copy(),
        diagnostics,
    )


# ------------------------------------------------------------
# AS-OF SELLER HISTORY CALCULATION
# ------------------------------------------------------------

def calculate_seller_history(
    current_pairs: pd.DataFrame,
    historical_pairs: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate historical seller statistics for each current
    order-seller pair, as of the current order's approval time.

    A delivery contributes only when:
        historical actual delivery <= current approval

    The current order is explicitly excluded from its own history.

    The 90-day interval is:
        [current approval - 90 days, current approval]
    """

    print("\nIndexing historical events by seller...")

    event_groups = {
        seller_id: group.sort_values(
            ["event_time", "order_id"]
        ).reset_index(drop=True)
        for seller_id, group in historical_pairs.groupby(
            "seller_id",
            sort=False,
        )
    }

    results = []

    explicit_self_exclusions = 0

    print("Calculating as-of history for each current seller pair...")

    for seller_id, current_group in current_pairs.groupby(
        "seller_id",
        sort=False,
    ):
        current_group = current_group.copy()

        # A seller with no eligible historical event receives
        # zero counts and undefined late rates.
        if seller_id not in event_groups:
            current_group["history_orders"] = 0
            current_group["history_late_orders"] = 0
            current_group["history_late_rate"] = np.nan

            current_group["history_90d_orders"] = 0
            current_group["history_90d_late_orders"] = 0
            current_group["history_90d_late_rate"] = np.nan

            results.append(current_group)
            continue

        events = event_groups[seller_id]

        event_times = events["event_time"].to_numpy(
            dtype="datetime64[ns]"
        )

        event_late = events["is_late"].to_numpy(
            dtype=np.int64
        )

        event_order_ids = events["order_id"].to_numpy()

        event_positions = {
            order_id: position
            for position, order_id in enumerate(event_order_ids)
        }

        # Prefix sum gives historical late-event counts
        # without repeatedly scanning all prior events.
        late_prefix = np.concatenate(
            [
                np.array([0], dtype=np.int64),
                np.cumsum(event_late),
            ]
        )

        approval_times = current_group[
            "order_approved_at"
        ].to_numpy(dtype="datetime64[ns]")

        current_order_ids = current_group[
            "order_id"
        ].to_numpy()

        # Position immediately after all events completed
        # on or before the current approval timestamp.
        upper = np.searchsorted(
            event_times,
            approval_times,
            side="right",
        )

        # Explicit self-event exclusion.
        own_positions = np.array(
            [
                event_positions.get(order_id, -1)
                for order_id in current_order_ids
            ],
            dtype=np.int64,
        )

        own_event_in_history = (
            (own_positions >= 0)
            & (own_positions < upper)
        )

        explicit_self_exclusions += int(
            own_event_in_history.sum()
        )

        own_late_flags = np.zeros(
            len(current_group),
            dtype=np.int64,
        )

        own_late_flags[own_event_in_history] = (
            event_late[own_positions[own_event_in_history]]
        )

        history_orders = (
            upper - own_event_in_history.astype(np.int64)
        )

        history_late_orders = (
            late_prefix[upper] - own_late_flags
        )

        # ----------------------------------------------------
        # 90-DAY HISTORY
        # ----------------------------------------------------

        window_start = (
            approval_times - np.timedelta64(90, "D")
        )

        # Include events exactly 90 days before approval.
        lower = np.searchsorted(
            event_times,
            window_start,
            side="left",
        )

        history_90d_orders = upper - lower

        history_90d_late_orders = (
            late_prefix[upper] - late_prefix[lower]
        )

        own_event_in_90d = (
            own_event_in_history
            & (own_positions >= lower)
        )

        own_90d_late_flags = (
            own_late_flags
            * own_event_in_90d.astype(np.int64)
        )

        history_90d_orders -= (
            own_event_in_90d.astype(np.int64)
        )

        history_90d_late_orders -= own_90d_late_flags

        # ----------------------------------------------------
        # RATE FEATURES
        # ----------------------------------------------------

        history_late_rate = np.divide(
            history_late_orders,
            history_orders,
            out=np.full(
                len(current_group),
                np.nan,
                dtype=float,
            ),
            where=history_orders > 0,
        )

        history_90d_late_rate = np.divide(
            history_90d_late_orders,
            history_90d_orders,
            out=np.full(
                len(current_group),
                np.nan,
                dtype=float,
            ),
            where=history_90d_orders > 0,
        )

        current_group["history_orders"] = history_orders
        current_group["history_late_orders"] = (
            history_late_orders
        )
        current_group["history_late_rate"] = (
            history_late_rate
        )

        current_group["history_90d_orders"] = (
            history_90d_orders
        )
        current_group["history_90d_late_orders"] = (
            history_90d_late_orders
        )
        current_group["history_90d_late_rate"] = (
            history_90d_late_rate
        )

        results.append(current_group)

    seller_history = pd.concat(
        results,
        ignore_index=True,
    )

    print(
        f"Current-order events explicitly excluded: "
        f"{explicit_self_exclusions:,}"
    )

    return seller_history


# ------------------------------------------------------------
# ORDER-LEVEL SELLER HISTORY AGGREGATION
# ------------------------------------------------------------

def aggregate_order_seller_history(
    seller_history: pd.DataFrame,
) -> pd.DataFrame:
    """
    Convert one row per order-seller pair into one row per order.

    Counts and late-rate features are retained separately.
    Sellers without history contribute zero to count features,
    but do not contribute a fabricated zero to late-rate averages.
    """

    print("\nAggregating seller history to order level...")

    order_features = (
        seller_history.groupby("order_id")
        .agg(
            # Number of unique sellers in the current order.
            seller_count=("seller_id", "nunique"),

            # All-time history availability.
            seller_history_available_seller_count=(
                "history_orders",
                lambda values: int((values > 0).sum()),
            ),

            seller_history_sellers_with_5plus_orders=(
                "history_orders",
                lambda values: int((values >= 5).sum()),
            ),

            seller_history_sellers_with_10plus_orders=(
                "history_orders",
                lambda values: int((values >= 10).sum()),
            ),

            seller_history_completed_orders_min=(
                "history_orders",
                "min",
            ),

            seller_history_completed_orders_mean=(
                "history_orders",
                "mean",
            ),

            seller_history_completed_orders_max=(
                "history_orders",
                "max",
            ),

            seller_history_completed_orders_total=(
                "history_orders",
                "sum",
            ),

            seller_history_late_orders_total=(
                "history_late_orders",
                "sum",
            ),

            seller_history_late_rate_mean=(
                "history_late_rate",
                "mean",
            ),

            seller_history_late_rate_min=(
                "history_late_rate",
                "min",
            ),

            seller_history_late_rate_max=(
                "history_late_rate",
                "max",
            ),

            # 90-day history availability and volume.
            seller_history_90d_available_seller_count=(
                "history_90d_orders",
                lambda values: int((values > 0).sum()),
            ),

            seller_history_90d_completed_orders_min=(
                "history_90d_orders",
                "min",
            ),

            seller_history_90d_completed_orders_mean=(
                "history_90d_orders",
                "mean",
            ),

            seller_history_90d_completed_orders_max=(
                "history_90d_orders",
                "max",
            ),

            seller_history_90d_completed_orders_total=(
                "history_90d_orders",
                "sum",
            ),

            seller_history_90d_late_orders_total=(
                "history_90d_late_orders",
                "sum",
            ),

            seller_history_90d_late_rate_mean=(
                "history_90d_late_rate",
                "mean",
            ),

            seller_history_90d_late_rate_min=(
                "history_90d_late_rate",
                "min",
            ),

            seller_history_90d_late_rate_max=(
                "history_90d_late_rate",
                "max",
            ),
        )
        .reset_index()
    )

    # --------------------------------------------------------
    # COVERAGE AND WEIGHTED RATE FEATURES
    # --------------------------------------------------------

    order_features["seller_history_missing_seller_count"] = (
        order_features["seller_count"]
        - order_features["seller_history_available_seller_count"]
    )

    order_features["seller_history_coverage"] = (
        order_features["seller_history_available_seller_count"]
        / order_features["seller_count"]
    )

    order_features["seller_history_all_sellers_available"] = (
        order_features["seller_history_missing_seller_count"] == 0
    )

    order_features["seller_history_90d_missing_seller_count"] = (
        order_features["seller_count"]
        - order_features["seller_history_90d_available_seller_count"]
    )

    order_features["seller_history_90d_coverage"] = (
        order_features["seller_history_90d_available_seller_count"]
        / order_features["seller_count"]
    )

    order_features["seller_history_90d_all_sellers_available"] = (
        order_features["seller_history_90d_missing_seller_count"] == 0
    )

    # Volume-weighted seller late rates.
    # These sum seller-level observations across the current order's
    # sellers. A historical multi-seller delivery can therefore
    # contribute to more than one seller's history.
    order_features["seller_history_late_rate_weighted"] = np.divide(
        order_features["seller_history_late_orders_total"],
        order_features["seller_history_completed_orders_total"],
        out=np.full(len(order_features), np.nan, dtype=float),
        where=(
            order_features["seller_history_completed_orders_total"] > 0
        ),
    )

    order_features["seller_history_90d_late_rate_weighted"] = np.divide(
        order_features["seller_history_90d_late_orders_total"],
        order_features["seller_history_90d_completed_orders_total"],
        out=np.full(len(order_features), np.nan, dtype=float),
        where=(
            order_features["seller_history_90d_completed_orders_total"] > 0
        ),
    )

    return order_features


# ------------------------------------------------------------
# MAIN PIPELINE
# ------------------------------------------------------------

def main() -> None:
    print("=" * 75)
    print("SHIPSURE - SELLER HISTORY FEATURE ENGINEERING")
    print("=" * 75)

    # --------------------------------------------------------
    # 1. LOAD DATA
    # --------------------------------------------------------

    print("\nLoading datasets...")

    orders = parse_order_dates(
        load_csv(ORDERS_FILE)
    )

    items = load_csv(ITEMS_FILE)

    print(f"Orders: {len(orders):,}")
    print(f"Order-item rows: {len(items):,}")

    # --------------------------------------------------------
    # 2. BUILD MODELLING COHORT
    # --------------------------------------------------------

    print("\nReconstructing conservative modelling cohort...")

    candidates = build_candidate_cohort(orders)

    candidate_count = len(candidates)
    late_count = int(candidates["is_late"].sum())

    print(f"Candidate orders: {candidate_count:,}")
    print(f"Late orders:      {late_count:,}")
    print(f"On-time orders:   {candidate_count - late_count:,}")

    if candidate_count != EXPECTED_CANDIDATES:
        raise ValueError(
            f"Expected {EXPECTED_CANDIDATES:,} candidates, "
            f"found {candidate_count:,}."
        )

    if late_count != EXPECTED_LATE_ORDERS:
        raise ValueError(
            f"Expected {EXPECTED_LATE_ORDERS:,} late orders, "
            f"found {late_count:,}."
        )

    candidate_ids = set(candidates["order_id"])

    print("Candidate cohort and target validation passed.")

    # --------------------------------------------------------
    # 3. BUILD BROADER HISTORICAL EVENT POOL
    # --------------------------------------------------------

    print("\nBuilding broader historical event pool...")

    historical_events, diagnostics = (
        build_historical_event_pool(orders)
    )

    print("\nHistorical event diagnostics:")
    print("-" * 75)

    for label, count in diagnostics.items():
        print(f"{label.replace('_', ' '):<42} {count:>10,}")

    history_event_ids = set(
        historical_events["order_id"]
    )

    if len(historical_events) != EXPECTED_HISTORY_EVENTS:
        raise ValueError(
            f"Expected {EXPECTED_HISTORY_EVENTS:,} valid history events, "
            f"found {len(historical_events):,}."
        )

    if not candidate_ids.issubset(history_event_ids):
        raise ValueError(
            "Some conservative candidate orders are missing "
            "from the historical event pool."
        )

    additional_event_ids = (
        history_event_ids - candidate_ids
    )

    if len(additional_event_ids) != 14:
        raise ValueError(
            f"Expected 14 additional historical events, "
            f"found {len(additional_event_ids):,}."
        )

    print("\nPASS  Historical event pool contains all candidate orders.")
    print("PASS  Fourteen additional valid historical orders included.")
    print("PASS  One estimated-date chronology anomaly excluded.")

    # --------------------------------------------------------
    # 4. BUILD CURRENT CANDIDATE ORDER-SELLER PAIRS
    # --------------------------------------------------------

    print("\nBuilding current candidate order-seller pairs...")

    candidate_items = items[
        items["order_id"].isin(candidate_ids)
    ].copy()

    current_pairs = (
        candidate_items[
            ["order_id", "seller_id"]
        ]
        .drop_duplicates()
        .merge(
            candidates[
                ["order_id", "order_approved_at", "is_late"]
            ],
            on="order_id",
            how="left",
            validate="many_to_one",
        )
    )

    if current_pairs.duplicated(
        ["order_id", "seller_id"]
    ).any():
        raise ValueError(
            "Duplicate current order-seller pairs detected."
        )

    if len(current_pairs) != EXPECTED_CURRENT_SELLER_PAIRS:
        raise ValueError(
            f"Expected {EXPECTED_CURRENT_SELLER_PAIRS:,} "
            f"current order-seller pairs, found {len(current_pairs):,}."
        )

    print(f"Candidate item rows: {len(candidate_items):,}")
    print(f"Unique order-seller pairs: {len(current_pairs):,}")
    print(f"Unique sellers: {current_pairs['seller_id'].nunique():,}")

    # --------------------------------------------------------
    # 5. BUILD HISTORICAL ORDER-SELLER EVENTS
    # --------------------------------------------------------

    print("\nBuilding historical order-seller events...")

    history_items = items[
        items["order_id"].isin(history_event_ids)
    ].copy()

    historical_pairs = (
        history_items[
            ["order_id", "seller_id"]
        ]
        .drop_duplicates()
        .merge(
            historical_events,
            on="order_id",
            how="left",
            validate="many_to_one",
        )
        .rename(
            columns={
                "order_delivered_customer_date": "event_time"
            }
        )
    )

    if historical_pairs.duplicated(
        ["order_id", "seller_id"]
    ).any():
        raise ValueError(
            "Duplicate historical order-seller events detected."
        )

    if len(historical_pairs) != EXPECTED_HISTORY_SELLER_PAIRS:
        raise ValueError(
            f"Expected {EXPECTED_HISTORY_SELLER_PAIRS:,} "
            f"historical order-seller events, "
            f"found {len(historical_pairs):,}."
        )

    if historical_pairs["event_time"].isna().any():
        raise ValueError(
            "Missing actual delivery timestamps in historical events."
        )

    if historical_pairs["is_late"].isna().any():
        raise ValueError(
            "Missing historical delivery labels detected."
        )

    print(
        f"Historical delivery orders: "
        f"{historical_pairs['order_id'].nunique():,}"
    )

    print(
        f"Historical order-seller events: "
        f"{len(historical_pairs):,}"
    )

    print(
        f"Historical sellers: "
        f"{historical_pairs['seller_id'].nunique():,}"
    )

    # --------------------------------------------------------
    # 6. CALCULATE AS-OF SELLER HISTORY
    # --------------------------------------------------------

    seller_pair_history = calculate_seller_history(
        current_pairs,
        historical_pairs,
    )

    # --------------------------------------------------------
    # 7. VALIDATE SELLER-PAIR HISTORY
    # --------------------------------------------------------

    print("\nValidating seller-pair history...")
    print("-" * 75)

    if len(seller_pair_history) != len(current_pairs):
        raise ValueError(
            "Seller-pair history row count mismatch."
        )

    if seller_pair_history.duplicated(
        ["order_id", "seller_id"]
    ).any():
        raise ValueError(
            "Duplicate keys in seller-pair history."
        )

    count_columns = [
        "history_orders",
        "history_late_orders",
        "history_90d_orders",
        "history_90d_late_orders",
    ]

    for column in count_columns:
        if (seller_pair_history[column] < 0).any():
            raise ValueError(
                f"Negative historical count in {column}."
            )

    if (
        seller_pair_history["history_late_orders"]
        > seller_pair_history["history_orders"]
    ).any():
        raise ValueError(
            "All-time historical late count exceeds total history."
        )

    if (
        seller_pair_history["history_90d_late_orders"]
        > seller_pair_history["history_90d_orders"]
    ).any():
        raise ValueError(
            "90-day historical late count exceeds total history."
        )

    if (
        seller_pair_history["history_90d_orders"]
        > seller_pair_history["history_orders"]
    ).any():
        raise ValueError(
            "90-day history exceeds all-time history."
        )

    print("PASS  Seller-pair row count matches current order-seller pairs.")
    print("PASS  No duplicate order-seller keys.")
    print("PASS  No negative historical counts.")
    print("PASS  Late counts do not exceed total history.")
    print("PASS  90-day history does not exceed all-time history.")

    # --------------------------------------------------------
    # 8. AGGREGATE TO ONE ROW PER CURRENT ORDER
    # --------------------------------------------------------

    order_features = aggregate_order_seller_history(
        seller_pair_history
    )

    # Add the target label for later supervised learning.
    # Keep it separate from the predictor columns.
    order_features = order_features.merge(
        candidates[
            ["order_id", "is_late"]
        ],
        on="order_id",
        how="left",
        validate="one_to_one",
    )

    # --------------------------------------------------------
    # 9. FINAL STRUCTURE AND BUSINESS RULE VALIDATION
    # --------------------------------------------------------

    print("\nValidating order-level seller history features...")
    print("-" * 75)

    if len(order_features) != EXPECTED_CANDIDATES:
        raise ValueError(
            f"Expected {EXPECTED_CANDIDATES:,} output rows, "
            f"found {len(order_features):,}."
        )

    if order_features["order_id"].duplicated().any():
        raise ValueError(
            "Duplicate order IDs in seller history output."
        )

    if order_features["is_late"].isna().any():
        raise ValueError(
            "Missing target labels in seller history output."
        )

    # Compare the seller count calculated from pair-level
    # history with the current order-seller relationships.
    expected_seller_counts = (
        current_pairs.groupby("order_id")["seller_id"]
        .nunique()
        .sort_index()
    )

    actual_seller_counts = (
        order_features.set_index("order_id")["seller_count"]
        .sort_index()
    )

    if not expected_seller_counts.equals(actual_seller_counts):
        raise ValueError(
            "Aggregated seller counts do not match current order pairs."
        )

    coverage_columns = [
        "seller_history_coverage",
        "seller_history_90d_coverage",
    ]

    for column in coverage_columns:
        if not order_features[column].between(0, 1).all():
            raise ValueError(
                f"Coverage outside [0, 1] in {column}."
            )

    if (
        order_features["seller_history_available_seller_count"]
        > order_features["seller_count"]
    ).any():
        raise ValueError(
            "Available seller count exceeds current seller count."
        )

    if (
        order_features["seller_history_90d_available_seller_count"]
        > order_features["seller_count"]
    ).any():
        raise ValueError(
            "90-day available seller count exceeds current seller count."
        )

    print("PASS  One output row per candidate order.")
    print("PASS  Output seller counts match current order-seller pairs.")
    print("PASS  History coverage values are within [0, 1].")
    print("PASS  Historical seller availability counts are consistent.")

    # --------------------------------------------------------
    # 10. SORT AND SAVE
    # --------------------------------------------------------

    order_features = order_features.sort_values(
        "order_id"
    ).reset_index(drop=True)

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    order_features.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # --------------------------------------------------------
    # 11. REPORT RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("SELLER HISTORY FEATURE SUMMARY")
    print("=" * 75)

    print(f"\nOutput orders: {len(order_features):,}")
    print(f"Output columns: {len(order_features.columns):,}")
    print(
        f"Late orders: "
        f"{int(order_features['is_late'].sum()):,}"
    )
    print(
        f"Late rate: "
        f"{order_features['is_late'].mean() * 100:.2f}%"
    )

    print("\nSeller history coverage across current order-seller pairs:")
    print("-" * 75)

    pair_count = len(seller_pair_history)

    coverage_checks = [
        (
            "At least 1 previous completed delivery",
            seller_pair_history["history_orders"] >= 1,
        ),
        (
            "At least 5 previous completed deliveries",
            seller_pair_history["history_orders"] >= 5,
        ),
        (
            "At least 10 previous completed deliveries",
            seller_pair_history["history_orders"] >= 10,
        ),
        (
            "At least 1 completed delivery in last 90 days",
            seller_pair_history["history_90d_orders"] >= 1,
        ),
    ]

    for label, mask in coverage_checks:
        count = int(mask.sum())

        print(
            f"{label:<48} {count:>8,} "
            f"({count / pair_count * 100:6.2f}%)"
        )

    print("\nOrder-level seller coverage:")
    print("-" * 75)

    print(
        f"Orders where all sellers have history: "
        f"{int(order_features['seller_history_all_sellers_available'].sum()):,}"
    )

    print(
        f"Orders with at least one seller missing history: "
        f"{int((order_features['seller_history_missing_seller_count'] > 0).sum()):,}"
    )

    print(
        f"Orders with complete 90-day seller history: "
        f"{int(order_features['seller_history_90d_all_sellers_available'].sum()):,}"
    )

    print("\nAll-time seller history rate summary:")
    print(
        order_features[
            [
                "seller_history_late_rate_mean",
                "seller_history_late_rate_min",
                "seller_history_late_rate_max",
                "seller_history_late_rate_weighted",
            ]
        ]
        .describe()
        .round(4)
        .to_string()
    )

    print("\n90-day seller history rate summary:")
    print(
        order_features[
            [
                "seller_history_90d_late_rate_mean",
                "seller_history_90d_late_rate_min",
                "seller_history_90d_late_rate_max",
                "seller_history_90d_late_rate_weighted",
            ]
        ]
        .describe()
        .round(4)
        .to_string()
    )

    print("\nFinal output validation:")
    print("-" * 75)
    print(f"Unique order IDs: {order_features['order_id'].nunique():,}")
    print(
        f"Duplicate order IDs: "
        f"{order_features['order_id'].duplicated().sum():,}"
    )
    print(f"Output rows: {len(order_features):,}")
    print(f"Output columns: {len(order_features.columns):,}")

    print("\nSaved seller history features:")
    print(OUTPUT_FILE)

    print("\nRemember: is_late is the target, not a predictor.")

    print("\n" + "=" * 75)
    print("SELLER HISTORY FEATURE ENGINEERING COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
