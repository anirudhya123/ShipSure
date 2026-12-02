
from pathlib import Path

import numpy as np
import pandas as pd


# ------------------------------------------------------------
# SHIPSURE - INDEPENDENT SELLER HISTORY FEATURE VALIDATION
#
# Validates:
# 1. Candidate cohort and target.
# 2. Historical event eligibility.
# 3. Current order-seller pair membership.
# 4. As-of history calculations.
# 5. 90-day rolling history calculations.
# 6. Order-level aggregations.
# 7. Saved CSV values.
# 8. Direct historical filtering on sampled records.
#
# No files are written or modified.
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

ORDERS_FILE = RAW_DIR / "olist_orders_dataset.csv"
ITEMS_FILE = RAW_DIR / "olist_order_items_dataset.csv"

FEATURES_FILE = (
    PROCESSED_DIR / "seller_history_features.csv"
)

EXPECTED_CANDIDATES = 96_394
EXPECTED_LATE_ORDERS = 6_532
EXPECTED_HISTORY_EVENTS = 96_408
EXPECTED_CURRENT_PAIRS = 97_733
EXPECTED_HISTORY_PAIRS = 97_747

NUMERIC_TOLERANCE = 1e-8


# ------------------------------------------------------------
# LOADING AND DATE PREPARATION
# ------------------------------------------------------------

def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    return pd.read_csv(path)


def prepare_orders(orders: pd.DataFrame) -> pd.DataFrame:
    orders = orders.copy()

    date_columns = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]

    for column in date_columns:
        orders[column] = pd.to_datetime(
            orders[column],
            errors="coerce",
        )

    return orders


# ------------------------------------------------------------
# MODELLING COHORT RECONSTRUCTION
# ------------------------------------------------------------

def build_candidate_cohort(
    orders: pd.DataFrame,
) -> pd.DataFrame:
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

    eligible = eligible[
        (
            eligible["order_purchase_timestamp"]
            <= eligible["order_approved_at"]
        )
        & (
            eligible["order_approved_at"]
            <= eligible["order_delivered_customer_date"]
        )
        & (
            eligible["order_estimated_delivery_date"].dt.normalize()
            >= eligible["order_approved_at"].dt.normalize()
        )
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
# HISTORICAL EVENT POOL RECONSTRUCTION
# ------------------------------------------------------------

def build_historical_event_pool(
    orders: pd.DataFrame,
) -> pd.DataFrame:
    """
    Reconstruct all valid delivered historical events.

    Missing approval is permitted for historical events.
    When approval exists, it must not be after actual delivery.

    Estimated calendar date must not precede purchase or,
    when approval exists, approval.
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

    valid = delivered[valid_mask].copy()

    valid["is_late"] = (
        valid["order_delivered_customer_date"].dt.normalize()
        > valid["order_estimated_delivery_date"].dt.normalize()
    )

    return valid[
        [
            "order_id",
            "order_delivered_customer_date",
            "is_late",
        ]
    ].copy()


# ------------------------------------------------------------
# CURRENT AND HISTORICAL ORDER-SELLER PAIRS
# ------------------------------------------------------------

def build_current_pairs(
    candidates: pd.DataFrame,
    items: pd.DataFrame,
) -> pd.DataFrame:
    candidate_ids = set(candidates["order_id"])

    candidate_items = items[
        items["order_id"].isin(candidate_ids)
    ]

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

    return current_pairs


def build_historical_pairs(
    history_events: pd.DataFrame,
    items: pd.DataFrame,
) -> pd.DataFrame:
    history_ids = set(
        history_events["order_id"]
    )

    history_items = items[
        items["order_id"].isin(history_ids)
    ]

    historical_pairs = (
        history_items[
            ["order_id", "seller_id"]
        ]
        .drop_duplicates()
        .merge(
            history_events,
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

    return historical_pairs


# ------------------------------------------------------------
# RECOMPUTE SELLER HISTORY
# ------------------------------------------------------------

def recompute_pair_history(
    current_pairs: pd.DataFrame,
    historical_pairs: pd.DataFrame,
) -> pd.DataFrame:
    """
    Independently rebuild one row per current order-seller pair.

    Events are sorted by completion time. Binary search identifies
    the events visible by each current approval timestamp.
    """

    output_blocks = []

    event_groups = {
        seller_id: group.sort_values(
            ["event_time", "order_id"]
        ).reset_index(drop=True)
        for seller_id, group in historical_pairs.groupby(
            "seller_id",
            sort=False,
        )
    }

    for seller_id, current_group in current_pairs.groupby(
        "seller_id",
        sort=False,
    ):
        current_group = current_group.copy()

        if seller_id not in event_groups:
            current_group["history_orders"] = 0
            current_group["history_late_orders"] = 0
            current_group["history_late_rate"] = np.nan

            current_group["history_90d_orders"] = 0
            current_group["history_90d_late_orders"] = 0
            current_group["history_90d_late_rate"] = np.nan

            output_blocks.append(current_group)
            continue

        events = event_groups[seller_id]

        event_times = events["event_time"].to_numpy(
            dtype="datetime64[ns]"
        )

        event_late = events["is_late"].to_numpy(
            dtype=np.int64
        )

        event_order_ids = events["order_id"].to_numpy()

        positions = {
            order_id: position
            for position, order_id in enumerate(event_order_ids)
        }

        cumulative_late = np.concatenate(
            [
                np.array([0], dtype=np.int64),
                np.cumsum(event_late),
            ]
        )

        approvals = current_group[
            "order_approved_at"
        ].to_numpy(dtype="datetime64[ns]")

        current_order_ids = current_group[
            "order_id"
        ].to_numpy()

        # Last event position whose timestamp is <= approval.
        upper = np.searchsorted(
            event_times,
            approvals,
            side="right",
        )

        own_positions = np.array(
            [
                positions.get(order_id, -1)
                for order_id in current_order_ids
            ],
            dtype=np.int64,
        )

        own_in_history = (
            (own_positions >= 0)
            & (own_positions < upper)
        )

        own_late = np.zeros(
            len(current_group),
            dtype=np.int64,
        )

        own_late[own_in_history] = (
            event_late[own_positions[own_in_history]]
        )

        history_orders = (
            upper - own_in_history.astype(np.int64)
        )

        history_late_orders = (
            cumulative_late[upper] - own_late
        )

        # Previous 90 days, including the lower boundary.
        window_start = (
            approvals - np.timedelta64(90, "D")
        )

        lower = np.searchsorted(
            event_times,
            window_start,
            side="left",
        )

        history_90d_orders = upper - lower

        history_90d_late_orders = (
            cumulative_late[upper]
            - cumulative_late[lower]
        )

        own_in_90d = (
            own_in_history
            & (own_positions >= lower)
        )

        history_90d_orders -= (
            own_in_90d.astype(np.int64)
        )

        history_90d_late_orders -= (
            own_late * own_in_90d.astype(np.int64)
        )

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

        output_blocks.append(current_group)

    return pd.concat(
        output_blocks,
        ignore_index=True,
    )


# ------------------------------------------------------------
# REBUILD ORDER-LEVEL AGGREGATIONS
# ------------------------------------------------------------

def aggregate_expected_order_features(
    pair_history: pd.DataFrame,
    candidates: pd.DataFrame,
) -> pd.DataFrame:
    expected = (
        pair_history.groupby("order_id")
        .agg(
            seller_count=("seller_id", "nunique"),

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

    expected["seller_history_missing_seller_count"] = (
        expected["seller_count"]
        - expected["seller_history_available_seller_count"]
    )

    expected["seller_history_coverage"] = (
        expected["seller_history_available_seller_count"]
        / expected["seller_count"]
    )

    expected["seller_history_all_sellers_available"] = (
        expected["seller_history_missing_seller_count"] == 0
    )

    expected["seller_history_90d_missing_seller_count"] = (
        expected["seller_count"]
        - expected["seller_history_90d_available_seller_count"]
    )

    expected["seller_history_90d_coverage"] = (
        expected["seller_history_90d_available_seller_count"]
        / expected["seller_count"]
    )

    expected["seller_history_90d_all_sellers_available"] = (
        expected["seller_history_90d_missing_seller_count"] == 0
    )

    expected["seller_history_late_rate_weighted"] = np.divide(
        expected["seller_history_late_orders_total"],
        expected["seller_history_completed_orders_total"],
        out=np.full(len(expected), np.nan, dtype=float),
        where=(
            expected["seller_history_completed_orders_total"] > 0
        ),
    )

    expected["seller_history_90d_late_rate_weighted"] = np.divide(
        expected["seller_history_90d_late_orders_total"],
        expected["seller_history_90d_completed_orders_total"],
        out=np.full(len(expected), np.nan, dtype=float),
        where=(
            expected["seller_history_90d_completed_orders_total"] > 0
        ),
    )

    expected = expected.merge(
        candidates[
            ["order_id", "is_late"]
        ],
        on="order_id",
        how="left",
        validate="one_to_one",
    )

    return expected


# ------------------------------------------------------------
# DIRECT SAMPLE CHECK OF AS-OF HISTORY
# ------------------------------------------------------------

def validate_direct_sample(
    pair_history: pd.DataFrame,
    historical_pairs: pd.DataFrame,
) -> int:
    """
    Independently filter raw historical events for selected
    current order-seller pairs.

    This deliberately uses direct DataFrame filtering rather
    than the cumulative-count calculation above.
    """

    print("\nDirect as-of checks on sampled seller pairs:")
    print("-" * 75)

    samples = []

    # Deterministic random sample.
    random_sample = pair_history.sample(
        n=min(30, len(pair_history)),
        random_state=2026,
    )

    samples.append(random_sample)

    # Include a few boundary cases.
    no_history = pair_history[
        pair_history["history_orders"] == 0
    ].head(5)

    has_history = pair_history[
        pair_history["history_orders"] > 0
    ].head(5)

    samples.extend([no_history, has_history])

    sample = (
        pd.concat(samples, ignore_index=True)
        .drop_duplicates(["order_id", "seller_id"])
    )

    checked = 0

    for _, current in sample.iterrows():
        seller_events = historical_pairs[
            historical_pairs["seller_id"] == current["seller_id"]
        ]

        # Only completed deliveries visible at current approval.
        prior = seller_events[
            (seller_events["event_time"] <= current["order_approved_at"])
            & (seller_events["order_id"] != current["order_id"])
        ]

        prior_90d = prior[
            prior["event_time"]
            >= current["order_approved_at"] - pd.Timedelta(days=90)
        ]

        expected_all_count = len(prior)
        expected_all_late = int(prior["is_late"].sum())

        expected_90d_count = len(prior_90d)
        expected_90d_late = int(prior_90d["is_late"].sum())

        actual_values = [
            int(current["history_orders"]),
            int(current["history_late_orders"]),
            int(current["history_90d_orders"]),
            int(current["history_90d_late_orders"]),
        ]

        expected_values = [
            expected_all_count,
            expected_all_late,
            expected_90d_count,
            expected_90d_late,
        ]

        if actual_values != expected_values:
            raise AssertionError(
                "Direct as-of sample mismatch for "
                f"order_id={current['order_id']}, "
                f"seller_id={current['seller_id']}. "
                f"Saved/recalculated={actual_values}; "
                f"direct={expected_values}."
            )

        checked += 1

    print(f"PASS  Direct historical filtering checks: {checked}")
    print("PASS  No future delivery events included in sampled histories.")
    print("PASS  Current order excluded from sampled histories.")
    print("PASS  90-day lower boundary and event counts agree.")

    return checked


# ------------------------------------------------------------
# SAVED CSV COMPARISON
# ------------------------------------------------------------

def compare_boolean_column(
    column: str,
    actual: pd.DataFrame,
    expected: pd.DataFrame,
) -> bool:
    actual_values = actual[column].astype(bool)
    expected_values = expected[column].astype(bool)

    matches = actual_values.eq(expected_values)
    mismatch_count = int((~matches).sum())

    if mismatch_count == 0:
        print(f"PASS  {column}")
        return True

    print(
        f"FAIL  {column}: {mismatch_count:,} mismatched rows"
    )

    return False


def compare_numeric_column(
    column: str,
    actual: pd.DataFrame,
    expected: pd.DataFrame,
) -> bool:
    actual_values = pd.to_numeric(
        actual[column],
        errors="coerce",
    ).to_numpy(dtype=float)

    expected_values = pd.to_numeric(
        expected[column],
        errors="coerce",
    ).to_numpy(dtype=float)

    matches = np.isclose(
        actual_values,
        expected_values,
        rtol=1e-10,
        atol=NUMERIC_TOLERANCE,
        equal_nan=True,
    )

    mismatch_count = int((~matches).sum())

    if mismatch_count == 0:
        print(f"PASS  {column}")
        return True

    print(
        f"FAIL  {column}: {mismatch_count:,} mismatched rows"
    )

    positions = np.flatnonzero(~matches)[:5]

    for position in positions:
        order_id = actual.index[position]

        print(
            f"      order_id={order_id}, "
            f"saved={actual_values[position]}, "
            f"expected={expected_values[position]}"
        )

    return False


# ------------------------------------------------------------
# MAIN VALIDATION
# ------------------------------------------------------------

def main() -> None:
    print("=" * 75)
    print("SHIPSURE - SELLER HISTORY FEATURE VALIDATION")
    print("=" * 75)

    # --------------------------------------------------------
    # 1. LOAD DATA
    # --------------------------------------------------------

    print("\nLoading raw datasets and saved feature CSV...")

    orders = prepare_orders(
        load_csv(ORDERS_FILE)
    )

    items = load_csv(ITEMS_FILE)
    saved = load_csv(FEATURES_FILE)

    print(f"Orders: {len(orders):,}")
    print(f"Order-item rows: {len(items):,}")
    print(f"Saved feature rows: {len(saved):,}")

    # --------------------------------------------------------
    # 2. STRUCTURE VALIDATION
    # --------------------------------------------------------

    print("\nChecking output structure...")
    print("-" * 75)

    if saved["order_id"].isna().any():
        raise ValueError("Null order IDs found.")

    if saved["order_id"].duplicated().any():
        raise ValueError("Duplicate order IDs found.")

    if len(saved) != EXPECTED_CANDIDATES:
        raise ValueError(
            f"Expected {EXPECTED_CANDIDATES:,} rows, "
            f"found {len(saved):,}."
        )

    if len(saved.columns) != 31:
        raise ValueError(
            f"Expected 31 columns, found {len(saved.columns)}."
        )

    print("PASS  No null order IDs.")
    print("PASS  No duplicate order IDs.")
    print(f"PASS  Expected output rows: {EXPECTED_CANDIDATES:,}")
    print("PASS  Expected output columns: 31")

    # --------------------------------------------------------
    # 3. REBUILD CANDIDATE COHORT AND HISTORICAL POOL
    # --------------------------------------------------------

    print("\nReconstructing candidate cohort and history event pool...")

    candidates = build_candidate_cohort(orders)
    history_events = build_historical_event_pool(orders)

    candidate_count = len(candidates)
    late_count = int(candidates["is_late"].sum())

    print(f"Candidate orders: {candidate_count:,}")
    print(f"Late orders: {late_count:,}")
    print(f"Historical delivery events: {len(history_events):,}")

    if candidate_count != EXPECTED_CANDIDATES:
        raise ValueError("Candidate count mismatch.")

    if late_count != EXPECTED_LATE_ORDERS:
        raise ValueError("Candidate target count mismatch.")

    if len(history_events) != EXPECTED_HISTORY_EVENTS:
        raise ValueError("Historical event count mismatch.")

    if not set(candidates["order_id"]).issubset(
        set(history_events["order_id"])
    ):
        raise ValueError(
            "Candidate orders missing from historical event pool."
        )

    additional_event_count = (
        len(
            set(history_events["order_id"])
            - set(candidates["order_id"])
        )
    )

    if additional_event_count != 14:
        raise ValueError(
            f"Expected 14 additional valid events, "
            f"found {additional_event_count}."
        )

    print("PASS  Conservative cohort and target match.")
    print("PASS  Historical event pool contains 14 additional valid events.")

    # --------------------------------------------------------
    # 4. REBUILD CURRENT AND HISTORICAL PAIRS
    # --------------------------------------------------------

    print("\nRebuilding current and historical order-seller pairs...")

    current_pairs = build_current_pairs(
        candidates,
        items,
    )

    historical_pairs = build_historical_pairs(
        history_events,
        items,
    )

    print(f"Current order-seller pairs: {len(current_pairs):,}")
    print(f"Historical order-seller events: {len(historical_pairs):,}")

    if len(current_pairs) != EXPECTED_CURRENT_PAIRS:
        raise ValueError("Current order-seller pair count mismatch.")

    if len(historical_pairs) != EXPECTED_HISTORY_PAIRS:
        raise ValueError("Historical order-seller pair count mismatch.")

    if current_pairs.duplicated(
        ["order_id", "seller_id"]
    ).any():
        raise ValueError("Duplicate current order-seller pairs.")

    if historical_pairs.duplicated(
        ["order_id", "seller_id"]
    ).any():
        raise ValueError("Duplicate historical order-seller events.")

    print("PASS  Current order-seller pair count.")
    print("PASS  Historical order-seller event count.")
    print("PASS  Pair keys are unique.")

    # --------------------------------------------------------
    # 5. RECOMPUTE SELLER HISTORY
    # --------------------------------------------------------

    print("\nIndependently recalculating seller history...")

    pair_history = recompute_pair_history(
        current_pairs,
        historical_pairs,
    )

    if len(pair_history) != EXPECTED_CURRENT_PAIRS:
        raise ValueError("Recomputed pair-history row count mismatch.")

    print("PASS  Recomputed history covers every current seller pair.")

    # --------------------------------------------------------
    # 6. DIRECT AS-OF SAMPLE VALIDATION
    # --------------------------------------------------------

    direct_checks = validate_direct_sample(
        pair_history,
        historical_pairs,
    )

    # --------------------------------------------------------
    # 7. REBUILD ORDER-LEVEL FEATURES
    # --------------------------------------------------------

    print("\nRebuilding order-level seller history features...")

    expected = aggregate_expected_order_features(
        pair_history,
        candidates,
    )

    if len(expected) != EXPECTED_CANDIDATES:
        raise ValueError("Expected feature row count mismatch.")

    if expected["order_id"].duplicated().any():
        raise ValueError("Duplicate order IDs in recomputed features.")

    # --------------------------------------------------------
    # 8. CHECK ORDER ID MEMBERSHIP
    # --------------------------------------------------------

    saved_indexed = (
        saved.set_index("order_id")
        .sort_index()
    )

    expected_indexed = (
        expected.set_index("order_id")
        .sort_index()
    )

    if not saved_indexed.index.equals(expected_indexed.index):
        missing = expected_indexed.index.difference(
            saved_indexed.index
        )

        extra = saved_indexed.index.difference(
            expected_indexed.index
        )

        raise ValueError(
            "Order ID membership mismatch. "
            f"Missing: {len(missing):,}; "
            f"unexpected: {len(extra):,}."
        )

    print("PASS  Saved output contains exactly the candidate order IDs.")

    # --------------------------------------------------------
    # 9. COMPARE EVERY FEATURE COLUMN
    # --------------------------------------------------------

    print("\nComparing saved values against recomputed values...")
    print("-" * 75)

    expected_columns = set(expected_indexed.columns)
    saved_columns = set(saved_indexed.columns)

    if saved_columns != expected_columns:
        raise ValueError(
            "Column mismatch. "
            f"Missing: {sorted(expected_columns - saved_columns)}; "
            f"unexpected: {sorted(saved_columns - expected_columns)}."
        )

    boolean_columns = {
        "is_late",
        "seller_history_all_sellers_available",
        "seller_history_90d_all_sellers_available",
    }

    compared = 0
    failed = 0

    for column in expected_indexed.columns:
        if column in boolean_columns:
            passed = compare_boolean_column(
                column,
                saved_indexed,
                expected_indexed,
            )
        else:
            passed = compare_numeric_column(
                column,
                saved_indexed,
                expected_indexed,
            )

        compared += 1

        if not passed:
            failed += 1

    # --------------------------------------------------------
    # 10. ADDITIONAL BUSINESS RULE CHECKS
    # --------------------------------------------------------

    print("\nAdditional business-rule checks:")
    print("-" * 75)

    business_checks = {
        "No order has zero current sellers": (
            saved_indexed["seller_count"] > 0
        ).all(),

        "Available seller count does not exceed seller count": (
            saved_indexed["seller_history_available_seller_count"]
            <= saved_indexed["seller_count"]
        ).all(),

        "90-day available seller count does not exceed seller count": (
            saved_indexed["seller_history_90d_available_seller_count"]
            <= saved_indexed["seller_count"]
        ).all(),

        "All-time history coverage is within [0, 1]": (
            saved_indexed["seller_history_coverage"].between(0, 1)
        ).all(),

        "90-day history coverage is within [0, 1]": (
            saved_indexed["seller_history_90d_coverage"].between(0, 1)
        ).all(),

        "All-time late totals do not exceed history totals": (
            saved_indexed["seller_history_late_orders_total"]
            <= saved_indexed["seller_history_completed_orders_total"]
        ).all(),

        "90-day late totals do not exceed history totals": (
            saved_indexed["seller_history_90d_late_orders_total"]
            <= saved_indexed["seller_history_90d_completed_orders_total"]
        ).all(),

        "90-day history totals do not exceed all-time totals": (
            saved_indexed["seller_history_90d_completed_orders_total"]
            <= saved_indexed["seller_history_completed_orders_total"]
        ).all(),

        "No negative all-time history counts": (
            saved_indexed["seller_history_completed_orders_total"] >= 0
        ).all(),

        "No negative 90-day history counts": (
            saved_indexed["seller_history_90d_completed_orders_total"] >= 0
        ).all(),
    }

    business_passed = 0

    for description, result in business_checks.items():
        if result:
            print(f"PASS  {description}")
            business_passed += 1
        else:
            print(f"FAIL  {description}")
            failed += 1

    # --------------------------------------------------------
    # 11. SUMMARY
    # --------------------------------------------------------

    total_passed = (
        compared - (failed - (len(business_checks) - business_passed))
        + business_passed
    )

    print("\n" + "=" * 75)
    print("SELLER HISTORY VALIDATION SUMMARY")
    print("=" * 75)

    print(f"Candidate orders:             {len(saved_indexed):,}")
    print(f"Current order-seller pairs:   {len(current_pairs):,}")
    print(f"Historical event orders:     {len(history_events):,}")
    print(f"Historical seller events:    {len(historical_pairs):,}")
    print(f"Output columns:               {len(saved.columns):,}")
    print(f"Compared columns:             {compared:,}")
    print(f"Direct as-of sample checks:   {direct_checks:,}")
    print(f"Business-rule checks:         {len(business_checks):,}")
    print(f"Failed checks:                {failed:,}")

    print("\nHistory coverage:")
    print(
        f"Orders where all sellers have history: "
        f"{int(saved_indexed['seller_history_all_sellers_available'].sum()):,}"
    )

    print(
        f"Orders with complete 90-day seller history: "
        f"{int(saved_indexed['seller_history_90d_all_sellers_available'].sum()):,}"
    )

    if failed:
        raise ValueError(
            f"Seller history validation failed: {failed} issue(s)."
        )

    print("\nALL SELLER HISTORY FEATURE VALIDATIONS PASSED.")

    print("\nNo files were modified by this validation script.")

    print("\n" + "=" * 75)
    print("VALIDATION COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
