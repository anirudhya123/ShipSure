
from pathlib import Path

import numpy as np
import pandas as pd


# ------------------------------------------------------------
# SHIPSURE - SELLER HISTORY FEASIBILITY AUDIT
#
# Historical seller outcomes are visible only after delivery.
# For each current order, count only previous eligible seller
# deliveries completed by the current order's approval time.
#
# The current order is explicitly excluded from its own history.
# No feature CSV is created in this audit.
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

ORDERS_FILE = RAW_DIR / "olist_orders_dataset.csv"
ITEMS_FILE = RAW_DIR / "olist_order_items_dataset.csv"

EXPECTED_CANDIDATES = 96_394
EXPECTED_LATE_ORDERS = 6_532


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    return pd.read_csv(path)


def build_candidate_cohort(orders: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct the established conservative candidate cohort."""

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
    ]


def main() -> None:
    print("=" * 75)
    print("SHIPSURE - SELLER HISTORY FEASIBILITY AUDIT")
    print("=" * 75)

    # --------------------------------------------------------
    # 1. LOAD DATA
    # --------------------------------------------------------

    print("\nLoading datasets...")

    orders = load_csv(ORDERS_FILE)
    items = load_csv(ITEMS_FILE)

    print(f"Orders: {len(orders):,}")
    print(f"Order-item rows: {len(items):,}")

    # --------------------------------------------------------
    # 2. BUILD CONSERVATIVE CANDIDATE COHORT
    # --------------------------------------------------------

    print("\nReconstructing candidate cohort...")

    candidates = build_candidate_cohort(orders)

    candidate_count = len(candidates)
    late_count = int(candidates["is_late"].sum())

    print(f"Candidate orders: {candidate_count:,}")
    print(f"Late orders:      {late_count:,}")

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

    print("Candidate cohort validation passed.")

    # --------------------------------------------------------
    # 3. BUILD UNIQUE ORDER-SELLER RELATIONSHIPS
    # --------------------------------------------------------

    print("\nBuilding unique order-seller relationships...")

    candidate_ids = set(candidates["order_id"])

    candidate_items = items[
        items["order_id"].isin(candidate_ids)
    ].copy()

    seller_pairs = (
        candidate_items[
            ["order_id", "seller_id"]
        ]
        .drop_duplicates()
    )

    if seller_pairs.duplicated(
        ["order_id", "seller_id"]
    ).any():
        raise ValueError("Duplicate order-seller pairs detected.")

    seller_pairs = seller_pairs.merge(
        candidates,
        on="order_id",
        how="left",
        validate="many_to_one",
    )

    if seller_pairs["order_approved_at"].isna().any():
        raise ValueError("Missing approval timestamps in seller pairs.")

    print(f"Candidate item rows: {len(candidate_items):,}")
    print(f"Unique order-seller pairs: {len(seller_pairs):,}")
    print(f"Unique sellers: {seller_pairs['seller_id'].nunique():,}")

    # Every current order must have at least one seller.
    if not seller_pairs.groupby("order_id").size().gt(0).all():
        raise ValueError("An order without a seller was detected.")

    # --------------------------------------------------------
    # 4. BUILD HISTORICAL DELIVERY EVENTS
    # --------------------------------------------------------

    print("\nPreparing historical seller delivery events...")

    # Each unique order-seller pair contributes exactly one
    # historical delivery event for that seller.
    history_events = seller_pairs[
        [
            "order_id",
            "seller_id",
            "order_delivered_customer_date",
            "is_late",
        ]
    ].copy()

    event_groups = {
        seller_id: group.sort_values(
            ["order_delivered_customer_date", "order_id"]
        ).reset_index(drop=True)
        for seller_id, group in history_events.groupby(
            "seller_id",
            sort=False,
        )
    }

    # --------------------------------------------------------
    # 5. AS-OF HISTORY CALCULATION
    # --------------------------------------------------------

    print("\nCalculating seller history as of each approval time...")
    print("Historical observation rule:")
    print("Previous actual delivery timestamp <= current approval time")
    print("Current order is excluded from its own history.")
    print("Recent-history window: 90 days")

    results = []
    self_event_exclusions = 0

    for seller_id, current_group in seller_pairs.groupby(
        "seller_id",
        sort=False,
    ):
        events = event_groups[seller_id]

        event_times = events[
            "order_delivered_customer_date"
        ].to_numpy(dtype="datetime64[ns]")

        event_late = events["is_late"].to_numpy(
            dtype=np.int64
        )

        event_order_ids = events["order_id"].to_numpy()

        event_positions = {
            order_id: position
            for position, order_id in enumerate(event_order_ids)
        }

        # Cumulative count of late historical deliveries.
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

        # Search for all historical deliveries completed by
        # the current order's approval timestamp.
        upper_positions = np.searchsorted(
            event_times,
            approval_times,
            side="right",
        )

        # The current order is normally not in its own history.
        # Explicitly exclude it in case its delivery timestamp
        # happens to equal its approval timestamp.
        own_positions = np.array(
            [
                event_positions.get(order_id, -1)
                for order_id in current_order_ids
            ],
            dtype=np.int64,
        )

        own_event_in_history = (
            (own_positions >= 0)
            & (own_positions < upper_positions)
        )

        self_event_exclusions += int(
            own_event_in_history.sum()
        )

        raw_history_count = upper_positions.copy()
        raw_late_count = late_prefix[upper_positions].copy()

        own_late_flags = np.zeros(
            len(current_group),
            dtype=np.int64,
        )

        own_late_flags[own_event_in_history] = (
            event_late[own_positions[own_event_in_history]]
        )

        history_count = (
            raw_history_count
            - own_event_in_history.astype(np.int64)
        )

        history_late_count = (
            raw_late_count - own_late_flags
        )

        # Calculate history in the 90 days leading up to approval.
        window_start = (
            approval_times - np.timedelta64(90, "D")
        )

        lower_positions = np.searchsorted(
            event_times,
            window_start,
            side="left",
        )

        raw_90d_count = (
            upper_positions - lower_positions
        )

        raw_90d_late_count = (
            late_prefix[upper_positions]
            - late_prefix[lower_positions]
        )

        own_event_in_90d = (
            own_event_in_history
            & (own_positions >= lower_positions)
        )

        own_90d_late_flags = (
            own_late_flags
            * own_event_in_90d.astype(np.int64)
        )

        history_90d_count = (
            raw_90d_count
            - own_event_in_90d.astype(np.int64)
        )

        history_90d_late_count = (
            raw_90d_late_count - own_90d_late_flags
        )

        # Rates remain undefined when no historical deliveries
        # are available; do not substitute zero.
        history_late_rate = np.divide(
            history_late_count,
            history_count,
            out=np.full(
                len(current_group),
                np.nan,
                dtype=float,
            ),
            where=history_count > 0,
        )

        history_90d_late_rate = np.divide(
            history_90d_late_count,
            history_90d_count,
            out=np.full(
                len(current_group),
                np.nan,
                dtype=float,
            ),
            where=history_90d_count > 0,
        )

        block = current_group[
            [
                "order_id",
                "seller_id",
                "order_approved_at",
                "is_late",
            ]
        ].copy()

        block["seller_history_completed_orders"] = history_count
        block["seller_history_late_orders"] = history_late_count
        block["seller_history_late_rate"] = history_late_rate

        block["seller_history_90d_orders"] = history_90d_count
        block["seller_history_90d_late_orders"] = (
            history_90d_late_count
        )
        block["seller_history_90d_late_rate"] = (
            history_90d_late_rate
        )

        results.append(block)

    seller_history = pd.concat(
        results,
        ignore_index=True,
    )

    # --------------------------------------------------------
    # 6. VALIDATE AS-OF HISTORY RESULTS
    # --------------------------------------------------------

    print("\nValidating historical calculations...")

    if len(seller_history) != len(seller_pairs):
        raise ValueError("Seller history row count mismatch.")

    if seller_history.duplicated(
        ["order_id", "seller_id"]
    ).any():
        raise ValueError("Duplicate seller history keys detected.")

    count_columns = [
        "seller_history_completed_orders",
        "seller_history_late_orders",
        "seller_history_90d_orders",
        "seller_history_90d_late_orders",
    ]

    for column in count_columns:
        if (seller_history[column] < 0).any():
            raise ValueError(f"Negative counts found in {column}.")

    if (
        seller_history["seller_history_late_orders"]
        > seller_history["seller_history_completed_orders"]
    ).any():
        raise ValueError("Historical late count exceeds history count.")

    if (
        seller_history["seller_history_90d_late_orders"]
        > seller_history["seller_history_90d_orders"]
    ).any():
        raise ValueError("90-day late count exceeds 90-day history count.")

    if (
        seller_history["seller_history_90d_orders"]
        > seller_history["seller_history_completed_orders"]
    ).any():
        raise ValueError("90-day history exceeds all-time history.")

    if self_event_exclusions:
        print(
            f"Current-order events explicitly excluded: "
            f"{self_event_exclusions:,}"
        )

    print("PASS  Unique order-seller keys.")
    print("PASS  No negative history counts.")
    print("PASS  Late counts do not exceed total counts.")
    print("PASS  90-day counts do not exceed all-time counts.")

    # --------------------------------------------------------
    # 7. HISTORY COVERAGE
    # --------------------------------------------------------

    print("\nSeller history availability:")
    print("-" * 75)

    total_pairs = len(seller_history)

    has_history = (
        seller_history["seller_history_completed_orders"] > 0
    )

    has_5_orders = (
        seller_history["seller_history_completed_orders"] >= 5
    )

    has_10_orders = (
        seller_history["seller_history_completed_orders"] >= 10
    )

    has_90d_history = (
        seller_history["seller_history_90d_orders"] > 0
    )

    def report_coverage(label: str, mask: pd.Series) -> None:
        count = int(mask.sum())
        percentage = count / total_pairs * 100

        print(
            f"{label:<42} {count:>8,} "
            f"({percentage:6.2f}%)"
        )

    report_coverage("At least 1 previous completed order", has_history)
    report_coverage("At least 5 previous completed orders", has_5_orders)
    report_coverage("At least 10 previous completed orders", has_10_orders)
    report_coverage("At least 1 previous order in last 90 days", has_90d_history)

    print("\nHistorical order count distribution:")
    print("-" * 75)

    print(
        seller_history["seller_history_completed_orders"]
        .describe(
            percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
        )
        .round(2)
        .to_string()
    )

    print("\n90-day historical order count distribution:")
    print("-" * 75)

    print(
        seller_history["seller_history_90d_orders"]
        .describe(
            percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
        )
        .round(2)
        .to_string()
    )

    # --------------------------------------------------------
    # 8. DESCRIPTIVE LATE-RATE COMPARISON
    # --------------------------------------------------------

    print("\nLate-rate comparison by historical seller experience:")
    print("-" * 75)

    seller_history["history_volume_band"] = pd.cut(
        seller_history["seller_history_completed_orders"],
        bins=[-1, 0, 4, 19, 49, float("inf")],
        labels=[
            "No history",
            "1-4 prior orders",
            "5-19 prior orders",
            "20-49 prior orders",
            "50+ prior orders",
        ],
    )

    band_summary = (
        seller_history.groupby(
            "history_volume_band",
            observed=False,
        )
        .agg(
            seller_order_pairs=("order_id", "count"),
            late_orders=("is_late", "sum"),
        )
    )

    band_summary["late_rate_pct"] = (
        band_summary["late_orders"]
        / band_summary["seller_order_pairs"]
        * 100
    )

    print(band_summary.round(2).to_string())

    print("\nAvailable historical late-rate distribution:")
    print("-" * 75)

    available_rates = seller_history.loc[
        has_history,
        "seller_history_late_rate",
    ]

    if available_rates.empty:
        print("No seller-order pairs have prior completed history.")
    else:
        print(
            available_rates.describe(
                percentiles=[0.25, 0.50, 0.75, 0.90]
            ).round(3).to_string()
        )

    # --------------------------------------------------------
    # 9. SAMPLE HIGH-HISTORY SELLER-ORDER PAIRS
    # --------------------------------------------------------

    print("\nExamples with the largest available seller history:")
    print("-" * 75)

    sample = seller_history.sort_values(
        "seller_history_completed_orders",
        ascending=False,
    ).head(10)

    print(
        sample[
            [
                "order_id",
                "seller_id",
                "order_approved_at",
                "seller_history_completed_orders",
                "seller_history_late_orders",
                "seller_history_late_rate",
                "seller_history_90d_orders",
            ]
        ].to_string(index=False)
    )

    # --------------------------------------------------------
    # 10. FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("SELLER HISTORY FEASIBILITY SUMMARY")
    print("=" * 75)

    print(f"Candidate orders:          {candidate_count:,}")
    print(f"Unique sellers:            {seller_pairs['seller_id'].nunique():,}")
    print(f"Unique order-seller pairs:  {total_pairs:,}")
    print(f"Pairs with prior history:   {int(has_history.sum()):,}")
    print(f"Pairs without prior history: {int((~has_history).sum()):,}")
    print(f"Explicit self-event exclusions: {self_event_exclusions:,}")

    print("\nNo feature dataset was written.")
    print("This was a feasibility audit only.")

    print("\n" + "=" * 75)
    print("SELLER HISTORY FEASIBILITY AUDIT COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
