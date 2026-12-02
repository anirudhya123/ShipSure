
from pathlib import Path

import numpy as np
import pandas as pd


# ------------------------------------------------------------
# SHIPSURE - SELLER HISTORY EVENT POOL COMPARISON
#
# Compare:
# 1. Candidate-only historical delivery events.
# 2. All valid historical delivered orders, including orders
#    outside the conservative modelling cohort.
#
# A historical event must have:
# - Delivered status
# - Valid purchase, delivery and estimated dates
# - Purchase <= actual delivery
# - If approval exists, approval <= actual delivery
# - Estimated calendar date >= purchase calendar date
#
# Only deliveries completed by the current approval time
# can contribute to that current order's seller history.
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


def parse_order_dates(orders: pd.DataFrame) -> pd.DataFrame:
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


def build_candidate_cohort(
    orders: pd.DataFrame,
) -> pd.DataFrame:
    """Reconstruct the established conservative candidate cohort."""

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


def calculate_as_of_history(
    current_pairs: pd.DataFrame,
    event_pairs: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate seller history as of each current order's approval.

    Excludes the current order explicitly from its own history.
    """

    event_groups = {
        seller_id: group.sort_values(
            ["event_time", "order_id"]
        ).reset_index(drop=True)
        for seller_id, group in event_pairs.groupby(
            "seller_id",
            sort=False,
        )
    }

    results = []

    for seller_id, current_group in current_pairs.groupby(
        "seller_id",
        sort=False,
    ):
        current_group = current_group.copy()

        # New seller or no eligible historical events.
        if seller_id not in event_groups:
            current_group["history_orders"] = 0
            current_group["history_late_orders"] = 0
            current_group["history_90d_orders"] = 0
            current_group["history_90d_late_orders"] = 0
            current_group["self_event_excluded"] = False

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

        # Events completed on or before current approval.
        upper = np.searchsorted(
            event_times,
            approval_times,
            side="right",
        )

        # Explicitly exclude the current order, even if its
        # delivery timestamp happens to equal approval time.
        own_positions = np.array(
            [
                event_positions.get(order_id, -1)
                for order_id in current_order_ids
            ],
            dtype=np.int64,
        )

        self_event = (
            (own_positions >= 0)
            & (own_positions < upper)
        )

        own_late = np.zeros(
            len(current_group),
            dtype=np.int64,
        )

        own_late[self_event] = event_late[
            own_positions[self_event]
        ]

        history_count = (
            upper - self_event.astype(np.int64)
        )

        history_late_count = (
            late_prefix[upper] - own_late
        )

        # Previous 90 days, ending at current approval.
        window_start = (
            approval_times - np.timedelta64(90, "D")
        )

        lower = np.searchsorted(
            event_times,
            window_start,
            side="left",
        )

        history_90d_count = (
            upper - lower
        )

        history_90d_late_count = (
            late_prefix[upper] - late_prefix[lower]
        )

        own_in_90d = (
            self_event
            & (own_positions >= lower)
        )

        history_90d_count -= own_in_90d.astype(np.int64)

        history_90d_late_count -= (
            own_late * own_in_90d.astype(np.int64)
        )

        current_group["history_orders"] = history_count
        current_group["history_late_orders"] = history_late_count
        current_group["history_90d_orders"] = history_90d_count
        current_group["history_90d_late_orders"] = (
            history_90d_late_count
        )
        current_group["self_event_excluded"] = self_event

        results.append(current_group)

    return pd.concat(results, ignore_index=True)


def report_history_coverage(
    name: str,
    history: pd.DataFrame,
) -> None:
    """Print availability and history-volume statistics."""

    total = len(history)

    print(f"\n{name}")
    print("-" * 75)

    checks = [
        (
            "At least 1 previous delivery",
            history["history_orders"] >= 1,
        ),
        (
            "At least 5 previous deliveries",
            history["history_orders"] >= 5,
        ),
        (
            "At least 10 previous deliveries",
            history["history_orders"] >= 10,
        ),
        (
            "At least 1 previous delivery in 90 days",
            history["history_90d_orders"] >= 1,
        ),
    ]

    for label, mask in checks:
        count = int(mask.sum())

        print(
            f"{label:<48} "
            f"{count:>8,} ({count / total * 100:6.2f}%)"
        )

    print("\nAll-time history distribution:")
    print(
        history["history_orders"]
        .describe(
            percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
        )
        .round(2)
        .to_string()
    )

    print("\n90-day history distribution:")
    print(
        history["history_90d_orders"]
        .describe(
            percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
        )
        .round(2)
        .to_string()
    )


def main() -> None:
    print("=" * 75)
    print("SHIPSURE - SELLER HISTORY EVENT POOL COMPARISON")
    print("=" * 75)

    # --------------------------------------------------------
    # 1. LOAD AND PREPARE DATA
    # --------------------------------------------------------

    print("\nLoading datasets...")

    orders = parse_order_dates(
        load_csv(ORDERS_FILE)
    )

    items = load_csv(ITEMS_FILE)

    print(f"Orders: {len(orders):,}")
    print(f"Order-item rows: {len(items):,}")

    # --------------------------------------------------------
    # 2. RECONSTRUCT CURRENT MODELLING COHORT
    # --------------------------------------------------------

    print("\nReconstructing conservative candidate cohort...")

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

    candidate_ids = set(candidates["order_id"])

    # --------------------------------------------------------
    # 3. BUILD CURRENT ORDER-SELLER PAIRS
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
        raise ValueError("Duplicate current order-seller pairs.")

    print(f"Candidate item rows: {len(candidate_items):,}")
    print(f"Unique current order-seller pairs: {len(current_pairs):,}")
    print(f"Unique current sellers: {current_pairs['seller_id'].nunique():,}")

    # --------------------------------------------------------
    # 4. BUILD THE BROADER HISTORICAL EVENT POOL
    # --------------------------------------------------------

    print("\nBuilding historical delivery event pool...")

    delivered = orders[
        orders["order_status"] == "delivered"
    ].copy()

    delivered["is_late"] = (
        delivered["order_delivered_customer_date"].dt.normalize()
        > delivered["order_estimated_delivery_date"].dt.normalize()
    )

    has_purchase = delivered[
        "order_purchase_timestamp"
    ].notna()

    has_delivery = delivered[
        "order_delivered_customer_date"
    ].notna()

    has_estimate = delivered[
        "order_estimated_delivery_date"
    ].notna()

    valid_purchase_delivery = (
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

    estimate_valid = (
        has_estimate
        & has_purchase
        & (
            delivered["order_estimated_delivery_date"].dt.normalize()
            >= delivered["order_purchase_timestamp"].dt.normalize()
        )
    )

    valid_history_mask = (
        has_purchase
        & has_delivery
        & has_estimate
        & valid_purchase_delivery
        & approval_valid
        & estimate_valid
    )

    valid_history_orders = delivered[
        valid_history_mask
    ][
        [
            "order_id",
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
            "is_late",
        ]
    ].copy()

    print(f"Delivered orders in raw dataset: {len(delivered):,}")
    print(
        f"Missing purchase timestamp: "
        f"{int((~has_purchase).sum()):,}"
    )
    print(
        f"Missing actual delivery timestamp: "
        f"{int((~has_delivery).sum()):,}"
    )
    print(
        f"Missing estimated delivery date: "
        f"{int((~has_estimate).sum()):,}"
    )
    print(
        f"Purchase after actual delivery: "
        f"{int((has_purchase & has_delivery & ~valid_purchase_delivery).sum()):,}"
    )
    print(
        f"Approval after actual delivery: "
        f"{int((~approval_valid).sum()):,}"
    )
    print(
        f"Estimated date before purchase calendar date: "
        f"{int((has_purchase & has_estimate & ~estimate_valid).sum()):,}"
    )

    print(
        f"\nValid historical delivered orders: "
        f"{len(valid_history_orders):,}"
    )

    # Missing approval does not automatically disqualify
    # a historical delivery event: the completed delivery
    # timestamp itself establishes when the outcome occurred.

    # --------------------------------------------------------
    # 5. BUILD ALL VALID HISTORICAL ORDER-SELLER EVENTS
    # --------------------------------------------------------

    valid_history_ids = set(
        valid_history_orders["order_id"]
    )

    history_items = items[
        items["order_id"].isin(valid_history_ids)
    ].copy()

    all_history_pairs = (
        history_items[
            ["order_id", "seller_id"]
        ]
        .drop_duplicates()
        .merge(
            valid_history_orders[
                [
                    "order_id",
                    "order_delivered_customer_date",
                    "is_late",
                ]
            ],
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

    if all_history_pairs.duplicated(
        ["order_id", "seller_id"]
    ).any():
        raise ValueError("Duplicate historical order-seller events.")

    # The baseline reproduces the original candidate-only event pool.
    candidate_events = current_pairs[
        [
            "order_id",
            "seller_id",
        ]
    ].merge(
        candidates[
            [
                "order_id",
                "order_delivered_customer_date",
                "is_late",
            ]
        ],
        on="order_id",
        how="left",
        validate="many_to_one",
    ).rename(
        columns={
            "order_delivered_customer_date": "event_time"
        }
    )

    baseline_event_ids = set(
        candidate_events["order_id"]
    )

    broader_event_ids = set(
        all_history_pairs["order_id"]
    )

    additional_event_ids = (
        broader_event_ids - baseline_event_ids
    )

    additional_event_pairs = all_history_pairs[
        all_history_pairs["order_id"].isin(
            additional_event_ids
        )
    ]

    print("\nHistorical event pool comparison:")
    print("-" * 75)
    print(
        f"Candidate-only historical orders: "
        f"{candidate_events['order_id'].nunique():,}"
    )
    print(
        f"Broader valid historical orders:  "
        f"{all_history_pairs['order_id'].nunique():,}"
    )
    print(
        f"Additional historical orders:     "
        f"{len(additional_event_ids):,}"
    )
    print(
        f"Additional order-seller events:    "
        f"{len(additional_event_pairs):,}"
    )

    # --------------------------------------------------------
    # 6. CALCULATE HISTORY USING BOTH EVENT POOLS
    # --------------------------------------------------------

    print("\nCalculating candidate-only seller history...")

    baseline_history = calculate_as_of_history(
        current_pairs,
        candidate_events,
    )

    print("Calculating broader valid-event seller history...")

    broader_history = calculate_as_of_history(
        current_pairs,
        all_history_pairs,
    )

    # --------------------------------------------------------
    # 7. VALIDATE COMPARISON
    # --------------------------------------------------------

    print("\nValidating history calculations...")
    print("-" * 75)

    if len(baseline_history) != len(current_pairs):
        raise ValueError("Candidate-only history row count mismatch.")

    if len(broader_history) != len(current_pairs):
        raise ValueError("Broader history row count mismatch.")

    key_columns = ["order_id", "seller_id"]

    if baseline_history.duplicated(key_columns).any():
        raise ValueError("Duplicate keys in candidate-only history.")

    if broader_history.duplicated(key_columns).any():
        raise ValueError("Duplicate keys in broader history.")

    count_columns = [
        "history_orders",
        "history_late_orders",
        "history_90d_orders",
        "history_90d_late_orders",
    ]

    for history in [baseline_history, broader_history]:
        for column in count_columns:
            if (history[column] < 0).any():
                raise ValueError(f"Negative values in {column}.")

        if (
            history["history_late_orders"]
            > history["history_orders"]
        ).any():
            raise ValueError("All-time late count exceeds history count.")

        if (
            history["history_90d_late_orders"]
            > history["history_90d_orders"]
        ).any():
            raise ValueError("90-day late count exceeds history count.")

        if (
            history["history_90d_orders"]
            > history["history_orders"]
        ).any():
            raise ValueError("90-day history exceeds all-time history.")

    print("PASS  Both methods return the same current candidate pairs.")
    print("PASS  No duplicate order-seller keys.")
    print("PASS  No negative historical counts.")
    print("PASS  Late counts do not exceed history counts.")
    print("PASS  90-day history does not exceed all-time history.")

    # --------------------------------------------------------
    # 8. COMPARE HISTORY COVERAGE
    # --------------------------------------------------------

    report_history_coverage(
        "CANDIDATE-ONLY HISTORICAL EVENTS",
        baseline_history,
    )

    report_history_coverage(
        "BROADER VALID HISTORICAL EVENTS",
        broader_history,
    )

    # --------------------------------------------------------
    # 9. DIRECT IMPACT OF BROADER HISTORY
    # --------------------------------------------------------

    print("\nDirect coverage improvement:")
    print("-" * 75)

    comparisons = [
        (
            "At least 1 all-time previous delivery",
            baseline_history["history_orders"] >= 1,
            broader_history["history_orders"] >= 1,
        ),
        (
            "At least 5 all-time previous deliveries",
            baseline_history["history_orders"] >= 5,
            broader_history["history_orders"] >= 5,
        ),
        (
            "At least 10 all-time previous deliveries",
            baseline_history["history_orders"] >= 10,
            broader_history["history_orders"] >= 10,
        ),
        (
            "At least 1 previous delivery in 90 days",
            baseline_history["history_90d_orders"] >= 1,
            broader_history["history_90d_orders"] >= 1,
        ),
    ]

    for label, old_mask, new_mask in comparisons:
        old_count = int(old_mask.sum())
        new_count = int(new_mask.sum())

        print(
            f"{label}: "
            f"{old_count:,} -> {new_count:,} "
            f"(increase {new_count - old_count:+,})"
        )

    baseline_counts = baseline_history.set_index(
        key_columns
    )["history_orders"]

    broader_counts = broader_history.set_index(
        key_columns
    )["history_orders"]

    history_increase = (
        broader_counts - baseline_counts
    )

    if (history_increase < 0).any():
        raise ValueError(
            "Broader event pool unexpectedly reduced history counts."
        )

    print("\nChange in all-time history counts per current pair:")
    print(
        history_increase.describe(
            percentiles=[0.50, 0.75, 0.90, 0.95, 0.99]
        ).round(2).to_string()
    )

    print(
        f"\nCurrent pairs with increased history: "
        f"{int((history_increase > 0).sum()):,}"
    )

    print(
        f"Total additional historical pair observations across "
        f"current rows: {int(history_increase.sum()):,}"
    )

    # --------------------------------------------------------
    # 10. BROADER HISTORY LATE-RATE COMPARISON
    # --------------------------------------------------------

    broader_history["history_volume_band"] = pd.cut(
        broader_history["history_orders"],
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
        broader_history.groupby(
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

    print("\nLate-rate comparison using broader historical events:")
    print("-" * 75)
    print(band_summary.round(2).to_string())

    # --------------------------------------------------------
    # 11. FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("SELLER HISTORY EVENT POOL COMPARISON COMPLETED")
    print("=" * 75)

    print(f"Current candidate orders: {candidate_count:,}")
    print(f"Current order-seller pairs: {len(current_pairs):,}")
    print(
        f"Broader valid historical order-seller events: "
        f"{len(all_history_pairs):,}"
    )
    print(
        f"Current pairs gaining additional history: "
        f"{int((history_increase > 0).sum()):,}"
    )

    print("\nNo feature dataset was written.")
    print("This was a historical-event eligibility comparison.")


if __name__ == "__main__":
    main()
