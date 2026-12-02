
from pathlib import Path

import pandas as pd


# ------------------------------------------------------------
# SHIPSURE - INSPECT ADDITIONAL SELLER HISTORY EVENTS
#
# Identifies valid broad-pool historical deliveries that are
# not part of the conservative modelling cohort.
#
# No files are written or modified.
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

ORDERS_FILE = RAW_DIR / "olist_orders_dataset.csv"
ITEMS_FILE = RAW_DIR / "olist_order_items_dataset.csv"


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    return pd.read_csv(path)


def prepare_orders(orders: pd.DataFrame) -> pd.DataFrame:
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


def build_candidate_cohort(orders: pd.DataFrame) -> pd.DataFrame:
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

    return eligible


def build_broader_history_pool(orders: pd.DataFrame) -> pd.DataFrame:
    delivered = orders[
        orders["order_status"] == "delivered"
    ].copy()

    has_purchase = delivered[
        "order_purchase_timestamp"
    ].notna()

    has_delivery = delivered[
        "order_delivered_customer_date"
    ].notna()

    has_estimate = delivered[
        "order_estimated_delivery_date"
    ].notna()

    purchase_before_delivery = (
        has_purchase
        & has_delivery
        & (
            delivered["order_purchase_timestamp"]
            <= delivered["order_delivered_customer_date"]
        )
    )

    # Missing approval is allowed for historical events because
    # the completed delivery timestamp establishes when the
    # outcome became observable.
    approval_valid = (
        delivered["order_approved_at"].isna()
        | (
            delivered["order_approved_at"]
            <= delivered["order_delivered_customer_date"]
        )
    )

    estimate_valid = (
        has_purchase
        & has_estimate
        & (
            delivered["order_estimated_delivery_date"].dt.normalize()
            >= delivered["order_purchase_timestamp"].dt.normalize()
        )
    )

    valid_mask = (
        has_purchase
        & has_delivery
        & has_estimate
        & purchase_before_delivery
        & approval_valid
        & estimate_valid
    )

    valid = delivered[valid_mask].copy()

    valid["is_late"] = (
        valid["order_delivered_customer_date"].dt.normalize()
        > valid["order_estimated_delivery_date"].dt.normalize()
    )

    return valid


def explain_candidate_exclusion(row: pd.Series) -> str:
    reasons = []

    if pd.isna(row["order_approved_at"]):
        reasons.append("Missing approval timestamp")
    else:
        if (
            row["order_purchase_timestamp"]
            > row["order_approved_at"]
        ):
            reasons.append("Purchase occurred after approval")

        if (
            row["order_approved_at"]
            > row["order_delivered_customer_date"]
        ):
            reasons.append("Delivery occurred before approval")

        if (
            row["order_estimated_delivery_date"].normalize()
            < row["order_approved_at"].normalize()
        ):
            reasons.append("Estimated date was before approval calendar date")

    return "; ".join(reasons) if reasons else "Other candidate eligibility difference"


def main() -> None:
    print("=" * 75)
    print("SHIPSURE - ADDITIONAL SELLER HISTORY EVENT INSPECTION")
    print("=" * 75)

    print("\nLoading datasets...")

    orders = prepare_orders(
        load_csv(ORDERS_FILE)
    )

    items = load_csv(ITEMS_FILE)

    # --------------------------------------------------------
    # 1. RECONSTRUCT BOTH EVENT SETS
    # --------------------------------------------------------

    candidates = build_candidate_cohort(orders)
    broader_pool = build_broader_history_pool(orders)

    candidate_ids = set(candidates["order_id"])
    broader_ids = set(broader_pool["order_id"])

    additional_ids = broader_ids - candidate_ids

    print("\nEvent pool counts:")
    print("-" * 75)
    print(f"Conservative candidate orders: {len(candidate_ids):,}")
    print(f"Broader valid historical orders: {len(broader_ids):,}")
    print(f"Additional historical orders: {len(additional_ids):,}")

    if not additional_ids:
        print("\nNo additional historical orders found.")
        return

    # --------------------------------------------------------
    # 2. INSPECT ADDITIONAL ORDER RECORDS
    # --------------------------------------------------------

    additional = broader_pool[
        broader_pool["order_id"].isin(additional_ids)
    ].copy()

    additional["candidate_exclusion_reason"] = additional.apply(
        explain_candidate_exclusion,
        axis=1,
    )

    additional = additional.sort_values(
        "order_delivered_customer_date"
    )

    # --------------------------------------------------------
    # 3. ADD SELLER INFORMATION
    # --------------------------------------------------------

    additional_items = items[
        items["order_id"].isin(additional_ids)
    ].copy()

    seller_summary = (
        additional_items.groupby("order_id")
        .agg(
            item_count=("order_item_id", "count"),
            seller_count=("seller_id", "nunique"),
            seller_ids=(
                "seller_id",
                lambda values: ", ".join(
                    sorted(values.astype(str).unique())
                ),
            ),
        )
        .reset_index()
    )

    additional = additional.merge(
        seller_summary,
        on="order_id",
        how="left",
        validate="one_to_one",
    )

    # --------------------------------------------------------
    # 4. REPORT INDIVIDUAL EVENTS
    # --------------------------------------------------------

    print("\nIndividual additional historical events:")
    print("-" * 75)

    display_columns = [
        "order_id",
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
        "is_late",
        "candidate_exclusion_reason",
        "item_count",
        "seller_count",
        "seller_ids",
    ]

    with pd.option_context(
        "display.max_columns",
        None,
        "display.width",
        220,
        "display.max_colwidth",
        100,
    ):
        print(
            additional[display_columns]
            .to_string(index=False)
        )

    # --------------------------------------------------------
    # 5. SUMMARISE REASONS
    # --------------------------------------------------------

    print("\nCandidate exclusion reason counts:")
    print("-" * 75)

    print(
        additional["candidate_exclusion_reason"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nAdditional historical event statistics:")
    print("-" * 75)

    print(
        f"Additional late events: "
        f"{int(additional['is_late'].sum()):,}"
    )

    print(
        f"Additional on-time events: "
        f"{int((~additional['is_late']).sum()):,}"
    )

    print(
        f"Orders with missing approval timestamp: "
        f"{int(additional['order_approved_at'].isna().sum()):,}"
    )

    print(
        f"Orders estimated before approval calendar date: "
        f"{int((
            additional['order_estimated_delivery_date'].dt.normalize()
            < additional['order_approved_at'].dt.normalize()
        ).sum()):,}"
    )

    print(
        f"Additional order-seller pairs: "
        f"{additional_items[['order_id', 'seller_id']].drop_duplicates().shape[0]:,}"
    )

    print("\n" + "=" * 75)
    print("ADDITIONAL EVENT INSPECTION COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
