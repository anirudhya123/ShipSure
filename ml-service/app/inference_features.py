from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import joblib


# ============================================================
# SHIPSURE - INFERENCE FEATURE ENGINEERING
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

MODEL_FILE = (
    ROOT / "ml-service" / "models" /
    "shipsure_delivery_risk_v1.joblib"
)

FEATURE_COLUMNS = [
    "item_count",
    "distinct_product_count",
    "distinct_seller_count",
    "total_merchandise_value",
    "average_item_price",
    "median_item_price",
    "maximum_item_price",
    "total_freight_value",
    "average_item_freight",
    "maximum_item_freight",
    "product_category_count",
    "missing_category_item_count",
    "freight_to_merchandise_ratio",
    "weight_known_item_count",
    "observed_product_weight_total_g",
    "average_observed_product_weight_g",
    "maximum_observed_product_weight_g",
    "volume_known_item_count",
    "observed_product_volume_total_cm3",
    "average_observed_product_volume_cm3",
    "maximum_observed_product_volume_cm3",
    "product_weight_coverage",
    "product_volume_coverage",
    "all_product_weights_available",
    "all_product_volumes_available",
    "customer_geo_available",
    "customer_reference_dominant_share",
    "seller_geo_available_count",
    "seller_distance_available_count",
    "seller_to_customer_distance_min_km",
    "seller_to_customer_distance_mean_km",
    "seller_to_customer_distance_max_km",
    "seller_geo_missing_count",
    "all_seller_locations_available",
    "seller_count",
    "seller_history_available_seller_count",
    "seller_history_sellers_with_5plus_orders",
    "seller_history_sellers_with_10plus_orders",
    "seller_history_completed_orders_min",
    "seller_history_completed_orders_mean",
    "seller_history_completed_orders_max",
    "seller_history_completed_orders_total",
    "seller_history_late_orders_total",
    "seller_history_late_rate_mean",
    "seller_history_late_rate_min",
    "seller_history_late_rate_max",
    "seller_history_90d_available_seller_count",
    "seller_history_90d_completed_orders_min",
    "seller_history_90d_completed_orders_mean",
    "seller_history_90d_completed_orders_max",
    "seller_history_90d_completed_orders_total",
    "seller_history_90d_late_orders_total",
    "seller_history_90d_late_rate_mean",
    "seller_history_90d_late_rate_min",
    "seller_history_90d_late_rate_max",
    "seller_history_missing_seller_count",
    "seller_history_coverage",
    "seller_history_all_sellers_available",
    "seller_history_90d_missing_seller_count",
    "seller_history_90d_coverage",
    "seller_history_90d_all_sellers_available",
    "seller_history_late_rate_weighted",
    "seller_history_90d_late_rate_weighted",
    "purchase_year",
    "purchase_month",
    "purchase_day_of_week",
    "purchase_hour",
    "purchase_is_weekend",
    "approval_year",
    "approval_month",
    "approval_day_of_week",
    "approval_hour",
    "approval_is_weekend",
    "purchase_to_approval_hours",
    "estimated_lead_days_from_purchase",
    "estimated_lead_days_from_approval",
]

PRODUCT_FIELDS = [
    "product_category_name",
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm",
]

EARTH_RADIUS_KM = 6371.0088


# ============================================================
# GENERAL HELPERS
# ============================================================

def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    return pd.read_csv(path)


def zip_prefix(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None

    value = str(value).strip().removesuffix(".0")

    return value.zfill(5) if value else None


def state_code(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None

    value = str(value).strip().upper()

    return value or None


def as_time(value: Any, field: str) -> pd.Timestamp:
    result = pd.to_datetime(value, errors="coerce")

    if pd.isna(result):
        raise ValueError(f"Missing or invalid {field}.")

    result = pd.Timestamp(result)

    if result.tzinfo is not None:
        raise ValueError(
            f"{field} must use timezone-naive timestamps."
        )

    return result


def as_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    if pd.isna(value):
        return False

    return str(value).strip().lower() in {
        "true", "1", "yes"
    }


def as_float(value: Any) -> float:
    if value is None or pd.isna(value):
        return np.nan

    return float(value)


def safe_mean(values: list[float]) -> float:
    values = [
        float(x) for x in values
        if not pd.isna(x)
    ]

    return float(np.mean(values)) if values else np.nan


def safe_min(values: list[float]) -> float:
    values = [
        float(x) for x in values
        if not pd.isna(x)
    ]

    return float(min(values)) if values else np.nan


def safe_max(values: list[float]) -> float:
    values = [
        float(x) for x in values
        if not pd.isna(x)
    ]

    return float(max(values)) if values else np.nan


def haversine(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> float:

    lat1, lon1, lat2, lon2 = np.radians(
        [lat1, lon1, lat2, lon2]
    )

    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin((lon2 - lon1) / 2) ** 2
    )

    return float(
        2 * EARTH_RADIUS_KM
        * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    )


# ============================================================
# INFERENCE FEATURE BUILDER
# ============================================================

class InferenceFeatureBuilder:

    def __init__(self) -> None:

        print("Loading inference reference data...")

        self.orders = read_csv(
            RAW / "olist_orders_dataset.csv"
        )

        self.items = read_csv(
            RAW / "olist_order_items_dataset.csv"
        )

        self.products = read_csv(
            RAW / "olist_products_dataset.csv"
        )

        self.customers = read_csv(
            RAW / "olist_customers_dataset.csv"
        )

        self.sellers = read_csv(
            RAW / "olist_sellers_dataset.csv"
        )

        self.geo = read_csv(
            PROCESSED / "geolocation_reference.csv"
        )

        for frame, column in [
            (self.orders, "order_id"),
            (self.items, "order_id"),
            (self.items, "seller_id"),
            (self.items, "product_id"),
            (self.products, "product_id"),
            (self.customers, "customer_id"),
            (self.sellers, "seller_id"),
        ]:
            frame[column] = frame[column].astype("string")

        self._validate_lookup_tables()

        self.customer_lookup = (
            self.customers.set_index("customer_id").to_dict("index")
        )

        self.seller_lookup = (
            self.sellers.set_index("seller_id").to_dict("index")
        )

        self.product_lookup = (
            self.products.set_index("product_id").to_dict("index")
        )

        self.geo_lookup = self._make_geo_lookup()

        self.history_lookup = self._make_history_lookup()

        print(
            f"Loaded {len(self.geo_lookup):,} geographic references "
            f"and {len(self.history_lookup):,} seller histories."
        )

    # ========================================================
    # REFERENCE VALIDATION
    # ========================================================

    def _validate_lookup_tables(self) -> None:

        for frame, name, key in [
            (self.products, "products", "product_id"),
            (self.customers, "customers", "customer_id"),
            (self.sellers, "sellers", "seller_id"),
        ]:

            if (
                frame[key].isna().any()
                or frame[key].duplicated().any()
            ):
                raise ValueError(
                    f"{name} has null or duplicate {key} values."
                )

        required = {
            "_zip_prefix",
            "_geo_state",
            "reference_latitude",
            "reference_longitude",
            "dominant_coordinate_share",
            "reference_available",
        }

        missing = required - set(self.geo.columns)

        if missing:
            raise ValueError(
                f"Geolocation reference missing: {sorted(missing)}"
            )

        self.geo["_zip_prefix"] = (
            self.geo["_zip_prefix"]
            .astype("string")
            .str.zfill(5)
        )

        self.geo["_geo_state"] = (
            self.geo["_geo_state"]
            .astype("string")
            .str.upper()
        )

        if self.geo.duplicated(
            ["_zip_prefix", "_geo_state"]
        ).any():
            raise ValueError(
                "Duplicate geolocation reference keys."
            )

    def _make_geo_lookup(self) -> dict:

        result = {}

        for row in self.geo.to_dict("records"):

            key = (
                str(row["_zip_prefix"]),
                str(row["_geo_state"]),
            )

            result[key] = {
                "available": as_bool(
                    row["reference_available"]
                ),
                "lat": as_float(
                    row["reference_latitude"]
                ),
                "lon": as_float(
                    row["reference_longitude"]
                ),
                "share": as_float(
                    row["dominant_coordinate_share"]
                ),
            }

        return result

    # ========================================================
    # SELLER HISTORY INDEX
    # ========================================================

    def _make_history_lookup(self) -> dict:
        """
        Reconstruct the same eligible historical delivery events
        used by the training seller-history builder.
        """

        orders = self.orders.copy()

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

        delivered = orders.loc[
            orders["order_status"].eq("delivered")
        ].copy()

        purchase = delivered[date_columns[0]]
        approval = delivered[date_columns[1]]
        actual = delivered[date_columns[2]]
        estimated = delivered[date_columns[3]]

        valid = (
            purchase.notna()
            & actual.notna()
            & estimated.notna()
            & (purchase <= actual)
            & (approval.isna() | (approval <= actual))
            & (
                estimated.dt.normalize()
                >= purchase.dt.normalize()
            )
            & (
                approval.isna()
                | (
                    estimated.dt.normalize()
                    >= approval.dt.normalize()
                )
            )
        )

        events = delivered.loc[
            valid,
            [
                "order_id",
                date_columns[2],
                date_columns[3],
            ],
        ].copy()

        events["is_late"] = (
            events[date_columns[2]].dt.normalize()
            > events[date_columns[3]].dt.normalize()
        ).astype("int8")

        events = events[
            ["order_id", date_columns[2], "is_late"]
        ]

        pairs = self.items.loc[
            self.items["order_id"].isin(
                set(events["order_id"])
            ),
            ["order_id", "seller_id"],
        ].drop_duplicates()

        pairs = pairs.merge(
            events,
            on="order_id",
            how="inner",
            validate="many_to_one",
        )

        lookup = {}

        for seller, group in pairs.groupby(
            "seller_id",
            sort=False,
        ):

            group = group.sort_values(
                ["order_delivered_customer_date", "order_id"]
            ).reset_index(drop=True)

            times = group[
                "order_delivered_customer_date"
            ].to_numpy(dtype="datetime64[ns]")

            late = group["is_late"].to_numpy(dtype=np.int64)

            ids = (
                group["order_id"]
                .astype(str)
                .to_numpy()
            )

            lookup[str(seller)] = {
                "times": times,
                "late": late,
                "prefix": np.concatenate(
                    ([0], np.cumsum(late))
                ),
                "positions": {
                    oid: i for i, oid in enumerate(ids)
                },
            }

        return lookup

    # ========================================================
    # LOCATION RESOLUTION
    # ========================================================

    def _geo_for(
        self,
        prefix: Any,
        state: Any,
    ) -> dict:

        key = (
            zip_prefix(prefix),
            state_code(state),
        )

        if None in key or key not in self.geo_lookup:

            return {
                "available": False,
                "lat": np.nan,
                "lon": np.nan,
                "share": np.nan,
            }

        return self.geo_lookup[key]

    def _customer_postal(
        self,
        order: dict,
    ) -> tuple[Any, Any]:

        prefix = order.get("customer_zip_code_prefix")
        state = order.get("customer_state")

        if (
            prefix is not None
            and not pd.isna(prefix)
            and state is not None
            and not pd.isna(state)
        ):
            return prefix, state

        customer_id = order.get("customer_id")

        customer = (
            self.customer_lookup.get(str(customer_id))
            if customer_id is not None
            else None
        )

        if customer is None:
            raise ValueError(
                "Supply customer postal prefix/state or a known customer_id."
            )

        return (
            customer["customer_zip_code_prefix"],
            customer["customer_state"],
        )

    # ========================================================
    # ORDER ITEM PREPARATION
    # ========================================================

    def _prepare_items(
        self,
        items: list[dict],
    ) -> pd.DataFrame:

        if not items:
            raise ValueError(
                "At least one order item is required."
            )

        frame = pd.DataFrame(items).copy()

        required = {
            "product_id",
            "seller_id",
            "price",
            "freight_value",
        }

        missing = required - set(frame.columns)

        if missing:
            raise ValueError(
                f"Order items missing fields: {sorted(missing)}"
            )

        for column in ["product_id", "seller_id"]:

            frame[column] = frame[column].astype("string")

            if (
                frame[column].isna().any()
                or frame[column].str.strip().eq("").any()
            ):
                raise ValueError(
                    f"Order item {column} values must be present."
                )

        if "order_item_id" not in frame:
            frame["order_item_id"] = np.arange(
                1,
                len(frame) + 1,
            )

        if (
            frame["order_item_id"].isna().any()
            or frame["order_item_id"].duplicated().any()
        ):
            raise ValueError(
                "order_item_id values must be non-null and unique."
            )

        for column in ["price", "freight_value"]:

            frame[column] = pd.to_numeric(
                frame[column],
                errors="coerce",
            )

            if (
                frame[column].isna().any()
                or (frame[column] < 0).any()
            ):
                raise ValueError(
                    f"{column} must contain valid non-negative values."
                )

        # Resolve product attributes from the catalogue.
        for column in PRODUCT_FIELDS:

            values = []

            for _, row in frame.iterrows():

                product = self.product_lookup.get(
                    str(row["product_id"])
                )

                if product is None:
                    raise ValueError(
                        f"Unknown product_id {row['product_id']!r}."
                    )

                supplied = row.get(column)

                if (
                    supplied is not None
                    and not pd.isna(supplied)
                ):
                    values.append(supplied)
                else:
                    values.append(product.get(column))

            frame[column] = values

        for column in PRODUCT_FIELDS[1:]:

            frame[column] = pd.to_numeric(
                frame[column],
                errors="coerce",
            )

        # Resolve seller postal information.
        prefixes = []
        states = []

        for _, row in frame.iterrows():

            seller = self.seller_lookup.get(
                str(row["seller_id"])
            )

            prefix = row.get("seller_zip_code_prefix")
            state = row.get("seller_state")

            if seller is not None:

                if prefix is None or pd.isna(prefix):
                    prefix = seller["seller_zip_code_prefix"]

                if state is None or pd.isna(state):
                    state = seller["seller_state"]

            prefixes.append(prefix)
            states.append(state)

        frame["seller_zip_code_prefix"] = prefixes
        frame["seller_state"] = states

        return frame

    # ========================================================
    # 1. ORDER COMPOSITION FEATURES
    # ========================================================

    def _composition(
        self,
        items: pd.DataFrame,
    ) -> dict:

        n = len(items)

        price = items["price"]
        freight = items["freight_value"]

        weight = items["product_weight_g"].where(
            items["product_weight_g"].notna()
            & (items["product_weight_g"] >= 0)
        )

        dimensions = [
            "product_length_cm",
            "product_height_cm",
            "product_width_cm",
        ]

        valid_volume = (
            items[dimensions].notna().all(axis=1)
            & (items[dimensions] > 0).all(axis=1)
        )

        volume = pd.Series(
            np.nan,
            index=items.index,
            dtype=float,
        )

        volume.loc[valid_volume] = (
            items.loc[valid_volume, dimensions].prod(axis=1)
        )

        merchandise = float(price.sum())
        freight_total = float(freight.sum())

        return {
            "item_count": n,

            "distinct_product_count": int(
                items["product_id"].nunique()
            ),

            "distinct_seller_count": int(
                items["seller_id"].nunique()
            ),

            "total_merchandise_value": merchandise,
            "average_item_price": float(price.mean()),
            "median_item_price": float(price.median()),
            "maximum_item_price": float(price.max()),

            "total_freight_value": freight_total,
            "average_item_freight": float(freight.mean()),
            "maximum_item_freight": float(freight.max()),

            "product_category_count": int(
                items["product_category_name"].nunique()
            ),

            "missing_category_item_count": int(
                items["product_category_name"].isna().sum()
            ),

            "freight_to_merchandise_ratio": (
                freight_total / merchandise
                if merchandise
                else np.nan
            ),

            "weight_known_item_count": int(weight.count()),

            "observed_product_weight_total_g": (
                float(weight.sum(min_count=1))
                if weight.notna().any()
                else np.nan
            ),

            "average_observed_product_weight_g": safe_mean(
                weight.dropna().tolist()
            ),

            "maximum_observed_product_weight_g": safe_max(
                weight.dropna().tolist()
            ),

            "volume_known_item_count": int(volume.count()),

            "observed_product_volume_total_cm3": (
                float(volume.sum(min_count=1))
                if volume.notna().any()
                else np.nan
            ),

            "average_observed_product_volume_cm3": safe_mean(
                volume.dropna().tolist()
            ),

            "maximum_observed_product_volume_cm3": safe_max(
                volume.dropna().tolist()
            ),

            "product_weight_coverage": float(
                weight.count() / n
            ),

            "product_volume_coverage": float(
                volume.count() / n
            ),

            "all_product_weights_available": bool(
                weight.count() == n
            ),

            "all_product_volumes_available": bool(
                volume.count() == n
            ),
        }

    # ========================================================
    # 2. GEOGRAPHIC FEATURES
    # ========================================================

    def _geography(
        self,
        customer_prefix: Any,
        customer_state: Any,
        items: pd.DataFrame,
    ) -> dict:

        customer = self._geo_for(
            customer_prefix,
            customer_state,
        )

        customer_ok = bool(customer["available"])

        sellers = items.drop_duplicates("seller_id")

        seller_ok = []
        distances = []

        for _, row in sellers.iterrows():

            geo = self._geo_for(
                row["seller_zip_code_prefix"],
                row["seller_state"],
            )

            available = bool(geo["available"])
            seller_ok.append(available)

            if (
                customer_ok
                and available
                and np.isfinite([
                    customer["lat"],
                    customer["lon"],
                    geo["lat"],
                    geo["lon"],
                ]).all()
            ):

                distances.append(
                    haversine(
                        geo["lat"],
                        geo["lon"],
                        customer["lat"],
                        customer["lon"],
                    )
                )

            else:
                distances.append(np.nan)

        seller_count = len(sellers)
        geo_count = int(sum(seller_ok))
        distance_count = int(np.isfinite(distances).sum())

        missing_count = seller_count - geo_count

        all_available = bool(
            customer_ok
            and seller_count > 0
            and missing_count == 0
            and distance_count == seller_count
        )

        valid = (
            np.asarray(distances, dtype=float)
            if all_available
            else np.array([], dtype=float)
        )

        return {
            "customer_geo_available": customer_ok,

            "customer_reference_dominant_share": (
                customer["share"]
            ),

            "seller_geo_available_count": geo_count,
            "seller_distance_available_count": distance_count,

            "seller_to_customer_distance_min_km": (
                float(valid.min())
                if len(valid)
                else np.nan
            ),

            "seller_to_customer_distance_mean_km": (
                float(valid.mean())
                if len(valid)
                else np.nan
            ),

            "seller_to_customer_distance_max_km": (
                float(valid.max())
                if len(valid)
                else np.nan
            ),

            "seller_geo_missing_count": missing_count,
            "all_seller_locations_available": all_available,
        }

    # ========================================================
    # 3. HISTORICAL SELLER FEATURES
    # ========================================================

    def _seller_stats(
        self,
        seller_id: str,
        approval: pd.Timestamp,
        order_id: str,
    ) -> dict:

        history = self.history_lookup.get(seller_id)

        if history is None:

            return {
                "n": 0,
                "late": 0,
                "rate": np.nan,
                "n90": 0,
                "late90": 0,
                "rate90": np.nan,
            }

        times = history["times"]
        late = history["late"]
        prefix = history["prefix"]

        approval_np = np.datetime64(
            approval.to_datetime64()
        )

        upper = int(
            np.searchsorted(
                times,
                approval_np,
                side="right",
            )
        )

        # Explicitly exclude this current order, if present.
        own = history["positions"].get(order_id, -1)

        own_before = own >= 0 and own < upper
        own_late = int(late[own]) if own_before else 0

        count = upper - int(own_before)

        late_count = int(
            prefix[upper] - own_late
        )

        window_start = np.datetime64(
            (
                approval - pd.Timedelta(days=90)
            ).to_datetime64()
        )

        lower = int(
            np.searchsorted(
                times,
                window_start,
                side="left",
            )
        )

        own_90 = own_before and own >= lower

        own_late_90 = (
            int(late[own])
            if own_90
            else 0
        )

        count_90 = (
            upper - lower - int(own_90)
        )

        late_count_90 = int(
            prefix[upper]
            - prefix[lower]
            - own_late_90
        )

        return {
            "n": count,
            "late": late_count,
            "rate": (
                late_count / count
                if count
                else np.nan
            ),
            "n90": count_90,
            "late90": late_count_90,
            "rate90": (
                late_count_90 / count_90
                if count_90
                else np.nan
            ),
        }

    def _seller_history(
        self,
        items: pd.DataFrame,
        approval: pd.Timestamp,
        order_id: str,
    ) -> dict:

        sellers = (
            items["seller_id"]
            .drop_duplicates()
            .astype(str)
            .tolist()
        )

        stats = [
            self._seller_stats(
                seller,
                approval,
                order_id,
            )
            for seller in sellers
        ]

        counts = [x["n"] for x in stats]
        late = [x["late"] for x in stats]
        rates = [x["rate"] for x in stats]

        counts_90 = [x["n90"] for x in stats]
        late_90 = [x["late90"] for x in stats]
        rates_90 = [x["rate90"] for x in stats]

        total = sum(counts)
        total_late = sum(late)

        total_90 = sum(counts_90)
        total_late_90 = sum(late_90)

        available = sum(x > 0 for x in counts)
        available_90 = sum(x > 0 for x in counts_90)

        count = len(sellers)

        return {
            "seller_count": count,

            "seller_history_available_seller_count": available,

            "seller_history_sellers_with_5plus_orders": sum(
                x >= 5 for x in counts
            ),

            "seller_history_sellers_with_10plus_orders": sum(
                x >= 10 for x in counts
            ),

            "seller_history_completed_orders_min": min(counts),
            "seller_history_completed_orders_mean": float(
                np.mean(counts)
            ),
            "seller_history_completed_orders_max": max(counts),
            "seller_history_completed_orders_total": total,

            "seller_history_late_orders_total": total_late,

            "seller_history_late_rate_mean": safe_mean(rates),
            "seller_history_late_rate_min": safe_min(rates),
            "seller_history_late_rate_max": safe_max(rates),

            "seller_history_90d_available_seller_count": available_90,

            "seller_history_90d_completed_orders_min": min(counts_90),
            "seller_history_90d_completed_orders_mean": float(
                np.mean(counts_90)
            ),
            "seller_history_90d_completed_orders_max": max(counts_90),
            "seller_history_90d_completed_orders_total": total_90,

            "seller_history_90d_late_orders_total": total_late_90,

            "seller_history_90d_late_rate_mean": safe_mean(rates_90),
            "seller_history_90d_late_rate_min": safe_min(rates_90),
            "seller_history_90d_late_rate_max": safe_max(rates_90),

            "seller_history_missing_seller_count": (
                count - available
            ),

            "seller_history_coverage": (
                available / count
            ),

            "seller_history_all_sellers_available": (
                available == count
            ),

            "seller_history_90d_missing_seller_count": (
                count - available_90
            ),

            "seller_history_90d_coverage": (
                available_90 / count
            ),

            "seller_history_90d_all_sellers_available": (
                available_90 == count
            ),

            "seller_history_late_rate_weighted": (
                total_late / total
                if total
                else np.nan
            ),

            "seller_history_90d_late_rate_weighted": (
                total_late_90 / total_90
                if total_90
                else np.nan
            ),
        }

    # ========================================================
    # 4. BUILD EXACT 76-FEATURE ROW
    # ========================================================

    def build_feature_frame(
        self,
        order: dict[str, Any],
        items: list[dict[str, Any]],
    ) -> pd.DataFrame:
        """Generate exactly one model-compatible predictor row."""

        purchase = as_time(
            order.get("order_purchase_timestamp"),
            "order_purchase_timestamp",
        )

        approval = as_time(
            order.get("order_approved_at"),
            "order_approved_at",
        )

        estimated = as_time(
            order.get("order_estimated_delivery_date"),
            "order_estimated_delivery_date",
        )

        if purchase > approval:
            raise ValueError(
                "Purchase timestamp cannot be after approval."
            )

        if estimated.normalize() < approval.normalize():
            raise ValueError(
                "Estimated delivery date cannot precede approval."
            )

        order_id = str(
            order.get("order_id") or "__new_order__"
        )

        customer_prefix, customer_state = (
            self._customer_postal(order)
        )

        item_frame = self._prepare_items(items)

        values = {}

        values.update(
            self._composition(item_frame)
        )

        values.update(
            self._geography(
                customer_prefix,
                customer_state,
                item_frame,
            )
        )

        values.update(
            self._seller_history(
                item_frame,
                approval,
                order_id,
            )
        )

        purchase_day = purchase.day_of_week
        approval_day = approval.day_of_week

        values.update({
            "purchase_year": purchase.year,
            "purchase_month": purchase.month,
            "purchase_day_of_week": purchase_day,
            "purchase_hour": purchase.hour,
            "purchase_is_weekend": purchase_day >= 5,

            "approval_year": approval.year,
            "approval_month": approval.month,
            "approval_day_of_week": approval_day,
            "approval_hour": approval.hour,
            "approval_is_weekend": approval_day >= 5,

            "purchase_to_approval_hours": (
                (approval - purchase).total_seconds() / 3600
            ),

            "estimated_lead_days_from_purchase": (
                estimated.normalize() - purchase.normalize()
            ).days,

            "estimated_lead_days_from_approval": (
                estimated.normalize() - approval.normalize()
            ).days,
        })

        missing = (
            set(FEATURE_COLUMNS) - set(values)
        )

        unexpected = (
            set(values) - set(FEATURE_COLUMNS)
        )

        if missing or unexpected:
            raise ValueError(
                f"Feature schema mismatch. "
                f"Missing={sorted(missing)}; "
                f"unexpected={sorted(unexpected)}"
            )

        frame = pd.DataFrame(
            [[values[column] for column in FEATURE_COLUMNS]],
            columns=FEATURE_COLUMNS,
        )

        numeric_values = frame.to_numpy(
            dtype=float,
            na_value=np.nan,
        )

        if np.isinf(numeric_values).any():
            raise ValueError(
                "Infinite inference feature values found."
            )

        return frame

    # ========================================================
    # 5. MULTI-CASE HISTORICAL PARITY TEST
    # ========================================================

    def run_historical_parity_check(self) -> None:
        """
        Compare inference features against historical training rows.

        Tests a random sample and representative edge cases.
        """

        master = read_csv(
            PROCESSED / "shipsure_master_dataset.csv"
        )

        master["order_id"] = (
            master["order_id"].astype("string")
        )

        if master["order_id"].duplicated().any():
            raise ValueError(
                "Duplicate order IDs in master dataset."
            )

        artifact = joblib.load(MODEL_FILE)

        if artifact["feature_columns"] != FEATURE_COLUMNS:
            raise ValueError(
                "Inference schema differs from packaged model schema."
            )

        # ----------------------------------------------------
        # SELECT REPRESENTATIVE HISTORICAL ORDERS
        # ----------------------------------------------------

        selected_ids = set()

        # General random sample.
        random_sample = master.sample(
            n=min(20, len(master)),
            random_state=42,
        )

        selected_ids.update(
            random_sample["order_id"]
        )

        # Additional samples from important edge cases.
        groups = [
            (
                "Single-seller orders",
                master["seller_count"] == 1,
            ),
            (
                "Multi-seller orders",
                master["seller_count"] > 1,
            ),
            (
                "Incomplete geographic coverage",
                ~master[
                    "all_seller_locations_available"
                ].astype(bool),
            ),
            (
                "Incomplete seller history",
                ~master[
                    "seller_history_all_sellers_available"
                ].astype(bool),
            ),
            (
                "Incomplete physical product data",
                (
                    ~master[
                        "all_product_weights_available"
                    ].astype(bool)
                    |
                    ~master[
                        "all_product_volumes_available"
                    ].astype(bool)
                ),
            ),
            (
                "Incomplete 90-day seller history",
                ~master[
                    "seller_history_90d_all_sellers_available"
                ].astype(bool),
            ),
        ]

        for index, (label, mask) in enumerate(groups):

            eligible = master.loc[mask]

            if eligible.empty:
                continue

            sample = eligible.sample(
                n=min(5, len(eligible)),
                random_state=100 + index,
            )

            selected_ids.update(
                sample["order_id"]
            )

        sample_data = master.loc[
            master["order_id"].isin(selected_ids)
        ].copy()

        # ----------------------------------------------------
        # REBUILD AND COMPARE EACH ORDER
        # ----------------------------------------------------

        mismatches = []
        checked = 0

        for _, expected in sample_data.iterrows():

            order_id = str(expected["order_id"])

            raw_order = self.orders.loc[
                self.orders["order_id"].astype(str) == order_id
            ]

            raw_items = self.items.loc[
                self.items["order_id"].astype(str) == order_id
            ]

            if len(raw_order) != 1 or raw_items.empty:

                mismatches.append(
                    (order_id, "Missing raw source records")
                )

                continue

            raw_order = raw_order.iloc[0]

            payload = {
                "order_id": order_id,
                "customer_id": str(raw_order["customer_id"]),

                "order_purchase_timestamp": (
                    raw_order["order_purchase_timestamp"]
                ),

                "order_approved_at": (
                    raw_order["order_approved_at"]
                ),

                "order_estimated_delivery_date": (
                    raw_order["order_estimated_delivery_date"]
                ),
            }

            actual = self.build_feature_frame(
                payload,
                raw_items.to_dict("records"),
            ).iloc[0]

            checked += 1

            for column in FEATURE_COLUMNS:

                expected_value = pd.to_numeric(
                    pd.Series([expected[column]]),
                    errors="coerce",
                ).iloc[0]

                actual_value = pd.to_numeric(
                    pd.Series([actual[column]]),
                    errors="coerce",
                ).iloc[0]

                if (
                    pd.isna(expected_value)
                    and pd.isna(actual_value)
                ):
                    continue

                if (
                    pd.isna(expected_value)
                    != pd.isna(actual_value)
                ):

                    mismatches.append(
                        (
                            order_id,
                            column,
                            expected_value,
                            actual_value,
                        )
                    )

                    continue

                if not np.isclose(
                    float(expected_value),
                    float(actual_value),
                    rtol=1e-8,
                    atol=1e-8,
                ):

                    mismatches.append(
                        (
                            order_id,
                            column,
                            expected_value,
                            actual_value,
                        )
                    )

        # ----------------------------------------------------
        # REPORT
        # ----------------------------------------------------

        print("\n" + "=" * 75)
        print("SHIPSURE - MULTI-CASE INFERENCE FEATURE PARITY")
        print("=" * 75)

        print(
            f"\nHistorical orders selected: {len(selected_ids)}"
        )

        print(
            f"Historical orders checked:  {checked}"
        )

        print(
            f"Features per order:          {len(FEATURE_COLUMNS)}"
        )

        print(
            f"Total feature mismatches:    {len(mismatches)}"
        )

        if mismatches:

            print("\nFirst 30 mismatches:")

            for mismatch in mismatches[:30]:
                print(mismatch)

            raise AssertionError(
                "Multi-case inference parity failed."
            )

        print(
            f"\nPASS  All {checked} historical orders "
            f"matched across all 76 features."
        )


# ============================================================
# EXECUTION
# ============================================================

def main() -> None:

    builder = InferenceFeatureBuilder()

    builder.run_historical_parity_check()


if __name__ == "__main__":
    main()