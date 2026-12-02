
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from fastapi import APIRouter, HTTPException, Query, Request


router = APIRouter(
    prefix="/reference",
    tags=["Reference data"],
)

SAMPLE_ORDER_ID = "eea15eff73fcb780a208b80fff38e457"


def _text_column(frame: pd.DataFrame, column: str) -> pd.Series:
    return (
        frame[column]
        .astype("string")
        .fillna("")
        .str.strip()
    )


def _format_number(value: Any, suffix: str = "") -> str | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    if not np.isfinite(number) or number <= 0:
        return None

    formatted = (
        str(int(number))
        if number.is_integer()
        else f"{number:.1f}"
    )

    return f"{formatted}{suffix}"


def _make_index(
    ids: pd.Series,
    labels: pd.Series,
    details: pd.Series,
    search_text: pd.Series,
) -> pd.DataFrame:
    return pd.DataFrame({
        "id": ids.astype(str),
        "label": labels.astype(str),
        "detail": details.astype(str),
        "_search_text": search_text.astype(str).str.casefold(),
    })


def build_reference_data(builder: Any) -> dict:
    """
    Prepare compact reference indexes and product-seller relationships.

    The returned object is created once during FastAPI startup.
    """

    # --------------------------------------------------------
    # CUSTOMERS
    # --------------------------------------------------------

    customers = builder.customers

    customer_id = _text_column(customers, "customer_id")
    customer_city = _text_column(customers, "customer_city")
    customer_state = _text_column(customers, "customer_state")
    customer_zip = _text_column(
        customers,
        "customer_zip_code_prefix",
    )

    customer_labels = (
        customer_city.str.title()
        + ", "
        + customer_state
    )

    customer_details = (
        "Customer ID: "
        + customer_id
        + " · Postal prefix: "
        + customer_zip
    )

    customer_search = (
        customer_id
        + " "
        + customer_city
        + " "
        + customer_state
        + " "
        + customer_zip
    )

    # --------------------------------------------------------
    # PRODUCTS
    # --------------------------------------------------------

    products = builder.products

    product_id = _text_column(products, "product_id")
    category = _text_column(
        products,
        "product_category_name",
    )

    category_label = (
        category
        .str.replace("_", " ", regex=False)
        .str.title()
        .where(category.ne(""), "Uncategorized product")
    )

    product_details = []

    for row in products.to_dict("records"):
        product_code = str(row["product_id"])

        weight = _format_number(
            row.get("product_weight_g"),
            " g",
        )

        length = _format_number(
            row.get("product_length_cm"),
            "",
        )

        height = _format_number(
            row.get("product_height_cm"),
            "",
        )

        width = _format_number(
            row.get("product_width_cm"),
            "",
        )

        details = [f"Product ID: {product_code}"]

        if weight:
            details.append(f"Weight: {weight}")

        if length and height and width:
            details.append(
                f"Dimensions: {length} × {height} × {width} cm"
            )

        product_details.append(" · ".join(details))

    product_search = product_id + " " + category

    # --------------------------------------------------------
    # SELLERS
    # --------------------------------------------------------

    sellers = builder.sellers

    seller_id = _text_column(sellers, "seller_id")
    seller_city = _text_column(sellers, "seller_city")
    seller_state = _text_column(sellers, "seller_state")
    seller_zip = _text_column(
        sellers,
        "seller_zip_code_prefix",
    )

    seller_labels = (
        seller_city.str.title()
        + ", "
        + seller_state
    )

    seller_details = (
        "Seller ID: "
        + seller_id
        + " · Postal prefix: "
        + seller_zip
    )

    seller_search = (
        seller_id
        + " "
        + seller_city
        + " "
        + seller_state
        + " "
        + seller_zip
    )

    # --------------------------------------------------------
    # PRODUCT-SELLER RELATIONSHIPS
    # --------------------------------------------------------

    relationships = (
        builder.items[
            ["product_id", "seller_id"]
        ]
        .dropna()
        .drop_duplicates()
    )

    seller_ids_by_product: dict[str, set[str]] = {}

    for product, group in relationships.groupby(
        "product_id",
        sort=False,
    ):
        seller_ids_by_product[str(product)] = set(
            group["seller_id"].astype(str)
        )

    indexes = {
        "customers": _make_index(
            customer_id,
            customer_labels,
            customer_details,
            customer_search,
        ),
        "products": _make_index(
            product_id,
            category_label,
            pd.Series(product_details),
            product_search,
        ),
        "sellers": _make_index(
            seller_id,
            seller_labels,
            seller_details,
            seller_search,
        ),
    }

    return {
        "indexes": indexes,
        "seller_ids_by_product": seller_ids_by_product,
        "products_by_id": indexes["products"].set_index("id").to_dict("index"),
        "sellers_by_id": indexes["sellers"].set_index("id").to_dict("index"),
        "customers_by_id": indexes["customers"].set_index("id").to_dict("index"),
    }


def is_valid_product_seller(
    reference_data: dict | None,
    product_id: str,
    seller_id: str,
) -> bool:
    if not reference_data:
        return False

    seller_ids = reference_data["seller_ids_by_product"].get(
        product_id,
        set(),
    )

    return seller_id in seller_ids


def _search(
    request: Request,
    reference_type: str,
    query: str,
    limit: int,
    product_id: str | None = None,
) -> list[dict[str, str]]:
    reference_data = getattr(
        request.app.state,
        "reference_data",
        None,
    )

    if not reference_data:
        raise HTTPException(
            status_code=503,
            detail="Reference data is unavailable.",
        )

    index = reference_data["indexes"][reference_type]

    search_term = query.strip().casefold()

    matches = index.loc[
        index["_search_text"].str.contains(
            search_term,
            regex=False,
            na=False,
        )
    ].copy()

    if reference_type == "sellers" and product_id:
        valid_sellers = reference_data[
            "seller_ids_by_product"
        ].get(product_id)

        if valid_sellers is None:
            raise HTTPException(
                status_code=404,
                detail="Product reference was not found.",
            )

        matches = matches.loc[
            matches["id"].isin(valid_sellers)
        ]

    if matches.empty:
        return []

    id_starts = (
        matches["id"]
        .str.casefold()
        .str.startswith(search_term)
    )

    label_starts = (
        matches["label"]
        .str.casefold()
        .str.startswith(search_term)
    )

    matches["_rank"] = np.where(
        id_starts,
        0,
        np.where(label_starts, 1, 2),
    )

    matches = matches.sort_values(
        ["_rank", "label", "id"],
        kind="stable",
    ).head(limit)

    return matches[
        ["id", "label", "detail"]
    ].to_dict(orient="records")


@router.get("/customers")
def search_customers(
    request: Request,
    q: str = Query(min_length=2, max_length=100),
    limit: int = Query(default=10, ge=1, le=20),
):
    return _search(
        request,
        "customers",
        q,
        limit,
    )


@router.get("/products")
def search_products(
    request: Request,
    q: str = Query(min_length=2, max_length=100),
    limit: int = Query(default=10, ge=1, le=20),
):
    return _search(
        request,
        "products",
        q,
        limit,
    )


@router.get("/sellers")
def search_sellers(
    request: Request,
    q: str = Query(min_length=2, max_length=100),
    product_id: str | None = Query(default=None, max_length=100),
    limit: int = Query(default=10, ge=1, le=20),
):
    return _search(
        request,
        "sellers",
        q,
        limit,
        product_id,
    )


# ============================================================
# SAMPLE HISTORICAL ORDER
# ============================================================

@router.get("/sample-order")
def get_sample_order(request: Request):
    """
    Return a genuine historical order for the frontend demonstration.

    This is the same Olist order previously validated through the
    FastAPI and ASP.NET prediction flows.
    """

    builder = getattr(
        request.app.state,
        "feature_builder",
        None,
    )

    reference_data = getattr(
        request.app.state,
        "reference_data",
        None,
    )

    if builder is None or reference_data is None:
        raise HTTPException(
            status_code=503,
            detail="Reference data is unavailable.",
        )

    raw_order = builder.orders.loc[
        builder.orders["order_id"].astype(str)
        == SAMPLE_ORDER_ID
    ]

    raw_items = builder.items.loc[
        builder.items["order_id"].astype(str)
        == SAMPLE_ORDER_ID
    ].sort_values("order_item_id")

    if len(raw_order) != 1 or raw_items.empty:
        raise HTTPException(
            status_code=404,
            detail="The configured sample order was not found.",
        )

    order = raw_order.iloc[0]
    customer_id = str(order["customer_id"])

    customer = reference_data["customers_by_id"].get(
        customer_id
    )

    if customer is None:
        raise HTTPException(
            status_code=500,
            detail="Sample customer reference is unavailable.",
        )

    items = []

    for _, row in raw_items.iterrows():
        product_id = str(row["product_id"])
        seller_id = str(row["seller_id"])

        product = reference_data["products_by_id"].get(
            product_id
        )

        seller = reference_data["sellers_by_id"].get(
            seller_id
        )

        if product is None or seller is None:
            raise HTTPException(
                status_code=500,
                detail="Sample item reference data is unavailable.",
            )

        items.append({
            "order_item_id": int(row["order_item_id"]),
            "product": {
                "id": product_id,
                "label": product["label"],
                "detail": product["detail"],
            },
            "seller": {
                "id": seller_id,
                "label": seller["label"],
                "detail": seller["detail"],
            },
            "price": float(row["price"]),
            "freight_value": float(row["freight_value"]),
        })

    purchase = pd.Timestamp(
        order["order_purchase_timestamp"]
    )

    approval = pd.Timestamp(
        order["order_approved_at"]
    )

    estimated = pd.Timestamp(
        order["order_estimated_delivery_date"]
    )

    return {
        "sample_label": "Previously validated historical Olist order",
        "order": {
            "order_id": SAMPLE_ORDER_ID,
            "customer_id": customer_id,
            "order_purchase_timestamp": purchase.strftime(
                "%Y-%m-%dT%H:%M"
            ),
            "order_approved_at": approval.strftime(
                "%Y-%m-%dT%H:%M"
            ),
            "order_estimated_delivery_date": estimated.strftime(
                "%Y-%m-%d"
            ),
        },
        "customer": {
            "id": customer_id,
            "label": customer["label"],
            "detail": customer["detail"],
        },
        "items": items,
    }
