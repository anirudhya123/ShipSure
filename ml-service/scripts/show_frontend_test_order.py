
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

ORDER_ID = "eea15eff73fcb780a208b80fff38e457"

orders = pd.read_csv(RAW / "olist_orders_dataset.csv")
items = pd.read_csv(RAW / "olist_order_items_dataset.csv")

order = orders.loc[orders["order_id"] == ORDER_ID]

order_items = items.loc[
    items["order_id"] == ORDER_ID
].sort_values("order_item_id")

if len(order) != 1 or order_items.empty:
    raise ValueError("Historical test order or its items were not found.")

order = order.iloc[0]

payload = {
    "order_reference": ORDER_ID,
    "customer_id": str(order["customer_id"]),
    "purchase_timestamp": pd.Timestamp(
        order["order_purchase_timestamp"]
    ).strftime("%Y-%m-%dT%H:%M"),
    "approval_timestamp": pd.Timestamp(
        order["order_approved_at"]
    ).strftime("%Y-%m-%dT%H:%M"),
    "estimated_delivery_date": pd.Timestamp(
        order["order_estimated_delivery_date"]
    ).strftime("%Y-%m-%d"),
    "items": [
        {
            "product_id": str(row["product_id"]),
            "seller_id": str(row["seller_id"]),
            "price": float(row["price"]),
            "freight_value": float(row["freight_value"]),
        }
        for _, row in order_items.iterrows()
    ],
}

print("=" * 70)
print("SHIPSURE - FRONTEND TEST ORDER")
print("=" * 70)
print(json.dumps(payload, indent=4))
