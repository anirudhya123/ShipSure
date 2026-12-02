
from __future__ import annotations

import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd

import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml-service"))

from app.inference_features import InferenceFeatureBuilder


API_BASE = "http://127.0.0.1:5001/api/predictions"
MASTER_PATH = ROOT / "data" / "processed" / "shipsure_master_dataset.csv"


def send_request(url: str, method: str = "GET", payload: dict | None = None):
    data = None

    headers = {}

    if payload is not None:
        data = json.dumps(payload, allow_nan=False).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = Request(
        url,
        data=data,
        headers=headers,
        method=method,
    )

    try:
        with urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))

    except HTTPError as exc:
        print(f"\nHTTP error: {exc.code}")
        print(exc.read().decode("utf-8"))
        raise

    except URLError as exc:
        raise RuntimeError(
            f"Could not connect to {url}: {exc.reason}"
        ) from exc


def main() -> None:
    print("=" * 75)
    print("SHIPSURE - ASP.NET ORDER INTEGRATION TEST")
    print("=" * 75)

    print("\nLoading a real historical Olist order...")

    builder = InferenceFeatureBuilder()

    master = pd.read_csv(MASTER_PATH, usecols=["order_id"])
    sample = master.sample(n=1, random_state=42).iloc[0]

    order_id = str(sample["order_id"])

    raw_order = builder.orders.loc[
        builder.orders["order_id"].astype(str) == order_id
    ]

    raw_items = builder.items.loc[
        builder.items["order_id"].astype(str) == order_id
    ]

    if len(raw_order) != 1 or raw_items.empty:
        raise ValueError("Could not retrieve the selected historical order.")

    raw_order = raw_order.iloc[0]

    order_payload = {
        "order_id": order_id,
        "customer_id": str(raw_order["customer_id"]),
        "order_purchase_timestamp": str(
            raw_order["order_purchase_timestamp"]
        ),
        "order_approved_at": str(
            raw_order["order_approved_at"]
        ),
        "order_estimated_delivery_date": str(
            raw_order["order_estimated_delivery_date"]
        ),
    }

    items_payload = []

    for _, item in raw_items.iterrows():
        items_payload.append({
            "order_item_id": int(item["order_item_id"]),
            "product_id": str(item["product_id"]),
            "seller_id": str(item["seller_id"]),
            "price": float(item["price"]),
            "freight_value": float(item["freight_value"]),
        })

    payload = {
        "order": order_payload,
        "items": items_payload,
    }

    print(f"Historical order ID: {order_id}")
    print(f"Order item count:    {len(items_payload)}")

    print("\nSending order to ASP.NET Core...")

    result = send_request(
        f"{API_BASE}/order",
        method="POST",
        payload=payload,
    )

    print("\nASP.NET prediction response:")
    print(json.dumps(result, indent=4))

    prediction_id = result.get("predictionId")

    if not prediction_id:
        raise AssertionError(
            "ASP.NET response did not contain a prediction ID."
        )

    if result.get("orderReference") != order_id:
        raise AssertionError(
            "Returned order reference does not match the submitted order."
        )

    print("\nVerifying the saved prediction...")

    saved_record = send_request(
        f"{API_BASE}/{prediction_id}"
    )

    print("\nRetrieved database record:")
    print(json.dumps(saved_record, indent=4))

    if saved_record.get("predictionId") != prediction_id:
        raise AssertionError(
            "Retrieved prediction ID does not match."
        )

    if saved_record.get("orderReference") != order_id:
        raise AssertionError(
            "Saved order reference does not match."
        )

    if saved_record.get("modelVersion") != result.get("modelVersion"):
        raise AssertionError(
            "Saved model version does not match."
        )

    print("\n" + "=" * 75)
    print("PASS - ASP.NET ORDER INTEGRATION")
    print("=" * 75)
    print("Order accepted by ASP.NET:       PASS")
    print("Forwarded to FastAPI:             PASS")
    print("Prediction returned:              PASS")
    print("Prediction saved to database:     PASS")
    print("Saved record retrieved by ID:     PASS")


if __name__ == "__main__":
    main()
