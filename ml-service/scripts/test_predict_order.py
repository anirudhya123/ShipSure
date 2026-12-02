
from __future__ import annotations

import json
import sys

from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import joblib
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "ml-service"))

from app.inference_features import (
    InferenceFeatureBuilder,
    FEATURE_COLUMNS,
)

MODEL_PATH = (
    ROOT
    / "ml-service"
    / "models"
    / "shipsure_delivery_risk_v1.joblib"
)

MASTER_PATH = (
    ROOT
    / "data"
    / "processed"
    / "shipsure_master_dataset.csv"
)

API_URL = "http://127.0.0.1:8001/predict-order"


# ============================================================
# TEST
# ============================================================

def main() -> None:

    print("=" * 75)
    print("SHIPSURE - ORDER-LEVEL API INTEGRATION TEST")
    print("=" * 75)

    print("\nInitializing local feature builder...")

    builder = InferenceFeatureBuilder()

    master = pd.read_csv(
        MASTER_PATH,
        usecols=["order_id"],
    )

    sample = master.sample(
        n=1,
        random_state=42,
    ).iloc[0]

    order_id = str(sample["order_id"])

    raw_order = builder.orders.loc[
        builder.orders["order_id"].astype(str) == order_id
    ]

    raw_items = builder.items.loc[
        builder.items["order_id"].astype(str) == order_id
    ]

    if len(raw_order) != 1 or raw_items.empty:
        raise ValueError(
            "Could not retrieve the selected historical order."
        )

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

    print(f"\nHistorical order ID: {order_id}")
    print(f"Order item count:    {len(items_payload)}")

    # --------------------------------------------------------
    # LOCAL FEATURE GENERATION AND EXPECTED PREDICTION
    # --------------------------------------------------------

    feature_frame = builder.build_feature_frame(
        order=order_payload,
        items=items_payload,
    )

    artifact = joblib.load(MODEL_PATH)

    if list(feature_frame.columns) != artifact["feature_columns"]:
        raise ValueError(
            "Generated features do not match packaged model schema."
        )

    local_probability = float(
        artifact["estimator"].predict_proba(feature_frame)[0][1]
    )

    threshold = float(artifact["threshold"])

    local_risk = (
        "HIGH"
        if local_probability >= threshold
        else "LOW"
    )

    # --------------------------------------------------------
    # CALL FASTAPI
    # --------------------------------------------------------

    payload = {
        "order": order_payload,
        "items": items_payload,
    }

    request = Request(
        API_URL,
        data=json.dumps(
            payload,
            allow_nan=False,
        ).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
        },
        method="POST",
    )

    print("\nSending order to FastAPI...")

    try:

        with urlopen(request, timeout=30) as response:
            api_result = json.loads(
                response.read().decode("utf-8")
            )

    except HTTPError as exc:

        print(f"\nAPI HTTP error: {exc.code}")
        print(exc.read().decode("utf-8"))
        raise

    except URLError as exc:

        raise RuntimeError(
            f"Could not connect to FastAPI: {exc.reason}"
        ) from exc

    # --------------------------------------------------------
    # VALIDATE RESPONSE
    # --------------------------------------------------------

    api_probability = float(
        api_result["late_delivery_probability"]
    )

    api_risk = api_result["risk_level"]

    print("\n" + "-" * 75)
    print("LOCAL MODEL PREDICTION")
    print("-" * 75)

    print(f"Late probability: {local_probability:.6f}")
    print(f"Risk threshold:   {threshold:.6f}")
    print(f"Risk level:       {local_risk}")

    print("\n" + "-" * 75)
    print("FASTAPI RESPONSE")
    print("-" * 75)

    print(json.dumps(api_result, indent=4))

    print("\n" + "-" * 75)
    print("VALIDATION")
    print("-" * 75)

    probability_matches = (
        round(local_probability, 6)
        == api_result["late_delivery_probability"]
    )

    risk_matches = local_risk == api_risk

    version_matches = (
        api_result["model_version"]
        == artifact["artifact_version"]
    )

    print(
        f"Probability matches: {probability_matches}"
    )

    print(
        f"Risk classification matches: {risk_matches}"
    )

    print(
        f"Model version matches: {version_matches}"
    )

    if not all([
        probability_matches,
        risk_matches,
        version_matches,
    ]):
        raise AssertionError(
            "Order-level API integration validation failed."
        )

    print("\nPASS  Order-level FastAPI prediction validated.")


if __name__ == "__main__":
    main()
