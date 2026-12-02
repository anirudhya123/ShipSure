import json
import urllib.error
import urllib.request
from pathlib import Path

import joblib
import pandas as pd


# ---------------------------------------------------------
# 1. Configure project paths and API endpoint
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "ml-service"
    / "models"
    / "shipsure_delivery_risk_v1.joblib"
)

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "shipsure_master_dataset.csv"
)

API_URL = "http://127.0.0.1:5001/api/predictions"


# ---------------------------------------------------------
# 2. Load model artifact and feature schema
# ---------------------------------------------------------

print("=" * 75)
print("SHIPSURE - ASP.NET CORE INTEGRATION TEST")
print("=" * 75)

print("\nLoading model artifact...")

artifact = joblib.load(MODEL_PATH)
feature_columns = artifact["feature_columns"]

print(f"Model version: {artifact['artifact_version']}")
print(f"Expected features: {len(feature_columns)}")


# ---------------------------------------------------------
# 3. Load one record using the trained feature schema
# ---------------------------------------------------------

print("\nLoading one record from the master dataset...")

df = pd.read_csv(
    DATASET_PATH,
    usecols=feature_columns,
    nrows=1
)

if df.empty:
    raise RuntimeError("The master dataset contains no records.")

# Preserve the exact feature order expected by the model.
df = df[feature_columns]

# Convert the first record into JSON-safe Python values.
features = json.loads(
    df.to_json(orient="records")
)[0]

print(f"Prepared features: {len(features)}")

if len(features) != len(feature_columns):
    raise RuntimeError("Feature count does not match the model schema.")


# ---------------------------------------------------------
# 4. Prepare the ASP.NET Core request
# ---------------------------------------------------------

payload = {
    "features": features
}

request_data = json.dumps(payload).encode("utf-8")

request = urllib.request.Request(
    API_URL,
    data=request_data,
    headers={
        "Content-Type": "application/json",
        "Accept": "application/json"
    },
    method="POST"
)


# ---------------------------------------------------------
# 5. Send prediction request through ASP.NET Core
# ---------------------------------------------------------

print("\nSending prediction request to ASP.NET Core...")
print(f"Endpoint: {API_URL}")

try:
    with urllib.request.urlopen(request, timeout=60) as response:

        response_body = response.read().decode("utf-8")

        print(f"\nHTTP Status: {response.status}")
        print("Prediction response received!")

        result = json.loads(response_body)

        print("\nPrediction Result:")
        print(json.dumps(result, indent=4))

        print("\n" + "=" * 75)
        print("ASP.NET CORE INTEGRATION TEST PASSED")
        print("=" * 75)

except urllib.error.HTTPError as error:

    print(f"\nHTTP Error: {error.code}")
    print(error.read().decode("utf-8"))

except urllib.error.URLError as error:

    print("\nConnection Error:")
    print(error.reason)

except Exception as error:

    print(f"\nUnexpected error: {error}")