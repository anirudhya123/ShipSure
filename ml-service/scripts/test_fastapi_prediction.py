
import json
import urllib.request
import urllib.error
from pathlib import Path

import joblib
import pandas as pd


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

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

API_URL = "http://127.0.0.1:8001/predict"


# --------------------------------------------------
# LOAD MODEL SCHEMA AND DATASET
# --------------------------------------------------

print("=" * 65)
print("SHIPSURE - FASTAPI PREDICTION TEST")
print("=" * 65)

artifact = joblib.load(MODEL_PATH)
feature_columns = artifact["feature_columns"]

dataset = pd.read_csv(DATASET_PATH)

print(f"\nMaster dataset rows: {len(dataset):,}")
print(f"Expected model features: {len(feature_columns)}")


# --------------------------------------------------
# VALIDATE FEATURE SCHEMA
# --------------------------------------------------

missing_columns = [
    column
    for column in feature_columns
    if column not in dataset.columns
]

if missing_columns:
    raise ValueError(
        f"Missing dataset features: {missing_columns}"
    )

print("Feature schema validation: PASSED")


# --------------------------------------------------
# PREPARE ONE ORDER
# --------------------------------------------------

sample = dataset.iloc[0]

features = {}

for column in feature_columns:
    value = sample[column]

    if pd.isna(value):
        features[column] = None
    elif hasattr(value, "item"):
        features[column] = value.item()
    else:
        features[column] = value

print(f"Prepared features: {len(features)}")


# --------------------------------------------------
# SEND PREDICTION REQUEST
# --------------------------------------------------

payload = json.dumps(
    {"features": features},
    allow_nan=False
).encode("utf-8")

request = urllib.request.Request(
    API_URL,
    data=payload,
    headers={"Content-Type": "application/json"},
    method="POST",
)

print("\nSending prediction request...")

try:
    with urllib.request.urlopen(request, timeout=30) as response:
        result = json.loads(response.read().decode("utf-8"))

    print("\nPrediction successful!")
    print("-" * 65)
    print("Model version:", result["model_version"])
    print(
        "Late delivery probability:",
        result["late_delivery_probability"]
    )
    print("Risk threshold:", result["risk_threshold"])
    print("Risk level:", result["risk_level"])
    print("High risk:", result["is_high_risk"])
    print("-" * 65)

except urllib.error.HTTPError as error:
    print("\nAPI returned an HTTP error:")
    print(error.code)
    print(error.read().decode("utf-8"))

except urllib.error.URLError as error:
    print("\nCould not connect to FastAPI:")
    print(error.reason)
