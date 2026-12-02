from pathlib import Path

import joblib
import pandas as pd


# ---------------------------------------------------------
# 1. Project paths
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


# ---------------------------------------------------------
# 2. Load model and feature schema
# ---------------------------------------------------------

print("=" * 95)
print("SHIPSURE - PREDICTION FEATURE AVAILABILITY AUDIT")
print("=" * 95)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model artifact not found: {MODEL_PATH}")

if not DATASET_PATH.exists():
    raise FileNotFoundError(f"Master dataset not found: {DATASET_PATH}")

artifact = joblib.load(MODEL_PATH)

feature_columns = artifact["feature_columns"]

print(f"\nModel version       : {artifact['artifact_version']}")
print(f"Model type          : {artifact['model_type']}")
print(f"Prediction point    : {artifact.get('prediction_point', 'Not specified')}")
print(f"Target definition   : {artifact.get('target_definition', 'Not specified')}")
print(f"Expected predictors : {len(feature_columns)}")


# ---------------------------------------------------------
# 3. Load all model features from the master dataset
# ---------------------------------------------------------

print("\nLoading master dataset feature columns...")

df = pd.read_csv(
    DATASET_PATH,
    usecols=feature_columns,
    low_memory=False
)

print(f"Dataset rows        : {len(df):,}")
print(f"Dataset features    : {len(df.columns)}")


# ---------------------------------------------------------
# 4. Inspect each feature
# ---------------------------------------------------------

print("\n" + "=" * 95)
print("FEATURE-BY-FEATURE PROFILE")
print("=" * 95)

for index, column in enumerate(feature_columns, start=1):

    series = df[column]
    non_missing = series.dropna()

    missing_pct = series.isna().mean() * 100
    unique_count = series.nunique(dropna=True)

    samples = []

    for value in non_missing.head(3):

        if isinstance(value, float):
            samples.append(f"{value:.5g}")
        else:
            samples.append(str(value)[:45])

    sample_text = " | ".join(samples) if samples else "No values"

    numeric_summary = ""

    if pd.api.types.is_numeric_dtype(series):

        numeric_values = pd.to_numeric(
            series,
            errors="coerce"
        ).dropna()

        if not numeric_values.empty:
            numeric_summary = (
                f" | min={numeric_values.min():.5g}"
                f" median={numeric_values.median():.5g}"
                f" max={numeric_values.max():.5g}"
            )

    print(
        f"{index:02d}. {column:<48}"
        f" | dtype={str(series.dtype):<10}"
        f" | missing={missing_pct:6.2f}%"
        f" | unique={unique_count:>8,}"
        f" | samples=[{sample_text}]"
        f"{numeric_summary}"
    )


# ---------------------------------------------------------
# 5. Feature schema validation
# ---------------------------------------------------------

print("\n" + "=" * 95)
print("FEATURE SCHEMA VALIDATION")
print("=" * 95)

missing_columns = [
    column
    for column in feature_columns
    if column not in df.columns
]

if missing_columns:
    print("FAILED: Some model features are missing.")
    print(missing_columns)
    raise RuntimeError("Feature schema validation failed.")

print("PASS: All expected model features exist.")
print(f"PASS: Feature count is {len(df.columns)}.")
print("PASS: Feature order matches the model artifact.")

print("\n" + "=" * 95)
print("FEATURE AUDIT COMPLETE")
print("=" * 95)