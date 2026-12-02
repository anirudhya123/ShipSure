
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

try:
    from .inference_features import (
        InferenceFeatureBuilder,
        FEATURE_COLUMNS,
    )
    from .reference_data import (
        router as reference_router,
        build_reference_data,
        is_valid_product_seller,
    )
except ImportError:
    from inference_features import (
        InferenceFeatureBuilder,
        FEATURE_COLUMNS,
    )
    from reference_data import (
        router as reference_router,
        build_reference_data,
        is_valid_product_seller,
    )


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "ml-service"
    / "models"
    / "shipsure_delivery_risk_v1.joblib"
)

EXPECTED_FEATURE_COUNT = 76

artifact = None
model = None
feature_columns = []
model_load_error = None

feature_builder = None
feature_builder_error = None


# ============================================================
# MODEL LOADING
# ============================================================

def load_model() -> None:
    global artifact, model, feature_columns, model_load_error

    try:
        loaded_artifact = joblib.load(MODEL_PATH)

        if not isinstance(loaded_artifact, dict):
            raise ValueError("Invalid model artifact format.")

        required_keys = [
            "estimator",
            "feature_columns",
            "threshold",
            "artifact_version",
            "model_name",
            "model_type",
        ]

        missing_keys = [
            key for key in required_keys
            if key not in loaded_artifact
        ]

        if missing_keys:
            raise ValueError(
                f"Missing artifact fields: {missing_keys}"
            )

        loaded_model = loaded_artifact["estimator"]
        loaded_features = loaded_artifact["feature_columns"]

        if not isinstance(loaded_features, list):
            raise ValueError("Feature schema must be a list.")

        if len(loaded_features) != EXPECTED_FEATURE_COUNT:
            raise ValueError(
                f"Expected {EXPECTED_FEATURE_COUNT} features, "
                f"found {len(loaded_features)}."
            )

        if len(set(loaded_features)) != len(loaded_features):
            raise ValueError("Duplicate feature names detected.")

        if loaded_model.n_features_in_ != len(loaded_features):
            raise ValueError(
                "Estimator input dimension does not match feature schema."
            )

        if list(loaded_model.feature_names_in_) != loaded_features:
            raise ValueError(
                "Estimator feature names or order do not match artifact."
            )

        if not np.array_equal(
            loaded_model.classes_,
            np.array([0, 1]),
        ):
            raise ValueError(
                "Estimator classes must be ordered as [0, 1]."
            )

        if loaded_features != FEATURE_COLUMNS:
            raise ValueError(
                "Inference feature schema does not match model schema."
            )

        threshold = float(loaded_artifact["threshold"])

        if not np.isfinite(threshold) or not 0 < threshold < 1:
            raise ValueError("Invalid model risk threshold.")

        artifact = loaded_artifact
        model = loaded_model
        feature_columns = loaded_features
        model_load_error = None

        print(
            f"ShipSure model loaded successfully: "
            f"{len(feature_columns)} features."
        )
        print(f"Model version: {artifact['artifact_version']}")
        print(f"Risk threshold: {threshold:.8f}")

    except Exception as exc:
        artifact = None
        model = None
        feature_columns = []
        model_load_error = str(exc)

        print(f"ERROR: ShipSure model loading failed: {exc}")


# ============================================================
# FEATURE BUILDER AND REFERENCE DATA INITIALIZATION
# ============================================================

def load_feature_builder(app: FastAPI) -> None:
    global feature_builder, feature_builder_error

    try:
        if model is None:
            raise RuntimeError(
                "Cannot initialize feature builder without a loaded model."
            )

        builder = InferenceFeatureBuilder()
        reference_data = build_reference_data(builder)

        feature_builder = builder
        feature_builder_error = None

        app.state.feature_builder = builder
        app.state.reference_data = reference_data

        print(
            "ShipSure inference feature builder initialized successfully."
        )

        for name, index in reference_data["indexes"].items():
            print(
                f"Loaded {len(index):,} searchable {name}."
            )

        print(
            "Product-seller relationship index initialized."
        )

    except Exception as exc:
        feature_builder = None
        feature_builder_error = str(exc)

        app.state.feature_builder = None
        app.state.reference_data = None

        print(
            f"ERROR: Inference feature builder initialization failed: {exc}"
        )


# ============================================================
# SHARED PREDICTION LOGIC
# ============================================================

def generate_prediction(input_data: pd.DataFrame) -> dict:
    if model is None or artifact is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is unavailable.",
        )

    if list(input_data.columns) != feature_columns:
        raise ValueError(
            "Input DataFrame feature names or order do not match model."
        )

    if len(input_data) != 1:
        raise ValueError(
            "Exactly one order must be predicted per request."
        )

    for column in feature_columns:
        input_data[column] = pd.to_numeric(
            input_data[column],
            errors="raise",
        )

    numeric_values = input_data.to_numpy(dtype=float)

    if np.isinf(numeric_values).any():
        raise ValueError(
            "Infinite feature values are not permitted."
        )

    probabilities = model.predict_proba(input_data)[0]

    if (
        len(probabilities) != 2
        or not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or np.any(probabilities > 1)
    ):
        raise ValueError(
            "Model returned invalid prediction probabilities."
        )

    late_probability = float(probabilities[1])
    threshold = float(artifact["threshold"])
    is_high_risk = late_probability >= threshold

    return {
        "model_version": artifact["artifact_version"],
        "late_delivery_probability": round(
            late_probability, 6
        ),
        "risk_threshold": round(threshold, 6),
        "risk_level": "HIGH" if is_high_risk else "LOW",
        "is_high_risk": is_high_risk,
    }


# ============================================================
# FASTAPI APPLICATION
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.feature_builder = None
    app.state.reference_data = None

    load_model()

    if model is not None:
        load_feature_builder(app)

    yield


app = FastAPI(
    title="ShipSure Delivery Risk API",
    description="ML-powered delivery risk prediction service.",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(reference_router)


# ============================================================
# REQUEST SCHEMAS
# ============================================================

class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    features: dict[str, Any]


class OrderPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order: dict[str, Any]
    items: list[dict[str, Any]]


# ============================================================
# GENERAL ENDPOINTS
# ============================================================

@app.get("/")
def root():
    return {
        "application": "ShipSure",
        "service": "Delivery Risk Prediction API",
        "version": app.version,
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health():
    if model is None or feature_builder is None:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "unhealthy",
                "model_loaded": model is not None,
                "feature_builder_loaded": feature_builder is not None,
                "model_error": model_load_error,
                "feature_builder_error": feature_builder_error,
            },
        )

    return {
        "status": "healthy",
        "model_loaded": True,
        "feature_builder_loaded": True,
        "reference_data_loaded": True,
    }


@app.get("/model-info")
def model_info():
    if artifact is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded.",
        )

    return {
        "model_name": artifact["model_name"],
        "model_type": artifact["model_type"],
        "model_version": artifact["artifact_version"],
        "feature_count": len(feature_columns),
        "threshold": artifact["threshold"],
        "alert_capacity_pct": artifact["alert_capacity_pct"],
        "prediction_point": artifact["prediction_point"],
        "target_definition": artifact["target_definition"],
    }


# ============================================================
# EXISTING FEATURE-LEVEL PREDICTION
# ============================================================

@app.post("/predict")
def predict(request: PredictionRequest):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is unavailable.",
        )

    supplied_features = request.features

    missing_features = [
        name for name in feature_columns
        if name not in supplied_features
    ]

    unexpected_features = [
        name for name in supplied_features
        if name not in feature_columns
    ]

    if missing_features or unexpected_features:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Input feature schema does not match model.",
                "missing_features": missing_features,
                "unexpected_features": unexpected_features,
            },
        )

    try:
        input_data = pd.DataFrame(
            [[supplied_features[name] for name in feature_columns]],
            columns=feature_columns,
        )

        return generate_prediction(input_data)

    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid feature values: {str(exc)}",
        )

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(exc)}",
        )


# ============================================================
# ORDER-LEVEL PREDICTION
# ============================================================

@app.post("/predict-order")
def predict_order(request: OrderPredictionRequest):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is unavailable.",
        )

    if feature_builder is None:
        raise HTTPException(
            status_code=503,
            detail={
                "message": "Inference feature builder is unavailable.",
                "error": feature_builder_error,
            },
        )

    try:
        reference_data = app.state.reference_data

        for index, item in enumerate(request.items, start=1):
            product_id = str(item.get("product_id") or "")
            seller_id = str(item.get("seller_id") or "")

            if not is_valid_product_seller(
                reference_data,
                product_id,
                seller_id,
            ):
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"Item {index}: seller is not associated "
                        f"with the selected product in the Olist dataset."
                    ),
                )

        input_data = feature_builder.build_feature_frame(
            order=request.order,
            items=request.items,
        )

        return generate_prediction(input_data)

    except (TypeError, ValueError, KeyError) as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid order input: {str(exc)}",
        )

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Order prediction failed: {str(exc)}",
        )
