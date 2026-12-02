
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd


# ============================================================
# SHIPSURE - PACKAGE DELIVERY RISK MODEL
#
# Packages:
# - Trained HistGradientBoosting estimator
# - Exact 76 predictor column names
# - Selected 10% risk-queue threshold
# - Validation metrics
# - Prediction metadata
#
# Output:
# ml-service/models/shipsure_delivery_risk_v1.joblib
# ml-service/models/shipsure_model_card.json
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "ml-service" / "models"

MASTER_FILE = (
    PROCESSED_DIR / "shipsure_master_dataset.csv"
)

MODEL_FILE = (
    MODEL_DIR / "delivery_risk_threshold_validation.joblib"
)

METRICS_FILE = (
    MODEL_DIR / "threshold_validation_metrics.json"
)

OUTPUT_MODEL_FILE = (
    MODEL_DIR / "shipsure_delivery_risk_v1.joblib"
)

MODEL_CARD_FILE = (
    MODEL_DIR / "shipsure_model_card.json"
)

SELECTED_ALERT_CAPACITY = 10.0


def load_metrics(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Metrics file not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def main() -> None:

    print("=" * 75)
    print("SHIPSURE - MODEL PACKAGING")
    print("=" * 75)

    # --------------------------------------------------------
    # 1. LOAD EXISTING MODEL AND DATA
    # --------------------------------------------------------

    print("\nLoading trained model and validation results...")

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_FILE}"
        )

    master = pd.read_csv(MASTER_FILE)
    model = joblib.load(MODEL_FILE)
    metrics = load_metrics(METRICS_FILE)

    print(f"Master dataset rows: {len(master):,}")

    # --------------------------------------------------------
    # 2. RECONSTRUCT EXPECTED FEATURE SCHEMA
    # --------------------------------------------------------

    print("\nValidating model feature schema...")

    excluded_columns = [
        "order_id",
        "is_late",
        "order_approved_at",
    ]

    feature_columns = [
        column
        for column in master.columns
        if column not in excluded_columns
    ]

    if len(feature_columns) != 76:
        raise ValueError(
            f"Expected 76 predictors, found {len(feature_columns)}."
        )

    if len(set(feature_columns)) != len(feature_columns):
        raise ValueError("Duplicate predictor names detected.")

    trained_feature_names = list(model.feature_names_in_)

    if trained_feature_names != feature_columns:
        raise ValueError(
            "The trained model feature names or order do not "
            "match the current master dataset."
        )

    if model.n_features_in_ != len(feature_columns):
        raise ValueError(
            "Model input dimension does not match feature schema."
        )

    print(f"Predictor count: {len(feature_columns)}")
    print("PASS  Feature names match the trained model.")
    print("PASS  Feature order matches the trained model.")

    # --------------------------------------------------------
    # 3. FIND THE SELECTED 10% RISK THRESHOLD
    # --------------------------------------------------------

    print("\nSelecting the 10% risk-queue threshold...")

    threshold_options = metrics.get(
        "alert_capacity_results",
        [],
    )

    selected_options = [
        result
        for result in threshold_options
        if np.isclose(
            result["alert_capacity_pct"],
            SELECTED_ALERT_CAPACITY,
        )
    ]

    if len(selected_options) != 1:
        raise ValueError(
            "Could not find exactly one 10% alert-capacity result."
        )

    selected_result = selected_options[0]

    selected_threshold = float(
        selected_result["threshold"]
    )

    if not 0 < selected_threshold < 1:
        raise ValueError("Invalid risk threshold.")

    print(f"Selected threshold: {selected_threshold:.4f}")
    print(
        f"Alert capacity: "
        f"{selected_result['alert_capacity_pct']:.2f}%"
    )
    print(
        f"Validation precision: "
        f"{selected_result['precision']:.4f}"
    )
    print(
        f"Validation recall: "
        f"{selected_result['recall']:.4f}"
    )

    # --------------------------------------------------------
    # 4. VERIFY THE MODEL CAN MAKE PREDICTIONS
    # --------------------------------------------------------

    print("\nPerforming model prediction smoke test...")

    sample = master[feature_columns].head(5).copy()

    for column in feature_columns:

        if pd.api.types.is_bool_dtype(sample[column]):
            sample[column] = sample[column].astype("int8")

        elif not pd.api.types.is_numeric_dtype(sample[column]):
            sample[column] = pd.to_numeric(
                sample[column],
                errors="raise",
            )

    sample_probabilities = model.predict_proba(
        sample
    )[:, 1]

    if len(sample_probabilities) != 5:
        raise ValueError("Unexpected prediction output length.")

    if not np.isfinite(sample_probabilities).all():
        raise ValueError("Invalid prediction probabilities.")

    if (
        (sample_probabilities < 0)
        | (sample_probabilities > 1)
    ).any():
        raise ValueError("Predictions outside probability range.")

    print("PASS  Model generates five valid probabilities.")
    print(
        "Sample probabilities: "
        + ", ".join(
            f"{value:.4f}"
            for value in sample_probabilities
        )
    )

    # --------------------------------------------------------
    # 5. PREPARE DEPLOYMENT ARTIFACT
    # --------------------------------------------------------

    print("\nPreparing deployment artifact...")

    artifact = {
        "artifact_version": "1.0.0",
        "model_name": "ShipSure Delivery Risk Model",
        "model_type": "HistGradientBoostingClassifier",
        "estimator": model,
        "feature_columns": feature_columns,
        "threshold": selected_threshold,
        "alert_capacity_pct": SELECTED_ALERT_CAPACITY,
        "threshold_method": (
            "Top 10 percent highest-risk orders "
            "on chronological validation data"
        ),
        "prediction_point": "After order approval",
        "target_column": "is_late",
        "target_definition": (
            "Actual delivery calendar date is later than "
            "estimated delivery calendar date."
        ),
        "validation": {
            "training_rows": metrics["training_rows"],
            "validation_rows": metrics["validation_rows"],
            "training_cutoff": metrics["training_cutoff"],
            "validation_cutoff": metrics["validation_cutoff"],
            "average_precision": metrics["average_precision"],
            "roc_auc": metrics["roc_auc"],
            "brier_score": metrics["brier_score"],
            "validation_late_rate": metrics["validation_late_rate"],
            "precision_at_selected_threshold": (
                selected_result["precision"]
            ),
            "recall_at_selected_threshold": (
                selected_result["recall"]
            ),
            "flagged_orders": selected_result["flagged_orders"],
        },
        "evaluation_note": (
            "The later 20 percent of the dataset was examined "
            "during earlier experiments and is not an untouched "
            "final test set."
        ),
    }

    # --------------------------------------------------------
    # 6. SAVE DEPLOYMENT ARTIFACT
    # --------------------------------------------------------

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        artifact,
        OUTPUT_MODEL_FILE,
    )

    # --------------------------------------------------------
    # 7. SAVE MODEL CARD
    # --------------------------------------------------------

    model_card = {
        "project": "ShipSure",
        "model_version": "1.0.0",
        "model_name": artifact["model_name"],
        "model_type": artifact["model_type"],
        "prediction_point": artifact["prediction_point"],
        "target": artifact["target_definition"],
        "predictor_count": len(feature_columns),
        "threshold": selected_threshold,
        "alert_capacity_pct": SELECTED_ALERT_CAPACITY,
        "threshold_selection": artifact["threshold_method"],
        "validation": artifact["validation"],
        "evaluation_note": artifact["evaluation_note"],
        "model_artifact": OUTPUT_MODEL_FILE.name,
        "feature_columns": feature_columns,
    }

    with open(
        MODEL_CARD_FILE,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            model_card,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # 8. FINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("SHIPSURE MODEL PACKAGE SUMMARY")
    print("=" * 75)

    print(f"\nModel version:       {artifact['artifact_version']}")
    print(f"Model type:          {artifact['model_type']}")
    print(f"Predictor count:     {len(feature_columns)}")
    print(f"Selected threshold:  {selected_threshold:.4f}")
    print(f"Alert capacity:      {SELECTED_ALERT_CAPACITY:.0f}%")

    print("\nValidation performance:")
    print(
        f"Average Precision: "
        f"{metrics['average_precision']:.4f}"
    )
    print(f"ROC-AUC:            {metrics['roc_auc']:.4f}")
    print(f"Brier score:        {metrics['brier_score']:.4f}")

    print("\nSaved deployment model:")
    print(OUTPUT_MODEL_FILE)

    print("\nSaved model card:")
    print(MODEL_CARD_FILE)

    print("\n" + "=" * 75)
    print("MODEL PACKAGING COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
