
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


# ============================================================
# SHIPSURE - HISTOGRAM-BASED GRADIENT BOOSTING
#
# Uses:
# - Same 96,394 master dataset rows
# - Same chronological split
# - All 74 predictors, including calendar features
# - No class weighting
# - Native missing-value handling
#
# Existing models are not overwritten.
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "ml-service" / "models"

MASTER_FILE = (
    PROCESSED_DIR / "shipsure_master_dataset.csv"
)

ORDERS_FILE = (
    RAW_DIR / "olist_orders_dataset.csv"
)

WEIGHTED_METRICS_FILE = (
    MODEL_DIR / "baseline_metrics.json"
)

UNWEIGHTED_METRICS_FILE = (
    MODEL_DIR / "unweighted_metrics.json"
)

NO_CALENDAR_METRICS_FILE = (
    MODEL_DIR / "no_calendar_metrics.json"
)

MODEL_FILE = (
    MODEL_DIR / "delivery_risk_hist_gradient_boosting.joblib"
)

METRICS_FILE = (
    MODEL_DIR / "hist_gradient_boosting_metrics.json"
)

TRAIN_RATIO = 0.80
RANDOM_STATE = 42
THRESHOLD = 0.50


# ============================================================
# 1. HELPERS
# ============================================================

def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    return pd.read_csv(path)


def load_metrics(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Previous experiment metrics not found: {path}"
        )

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def prepare_features(
    dataframe: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:

    features = dataframe[feature_columns].copy()

    for column in feature_columns:

        if pd.api.types.is_bool_dtype(features[column]):
            features[column] = features[column].astype("int8")

        elif not pd.api.types.is_numeric_dtype(features[column]):
            features[column] = pd.to_numeric(
                features[column],
                errors="raise",
            )

    # HistGradientBoosting handles NaN values natively.
    # Infinite values are not valid inputs.
    if np.isinf(
        features.to_numpy(dtype=float)
    ).any():
        raise ValueError(
            "Infinite values found in model predictors."
        )

    return features


# ============================================================
# 2. MAIN TRAINING PIPELINE
# ============================================================

def main() -> None:

    print("=" * 75)
    print("SHIPSURE - HISTOGRAM-BASED GRADIENT BOOSTING")
    print("=" * 75)

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    print("\nLoading datasets...")

    master = load_csv(MASTER_FILE)
    orders = load_csv(ORDERS_FILE)

    weighted_metrics = load_metrics(
        WEIGHTED_METRICS_FILE
    )

    unweighted_metrics = load_metrics(
        UNWEIGHTED_METRICS_FILE
    )

    no_calendar_metrics = load_metrics(
        NO_CALENDAR_METRICS_FILE
    )

    master["order_id"] = master["order_id"].astype("string")
    orders["order_id"] = orders["order_id"].astype("string")

    orders["order_approved_at"] = pd.to_datetime(
        orders["order_approved_at"],
        errors="coerce",
    )

    print(f"Master dataset rows: {len(master):,}")

    # --------------------------------------------------------
    # RECREATE IDENTICAL CHRONOLOGICAL SPLIT
    # --------------------------------------------------------

    print("\nPreparing chronological split...")

    timeline = orders[
        ["order_id", "order_approved_at"]
    ].dropna(
        subset=["order_approved_at"]
    )

    if timeline["order_id"].duplicated().any():
        raise ValueError(
            "Duplicate order IDs in raw order timeline."
        )

    master = master.merge(
        timeline,
        on="order_id",
        how="left",
        validate="one_to_one",
    )

    if master["order_approved_at"].isna().any():
        raise ValueError(
            "Missing approval timestamps detected."
        )

    master = master.sort_values(
        "order_approved_at"
    ).reset_index(drop=True)

    split_position = int(
        len(master) * TRAIN_RATIO
    )

    cutoff_time = master.loc[
        split_position,
        "order_approved_at",
    ]

    if str(cutoff_time) != weighted_metrics["cutoff_timestamp"]:
        raise ValueError(
            "Chronological cutoff does not match previous experiments."
        )

    train_data = master[
        master["order_approved_at"] < cutoff_time
    ].copy()

    test_data = master[
        master["order_approved_at"] >= cutoff_time
    ].copy()

    print(f"Training orders: {len(train_data):,}")
    print(f"Testing orders:  {len(test_data):,}")
    print(f"Test cutoff:     {cutoff_time}")

    # --------------------------------------------------------
    # PREPARE PREDICTORS AND TARGET
    # --------------------------------------------------------

    print("\nPreparing model inputs...")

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

    X_train = prepare_features(
        train_data,
        feature_columns,
    )

    X_test = prepare_features(
        test_data,
        feature_columns,
    )

    y_train = train_data["is_late"].astype(int)
    y_test = test_data["is_late"].astype(int)

    if y_train.nunique() != 2 or y_test.nunique() != 2:
        raise ValueError(
            "Both target classes must exist in train and test."
        )

    print(f"Predictor count: {len(feature_columns)}")
    print(f"Training late rate: {y_train.mean() * 100:.2f}%")
    print(f"Testing late rate:  {y_test.mean() * 100:.2f}%")

    print(
        f"Missing predictor cells in training: "
        f"{int(X_train.isna().sum().sum()):,}"
    )

    print(
        "Missing values will be handled natively by "
        "HistGradientBoostingClassifier."
    )

    # --------------------------------------------------------
    # DUMMY BASELINE
    # --------------------------------------------------------

    print("\nCalculating dummy baseline...")

    dummy = DummyClassifier(
        strategy="prior"
    )

    dummy.fit(
        X_train,
        y_train,
    )

    dummy_probabilities = dummy.predict_proba(
        X_test
    )[:, 1]

    dummy_ap = average_precision_score(
        y_test,
        dummy_probabilities,
    )

    dummy_brier = brier_score_loss(
        y_test,
        dummy_probabilities,
    )

    # --------------------------------------------------------
    # TRAIN HISTOGRAM-BASED GRADIENT BOOSTING
    # --------------------------------------------------------

    print("\nTraining HistGradientBoostingClassifier...")

    model = HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=0.05,
        max_iter=250,
        max_leaf_nodes=15,
        min_samples_leaf=50,
        l2_regularization=5.0,
        early_stopping=False,
        class_weight=None,
        random_state=RANDOM_STATE,
        verbose=0,
    )

    model.fit(
        X_train,
        y_train,
    )

    print(f"Training iterations completed: {model.n_iter_}")

    # --------------------------------------------------------
    # EVALUATE MODEL
    # --------------------------------------------------------

    print("\nEvaluating model...")

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    average_precision = average_precision_score(
        y_test,
        probabilities,
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities,
    )

    brier = brier_score_loss(
        y_test,
        probabilities,
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    # --------------------------------------------------------
    # DISPLAY MODEL COMPARISON
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("MODEL COMPARISON")
    print("=" * 75)

    comparison = pd.DataFrame(
        [
            {
                "Model": "Dummy baseline",
                "Average Precision": dummy_ap,
                "ROC-AUC": 0.50,
                "Brier score": dummy_brier,
            },
            {
                "Model": "Weighted Random Forest",
                "Average Precision": weighted_metrics["average_precision"],
                "ROC-AUC": weighted_metrics["roc_auc"],
                "Brier score": np.nan,
            },
            {
                "Model": "Unweighted Random Forest",
                "Average Precision": unweighted_metrics["average_precision"],
                "ROC-AUC": unweighted_metrics["roc_auc"],
                "Brier score": unweighted_metrics["brier_score"],
            },
            {
                "Model": "Random Forest without calendar",
                "Average Precision": no_calendar_metrics["average_precision"],
                "ROC-AUC": no_calendar_metrics["roc_auc"],
                "Brier score": no_calendar_metrics["brier_score"],
            },
            {
                "Model": "Histogram Gradient Boosting",
                "Average Precision": average_precision,
                "ROC-AUC": roc_auc,
                "Brier score": brier,
            },
        ]
    )

    print(
        comparison.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nGradient Boosting metrics:")
    print(f"Precision at 0.50: {precision:.4f}")
    print(f"Recall at 0.50:    {recall:.4f}")
    print(f"F1-score at 0.50:  {f1:.4f}")

    print(f"\nActual test late rate: {y_test.mean() * 100:.2f}%")
    print(f"Mean predicted risk:   {probabilities.mean() * 100:.2f}%")

    print("\nPrediction probability distribution:")

    print(
        pd.Series(probabilities)
        .describe(
            percentiles=[
                0.50,
                0.75,
                0.90,
                0.95,
                0.99,
            ]
        )
        .round(4)
        .to_string()
    )

    print("\nConfusion matrix:")
    print("Rows = Actual | Columns = Predicted")
    print("                 Predicted On-time   Predicted Late")
    print(
        f"Actual On-time       {matrix[0, 0]:>8,}"
        f"          {matrix[0, 1]:>8,}"
    )
    print(
        f"Actual Late          {matrix[1, 0]:>8,}"
        f"          {matrix[1, 1]:>8,}"
    )

    # --------------------------------------------------------
    # SAVE MODEL AND METRICS
    # --------------------------------------------------------

    print("\nSaving model and metrics...")

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        model,
        MODEL_FILE,
    )

    metrics = {
        "model": "HistGradientBoostingClassifier",
        "prediction_point": "order approval",
        "split_method": "chronological",
        "cutoff_timestamp": str(cutoff_time),
        "training_rows": int(len(train_data)),
        "testing_rows": int(len(test_data)),
        "predictor_count": int(len(feature_columns)),
        "training_late_rate": float(y_train.mean()),
        "testing_late_rate": float(y_test.mean()),
        "dummy_average_precision": float(dummy_ap),
        "weighted_random_forest_average_precision": float(
            weighted_metrics["average_precision"]
        ),
        "unweighted_random_forest_average_precision": float(
            unweighted_metrics["average_precision"]
        ),
        "no_calendar_random_forest_average_precision": float(
            no_calendar_metrics["average_precision"]
        ),
        "average_precision": float(average_precision),
        "roc_auc": float(roc_auc),
        "brier_score": float(brier),
        "dummy_brier_score": float(dummy_brier),
        "mean_predicted_risk": float(probabilities.mean()),
        "precision_at_0_50": float(precision),
        "recall_at_0_50": float(recall),
        "f1_at_0_50": float(f1),
        "confusion_matrix": matrix.tolist(),
        "threshold": THRESHOLD,
        "iterations_completed": int(model.n_iter_),
        "random_state": RANDOM_STATE,
    }

    with open(
        METRICS_FILE,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metrics,
            file,
            indent=4,
        )

    print(f"\nSaved model: {MODEL_FILE}")
    print(f"Saved metrics: {METRICS_FILE}")

    print("\n" + "=" * 75)
    print("HISTOGRAM GRADIENT BOOSTING COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
