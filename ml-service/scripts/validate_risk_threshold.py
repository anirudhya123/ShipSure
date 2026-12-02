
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
# SHIPSURE - CHRONOLOGICAL RISK THRESHOLD VALIDATION
#
# Split:
#   Earliest 70% = Training
#   Next 10%     = Threshold validation
#   Final 20%    = Kept separate from this experiment
#
# The final 20% was previously inspected during experiments.
# It must not be described as an untouched test set.
#
# Threshold options:
#   Flag top 5%, 10%, and 20% highest-risk orders.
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

MODEL_FILE = (
    MODEL_DIR / "delivery_risk_threshold_validation.joblib"
)

METRICS_FILE = (
    MODEL_DIR / "threshold_validation_metrics.json"
)

TRAIN_RATIO = 0.70
VALIDATION_END_RATIO = 0.80

RANDOM_STATE = 42

ALERT_CAPACITIES = [0.05, 0.10, 0.20]


# ============================================================
# HELPERS
# ============================================================

def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    return pd.read_csv(path)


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

    if np.isinf(
        features.to_numpy(dtype=float)
    ).any():
        raise ValueError(
            "Infinite values found in model predictors."
        )

    return features


def describe_period(
    name: str,
    dataframe: pd.DataFrame,
) -> None:

    print(f"\n{name}")
    print("-" * 75)

    print(f"Orders: {len(dataframe):,}")
    print(
        f"Period: {dataframe['order_approved_at'].min()} "
        f"to {dataframe['order_approved_at'].max()}"
    )

    print(
        f"Late orders: {int(dataframe['is_late'].sum()):,}"
    )

    print(
        f"Late rate: {dataframe['is_late'].mean() * 100:.2f}%"
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print("=" * 75)
    print("SHIPSURE - RISK THRESHOLD VALIDATION")
    print("=" * 75)

    # --------------------------------------------------------
    # 1. LOAD DATASETS
    # --------------------------------------------------------

    print("\nLoading master dataset and approval timestamps...")

    master = load_csv(MASTER_FILE)
    orders = load_csv(ORDERS_FILE)

    master["order_id"] = master["order_id"].astype("string")
    orders["order_id"] = orders["order_id"].astype("string")

    if master["order_id"].duplicated().any():
        raise ValueError(
            "Duplicate order IDs in master dataset."
        )

    timeline = orders[
        ["order_id", "order_approved_at"]
    ].copy()

    if timeline["order_id"].duplicated().any():
        raise ValueError(
            "Duplicate order IDs in raw order timeline."
        )

    timeline["order_approved_at"] = pd.to_datetime(
        timeline["order_approved_at"],
        errors="coerce",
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

    # --------------------------------------------------------
    # 2. SORT CHRONOLOGICALLY
    # --------------------------------------------------------

    master = master.sort_values(
        ["order_approved_at", "order_id"]
    ).reset_index(drop=True)

    total_rows = len(master)

    train_position = int(total_rows * TRAIN_RATIO)
    validation_position = int(
        total_rows * VALIDATION_END_RATIO
    )

    if not (
        0 < train_position < validation_position < total_rows
    ):
        raise ValueError(
            "Invalid chronological split positions."
        )

    train_cutoff = master.loc[
        train_position,
        "order_approved_at",
    ]

    validation_cutoff = master.loc[
        validation_position,
        "order_approved_at",
    ]

    train_data = master[
        master["order_approved_at"] < train_cutoff
    ].copy()

    validation_data = master[
        (master["order_approved_at"] >= train_cutoff)
        & (master["order_approved_at"] < validation_cutoff)
    ].copy()

    previously_examined_period = master[
        master["order_approved_at"] >= validation_cutoff
    ].copy()

    if (
        train_data.empty
        or validation_data.empty
        or previously_examined_period.empty
    ):
        raise ValueError(
            "Chronological split produced an empty partition."
        )

    if (
        train_data["order_approved_at"].max()
        >= validation_data["order_approved_at"].min()
    ):
        raise ValueError(
            "Training and validation periods overlap."
        )

    if (
        validation_data["order_approved_at"].max()
        >= previously_examined_period["order_approved_at"].min()
    ):
        raise ValueError(
            "Validation and later periods overlap."
        )

    describe_period("TRAINING PERIOD - 70%", train_data)
    describe_period("THRESHOLD VALIDATION - 10%", validation_data)

    print("\nPreviously examined later period:")
    print("-" * 75)
    print(
        f"Orders kept separate: "
        f"{len(previously_examined_period):,}"
    )
    print(
        "This period was examined in earlier experiments; "
        "it is not an untouched test set."
    )

    # --------------------------------------------------------
    # 3. PREPARE MODEL INPUTS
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

    X_validation = prepare_features(
        validation_data,
        feature_columns,
    )

    y_train = train_data["is_late"].astype(int)
    y_validation = validation_data["is_late"].astype(int)

    if y_train.nunique() != 2:
        raise ValueError(
            "Training period must contain both target classes."
        )

    if y_validation.nunique() != 2:
        raise ValueError(
            "Validation period must contain both target classes."
        )

    print(f"\nPredictor count: {len(feature_columns)}")
    print(f"Training rows:   {len(X_train):,}")
    print(f"Validation rows: {len(X_validation):,}")

    # --------------------------------------------------------
    # 4. DUMMY BASELINE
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
        X_validation
    )[:, 1]

    dummy_ap = average_precision_score(
        y_validation,
        dummy_probabilities,
    )

    dummy_brier = brier_score_loss(
        y_validation,
        dummy_probabilities,
    )

    # --------------------------------------------------------
    # 5. TRAIN HISTOGRAM GRADIENT BOOSTING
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

    # --------------------------------------------------------
    # 6. VALIDATION PREDICTIONS
    # --------------------------------------------------------

    print("\nGenerating validation predictions...")

    probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    validation_ap = average_precision_score(
        y_validation,
        probabilities,
    )

    validation_auc = roc_auc_score(
        y_validation,
        probabilities,
    )

    validation_brier = brier_score_loss(
        y_validation,
        probabilities,
    )

    # --------------------------------------------------------
    # 7. OVERALL MODEL PERFORMANCE
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("VALIDATION MODEL PERFORMANCE")
    print("=" * 75)

    print(f"\nDummy Average Precision: {dummy_ap:.4f}")
    print(f"Model Average Precision: {validation_ap:.4f}")

    print(f"\nModel ROC-AUC:    {validation_auc:.4f}")
    print(f"Dummy Brier:      {dummy_brier:.4f}")
    print(f"Model Brier:      {validation_brier:.4f}")

    print(
        f"\nActual validation late rate: "
        f"{y_validation.mean() * 100:.2f}%"
    )

    print(
        f"Mean predicted risk:         "
        f"{probabilities.mean() * 100:.2f}%"
    )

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

    # --------------------------------------------------------
    # 8. COMPARE ALERT CAPACITIES
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("RISK ALERT THRESHOLD OPTIONS")
    print("=" * 75)

    print(
        "\nWe compare alert queues that flag the highest-risk "
        "5%, 10%, and 20% of validation orders."
    )

    threshold_results = []

    for capacity in ALERT_CAPACITIES:

        # Select the risk score at the desired top-risk percentile.
        threshold = float(
            np.quantile(
                probabilities,
                1 - capacity,
                method="higher",
            )
        )

        predictions = (
            probabilities >= threshold
        ).astype(int)

        flagged_count = int(predictions.sum())

        precision = precision_score(
            y_validation,
            predictions,
            zero_division=0,
        )

        recall = recall_score(
            y_validation,
            predictions,
            zero_division=0,
        )

        f1 = f1_score(
            y_validation,
            predictions,
            zero_division=0,
        )

        matrix = confusion_matrix(
            y_validation,
            predictions,
            labels=[0, 1],
        )

        result = {
            "alert_capacity_pct": capacity * 100,
            "threshold": threshold,
            "flagged_orders": flagged_count,
            "flagged_pct": flagged_count / len(validation_data) * 100,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "true_positives": int(matrix[1, 1]),
            "false_positives": int(matrix[0, 1]),
            "false_negatives": int(matrix[1, 0]),
            "true_negatives": int(matrix[0, 0]),
        }

        threshold_results.append(result)

        print(f"\nTop {capacity * 100:.0f}% risk queue")
        print("-" * 55)

        print(f"Risk threshold:       {threshold:.4f}")
        print(f"Flagged orders:       {flagged_count:,}")
        print(f"Flagged percentage:   {result['flagged_pct']:.2f}%")
        print(f"Precision:            {precision:.4f}")
        print(f"Recall:               {recall:.4f}")
        print(f"F1-score:             {f1:.4f}")

        print(
            f"True positives:       {matrix[1, 1]:,}"
        )
        print(
            f"False positives:      {matrix[0, 1]:,}"
        )
        print(
            f"False negatives:      {matrix[1, 0]:,}"
        )

    # --------------------------------------------------------
    # 9. SAVE VALIDATION MODEL AND RESULTS
    # --------------------------------------------------------

    print("\nSaving validation model and threshold results...")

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
        "experiment": "chronological_threshold_validation",
        "prediction_point": "order approval",
        "training_fraction": TRAIN_RATIO,
        "validation_fraction": (
            VALIDATION_END_RATIO - TRAIN_RATIO
        ),
        "later_period_fraction": (
            1 - VALIDATION_END_RATIO
        ),
        "training_cutoff": str(train_cutoff),
        "validation_cutoff": str(validation_cutoff),
        "training_rows": int(len(train_data)),
        "validation_rows": int(len(validation_data)),
        "later_period_rows": int(len(previously_examined_period)),
        "predictor_count": int(len(feature_columns)),
        "training_late_rate": float(y_train.mean()),
        "validation_late_rate": float(y_validation.mean()),
        "dummy_average_precision": float(dummy_ap),
        "average_precision": float(validation_ap),
        "roc_auc": float(validation_auc),
        "dummy_brier_score": float(dummy_brier),
        "brier_score": float(validation_brier),
        "mean_predicted_risk": float(probabilities.mean()),
        "alert_capacity_results": threshold_results,
        "random_state": RANDOM_STATE,
        "note": (
            "The later 20 percent was previously examined during "
            "model experimentation and is not an untouched test set."
        ),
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
    print("RISK THRESHOLD VALIDATION COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
