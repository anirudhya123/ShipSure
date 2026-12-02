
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
# SHIPSURE - GRADIENT BOOSTING WITH DELIVERY LEAD TIME
#
# New predictors:
# 1. estimated_lead_days_from_purchase
# 2. estimated_lead_days_from_approval
#
# Same chronological split and model parameters as the
# previous HistGradientBoosting experiment.
#
# Existing models and datasets are preserved.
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

PREVIOUS_METRICS_FILE = (
    MODEL_DIR / "hist_gradient_boosting_metrics.json"
)

MODEL_FILE = (
    MODEL_DIR / "delivery_risk_with_lead_time.joblib"
)

METRICS_FILE = (
    MODEL_DIR / "lead_time_metrics.json"
)

TRAIN_RATIO = 0.80
RANDOM_STATE = 42
THRESHOLD = 0.50


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )
    return pd.read_csv(path)


def main() -> None:

    print("=" * 75)
    print("SHIPSURE - GRADIENT BOOSTING WITH DELIVERY LEAD TIME")
    print("=" * 75)

    # --------------------------------------------------------
    # 1. LOAD DATA
    # --------------------------------------------------------

    print("\nLoading datasets...")

    master = load_csv(MASTER_FILE)
    orders = load_csv(ORDERS_FILE)

    with open(
        PREVIOUS_METRICS_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        previous_metrics = json.load(file)

    master["order_id"] = master["order_id"].astype("string")
    orders["order_id"] = orders["order_id"].astype("string")

    if master["order_id"].duplicated().any():
        raise ValueError("Duplicate IDs in master dataset.")

    if orders["order_id"].duplicated().any():
        raise ValueError("Duplicate IDs in raw orders.")

    # --------------------------------------------------------
    # 2. PREPARE DELIVERY PROMISE FEATURES
    # --------------------------------------------------------

    print("\nPreparing delivery-promise lead-time features...")

    timing_columns = [
        "order_id",
        "order_purchase_timestamp",
        "order_approved_at",
        "order_estimated_delivery_date",
    ]

    timing = orders[timing_columns].copy()

    for column in [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_estimated_delivery_date",
    ]:
        timing[column] = pd.to_datetime(
            timing[column],
            errors="coerce",
        )

    # Only retain the records that belong to our master dataset.
    timing = timing[
        timing["order_id"].isin(set(master["order_id"]))
    ].copy()

    if len(timing) != len(master):
        raise ValueError(
            "Raw timing data does not match master dataset row count."
        )

    if timing[
        [
            "order_purchase_timestamp",
            "order_approved_at",
            "order_estimated_delivery_date",
        ]
    ].isna().any().any():
        raise ValueError(
            "Missing timing data found for candidate orders."
        )

    # The estimate is date-only. Therefore, calculate calendar
    # day differences rather than treating its midnight timestamp
    # as an exact promised delivery time.
    purchase_date = (
        timing["order_purchase_timestamp"].dt.normalize()
    )

    approval_date = (
        timing["order_approved_at"].dt.normalize()
    )

    estimated_date = (
        timing["order_estimated_delivery_date"].dt.normalize()
    )

    timing["estimated_lead_days_from_purchase"] = (
        estimated_date - purchase_date
    ).dt.days

    timing["estimated_lead_days_from_approval"] = (
        estimated_date - approval_date
    ).dt.days

    lead_columns = [
        "estimated_lead_days_from_purchase",
        "estimated_lead_days_from_approval",
    ]

    for column in lead_columns:
        if (timing[column] < 0).any():
            raise ValueError(
                f"Negative values found in {column}."
            )

    # Check point-in-time availability of the features.
    # The dataset documentation identifies the estimate as
    # customer-facing information supplied at purchase.
    print(
        "Assumption: delivery estimate was available at purchase."
    )

    print("\nLead-time feature summary:")
    print(
        timing[lead_columns]
        .describe()
        .round(2)
        .to_string()
    )

    # --------------------------------------------------------
    # 3. JOIN FEATURES TO THE MASTER DATASET
    # --------------------------------------------------------

    print("\nJoining lead-time features...")

    timing_features = timing[
        [
            "order_id",
            "order_purchase_timestamp",
            "order_approved_at",
            *lead_columns,
        ]
    ].copy()

    master = master.merge(
        timing_features,
        on="order_id",
        how="left",
        validate="one_to_one",
    )

    if master[lead_columns].isna().any().any():
        raise ValueError(
            "Missing delivery-promise features after joining."
        )

    print("PASS  Lead-time features joined one-to-one.")
    print(f"Updated dataset rows: {len(master):,}")

    # --------------------------------------------------------
    # 4. RECREATE THE SAME CHRONOLOGICAL SPLIT
    # --------------------------------------------------------

    print("\nPreparing original chronological split...")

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

    if str(cutoff_time) != previous_metrics["cutoff_timestamp"]:
        raise ValueError(
            "Chronological cutoff differs from previous experiment."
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
    # 5. PREPARE MODEL INPUTS
    # --------------------------------------------------------

    print("\nPreparing model inputs...")

    excluded_columns = [
        "order_id",
        "is_late",
        "order_approved_at",
        "order_purchase_timestamp",
    ]

    feature_columns = [
        column
        for column in master.columns
        if column not in excluded_columns
    ]

    X_train = train_data[feature_columns].copy()
    X_test = test_data[feature_columns].copy()

    y_train = train_data["is_late"].astype(int)
    y_test = test_data["is_late"].astype(int)

    # Convert booleans to numeric values.
    for column in feature_columns:
        if pd.api.types.is_bool_dtype(X_train[column]):
            X_train[column] = X_train[column].astype("int8")
            X_test[column] = X_test[column].astype("int8")

        elif not pd.api.types.is_numeric_dtype(X_train[column]):
            X_train[column] = pd.to_numeric(
                X_train[column],
                errors="raise",
            )
            X_test[column] = pd.to_numeric(
                X_test[column],
                errors="raise",
            )

    if np.isinf(X_train.to_numpy(dtype=float)).any():
        raise ValueError("Infinite training values found.")

    if np.isinf(X_test.to_numpy(dtype=float)).any():
        raise ValueError("Infinite test values found.")

    print(f"Predictor count: {len(feature_columns)}")
    print(f"Training late rate: {y_train.mean() * 100:.2f}%")
    print(f"Testing late rate:  {y_test.mean() * 100:.2f}%")

    print("\nNew predictors:")
    for column in lead_columns:
        print(f"  - {column}")

    # --------------------------------------------------------
    # 6. DUMMY BASELINE
    # --------------------------------------------------------

    print("\nCalculating dummy baseline...")

    dummy = DummyClassifier(
        strategy="prior"
    )

    dummy.fit(X_train, y_train)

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
    # 7. TRAIN HISTOGRAM GRADIENT BOOSTING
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
    # 8. EVALUATE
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
    # 9. COMPARE WITH PREVIOUS EXPERIMENT
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("DELIVERY LEAD-TIME EXPERIMENT RESULTS")
    print("=" * 75)

    print("\nAverage Precision:")
    print(f"Dummy baseline:              {dummy_ap:.4f}")
    print(
        f"Previous Gradient Boosting: "
        f"{previous_metrics['average_precision']:.4f}"
    )
    print(f"With lead-time features:     {average_precision:.4f}")

    print("\nROC-AUC:")
    print(f"Previous Gradient Boosting: {previous_metrics['roc_auc']:.4f}")
    print(f"With lead-time features:    {roc_auc:.4f}")

    print("\nBrier score:")
    print(f"Dummy baseline:              {dummy_brier:.4f}")
    print(f"Previous Gradient Boosting: {previous_metrics['brier_score']:.4f}")
    print(f"With lead-time features:     {brier:.4f}")

    print("\nOther metrics at threshold 0.50:")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print(f"\nActual test late rate: {y_test.mean() * 100:.2f}%")
    print(f"Mean predicted risk:   {probabilities.mean() * 100:.2f}%")

    print("\nProbability distribution:")
    print(
        pd.Series(probabilities)
        .describe(
            percentiles=[0.50, 0.75, 0.90, 0.95, 0.99]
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
    # 10. SAVE EXPERIMENT SEPARATELY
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
        "experiment": "with_delivery_promise_lead_time",
        "prediction_point": "order approval",
        "split_method": "chronological",
        "cutoff_timestamp": str(cutoff_time),
        "training_rows": int(len(train_data)),
        "testing_rows": int(len(test_data)),
        "predictor_count": int(len(feature_columns)),
        "new_features": lead_columns,
        "training_late_rate": float(y_train.mean()),
        "testing_late_rate": float(y_test.mean()),
        "dummy_average_precision": float(dummy_ap),
        "previous_average_precision": float(
            previous_metrics["average_precision"]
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
    print("DELIVERY LEAD-TIME EXPERIMENT COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
