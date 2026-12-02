
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline


# ============================================================
# SHIPSURE - RANDOM FOREST WITHOUT CALENDAR MONTH/YEAR
#
# Experiment:
# Remove purchase_month, approval_month,
# purchase_year and approval_year.
#
# Everything else stays the same:
# - Same master dataset
# - Same chronological split
# - Same Random Forest hyperparameters
# - No class weighting
#
# The existing models are preserved.
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "ml-service" / "models"

MASTER_FILE = PROCESSED_DIR / "shipsure_master_dataset.csv"
ORDERS_FILE = RAW_DIR / "olist_orders_dataset.csv"

UNWEIGHTED_METRICS_FILE = MODEL_DIR / "unweighted_metrics.json"

MODEL_FILE = MODEL_DIR / "delivery_risk_no_calendar.joblib"
METRICS_FILE = MODEL_DIR / "no_calendar_metrics.json"

TRAIN_RATIO = 0.80
RANDOM_STATE = 42
THRESHOLD = 0.50

CALENDAR_COLUMNS_TO_REMOVE = [
    "purchase_month",
    "approval_month",
    "purchase_year",
    "approval_year",
]


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_csv(path)


def main() -> None:

    print("=" * 75)
    print("SHIPSURE - RANDOM FOREST WITHOUT CALENDAR FEATURES")
    print("=" * 75)

    # --------------------------------------------------------
    # 1. LOAD DATA
    # --------------------------------------------------------

    print("\nLoading datasets...")

    master = load_csv(MASTER_FILE)
    orders = load_csv(ORDERS_FILE)

    master["order_id"] = master["order_id"].astype("string")
    orders["order_id"] = orders["order_id"].astype("string")

    orders["order_approved_at"] = pd.to_datetime(
        orders["order_approved_at"],
        errors="coerce",
    )

    with open(
        UNWEIGHTED_METRICS_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        original_metrics = json.load(file)

    # --------------------------------------------------------
    # 2. RECREATE THE SAME CHRONOLOGICAL SPLIT
    # --------------------------------------------------------

    print("\nPreparing chronological split...")

    timeline = orders[
        ["order_id", "order_approved_at"]
    ].dropna(
        subset=["order_approved_at"]
    )

    if timeline["order_id"].duplicated().any():
        raise ValueError("Duplicate order IDs in raw timeline.")

    master = master.merge(
        timeline,
        on="order_id",
        how="left",
        validate="one_to_one",
    )

    if master["order_approved_at"].isna().any():
        raise ValueError("Missing approval timestamps.")

    master = master.sort_values(
        "order_approved_at"
    ).reset_index(drop=True)

    split_position = int(len(master) * TRAIN_RATIO)

    cutoff_time = master.loc[
        split_position,
        "order_approved_at",
    ]

    if str(cutoff_time) != original_metrics["cutoff_timestamp"]:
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
    # 3. PREPARE FEATURES
    # --------------------------------------------------------

    excluded_columns = [
        "order_id",
        "is_late",
        "order_approved_at",
    ]

    feature_columns = [
        column
        for column in master.columns
        if column not in excluded_columns
        and column not in CALENDAR_COLUMNS_TO_REMOVE
    ]

    missing_calendar_columns = [
        column
        for column in CALENDAR_COLUMNS_TO_REMOVE
        if column not in master.columns
    ]

    if missing_calendar_columns:
        raise ValueError(
            f"Expected calendar columns missing: "
            f"{missing_calendar_columns}"
        )

    X_train = train_data[feature_columns].copy()
    X_test = test_data[feature_columns].copy()

    y_train = train_data["is_late"].astype(int)
    y_test = test_data["is_late"].astype(int)

    for column in feature_columns:

        if pd.api.types.is_bool_dtype(X_train[column]):
            X_train[column] = X_train[column].astype(int)
            X_test[column] = X_test[column].astype(int)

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
        raise ValueError("Infinite values in training features.")

    if np.isinf(X_test.to_numpy(dtype=float)).any():
        raise ValueError("Infinite values in test features.")

    print(f"\nRemoved features: {CALENDAR_COLUMNS_TO_REMOVE}")
    print(f"Remaining predictors: {len(feature_columns)}")
    print(f"Training late rate: {y_train.mean() * 100:.2f}%")
    print(f"Testing late rate:  {y_test.mean() * 100:.2f}%")

    # --------------------------------------------------------
    # 4. DUMMY BASELINE
    # --------------------------------------------------------

    dummy = DummyClassifier(strategy="prior")
    dummy.fit(X_train, y_train)

    dummy_probabilities = dummy.predict_proba(X_test)[:, 1]

    dummy_ap = average_precision_score(
        y_test,
        dummy_probabilities,
    )

    dummy_brier = brier_score_loss(
        y_test,
        dummy_probabilities,
    )

    # --------------------------------------------------------
    # 5. TRAIN RANDOM FOREST
    # --------------------------------------------------------

    print("\nTraining Random Forest without calendar month/year...")

    model = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    add_indicator=True,
                ),
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=16,
                    min_samples_leaf=20,
                    max_features="sqrt",
                    class_weight=None,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)

    # --------------------------------------------------------
    # 6. EVALUATE
    # --------------------------------------------------------

    print("\nEvaluating model...")

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    ap = average_precision_score(y_test, probabilities)
    roc_auc = roc_auc_score(y_test, probabilities)
    brier = brier_score_loss(y_test, probabilities)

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
    # 7. REPORT COMPARISON
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("CALENDAR-FEATURE ABLATION RESULTS")
    print("=" * 75)

    print("\nAverage Precision:")
    print(f"Dummy baseline:          {dummy_ap:.4f}")
    print(
        f"Original unweighted RF:  "
        f"{original_metrics['average_precision']:.4f}"
    )
    print(f"No-calendar RF:          {ap:.4f}")

    print("\nROC-AUC:")
    print(f"No-calendar RF:          {roc_auc:.4f}")

    print("\nBrier score:")
    print(f"Dummy baseline:          {dummy_brier:.4f}")
    print(f"No-calendar RF:          {brier:.4f}")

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
    print(f"Actual On-time       {matrix[0, 0]:>8,}          {matrix[0, 1]:>8,}")
    print(f"Actual Late          {matrix[1, 0]:>8,}          {matrix[1, 1]:>8,}")

    # --------------------------------------------------------
    # 8. FEATURE IMPORTANCE
    # --------------------------------------------------------

    print("\nTop 10 feature importances:")
    print("-" * 75)

    imputer = model.named_steps["imputer"]
    classifier = model.named_steps["classifier"]

    transformed_names = imputer.get_feature_names_out(
        feature_columns
    )

    importance_table = pd.DataFrame({
        "feature": transformed_names,
        "importance": classifier.feature_importances_,
    }).sort_values(
        "importance",
        ascending=False,
    )

    print(
        importance_table.head(10)
        .to_string(index=False)
    )

    # --------------------------------------------------------
    # 9. SAVE SEPARATELY
    # --------------------------------------------------------

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(model, MODEL_FILE)

    metrics = {
        "model": "RandomForestClassifier",
        "experiment": "without_purchase_approval_month_and_year",
        "class_weight": None,
        "prediction_point": "order approval",
        "split_method": "chronological",
        "cutoff_timestamp": str(cutoff_time),
        "training_rows": int(len(train_data)),
        "testing_rows": int(len(test_data)),
        "predictor_count": int(len(feature_columns)),
        "removed_features": CALENDAR_COLUMNS_TO_REMOVE,
        "dummy_average_precision": float(dummy_ap),
        "original_unweighted_average_precision": float(
            original_metrics["average_precision"]
        ),
        "average_precision": float(ap),
        "roc_auc": float(roc_auc),
        "brier_score": float(brier),
        "dummy_brier_score": float(dummy_brier),
        "mean_predicted_risk": float(probabilities.mean()),
        "precision_at_0_50": float(precision),
        "recall_at_0_50": float(recall),
        "f1_at_0_50": float(f1),
        "confusion_matrix": matrix.tolist(),
        "threshold": THRESHOLD,
        "random_state": RANDOM_STATE,
    }

    with open(
        METRICS_FILE,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=4)

    print("\nSaved model:")
    print(MODEL_FILE)

    print("\nSaved metrics:")
    print(METRICS_FILE)

    print("\n" + "=" * 75)
    print("CALENDAR-FEATURE ABLATION COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
