
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline


# ============================================================
# SHIPSURE - FIRST DELIVERY RISK BASELINE MODEL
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
    MODEL_DIR / "delivery_risk_baseline.joblib"
)

METRICS_FILE = (
    MODEL_DIR / "baseline_metrics.json"
)

RANDOM_STATE = 42
TRAIN_RATIO = 0.80


# ============================================================
# 1. LOAD DATA
# ============================================================

def load_csv(path: Path) -> pd.DataFrame:

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    return pd.read_csv(path)


def main():

    print("=" * 75)
    print("SHIPSURE - DELIVERY RISK BASELINE MODEL")
    print("=" * 75)

    print("\nLoading datasets...")

    master = load_csv(MASTER_FILE)
    orders = load_csv(ORDERS_FILE)

    master["order_id"] = master["order_id"].astype("string")
    orders["order_id"] = orders["order_id"].astype("string")

    orders["order_approved_at"] = pd.to_datetime(
        orders["order_approved_at"],
        errors="coerce",
    )

    print(f"Master dataset rows: {len(master):,}")

    if master["order_id"].duplicated().any():
        raise ValueError("Duplicate order IDs found.")

    # --------------------------------------------------------
    # 2. RECONSTRUCT APPROVAL TIMELINE
    # --------------------------------------------------------

    print("\nPreparing chronological split...")

    timeline = orders[
        ["order_id", "order_approved_at"]
    ].copy()

    if timeline["order_id"].duplicated().any():
        raise ValueError("Duplicate IDs in raw orders.")

    timeline = timeline.dropna(
        subset=["order_approved_at"]
    )

    master = master.merge(
        timeline,
        on="order_id",
        how="left",
        validate="one_to_one",
    )

    if master["order_approved_at"].isna().any():
        raise ValueError(
            "Missing approval timestamps in master dataset."
        )

    # Sort all orders by their prediction timestamp.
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

    # All orders with the same cutoff timestamp go into test.
    train_mask = (
        master["order_approved_at"] < cutoff_time
    )

    test_mask = (
        master["order_approved_at"] >= cutoff_time
    )

    train_data = master.loc[train_mask].copy()
    test_data = master.loc[test_mask].copy()

    if train_data.empty or test_data.empty:
        raise ValueError(
            "Chronological train/test split produced an empty set."
        )

    print(f"Training orders: {len(train_data):,}")
    print(f"Testing orders:  {len(test_data):,}")
    print(f"Test cutoff:     {cutoff_time}")

    print(
        f"Training period: "
        f"{train_data['order_approved_at'].min()} "
        f"to {train_data['order_approved_at'].max()}"
    )

    print(
        f"Testing period:  "
        f"{test_data['order_approved_at'].min()} "
        f"to {test_data['order_approved_at'].max()}"
    )

    # --------------------------------------------------------
    # 3. PREPARE FEATURES AND TARGET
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

    X_train = train_data[feature_columns].copy()
    X_test = test_data[feature_columns].copy()

    y_train = train_data["is_late"].astype(int)
    y_test = test_data["is_late"].astype(int)

    # Convert boolean predictors into numeric values.
    for column in feature_columns:

        if pd.api.types.is_bool_dtype(X_train[column]):
            X_train[column] = X_train[column].astype(int)
            X_test[column] = X_test[column].astype(int)

        elif not pd.api.types.is_numeric_dtype(X_train[column]):

            try:
                X_train[column] = pd.to_numeric(
                    X_train[column],
                    errors="raise",
                )

                X_test[column] = pd.to_numeric(
                    X_test[column],
                    errors="raise",
                )

            except (ValueError, TypeError) as error:
                raise ValueError(
                    f"Non-numeric feature found: {column}"
                ) from error

    if np.isinf(
        X_train.to_numpy(dtype=float)
    ).any() or np.isinf(
        X_test.to_numpy(dtype=float)
    ).any():
        raise ValueError(
            "Infinite values found in model inputs."
        )

    if y_train.nunique() < 2:
        raise ValueError(
            "Training data must contain both target classes."
        )

    if y_test.nunique() < 2:
        raise ValueError(
            "Testing data must contain both target classes."
        )

    print(f"Predictor count: {len(feature_columns)}")
    print(f"Training late rate: {y_train.mean() * 100:.2f}%")
    print(f"Testing late rate:  {y_test.mean() * 100:.2f}%")

    # --------------------------------------------------------
    # 4. DUMMY BASELINE
    # --------------------------------------------------------

    print("\nTraining dummy baseline...")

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

    print(
        f"Dummy baseline Average Precision: "
        f"{dummy_ap:.4f}"
    )

    # --------------------------------------------------------
    # 5. RANDOM FOREST MODEL
    # --------------------------------------------------------

    print("\nTraining Random Forest model...")
    print("This may take some time for the full dataset.")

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
                    class_weight="balanced_subsample",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    model.fit(
        X_train,
        y_train,
    )

    # --------------------------------------------------------
    # 6. EVALUATE MODEL
    # --------------------------------------------------------

    print("\nEvaluating model...")

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    predictions = (
        probabilities >= 0.50
    ).astype(int)

    average_precision = average_precision_score(
        y_test,
        probabilities,
    )

    roc_auc = roc_auc_score(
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

    print("\n" + "=" * 75)
    print("RANDOM FOREST EVALUATION")
    print("=" * 75)

    print(f"\nAverage Precision (PR-AUC): {average_precision:.4f}")
    print(f"ROC-AUC:                    {roc_auc:.4f}")
    print(f"Precision (threshold 0.50): {precision:.4f}")
    print(f"Recall (threshold 0.50):    {recall:.4f}")
    print(f"F1-score (threshold 0.50):  {f1:.4f}")

    print("\nConfusion Matrix:")
    print("Rows = Actual | Columns = Predicted")
    print("                 Predicted On-time   Predicted Late")
    print(f"Actual On-time       {matrix[0, 0]:>8,}          {matrix[0, 1]:>8,}")
    print(f"Actual Late          {matrix[1, 0]:>8,}          {matrix[1, 1]:>8,}")

    print("\nDummy vs Random Forest:")
    print(f"Dummy Average Precision:        {dummy_ap:.4f}")
    print(f"Random Forest Average Precision: {average_precision:.4f}")

    # --------------------------------------------------------
    # 7. TOP FEATURE IMPORTANCES
    # --------------------------------------------------------

    print("\nTop 15 feature importances:")
    print("-" * 75)

    imputer = model.named_steps["imputer"]
    classifier = model.named_steps["classifier"]

    transformed_names = imputer.get_feature_names_out(
        feature_columns
    )

    importances = pd.DataFrame(
        {
            "feature": transformed_names,
            "importance": classifier.feature_importances_,
        }
    ).sort_values(
        "importance",
        ascending=False,
    )

    print(
        importances.head(15)
        .to_string(index=False)
    )

    # --------------------------------------------------------
    # 8. SAVE MODEL AND METRICS
    # --------------------------------------------------------

    print("\nSaving model and evaluation metrics...")

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        model,
        MODEL_FILE,
    )

    metrics = {
        "model": "RandomForestClassifier",
        "prediction_point": "order approval",
        "split_method": "chronological",
        "cutoff_timestamp": str(cutoff_time),
        "training_rows": int(len(train_data)),
        "testing_rows": int(len(test_data)),
        "predictor_count": int(len(feature_columns)),
        "training_late_rate": float(y_train.mean()),
        "testing_late_rate": float(y_test.mean()),
        "dummy_average_precision": float(dummy_ap),
        "average_precision": float(average_precision),
        "roc_auc": float(roc_auc),
        "precision_at_0_50": float(precision),
        "recall_at_0_50": float(recall),
        "f1_at_0_50": float(f1),
        "confusion_matrix": matrix.tolist(),
        "threshold": 0.50,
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

    print(f"\nModel saved: {MODEL_FILE}")
    print(f"Metrics saved: {METRICS_FILE}")

    print("\n" + "=" * 75)
    print("BASELINE MODEL TRAINING COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
