
from pathlib import Path
import json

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


# ============================================================================
# SHIPSURE - LEAD-TIME ABLATION WITH CHRONOLOGICAL VALIDATION
# ============================================================================

ROOT = Path(__file__).resolve().parents[2]
MASTER_FILE = ROOT / "data/processed/shipsure_master_dataset.csv"
ORDERS_FILE = ROOT / "data/raw/olist_orders_dataset.csv"
BASELINE_FILE = ROOT / "ml-service/models/hist_gradient_boosting_metrics.json"
OUTPUT_FILE = ROOT / "ml-service/models/lead_time_ablation_three_way_metrics.json"

LEAD_COLUMNS = [
    "estimated_lead_days_from_purchase",
    "estimated_lead_days_from_approval",
]

TIME_COLUMNS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_estimated_delivery_date",
]

EXCLUDED_COLUMNS = {"order_id", "is_late", *TIME_COLUMNS}

TRAIN_FRACTION = 0.70
TEST_START_FRACTION = 0.80
TARGET_REVIEW_RATE = 0.10

MODEL_PARAMETERS = {
    "loss": "log_loss",
    "learning_rate": 0.05,
    "max_iter": 250,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 50,
    "l2_regularization": 5.0,
    "early_stopping": False,
    "class_weight": None,
    "random_state": 42,
    "verbose": 0,
}


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    return pd.read_csv(path)


def prepare_data(master: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    """Validate existing lead-time features against raw timestamps."""

    master = master.copy()
    orders = orders.copy()

    master["order_id"] = master["order_id"].astype("string")
    orders["order_id"] = orders["order_id"].astype("string")

    for name, frame in [("master", master), ("raw orders", orders)]:
        if frame["order_id"].isna().any() or frame["order_id"].duplicated().any():
            raise ValueError(f"Null or duplicate order IDs in {name}.")

    missing = set(LEAD_COLUMNS) - set(master.columns)
    if missing:
        raise ValueError(
            f"Master dataset missing lead-time features: {sorted(missing)}"
        )

    timing = orders.loc[
        orders["order_id"].isin(set(master["order_id"])),
        ["order_id", *TIME_COLUMNS],
    ].copy()

    if len(timing) != len(master) or set(timing["order_id"]) != set(master["order_id"]):
        raise ValueError("Raw timing IDs do not exactly match master dataset IDs.")

    for col in TIME_COLUMNS:
        timing[col] = pd.to_datetime(timing[col], errors="coerce")

    if timing[TIME_COLUMNS].isna().any().any():
        raise ValueError("Missing raw timestamps in candidate orders.")

    purchase = timing["order_purchase_timestamp"]
    approval = timing["order_approved_at"]
    estimated = timing["order_estimated_delivery_date"]

    if (purchase > approval).any():
        raise ValueError("Purchase timestamp occurs after approval.")

    if (estimated.dt.normalize() < approval.dt.normalize()).any():
        raise ValueError("Estimated delivery date precedes approval date.")

    timing[LEAD_COLUMNS[0]] = (
        estimated.dt.normalize() - purchase.dt.normalize()
    ).dt.days

    timing[LEAD_COLUMNS[1]] = (
        estimated.dt.normalize() - approval.dt.normalize()
    ).dt.days

    lookup = timing.set_index("order_id")

    for col in [*TIME_COLUMNS, *LEAD_COLUMNS]:
        expected = master["order_id"].map(lookup[col])

        if col in master.columns:
            if col in TIME_COLUMNS:
                actual = pd.to_datetime(master[col], errors="coerce")
                mismatch = actual.isna() | expected.isna() | actual.ne(expected)
            else:
                actual = pd.to_numeric(master[col], errors="coerce").to_numpy(float)
                wanted = pd.to_numeric(expected, errors="coerce").to_numpy(float)
                mismatch = ~np.isclose(
                    actual, wanted, rtol=0, atol=1e-9, equal_nan=False
                )

            if np.asarray(mismatch).any():
                raise ValueError(
                    f"{col} does not match raw timestamp reconstruction."
                )

        master[col] = expected.to_numpy()

    print("PASS  Existing lead-time features match raw timestamp reconstruction.")
    print("PASS  Raw timestamps aligned with master order IDs.")

    return master


def numeric_features(
    frame: pd.DataFrame,
    columns: list[str],
    label: str,
) -> pd.DataFrame:

    X = frame[columns].copy()

    for col in columns:
        if pd.api.types.is_bool_dtype(X[col]):
            X[col] = X[col].astype("int8")
        elif not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = pd.to_numeric(X[col], errors="raise")

    if np.isinf(X.to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError(f"Infinite feature values found in {label}.")

    return X


def select_threshold(validation_probabilities: np.ndarray) -> tuple[float, float]:
    """Select a score threshold on validation data for a 10% review queue."""

    k = max(
        1,
        int(np.ceil(len(validation_probabilities) * TARGET_REVIEW_RATE)),
    )

    threshold = float(np.sort(validation_probabilities)[-k])
    achieved_rate = float(np.mean(validation_probabilities >= threshold))

    return threshold, achieved_rate


def evaluate(
    y_true: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
) -> dict:

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    flagged = fp + tp

    return {
        "average_precision": float(
            average_precision_score(y_true, probabilities)
        ),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "threshold": float(threshold),
        "predicted_high_risk": int(flagged),
        "review_queue_rate": float(flagged / len(y_true)),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "confusion_matrix": [
            [int(tn), int(fp)],
            [int(fn), int(tp)],
        ],
    }


def run_variant(
    label: str,
    columns: list[str],
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    y_train: pd.Series,
    y_validation: pd.Series,
    y_test: pd.Series,
) -> dict:

    print(f"\nTraining {label} ({len(columns)} predictors)...")

    X_train = numeric_features(train, columns, f"{label} training")
    X_validation = numeric_features(
        validation, columns, f"{label} validation"
    )
    X_test = numeric_features(test, columns, f"{label} test")

    model = HistGradientBoostingClassifier(**MODEL_PARAMETERS)
    model.fit(X_train, y_train)

    print(f"Completed iterations: {model.n_iter_}")

    validation_probabilities = model.predict_proba(X_validation)[:, 1]

    threshold, validation_queue = select_threshold(
        validation_probabilities
    )

    test_probabilities = model.predict_proba(X_test)[:, 1]

    return {
        "predictor_count": len(columns),
        "feature_names": columns,
        "validation_selected_threshold": threshold,
        "validation_achieved_review_rate": validation_queue,
        "validation_metrics": evaluate(
            y_validation, validation_probabilities, threshold
        ),
        "test_metrics": evaluate(
            y_test, test_probabilities, threshold
        ),
        "iterations_completed": int(model.n_iter_),
    }


def main() -> None:

    print("=" * 75)
    print("SHIPSURE - LEAD-TIME ABLATION WITH VALIDATION THRESHOLDS")
    print("=" * 75)

    print("\nLoading datasets...")

    master = load_csv(MASTER_FILE)
    orders = load_csv(ORDERS_FILE)

    with BASELINE_FILE.open("r", encoding="utf-8") as file:
        baseline = json.load(file)

    if "cutoff_timestamp" not in baseline:
        raise ValueError("Baseline metrics file has no cutoff_timestamp.")

    if "is_late" not in master.columns:
        raise ValueError("Master dataset has no is_late target.")

    master = prepare_data(master, orders)

    master["order_approved_at"] = pd.to_datetime(
        master["order_approved_at"], errors="coerce"
    )

    if master["order_approved_at"].isna().any():
        raise ValueError("Missing approval timestamps.")

    master = master.sort_values(
        "order_approved_at"
    ).reset_index(drop=True)

    # Preserve the original held-out 20% test period.
    test_cutoff = pd.Timestamp(baseline["cutoff_timestamp"])

    reconstructed_test_cutoff = master.loc[
        int(len(master) * TEST_START_FRACTION),
        "order_approved_at",
    ]

    if str(reconstructed_test_cutoff) != str(test_cutoff):
        raise ValueError(
            "Original 80/20 test cutoff does not match. "
            f"Stored={test_cutoff}; reconstructed={reconstructed_test_cutoff}."
        )

    train_cutoff = master.loc[
        int(len(master) * TRAIN_FRACTION),
        "order_approved_at",
    ]

    if train_cutoff >= test_cutoff:
        raise ValueError("Training cutoff must precede test cutoff.")

    train = master.loc[
        master["order_approved_at"] < train_cutoff
    ].copy()

    validation = master.loc[
        (master["order_approved_at"] >= train_cutoff)
        & (master["order_approved_at"] < test_cutoff)
    ].copy()

    test = master.loc[
        master["order_approved_at"] >= test_cutoff
    ].copy()

    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("A chronological partition is empty.")

    if len(train) + len(validation) + len(test) != len(master):
        raise AssertionError("Chronological partitions do not cover all rows.")

    print("\nChronological partitions:")
    print(f"Training:   {len(train):,} (first 70%)")
    print(f"Validation: {len(validation):,} (next 10%)")
    print(f"Test:       {len(test):,} (final 20%)")
    print(f"Training cutoff: {train_cutoff}")
    print(f"Test cutoff:     {test_cutoff}")

    columns_76 = [
        col for col in master.columns
        if col not in EXCLUDED_COLUMNS
    ]

    columns_74 = [
        col for col in columns_76
        if col not in LEAD_COLUMNS
    ]

    if len(columns_74) != 74 or len(columns_76) != 76:
        raise ValueError(
            f"Expected 74/76 features; found "
            f"{len(columns_74)}/{len(columns_76)}."
        )

    if set(columns_76) - set(columns_74) != set(LEAD_COLUMNS):
        raise AssertionError(
            "The two variants differ by more than the two lead-time features."
        )

    y_train = train["is_late"].astype(int)
    y_validation = validation["is_late"].astype(int)
    y_test = test["is_late"].astype(int)

    for label, target in [
        ("training", y_train),
        ("validation", y_validation),
        ("test", y_test),
    ]:
        if target.nunique() != 2:
            raise ValueError(f"Both target classes are required in {label} data.")

    print(
        f"\nLate rate — train: {y_train.mean():.2%}; "
        f"validation: {y_validation.mean():.2%}; "
        f"test: {y_test.mean():.2%}"
    )

    print("Feature variants: 74 without lead-time features; 76 with both.")

    result_74 = run_variant(
        "74-feature model",
        columns_74,
        train,
        validation,
        test,
        y_train,
        y_validation,
        y_test,
    )

    result_76 = run_variant(
        "76-feature model",
        columns_76,
        train,
        validation,
        test,
        y_train,
        y_validation,
        y_test,
    )

    # Dummy baseline uses training prevalence and the same held-out test set.
    X_train_dummy = numeric_features(train, columns_74, "dummy training")
    X_test_dummy = numeric_features(test, columns_74, "dummy test")

    dummy = DummyClassifier(strategy="prior").fit(
        X_train_dummy, y_train
    )

    dummy_probabilities = dummy.predict_proba(X_test_dummy)[:, 1]

    dummy_metrics = {
        "average_precision": float(
            average_precision_score(y_test, dummy_probabilities)
        ),
        "brier_score": float(
            brier_score_loss(y_test, dummy_probabilities)
        ),
    }

    print("\n" + "=" * 75)
    print("HELD-OUT TEST RESULTS — THRESHOLDS SELECTED ON VALIDATION")
    print("=" * 75)

    rows = []

    for label, result in [
        ("74 features", result_74),
        ("76 features", result_76),
    ]:

        m = result["test_metrics"]

        rows.append({
            "Model": label,
            "Val_threshold": result["validation_selected_threshold"],
            "Val_queue_%": result["validation_achieved_review_rate"] * 100,
            "Test_queue_%": m["review_queue_rate"] * 100,
            "AP": m["average_precision"],
            "ROC_AUC": m["roc_auc"],
            "Brier": m["brier_score"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "F1": m["f1"],
            "TP": m["true_positives"],
            "FP": m["false_positives"],
        })

        print(f"\n{label} test confusion matrix [ [TN, FP], [FN, TP] ]:")
        print(np.array(m["confusion_matrix"]))

    comparison = pd.DataFrame(rows).set_index("Model")

    print("\n" + comparison.round(5).to_string())
    print(f"\nDummy test AP: {dummy_metrics['average_precision']:.5f}")
    print(f"Dummy test Brier: {dummy_metrics['brier_score']:.5f}")

    output = {
        "experiment": "lead_time_feature_ablation_three_way_temporal_split",
        "split_method": "chronological 70% train / 10% validation / 20% test",
        "training_cutoff_timestamp": str(train_cutoff),
        "test_cutoff_timestamp": str(test_cutoff),
        "training_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "testing_rows": int(len(test)),
        "target_review_rate": TARGET_REVIEW_RATE,
        "model_parameters": MODEL_PARAMETERS,
        "removed_features_in_74_variant": LEAD_COLUMNS,
        "dummy_test_metrics": dummy_metrics,
        "without_lead_time_74_features": result_74,
        "with_lead_time_76_features": result_76,
        "note": (
            "Thresholds were selected using only the chronological validation "
            "partition to target a 10% review queue, then applied unchanged "
            "to the held-out test partition. Tied validation scores can cause "
            "the achieved validation queue to exceed 10%. No existing model "
            "artifact or processed dataset was overwritten."
        ),
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print(f"\nMetrics saved: {OUTPUT_FILE}")
    print("No existing model artifacts or processed datasets were modified.")
    print("\nLEAD-TIME ABLATION COMPLETED")


if __name__ == "__main__":
    main()
