
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
)


# ============================================================
# SHIPSURE - BASELINE MODEL DIAGNOSTICS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "ml-service" / "models"

MASTER_FILE = PROCESSED_DIR / "shipsure_master_dataset.csv"
ORDERS_FILE = RAW_DIR / "olist_orders_dataset.csv"
MODEL_FILE = MODEL_DIR / "delivery_risk_baseline.joblib"
METRICS_FILE = MODEL_DIR / "baseline_metrics.json"

TRAIN_RATIO = 0.80
THRESHOLD = 0.50


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_csv(path)


def main() -> None:

    print("=" * 75)
    print("SHIPSURE - BASELINE MODEL DIAGNOSTICS")
    print("=" * 75)

    # --------------------------------------------------------
    # 1. LOAD THE EXISTING MODEL AND DATA
    # --------------------------------------------------------

    print("\nLoading existing model and datasets...")

    master = load_csv(MASTER_FILE)
    orders = load_csv(ORDERS_FILE)

    with open(METRICS_FILE, "r", encoding="utf-8") as file:
        saved_metrics = json.load(file)

    model = joblib.load(MODEL_FILE)

    master["order_id"] = master["order_id"].astype("string")
    orders["order_id"] = orders["order_id"].astype("string")

    orders["order_approved_at"] = pd.to_datetime(
        orders["order_approved_at"],
        errors="coerce",
    )

    print(f"Master rows: {len(master):,}")
    print(f"Saved test cutoff: {saved_metrics['cutoff_timestamp']}")

    # --------------------------------------------------------
    # 2. RECREATE THE ORIGINAL CHRONOLOGICAL SPLIT
    # --------------------------------------------------------

    print("\nReconstructing the original chronological split...")

    timeline = orders[
        ["order_id", "order_approved_at"]
    ].copy()

    if timeline["order_id"].duplicated().any():
        raise ValueError("Duplicate raw order IDs detected.")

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
        raise ValueError("Missing approval timestamp detected.")

    master = master.sort_values(
        "order_approved_at"
    ).reset_index(drop=True)

    split_position = int(len(master) * TRAIN_RATIO)

    cutoff_time = master.loc[
        split_position,
        "order_approved_at",
    ]

    train = master[
        master["order_approved_at"] < cutoff_time
    ].copy()

    test = master[
        master["order_approved_at"] >= cutoff_time
    ].copy()

    if str(cutoff_time) != saved_metrics["cutoff_timestamp"]:
        raise ValueError(
            "Reconstructed cutoff differs from saved model metrics."
        )

    print(f"Training rows: {len(train):,}")
    print(f"Testing rows:  {len(test):,}")
    print(f"Cutoff:        {cutoff_time}")

    # --------------------------------------------------------
    # 3. RECREATE MODEL INPUTS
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
    ]

    X_test = test[feature_columns].copy()

    for column in feature_columns:
        if pd.api.types.is_bool_dtype(X_test[column]):
            X_test[column] = X_test[column].astype(int)
        elif not pd.api.types.is_numeric_dtype(X_test[column]):
            X_test[column] = pd.to_numeric(
                X_test[column],
                errors="raise",
            )

    y_train = train["is_late"].astype(int)
    y_test = test["is_late"].astype(int)

    # --------------------------------------------------------
    # 4. GENERATE TEST PREDICTIONS
    # --------------------------------------------------------

    print("\nGenerating predictions with the saved model...")

    probabilities = model.predict_proba(X_test)[:, 1]

    result = pd.DataFrame({
        "approval_timestamp": test["order_approved_at"].to_numpy(),
        "actual": y_test.to_numpy(),
        "risk_probability": probabilities,
    })

    result["approval_month"] = (
        pd.to_datetime(result["approval_timestamp"])
        .dt.to_period("M")
        .astype(str)
    )

    result["predicted_late"] = (
        result["risk_probability"] >= THRESHOLD
    ).astype(int)

    # --------------------------------------------------------
    # 5. TRAIN VS TEST PREVALENCE
    # --------------------------------------------------------

    print("\nTraining vs testing late-delivery rate:")
    print("-" * 75)

    print(
        f"Training: {y_train.mean() * 100:.2f}% "
        f"({int(y_train.sum()):,}/{len(y_train):,})"
    )

    print(
        f"Testing:  {y_test.mean() * 100:.2f}% "
        f"({int(y_test.sum()):,}/{len(y_test):,})"
    )

    prevalence_difference = (
        y_test.mean() - y_train.mean()
    ) * 100

    print(
        f"Difference: {prevalence_difference:+.2f} percentage points"
    )

    # --------------------------------------------------------
    # 6. MONTHLY LATE-RATE DISTRIBUTION
    # --------------------------------------------------------

    print("\nMonthly delivery performance across the full cohort:")
    print("-" * 75)

    full = master.copy()

    full["approval_month"] = (
        full["order_approved_at"]
        .dt.to_period("M")
        .astype(str)
    )

    full["split"] = np.where(
        full["order_approved_at"] < cutoff_time,
        "Train",
        "Test",
    )

    monthly = (
        full.groupby(
            ["approval_month", "split"],
            observed=True,
        )
        .agg(
            orders=("is_late", "size"),
            late_orders=("is_late", "sum"),
        )
        .reset_index()
    )

    monthly["late_rate_pct"] = (
        monthly["late_orders"]
        / monthly["orders"]
        * 100
    )

    print(
        monthly.to_string(
            index=False,
            formatters={
                "late_rate_pct": "{:.2f}%".format,
            },
        )
    )

    # --------------------------------------------------------
    # 7. MONTHLY MODEL PERFORMANCE IN TEST PERIOD
    # --------------------------------------------------------

    print("\nModel performance by test month:")
    print("-" * 75)

    monthly_results = []

    for month, group in result.groupby(
        "approval_month",
        sort=True,
    ):

        actual = group["actual"]
        scores = group["risk_probability"]
        predicted = group["predicted_late"]

        ap = (
            average_precision_score(actual, scores)
            if actual.sum() > 0
            else np.nan
        )

        auc = (
            roc_auc_score(actual, scores)
            if actual.nunique() == 2
            else np.nan
        )

        precision = precision_score(
            actual,
            predicted,
            zero_division=0,
        )

        recall = recall_score(
            actual,
            predicted,
            zero_division=0,
        )

        monthly_results.append({
            "month": month,
            "orders": len(group),
            "late_orders": int(actual.sum()),
            "late_rate_pct": actual.mean() * 100,
            "average_risk_pct": scores.mean() * 100,
            "average_precision": ap,
            "roc_auc": auc,
            "precision_at_050": precision,
            "recall_at_050": recall,
        })

    monthly_model = pd.DataFrame(monthly_results)

    print(
        monthly_model.to_string(
            index=False,
            formatters={
                "late_rate_pct": "{:.2f}%".format,
                "average_risk_pct": "{:.2f}%".format,
                "average_precision": lambda x: (
                    f"{x:.4f}" if pd.notna(x) else "N/A"
                ),
                "roc_auc": lambda x: (
                    f"{x:.4f}" if pd.notna(x) else "N/A"
                ),
                "precision_at_050": "{:.4f}".format,
                "recall_at_050": "{:.4f}".format,
            },
        )
    )

    # --------------------------------------------------------
    # 8. PREDICTION DISTRIBUTION
    # --------------------------------------------------------

    print("\nTest prediction probability distribution:")
    print("-" * 75)

    print(
        result["risk_probability"]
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

    flagged = int(result["predicted_late"].sum())

    print(
        f"\nOrders flagged at threshold {THRESHOLD:.2f}: "
        f"{flagged:,} ({flagged / len(result) * 100:.2f}%)"
    )

    # --------------------------------------------------------
    # 9. OVERALL TEST METRICS
    # --------------------------------------------------------

    print("\nOverall test metrics:")
    print("-" * 75)

    print(
        f"Average Precision: "
        f"{average_precision_score(y_test, probabilities):.4f}"
    )

    print(
        f"ROC-AUC:           "
        f"{roc_auc_score(y_test, probabilities):.4f}"
    )

    print(
        f"Actual late rate:  "
        f"{y_test.mean() * 100:.2f}%"
    )

    print(
        f"Mean predicted risk: "
        f"{probabilities.mean() * 100:.2f}%"
    )

    print("\n" + "=" * 75)
    print("BASELINE DIAGNOSTICS COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
