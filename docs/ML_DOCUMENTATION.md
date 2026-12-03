# ShipSure — Machine Learning Documentation

## 1. Prediction objective

ShipSure performs binary classification for an eligible e-commerce order:

- `1`: actual delivery calendar date is later than the estimated delivery calendar date (late).
- `0`: actual delivery calendar date is on or before the estimated delivery calendar date (on time).

The application presents a risk estimate to support review. It does not guarantee an outcome.

## 2. Final model

| Item | Value |
|---|---|
| Estimator | `HistGradientBoostingClassifier` |
| Artifact | `ml-service/models/shipsure_delivery_risk_v1.joblib` |
| Artifact version | `1.0.0` |
| Predictor count | 76 |
| Threshold | `0.1356802968373147` |

The FastAPI startup validation checks the artifact structure, estimator input dimension, feature names and order, class order, threshold, and equality between the packaged feature schema and `FEATURE_COLUMNS`.

## 3. Recorded validation metrics

| Metric | Value |
|---|---:|
| Average Precision | 0.1211 |
| ROC-AUC | 0.6765 |
| Brier Score | 0.0550 |

These values are the recorded validation metrics for the packaged model. They indicate moderate discrimination on the evaluation data. Because the positive class is relatively uncommon, Average Precision is particularly relevant. The Brier Score is a probability-error metric; it does not by itself establish perfect calibration.

Do not describe the model as highly accurate or production validated. The training and evaluation data is historical and Brazil-specific.

## 4. Threshold interpretation

The threshold was selected to produce a nominal top-10% risk review queue on validation data. For a returned probability/score `p`:

- high risk when `p >= threshold`;
- otherwise classified below the high-risk threshold.

The threshold is a review prioritization choice, not a universal business rule. Its real-world operating characteristics may change with population, geography, season, and prevalence.

## 5. Feature engineering

`InferenceFeatureBuilder` produces a one-row pandas DataFrame with the exact ordered 76 predictors expected by the model. Feature groups include:

- order composition and item counts;
- merchandise and freight amounts;
- product category, weight, and volume information;
- customer and seller geolocation availability and distances;
- seller historical completed-order and late-delivery statistics;
- purchase and approval calendar/time features; and
- estimated lead-time features.

The feature builder reads the reference CSVs described in `DATASET_PROFILE.md`. Seller historical features are constructed relative to the order's approval time to avoid using future seller outcomes for that order.

## 6. Inference API

The ML service exposes:

- `GET /health`
- `GET /model-info`
- `POST /predict` for the legacy feature-level contract
- `POST /predict-order` for order and item input
- `/reference/customers`
- `/reference/products`
- `/reference/sellers`
- `/reference/sample-order`

The reference search index includes product–seller relationships so a seller can be checked against the selected product.

## 7. Historical integration smoke test

A historical Olist order was submitted through ASP.NET Core to FastAPI. The API returned model version `1.0.0`, a probability of `0.019392`, threshold `0.13568`, and `LOW` risk. The ASP.NET API saved the record to PostgreSQL and retrieved it by prediction ID. This is an integration smoke test, not an independent assessment of model quality.

## 8. Reproducibility and limitations

The deployed model artifact is not retrained at application startup. It is loaded and schema-validated. The current release intentionally does not introduce online learning, model monitoring, automated drift detection, recalibration, or new model training.
