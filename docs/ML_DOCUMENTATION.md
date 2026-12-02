# ShipSure — Machine Learning Documentation

**Last updated:** 2026-12-02

## Objective

Estimate the risk that an order will be delivered after its estimated delivery calendar date. The packaged model is served by FastAPI and called through the ASP.NET Core application backend. Successful prediction results are persisted in Supabase PostgreSQL and displayed by the React dashboard.

## Training table and target

- Source: engineered Olist Brazilian e-commerce order-level data.
- Processed rows: 96,394.
- Predictors: 76.
- Target: `is_late`.
- Late class: 6,532 rows.
- On-time/early class: 89,862 rows.
- Late definition: actual delivery calendar date is later than estimated delivery calendar date; same-day delivery is on time.

## Packaged artifact

Path: `ml-service/models/shipsure_delivery_risk_v1.joblib`

The artifact is a dictionary containing metadata and the fitted estimator, including:

- artifact version `1.0.0`;
- estimator (`HistGradientBoostingClassifier`);
- ordered `feature_columns` (76 entries);
- threshold `0.1356802968373147`;
- alert capacity setting of approximately the top 10% review queue;
- validation and evaluation metadata.

## Reported validation results

| Metric | Result |
|---|---:|
| Average precision | 0.1211 |
| Dummy baseline average precision | 0.0597 |
| ROC AUC | 0.6765 |
| Brier score | 0.0550 |
| Dummy baseline Brier score | 0.0564 |

These results indicate ranking lift over the stated dummy baseline in the reported validation setup, but overall discrimination is moderate. The Brier score is only slightly better than the dummy baseline. Do not describe the raw output as calibrated.

The threshold of approximately 0.13568 was selected to support a review queue of around 10% of orders. It is an operational threshold choice for the experiment, not a universal definition of risk.

## Inference service

FastAPI app: `ml-service/app/main.py`

Endpoints:

- `GET /` — service metadata;
- `GET /health` — model loading status;
- `GET /model-info` — model metadata;
- `POST /predict` — validates the incoming 76-feature object and runs inference;
- `POST /predict-order` — accepts an order and its line items, builds the 76 model features internally, and runs inference;
- `GET /docs` — interactive API docs.

`POST /predict` accepts a `features` object with all 76 expected fields; the service arranges values in the artifact's stored feature order before calling `predict_proba`. `POST /predict-order` instead accepts an `order` object and non-empty `items` array, invokes `InferenceFeatureBuilder`, and passes its one-row 76-column DataFrame to the same estimator and threshold logic. The builder is initialized once during FastAPI startup and reused.

## ASP.NET Core and persistence path

`ml-service/scripts/test_aspnet_prediction.py` reads one row from `data/processed/shipsure_master_dataset.csv`, selects the 76 model features, and posts them to `http://127.0.0.1:5001/api/predictions`.

The ASP.NET Core controller:

1. forwards `features` to FastAPI `POST /predict`;
2. deserializes and minimally validates the ML response;
3. maps output and optional order reference to `PredictionRecord`;
4. saves the record through EF Core to Supabase PostgreSQL;
5. returns the saved response including `predictionId` and `createdAtUtc`.

Verified successful response on 2026-11-28:

```json
{
  "predictionId": "faa72ff1-9cfc-4e59-8af8-e0bff4d16d65",
  "orderReference": null,
  "modelVersion": "1.0.0",
  "lateDeliveryProbability": 0.033299,
  "riskThreshold": 0.135680,
  "riskLevel": "LOW",
  "isHighRisk": false,
  "createdAtUtc": "2026-11-28T06:52:40.45502Z"
}
```

The request returned HTTP 200. The same record was then retrieved through `GET /api/predictions?limit=5` and `GET /api/predictions/faa72ff1-9cfc-4e59-8af8-e0bff4d16d65`. The raw history response body was inspected and confirmed to be a JSON array. This verifies the integration, insert, and retrieval path for one dataset row; it is not a model-quality test or a broad application test.

## Order-level ASP.NET Core integration and persistence (2026-12-02)

ASP.NET Core now exposes `POST /api/predictions/order`, accepting `{ "order": {...}, "items": [...] }`. The controller forwards this payload to FastAPI `/predict-order`, then runs the same response validation and Supabase persistence path used by the legacy `POST /api/predictions` feature-level endpoint. If `order.order_id` is supplied as a JSON string, it is stored in `PredictionRecord.OrderReference`. The existing history and detail endpoints continue to return the saved record shape.

The integration test `ml-service/scripts/test_aspnet_order_integration.py` selected historical order `eea15eff73fcb780a208b80fff38e457` with one item. The local ASP.NET build succeeded. The create request returned HTTP 200 and saved prediction ID `95a08077-7e22-4504-8b0f-edec4f4f5e27`; the detail endpoint retrieved the same record. Both create and retrieval showed model version `1.0.0`, score `0.019392`, threshold `0.135680`, and LOW risk. The prediction result matched the earlier direct FastAPI/local inference test. No database migration was required because the existing `prediction_records` table already supports an optional order reference and prediction output metadata.

This is a successful software integration test using an order from the same historical Olist dataset used for feature engineering. It is not evidence of future model performance, calibration, or live operational data coverage.

## React dashboard presentation

The React + TypeScript dashboard calls the ASP.NET Core API through Vite's `/api` development proxy. It currently:

- displays connectivity/readiness for the ASP.NET Core API, FastAPI with model-loaded status, and Supabase database;
- requests the most recent 20 prediction records;
- displays the count of loaded records, high-risk count, low-risk count, and average late-delivery score across the loaded records;
- displays each retrieved prediction's score, risk label, model version, timestamp, and short ID;
- retrieves a selected record by its prediction ID for a detail panel;
- refreshes on initial load and every 30 seconds, with a manual refresh control.

These dashboard summaries describe only the records returned by the current history endpoint. They are not estimates of model validation performance, calibration, or full-database trends. The dashboard now includes an order-entry form that sends the order and items to ASP.NET Core `POST /api/predictions/order`; it does not expose the 76 pre-engineered features. The UI displays the saved model result and refreshes prediction history after success. Its identifiers must resolve against static Olist reference data.

## Persisted output versus model input

The initial `prediction_records` table stores the prediction ID, optional order reference, model version, score, threshold, risk label, high-risk flag, and UTC creation time. The 76 engineered input values are not persisted. Therefore, the current record alone is insufficient to replay the exact prediction input.

## Known ML risks

1. The source represents Brazil and historical 2016–2018 operations; it is not representative evidence for current India logistics.
2. Estimated delivery lead-time fields may not be provably available at the intended prediction timestamp. The source data lacks estimate creation/update timestamps.
3. The target is defined for delivered orders, creating possible selection bias.
4. Discrimination is moderate and calibration has not been established.
5. Dataset-row inference tests do not establish future performance.

## Before operational use

Conduct point-in-time feature audits, temporal validation, drift analysis, probability calibration evaluation, threshold/capacity analysis, and validation on data representative of the intended geography and operating process. Define a human review workflow and monitor false positives/false negatives before using predictions to drive decisions.


## Order-level inference feature assembly (2026-12-02)

Implementation: `ml-service/app/inference_features.py` (`InferenceFeatureBuilder`). The builder accepts:

- an order dictionary containing purchase, approval, and estimated-delivery timestamps plus either a known `customer_id` or customer postal prefix/state;
- a non-empty list of items containing `product_id`, `seller_id`, `price`, and `freight_value` (an item ID is generated if one is not supplied).

Product attributes and seller postal information are resolved from Olist product/seller reference tables when not supplied. Customer location can be resolved from the customer reference table. Geographic features use the processed `geolocation_reference.csv`. Seller history is indexed from eligible delivered Olist orders and evaluated as of the supplied approval timestamp, excluding the current order. Timing features are derived from purchase, approval, and estimated delivery timestamps. The builder verifies that its output contains exactly the model's ordered 76 columns and rejects infinite values while retaining missing values where the model supports them.

### Feature parity validation

The multi-case parity test selected 50 historical orders, including representative single-/multi-seller, incomplete-geography, incomplete-history, physical-data, and 90-day-history cases. Every generated feature was compared with the corresponding training master-dataset value. Result: 50 orders × 76 features, zero mismatches (3,800 comparisons). This validates reproduction of the existing training feature logic over the tested cases; it does not prove that the source geolocation or historical business records are externally accurate.

### Direct `/predict-order` validation

FastAPI startup successfully loaded the packaged model, then initialized the builder and loaded 19,019 geographic references and 2,970 seller histories. The direct integration test sent one historical one-item order to `/predict-order`. The local model and API both returned late-delivery probability `0.019392`, risk threshold `0.135680`, `LOW` risk, and version `1.0.0`. Probability (to six decimal places), classification, and version all matched.

### Scope and limitations

- The builder currently relies on static Olist CSV lookup data and the processed Olist geolocation reference. Product, seller, and customer identifiers must be resolvable in those reference tables unless the corresponding supported location fields are supplied.
- Historical seller statistics come from the static Olist delivered-order history; this is not a continuously refreshed operational event store.
- This is a tested order-level inference demonstration, not proof that arbitrary live orders can be enriched.
- The legacy ASP.NET Core `/api/predictions` endpoint still calls `/predict` with 76 pre-engineered features for compatibility. The new `/api/predictions/order` route calls FastAPI `/predict-order` and its end-to-end persistence flow is verified.
- The React dashboard now submits order-level predictions through ASP.NET Core and displays the saved prediction; a historical Olist browser test displayed LOW risk and 1.94% probability. This is UI integration evidence, not additional model validation.


## React order-entry integration (2026-12-02)

The React form submits an `order` object and `items` array through the typed `api.predictOrder()` method to ASP.NET Core `POST /api/predictions/order`. The frontend does not construct or transmit the 76 model features. ASP.NET Core forwards the payload to FastAPI `/predict-order`; FastAPI resolves the current Olist reference data, assembles the ordered features, and scores the order. The backend persists the returned prediction record and the UI displays the stored prediction response and refreshes recent history.

Frontend verification on 2026-12-02: Oxlint reported 0 warnings and 0 errors; TypeScript compilation and Vite production build passed. A browser submission of the historical one-item Olist test order returned a LOW result at 1.94% displayed probability and showed successful persistence/history refresh. This confirms the connected UI workflow for a known historical Olist record; it does not expand the model's validation evidence or live-data applicability.
