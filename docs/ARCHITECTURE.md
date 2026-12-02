# ShipSure — Architecture

**Last updated:** 2026-12-02

## Current runtime architecture

```text
                  Browser: React + TypeScript dashboard
                         Vite dev server :5173
                                  |
                         fetch('/api/...')
                                  |
                       Vite development proxy
                                  |
                                  v
                       ASP.NET Core 10 API
                         127.0.0.1:5001
                                  |
              +-------------------+--------------------+
              |                                        |
       POST /api/predictions                POST /api/predictions/order
       76 pre-engineered features           order + line items
              |                                        |
              +---------- named HttpClient ------------+
                         MLService                     |
                              |                        |
                              v                        v
                       FastAPI inference service
                          127.0.0.1:8001
                   POST /predict or /predict-order
                              |
                 validate / generate ordered features
                              |
                              v
                    packaged scikit-learn estimator
                    HistGradientBoostingClassifier
                                  |
                      score + threshold decision
                                  |
                                  v
                        FastAPI prediction JSON
                                  |
                                  v
                  ASP.NET Core validates response
                  maps to PredictionRecord
                                  |
                          EF Core 10 + Npgsql
                                  |
                                  v
                       Supabase PostgreSQL
                         prediction_records table
                                  |
                         saved API response
                                  |
                                  v
                  React order form + result + history UI

GET /api/predictions?limit=N  ---> EF Core ---> JSON array ---> React
GET /api/predictions/{id}     ---> EF Core ---> JSON object --> React
GET /api/health*              ---> service checks -----------> React
GET /api/reference/*          ---> ASP.NET Core ------------> FastAPI reference indexes
```

## React frontend responsibilities

- Render the ShipSure delivery-risk dashboard and order-entry workflow.
- Use typed API functions in `frontend/src/services/api.ts` to call ASP.NET Core endpoints.
- Accept an order reference, customer ID, purchase/approval timestamps, estimated delivery date, and one or more product/seller line items.
- Perform client-side required-field, numeric, and date-order validation before submission.
- Submit the order and items to `POST /api/predictions/order`; do not expose the model's 76 engineered predictors.
- Display the saved prediction result (risk label, late-delivery score, threshold, model version, and prediction ID).
- Refresh recent history after a successful prediction; also refresh on initial load and every 30 seconds, with a manual refresh action.
- Show ASP.NET Core, FastAPI/model-loaded, and Supabase connectivity states, recent-record summary metrics, prediction history, and detail lookup.
- Use relative `/api/...` paths. Vite proxies these paths to the ASP.NET Core development server at `http://127.0.0.1:5001`.

The order form is verified with a historical one-item Olist order. ASP.NET Core now exposes Olist-backed customer, product, and seller search plus a sample-order route. Seller search accepts an optional product ID to constrain results to valid product/seller pairs. These endpoints were tested directly, but are not yet wired into the React UI; the form still relies on the user entering valid Olist identifiers. No live reference-data management exists.

## ASP.NET Core responsibilities

- Expose `POST /api/predictions` as a compatibility endpoint accepting an optional `orderReference` and the complete pre-engineered 76-feature dictionary; forward it to FastAPI `POST /predict`.
- Expose `POST /api/predictions/order` accepting an `order` dictionary and non-empty `items` array; forward this shape to FastAPI `POST /predict-order`.
- Use the named `MLService` `HttpClient` for both routes.
- Route both prediction types through shared response validation and persistence logic.
- Preserve non-success FastAPI response status/body; handle ML connection and timeout failures.
- Deserialize and minimally validate the ML response before persistence.
- Persist prediction output and metadata to Supabase through `ShipSureDbContext`.
- Return the saved record's ID and prediction fields as `PredictionResponse`. For the order-level route, `order.order_id` is mapped to the persisted `OrderReference` when it is a JSON string.
- Expose `GET /api/predictions?limit=N` for recent records; the controller clamps the limit to 1–100 and orders by `CreatedAtUtc` descending.
- Expose `GET /api/predictions/{id}` for one saved record, returning 404 when absent.
- Expose API, ML-service, and database health endpoints.
- Apply development-only CORS origins `http://localhost:5173` and `http://127.0.0.1:5173`.

## FastAPI responsibilities

- Load `ml-service/models/shipsure_delivery_risk_v1.joblib`.
- Expose health and model metadata routes.
- Validate the incoming feature names against the artifact schema.
- Construct the input DataFrame in the stored feature order.
- Run `predict_proba` and compare the positive-class score with the configured threshold.
- Return model version, late-delivery score, threshold, risk label, and high-risk flag.

## Persistence boundary

The initial EF Core entity is `PredictionRecord`, mapped to PostgreSQL table `prediction_records`.

Persisted fields:

- UUID `id`;
- nullable `order_reference`;
- `model_version`;
- `late_delivery_probability` and `risk_threshold` (`numeric(8,6)`);
- `risk_level`;
- `is_high_risk`;
- `created_at_utc` (`timestamp with time zone`, with database default `CURRENT_TIMESTAMP`).

The 76 engineered input values and raw order/item payload are not currently stored. This keeps the initial persistence scope small, but limits later audit/replay of the exact inputs; revisit that decision if auditability or reproducibility requirements become explicit.

The `InitialCreate` migration (`20261128055113_InitialCreate`) was applied to the ShipSure Supabase project and appears in `__EFMigrationsHistory`.

## Supabase configuration

- Database: separate Supabase project for ShipSure.
- Connection mode: Session Pooler, port `5432`.
- EF Core provider: `Npgsql.EntityFrameworkCore.PostgreSQL` `10.0.4`.
- EF Design package and `dotnet-ef` tool: `10.0.15`.
- Connection string key: `ConnectionStrings:DefaultConnection`.
- Secret storage: ASP.NET Core User Secrets; do not commit the password or put the full connection string in `appsettings.json`.
- Local startup sets `ASPNETCORE_ENVIRONMENT=Development` so User Secrets are loaded.

## Local services and proxy

`backend/ShipSure.Api/appsettings.json` contains the non-secret ML service URL:

```json
{
  "MLService": {
    "BaseUrl": "http://127.0.0.1:8001"
  }
}
```

Local ports:

- React/Vite: `127.0.0.1:5173`.
- ASP.NET Core: `127.0.0.1:5001`.
- FastAPI: `127.0.0.1:8001`.
- Supabase PostgreSQL: hosted, reached through Session Pooler; no local database process is required.

The Vite development proxy forwards the frontend's `/api` requests to `http://127.0.0.1:5001`. The browser therefore calls same-origin relative paths during local development. ASP.NET Core retains an explicit development CORS policy for the Vite origins; production frontend origins must be configured separately.

## API contracts

### Create and persist

`POST /api/predictions` accepts a JSON object with optional `orderReference` and a `features` dictionary. The feature dictionary must contain the 76 values expected by the packaged model.

A successful response uses camel-case fields:

```json
{
  "predictionId": "<uuid>",
  "orderReference": null,
  "modelVersion": "1.0.0",
  "lateDeliveryProbability": 0.033299,
  "riskThreshold": 0.135680,
  "riskLevel": "LOW",
  "isHighRisk": false,
  "createdAtUtc": "<UTC timestamp>"
}
```

Values above are an observed sample response, not a guaranteed prediction for other input records.

### History and detail

- `GET /api/predictions?limit=5` returns a raw JSON array of saved prediction response objects, ordered newest first.
- `GET /api/predictions/{id}` returns one object or 404.

### Health and browser access

- `GET /api/health` reports that ASP.NET Core responds.
- `GET /api/health/ml-service` calls FastAPI `GET /health` and relays the response.
- `GET /api/health/database` checks connectivity using EF Core `CanConnectAsync`.
- Development CORS allows `http://localhost:5173` and `http://127.0.0.1:5173`. The verified preflight returned HTTP 204 and the expected allow-origin header.
- CORS is not authentication or authorization. Production origins must be configured separately.

## Developer orchestration

`.vscode/tasks.json` defines:

- `ShipSure: FastAPI` — starts Uvicorn using `ml-service/.venv` on port `8001`.
- `ShipSure: ASP.NET Core` — starts the API on port `5001` with `ASPNETCORE_ENVIRONMENT=Development`.
- `ShipSure: React` — starts Vite on port `5173`.
- `ShipSure: Start All` — starts the three local services in parallel in dedicated VS Code task terminals.
- `ShipSure: Run Prediction Test` — runs the Python integration/persistence test.

Each long-running task uses a VS Code background problem matcher with begin and end patterns. Combined startup was verified: Vite reported its local URL, ASP.NET Core reported `Now listening on` port `5001`, and Uvicorn reported `Application startup complete`.

## Architectural cautions

- Do not expose the internal 76-feature model schema as the final stable frontend contract.
- Do not call the score a calibrated probability.
- A successful prediction or persistence request does not validate model quality.
- The current dashboard's summary statistics are limited to the most recent 20 records it retrieves.
- Do not deploy the current historical Olist model as an operational decision system without further validation and security work.


## Order-level inference path (verified end-to-end on 2026-12-02)

FastAPI now supports a second request shape in addition to the existing 76-feature `/predict` endpoint:

```text
Order + item payload
        |
        v
ASP.NET Core POST /api/predictions/order
        |
        v
FastAPI POST /predict-order
        |
        v
InferenceFeatureBuilder (initialized at startup; reused)
        |  Olist orders/items/products/customers/sellers
        |  processed geolocation_reference.csv
        v
One-row DataFrame with the exact 76 ordered model features
        |
        v
Same packaged estimator and risk threshold
        |
        v
Same prediction response shape
```

`InferenceFeatureBuilder` is implemented in `ml-service/app/inference_features.py`. It reconstructs order composition, geographic distances, seller-history-as-of-approval, and timing features. The historical feature parity test checked 50 representative orders (3,800 feature values) with zero mismatches against the master dataset. A separate direct API test compared one historical order's local prediction with `/predict-order`; probability, risk classification, and model version matched.

**Verified integration:** ASP.NET Core `POST /api/predictions/order` accepts the order + items request, calls FastAPI `/predict-order`, applies the shared prediction response validation/persistence path, and returns the saved database response. The 2026-12-02 test also retrieved the created record by ID. The legacy `POST /api/predictions` route and history/detail GET endpoints remain available. No schema migration was required because the existing `PredictionRecord` supports nullable order reference and prediction outcome metadata.

**Verified UI integration:** the React order-entry form calls ASP.NET Core `POST /api/predictions/order`, displays the saved prediction result, and refreshes recent history after successful submission. The form supports the order fields and item fields required by the current inference builder; it does not expose the model's 76 engineered features.

**Data boundary:** current order-level lookups are based on the historical Olist CSVs and processed geolocation reference. They demonstrate the feature-assembly workflow, but do not constitute a live customer/product/seller operational data store.


## Olist reference-data API (close-out milestone)

`ReferenceDataController` forwards four UI-support endpoints to FastAPI's `/reference` router:

- `GET /api/reference/customers?q=...&limit=...`
- `GET /api/reference/products?q=...&limit=...`
- `GET /api/reference/sellers?q=...&productId=...&limit=...`
- `GET /api/reference/sample-order`

FastAPI builds compact search indexes once during startup and retains the product-to-seller association index. The product-specific seller filter was verified using the returned sample order: the seller associated with product `8fe68d662b3eb9b22b8c6e1a3ef846ad` was returned for that product, and the local PowerShell check printed `Selected seller found: True`. The routes use the historical Olist reference data and should be described as demo lookup, not a production catalogue service.
