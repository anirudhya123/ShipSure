# ShipSure — Project Status

**Documentation version:** 1.4  
**Last updated:** 2026-12-02

## Current milestone: local portfolio MVP complete; reference-data backend added; final local verification pending

<ins>Completed and verified</ins>

### Data and ML

- All 9 Olist source CSV files inspected.
- Prepared order-level master dataset contains 96,394 rows and 78 columns: one order identifier, 76 predictors, and the `is_late` target.
- Packaged experimental model: `ml-service/models/shipsure_delivery_risk_v1.joblib` (version `1.0.0`), using `HistGradientBoostingClassifier` and 76 ordered features.
- FastAPI service in `ml-service/app/main.py` loads the artifact and exposes health, model metadata, docs, and prediction endpoints.
- Direct FastAPI inference and ASP.NET Core-mediated inference have both been tested successfully.

### ASP.NET Core backend

- Controller-based ASP.NET Core Web API at `backend/ShipSure.Api`, targeting `net10.0`; SDK used: `10.0.403`.
- Named `MLService` HTTP client forwards both feature-level and order-level requests to FastAPI at `http://127.0.0.1:8001`.
- Compatibility prediction endpoint: `POST /api/predictions` accepts the complete pre-engineered feature dictionary and calls FastAPI `/predict`.
- Order-level prediction endpoint: `POST /api/predictions/order` accepts an `order` object and `items` array and calls FastAPI `/predict-order`.
- Both POST routes use a shared validation, mapping, and persistence path; `order.order_id` is stored as `OrderReference` when present as a string.
- History endpoint: `GET /api/predictions?limit=N`, returning a JSON array (limit clamped to 1–100).
- Detail endpoint: `GET /api/predictions/{id}`.
- Health endpoints: `GET /api/health`, `GET /api/health/ml-service`, and `GET /api/health/database`.
- Reference-data endpoints: `GET /api/reference/customers`, `GET /api/reference/products`, `GET /api/reference/sellers`, and `GET /api/reference/sample-order`; the controller forwards requests to FastAPI.
- Seller lookup supports an optional `productId` filter so returned sellers can be restricted to known product/seller relationships.
- FastAPI builds reference indexes at startup. Verified startup counts: 99,441 searchable customers, 32,951 products, 3,095 sellers; product-to-seller association index initialized.
- The sample-order endpoint returned historical Olist order `eea15eff73fcb780a208b80fff38e457`. A product-specific seller search for its item returned the matching seller; the explicit PowerShell check printed `Selected seller found: True`.
- Development CORS allows `http://localhost:5173` and `http://127.0.0.1:5173`; verified preflight returned HTTP 204 with the expected allow-origin header.
- Prediction controller calls FastAPI, validates the inference response, saves the result via EF Core, and returns the saved record.
- `dotnet build` succeeded after adding the order-level route and updated contracts on 2026-12-02.
- The order-level integration test passed through ASP.NET Core → FastAPI → Supabase; the saved record was retrieved by ID.

### Supabase PostgreSQL and EF Core

- A separate Supabase project for ShipSure is used; database access uses the Supabase Session Pooler on port `5432`.
- Connection string is stored in ASP.NET Core User Secrets as `ConnectionStrings:DefaultConnection`, not in tracked application configuration. The application is run in the `Development` environment locally to load User Secrets.
- Packages: `Npgsql.EntityFrameworkCore.PostgreSQL` `10.0.4`; `Microsoft.EntityFrameworkCore.Design` `10.0.15`; `dotnet-ef` CLI `10.0.15`.
- `Models/PredictionRecord.cs` and `Data/ShipSureDbContext.cs` are implemented.
- Migration `20261128055113_InitialCreate` was applied successfully to Supabase.
- `GET /api/health/database` returned `{"database":"Supabase PostgreSQL","status":"healthy"}`.
- `dotnet ef migrations list` found `20261128055113_InitialCreate` in `__EFMigrationsHistory`.
- Supabase table `prediction_records` stores prediction outcomes and metadata, not the 76 engineered input values.

### Verified prediction persistence flow

On 2026-11-28, `ml-service/scripts/test_aspnet_prediction.py` successfully sent a complete 76-feature record through ASP.NET Core. The API called FastAPI, received a valid prediction, saved it in Supabase, and returned the saved row:

| Field | Verified value |
|---|---|
| HTTP status | `200` |
| Prediction ID | `faa72ff1-9cfc-4e59-8af8-e0bff4d16d65` |
| Model version | `1.0.0` |
| Late-delivery score | `0.033299` |
| Risk threshold | `0.135680` (model artifact threshold approximately `0.1356802968`) |
| Risk level | `LOW` |
| High-risk flag | `false` |

The subsequent `GET /api/predictions?limit=5` returned the saved row in a clean JSON array. The raw response body was inspected and began with `[` and ended with `]`. `GET /api/predictions/{id}` also returned the same record and values. This confirms insert, history retrieval, and retrieval by ID against the hosted database.

### React + TypeScript frontend

- Vite 8.4.0 application created in `frontend/` using the React + TypeScript template; React `19.3.1` and TypeScript `~7.0.2` are declared in `package.json`.
- Oxlint `1.94.0` is configured as the frontend linter.
- `frontend/src/services/api.ts` provides typed calls to the ASP.NET Core health, prediction-history, and prediction-detail endpoints.
- `frontend/vite.config.ts` proxies `/api` requests to `http://127.0.0.1:5001` during development.
- `frontend/src/App.tsx` and stylesheet files implement the ShipSure dashboard: three service-health cards, recent prediction summary, history table, and individual prediction detail panel.
- The dashboard loads the latest 20 predictions, refreshes on initial load and every 30 seconds, and supports manual refresh and detail lookup.
- `frontend/src/services/api.ts` now includes the typed `OrderPredictionPayload` contract and `api.predictOrder()` method targeting `/api/predictions/order`.
- `frontend/src/App.tsx` now includes an order-entry form for order/customer/timing fields and one or more product/seller line items; it performs client-side validation and displays the saved prediction response.
- `frontend/src/App.css` styles the form and result panel responsively. `frontend/src/index.css` was retained unchanged.
- After a successful submission, the form displays risk level, probability, threshold, model version, and prediction ID, then refreshes recent history.
- Frontend validation on 2026-12-02: `npm run lint` reported 0 warnings and 0 errors; `npm run build` passed TypeScript compilation and Vite production bundling.
- Browser workflow verification on 2026-12-02: the historical one-item Olist test order displayed `LOW` risk and 1.94% late-delivery probability; the UI reported successful persistence and history refresh. Prediction ID: `a0fc4647-82f2-4913-a973-bca6a11e5d6e`.
- The React form still uses manually entered IDs. The backend reference search endpoints are implemented, but React autocomplete/sample-order integration and live reference-data management are outside this close-out.

### Developer workflow and orchestration

- `.vscode/tasks.json` configures `ShipSure: Start All` to start FastAPI, ASP.NET Core, and React in parallel in dedicated integrated terminals.
- Each background task includes a begin and end pattern in its problem matcher so VS Code can recognize service readiness.
- The combined startup was verified on 2026-11-28: React listened on port `5173`, ASP.NET Core on `5001`, and Uvicorn completed FastAPI application startup on `8001`.
- `ShipSure: Run Prediction Test` remains available as a separate task.
- Supabase is hosted and requires no local process.

## Verified order-level prediction persistence flow

On 2026-12-02, `ml-service/scripts/test_aspnet_order_integration.py` selected the historical Olist order `eea15eff73fcb780a208b80fff38e457` (one item) and sent it to ASP.NET Core `POST /api/predictions/order`. ASP.NET Core forwarded the request to FastAPI `/predict-order`, received the model result, saved a `PredictionRecord` to Supabase, and returned the persisted response. The test then retrieved the same record through `GET /api/predictions/{id}`.

| Field | Verified value |
|---|---|
| ASP.NET build | Succeeded (`net10.0`) |
| HTTP status | `200` (successful create and detail retrieval) |
| Prediction ID | `95a08077-7e22-4504-8b0f-edec4f4f5e27` |
| Order reference | `eea15eff73fcb780a208b80fff38e457` |
| Model version | `1.0.0` |
| Late-delivery score | `0.019392` |
| Risk threshold | `0.135680` |
| Risk level | `LOW` |
| High-risk flag | `false` |

The create response and retrieved database record agreed on the prediction ID, order reference, model version, score, threshold, and risk classification. No EF Core migration was needed; the existing `prediction_records` schema already held the required output and order-reference fields.

## Current API contract

### Create and persist a prediction

```http
POST /api/predictions
Content-Type: application/json
```

```json
{
  "orderReference": "optional-order-reference",
  "features": {
    "<all 76 model feature names>": 0
  }
}
```

`orderReference` is optional. The `features` object must contain the model's complete 76-feature schema. FastAPI performs authoritative feature-name/schema validation. This is still a temporary technical integration contract, not the final business-facing order/shipment input contract.

A successful response is a saved prediction object with `predictionId`, `orderReference`, `modelVersion`, `lateDeliveryProbability`, `riskThreshold`, `riskLevel`, `isHighRisk`, and `createdAtUtc`.

### Create and persist an order-level prediction

```http
POST /api/predictions/order
Content-Type: application/json
```

```json
{
  "order": {
    "order_id": "historical-or-known-order-id",
    "customer_id": "customer-id",
    "order_purchase_timestamp": "2018-05-01T10:00:00",
    "order_approved_at": "2018-05-01T10:15:00",
    "order_estimated_delivery_date": "2018-05-20T00:00:00"
  },
  "items": [
    {
      "order_item_id": 1,
      "product_id": "product-id",
      "seller_id": "seller-id",
      "price": 100.0,
      "freight_value": 15.0
    }
  ]
}
```

The order and item data are forwarded to FastAPI `/predict-order`, where the 76 predictors are generated. `order_id` is optional for inference but, when supplied as a JSON string, is stored as `OrderReference`. Customer, product, and seller identifiers must resolve through the current Olist reference data unless supported location/product/seller values are supplied in the payload. The successful response has the same saved `PredictionResponse` shape as the legacy endpoint.

### Retrieve prediction history

```http
GET /api/predictions?limit=5
```

`limit` is bounded by the controller to 1–100 and defaults to 20. The endpoint returns a JSON array ordered by creation time descending.

### Retrieve one prediction

```http
GET /api/predictions/{predictionId}
```

Returns the matching saved prediction or HTTP 404 if it does not exist.

### Health endpoints

- `GET /api/health` — ASP.NET Core process response.
- `GET /api/health/ml-service` — checks FastAPI `/health` through the backend.
- `GET /api/health/database` — checks the PostgreSQL connection using EF Core `CanConnectAsync`.

## Implemented components

| Area | Status | Notes |
|---|---|---|
| Raw Olist data inspection | Complete | All 9 source CSV files inspected |
| Data preparation / master dataset | Complete for current experiment | 96,394 order rows |
| Feature engineering | Complete for current model experiment | 76 predictors |
| Model evaluation and packaging | Complete for experimental model | Version 1.0.0 artifact |
| FastAPI inference service | Complete for local MVP | Port 8001 |
| ASP.NET Core API | Implemented for current local MVP | .NET 10, feature-level and order-level endpoints, CORS, health endpoints |
| ASP.NET Core → FastAPI | Verified for both request shapes | Order-level route tested through to Supabase persistence |
| Supabase PostgreSQL connection | Verified | Session Pooler, port 5432 |
| EF Core schema and initial migration | Applied | `20261128055113_InitialCreate` |
| Prediction persistence | Verified | Prediction saved to Supabase |
| Prediction history and get-by-ID | Verified | JSON array and individual record returned |
| React + TypeScript dashboard | Implemented and validated | Health, latest-20 summary, order entry, result, history, detail view |
| One-command local orchestration | Verified | VS Code task starts all 3 local services |
| Order-level backend prediction input | Implemented and verified | `POST /api/predictions/order`; Olist-reference-backed |
| Olist reference-data API | Implemented; focused lookup tests passed | Customer/product/seller search, product-specific seller filter, sample order |
| React autocomplete/sample-order integration | Deliberately excluded from close-out | The React form still expects valid IDs entered by the user |
| React order-entry prediction form | Implemented and browser-tested | Multiple items, validation, result display, history refresh |
| Authentication / authorization | Not implemented | Not production-ready |
| Deployment / production hardening | Not implemented | Local API/ML services; hosted database |

## Known risks and limitations

1. Historical data is Brazilian and from 2016–2018; it is not evidence of performance for current Indian logistics operations.
2. Model probabilities have not been established as calibrated probabilities.
3. Estimated-lead-time features may have point-in-time leakage risk because estimate creation/update timestamps are unavailable.
4. Training/evaluation uses delivered orders for the late/on-time label; this can create selection bias.
5. The order-level backend feature builder and reference-data endpoints depend on static Olist reference data and are not a live operational customer/product/seller integration. The React UI is not yet wired to the new reference routes. The legacy 76-feature endpoint also remains available.
6. Persisted records currently store the prediction outcome and metadata, not the complete feature payload or input snapshot.
7. Dashboard summary metrics are computed over the most recent 20 records currently loaded, not the entire database. They are descriptive operational summaries, not model performance measurements.
8. Authentication, authorization, rate limiting, production observability, and deployment hardening remain incomplete.
9. CORS is configured for local development only and is not an authentication/security boundary.

## Close-out decision

The local portfolio MVP is considered feature-complete for its intended demonstration. No further model, database, architecture, deployment, or UI feature work is planned in this close-out. The following are explicitly outside this release: wiring autocomplete into React, production authentication/authorization, deployment, live catalogue ingestion, input-snapshot auditing, and further model research.

Remaining release actions are verification and publishing only:

1. Run the final Python syntax check and ASP.NET order-level integration test with all three local services running.
2. Run frontend Oxlint and production build.
3. Stop the ASP.NET process and run a clean `dotnet build` to avoid executable file-lock errors.
4. Capture final dashboard screenshots, review Git ignore/secrets, commit the source, and publish the repository with the limitations stated in `README.md`.
5. Stop local services when finished.


## 2026-12-02 milestone: order-level inference integrated through ASP.NET Core and Supabase

<ins>Completed and verified</ins>

- Added `ml-service/app/inference_features.py` with `InferenceFeatureBuilder`, producing one row in the exact 76-feature model schema from an order and its items.
- Multi-case historical feature parity: 50 orders × 76 features, zero mismatches (3,800 comparisons).
- FastAPI initializes the feature builder once at startup; startup reported 19,019 geographic references and 2,970 seller histories loaded.
- Added FastAPI `POST /predict-order` while retaining the original `POST /predict` feature-level endpoint.
- Direct FastAPI test matched local model inference: probability `0.019392`, threshold `0.135680`, LOW risk, model version `1.0.0`.
- Updated `PredictionContracts.cs` and `PredictionsController.cs` to add ASP.NET Core `POST /api/predictions/order`. It forwards order + items to FastAPI `/predict-order` and shares the existing response validation/persistence method with the legacy endpoint.
- Kept `POST /api/predictions`, `GET /api/predictions?limit=N`, and `GET /api/predictions/{id}`. Existing EF Core/Supabase schema was sufficient; no migration was required.
- ASP.NET `dotnet build` succeeded on 2026-12-02.
- End-to-end test `ml-service/scripts/test_aspnet_order_integration.py` passed. Historical order `eea15eff73fcb780a208b80fff38e457` (one item) returned a persisted LOW-risk prediction with score `0.019392` and threshold `0.135680`. Prediction ID `95a08077-7e22-4504-8b0f-edec4f4f5e27` was retrieved successfully through the detail endpoint.

<ins>Additional frontend milestone — completed 2026-12-02</ins>

- Added the React order-entry form in `frontend/src/App.tsx` and typed submission method in `frontend/src/services/api.ts`.
- Supports order reference, customer ID, purchase/approval timestamps, estimated delivery date, and multiple item rows with product ID, seller ID, price, and freight value.
- The form validates required fields, date order, and non-negative numeric values; it does not expose the 76 internal model features.
- Successful submissions display the saved risk assessment and refresh prediction history.
- `npm run lint`: 0 warnings and 0 errors. `npm run build`: TypeScript and Vite build passed.
- Browser workflow test displayed LOW risk and 1.94% probability for the historical test order and reported successful persistence/history refresh. UI prediction ID: `a0fc4647-82f2-4913-a973-bca6a11e5d6e`.

<ins>Remaining</ins>

- The order-level feature builder still relies on static historical Olist reference data; it is not a live operational data integration. The form currently requires users to know valid Olist identifiers.
- Persisted records contain prediction output metadata and order reference, not the full input payload or feature snapshot.
- Production authentication, deployment, monitoring, and hardening remain outside the local MVP.

### Historical next-step list (superseded by the close-out decision below)

The following were planning items at the end of the order-level integration milestone. Version 1.4 supersedes this list: the lookup API was added, while React lookup integration, additional audit work, model research, and production hardening were explicitly excluded from the current MVP close-out.


## 2026-12-02 close-out milestone: Olist reference-data API

<ins>Implemented and focused-tested</ins>

- Added `ml-service/app/reference_data.py` with customer, product, seller, and sample-order endpoints.
- Added searchable reference indexes to FastAPI startup: 99,441 customers, 32,951 products, and 3,095 sellers.
- Added product-to-seller relationship indexing. `/reference/sellers` accepts an optional `product_id` filter.
- Added ASP.NET Core `ReferenceDataController` routes under `/api/reference/*` to forward those requests to FastAPI.
- Python syntax compilation for the updated FastAPI modules passed.
- Sample-order endpoint returned historical Olist order `eea15eff73fcb780a208b80fff38e457`.
- Focused PowerShell validation confirmed the seller returned for the sample product matched the sample order's seller (`Selected seller found: True`).

<ins>Known close-out boundary</ins>

- Reference search and sample-order APIs are available in the backend, but the React form has not been connected to them. Users still enter valid Olist IDs manually in the UI.
- The latest ASP.NET build after adding `ReferenceDataController` and the final order-level integration regression should be run once more after stopping any process holding the API executable.
- This close-out does not claim production readiness or model suitability for Indian logistics.
