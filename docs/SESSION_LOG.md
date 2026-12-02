# ShipSure — Session Log

## 2026-11-28 — FastAPI and ASP.NET Core integration

### FastAPI milestone

- Confirmed FastAPI and Uvicorn dependencies in the Python virtual environment.
- Created `ml-service/app/main.py` to load the packaged model artifact and expose health, metadata, docs, and prediction routes.
- Port 8000 returned Windows `WinError 10013`; port 8001 was used successfully.
- Created `ml-service/scripts/test_fastapi_prediction.py`.
- Direct FastAPI inference test succeeded with 76 features and returned model version 1.0.0, score 0.033299, threshold 0.13568, LOW risk, and `is_high_risk: false`.

### ASP.NET Core milestone

- Verified .NET SDK `10.0.403`.
- Created controller-based project `backend/ShipSure.Api` targeting `net10.0`.
- Configured `MLService:BaseUrl` as `http://127.0.0.1:8001` and registered a named HTTP client.
- Created prediction and health controllers; removed unused WeatherForecast template files.
- Added development CORS for Vite origins `http://localhost:5173` and `http://127.0.0.1:5173`.
- Verified prediction forwarding, API health, proxied ML health, and CORS preflight.

## 2026-11-28 — Supabase and EF Core persistence

- Created a separate Supabase project for ShipSure and used its Session Pooler connection on port `5432`.
- Added `Npgsql.EntityFrameworkCore.PostgreSQL` `10.0.4` and `Microsoft.EntityFrameworkCore.Design` `10.0.15`.
- Aligned the `dotnet-ef` CLI to `10.0.15`.
- Initialized ASP.NET Core User Secrets and saved `ConnectionStrings:DefaultConnection`; the password was not placed in application configuration or documentation.
- Added `Models/PredictionRecord.cs` and `Data/ShipSureDbContext.cs`.
- Generated and reviewed migration `20261128055113_InitialCreate`; it creates `prediction_records` with UUID ID, optional order reference, model version, score, threshold, risk label, high-risk flag, and UTC creation timestamp.
- Applied the migration successfully to Supabase.
- `GET /api/health/database` returned `healthy`; `dotnet ef migrations list` displayed the applied migration.

## 2026-11-28 — Prediction persistence and retrieval

- Added `Contracts/PredictionContracts.cs` for incoming prediction, ML response, and saved API response contracts.
- Updated `PredictionsController` to call FastAPI, minimally validate its response, save successful predictions with EF Core, and return the saved record.
- Added `GET /api/predictions?limit=N` and `GET /api/predictions/{id}`.
- `dotnet build` succeeded after persistence changes.
- `ml-service/scripts/test_aspnet_prediction.py` returned HTTP 200 and saved prediction ID `faa72ff1-9cfc-4e59-8af8-e0bff4d16d65` with model version `1.0.0`, score `0.033299`, threshold `0.135680`, risk `LOW`, and `isHighRisk: false`.
- Retrieved the same row through recent history and by ID. The raw history response body was inspected and confirmed as a JSON array.
- Configured VS Code tasks to start FastAPI and ASP.NET Core and run the integration test.

## 2026-11-28 — React + TypeScript dashboard

- Created the Vite React + TypeScript frontend in `frontend/`.
- Selected Oxlint as the linter. Added `frontend/src/services/api.ts` with typed clients for API health, ML health, database health, recent predictions, and prediction detail.
- Implemented the initial ShipSure dashboard in `frontend/src/App.tsx`, with service health cards, latest-record summary statistics, a prediction-history table, and a prediction detail panel.
- Added responsive dashboard styling in `App.css` and global styling in `index.css`.
- Configured `frontend/vite.config.ts` to proxy `/api` requests to the ASP.NET Core backend on port `5001`.
- First lint run reported one React set-state-in-effect warning. Refactored initial loading so asynchronous data loading and state application are separated; subsequent `npm run lint` completed with 0 warnings and 0 errors.
- `npm run build` succeeded after TypeScript compilation and Vite production bundling.
- Browser screenshot verified `3/3 services online`; ASP.NET Core, FastAPI/model-loaded, and Supabase all showed Operational. Dashboard displayed one saved prediction, zero high-risk records, one low-risk record, and a 3.33% average across the one loaded record.
- The dashboard requests the latest 20 predictions; its summary metrics are not full-database aggregates or model performance metrics.

## 2026-11-28 — One-command local service orchestration

- Updated `.vscode/tasks.json` to define separate FastAPI, ASP.NET Core, and React tasks plus `ShipSure: Start All` and the prediction test task.
- Corrected VS Code background problem matchers to include both `beginsPattern` and `endsPattern` for each long-running service.
- Verified combined startup output: Vite ready at `http://127.0.0.1:5173/`, ASP.NET Core listening at `http://127.0.0.1:5001`, and Uvicorn reported `Application startup complete` at `http://127.0.0.1:8001`.

### Next steps

- Design a business-facing prediction request and a point-in-time-correct feature assembly workflow; do not expose the 76-feature schema to users.
- Consider whether input snapshots/audit data are necessary before expanding persistence.
- Add pagination and aggregate endpoints if dashboard history grows beyond the current latest-20 view.
- Revisit temporal validation, drift, feature availability, and calibration before making operational claims.
- Add production authentication, authorization, observability, and deployment hardening when requirements are defined.


## 2026-12-02 — Order-level inference feature pipeline

- Added `ml-service/app/inference_features.py` with `InferenceFeatureBuilder` to generate the exact 76 predictors from order-level and item-level inputs using the Olist reference data.
- Ran multi-case historical parity over 50 selected orders and all 76 features per order. Result: 3,800 comparisons and zero mismatches against `shipsure_master_dataset.csv`.
- Updated FastAPI `ml-service/app/main.py` to initialize the feature builder once during startup and expose additive `POST /predict-order`; the existing `POST /predict` route and payload contract were retained.
- Restarted FastAPI and verified the model loaded (version 1.0.0, 76 features), 19,019 geographic references and 2,970 seller histories loaded, and feature builder initialization completed.
- Added `ml-service/scripts/test_predict_order.py`. Direct order-level API test used a historical one-item order and compared API output with local feature generation/direct model inference. Both returned probability `0.019392`, threshold `0.135680`, LOW risk, and model version `1.0.0`; probability, classification, and version checks all passed.
- ASP.NET Core and React were not changed in this milestone. The existing ASP.NET request still uses the pre-engineered 76-feature `/predict` route. ASP.NET migration to the order + items request contract is the next implementation stage.


## 2026-12-02 — ASP.NET Core order-level prediction and persistence

- Updated `backend/ShipSure.Api/Contracts/PredictionContracts.cs` with the order-level request contract and FastAPI forwarding DTO.
- Updated `backend/ShipSure.Api/Controllers/PredictionsController.cs` to add `POST /api/predictions/order`, forwarding `order` + `items` to FastAPI `/predict-order`.
- Preserved the existing `POST /api/predictions` feature-level route and the prediction history/detail GET routes.
- Refactored both POST paths to share the same ML response validation, `PredictionRecord` mapping, and EF Core persistence routine.
- The order identifier in `order.order_id` is mapped to `OrderReference` when provided as a string.
- `dotnet build .\backend\ShipSure.Api\ShipSure.Api.csproj` succeeded (`ShipSure.Api net10.0`).
- Added and ran `ml-service/scripts/test_aspnet_order_integration.py`. It selected historical Olist order `eea15eff73fcb780a208b80fff38e457` with one item and sent it through ASP.NET Core to FastAPI.
- ASP.NET Core returned model version `1.0.0`, late-delivery score `0.019392`, threshold `0.135680`, and LOW risk. It saved prediction ID `95a08077-7e22-4504-8b0f-edec4f4f5e27` to Supabase.
- The script retrieved the same saved record through `GET /api/predictions/{id}` and verified prediction ID, order reference, and model version. All end-to-end checks passed.
- No EF Core migration was required because the existing prediction record schema already supported the fields used by the order-level flow.

### Next steps

- Add a React order-entry workflow that calls `POST /api/predictions/order` and displays the returned saved prediction.
- Keep the Olist reference-data boundary explicit; design live/reference-data ingestion separately rather than implying arbitrary customer/product/seller IDs are supported.
- Revisit audit snapshots, authentication, operational data quality, and production hardening as requirements mature.


## 2026-12-02 — React order-entry prediction workflow

- Replaced `frontend/src/App.tsx` with an integrated dashboard containing an order-entry form while preserving system-health cards, latest-record statistics, prediction history, and prediction detail retrieval.
- Extended `frontend/src/services/api.ts` with typed `OrderPredictionPayload` and `api.predictOrder()`, submitting to `POST /api/predictions/order` through the same-origin Vite `/api` proxy.
- Updated `frontend/src/App.css` with responsive order form, line-item cards, validation errors, and prediction-result styling. `frontend/src/index.css` was unchanged.
- The form accepts order reference, customer ID, purchase timestamp, approval timestamp, estimated delivery date, and one or more item rows with product ID, seller ID, price, and freight value. It validates required fields, purchase/approval/estimate chronology, non-negative amounts, and a UI maximum of 21 line items.
- Successful submissions show late-delivery probability, risk threshold, risk level, model version, and saved prediction ID, then trigger a refresh of recent prediction history.
- `npm run lint` completed with 0 warnings and 0 errors (4 files, 116 rules). `npm run build` passed TypeScript compilation and Vite 8.4.0 production bundling.
- Browser workflow test used the historical one-item Olist test order `eea15eff73fcb780a208b80fff38e457`. The UI displayed LOW risk and 1.94% late-delivery probability, model version 1.0.0, and prediction ID `a0fc4647-82f2-4913-a973-bca6a11e5d6e`; it reported successful persistence and history refresh.
- This completes the local portfolio MVP's main order-entry → ASP.NET Core → FastAPI feature generation/model inference → Supabase persistence → React result/history path.
- Limitation remains: valid customer/product/seller IDs must resolve against static Olist reference data; no live catalogue or operational data integration exists. Persisted rows do not contain full input snapshots.

### Next steps

- Improve the test/demo experience with Olist reference-ID lookup or autocomplete.
- Run focused negative/error-path tests and one final end-to-end regression check.
- Keep production security, deployment, observability, and model suitability claims clearly separate from the verified local demonstration.


## 2026-12-02 — Reference-data API and close-out

- Added `ml-service/app/reference_data.py`, implementing Olist-backed customer, product, seller, and sample-order routes.
- Updated FastAPI startup to build reference search indexes once and retain the product/seller relationship index. Startup reported 99,441 customers, 32,951 products, and 3,095 sellers.
- Added `backend/ShipSure.Api/Controllers/ReferenceDataController.cs`, forwarding `/api/reference/customers`, `/products`, `/sellers`, and `/sample-order` to FastAPI.
- Added product-specific seller filtering through `productId` in ASP.NET Core and `product_id` in FastAPI.
- `python -m py_compile` passed for `main.py` and `reference_data.py`.
- Called `/api/reference/sample-order`; it returned historical Olist order `eea15eff73fcb780a208b80fff38e457` with one item.
- Queried sellers by a prefix while filtering by the sample product ID. The expected seller was returned and the explicit check printed `Selected seller found: True`.
- Console output showed mojibake for a few accented characters and separators; this was a PowerShell terminal encoding/display issue. Returned identifiers and lookup result were correct.
- Project scope was frozen at the local portfolio MVP plus backend reference-data API. React autocomplete integration, deployment, authentication, live catalogue ingestion, and further model work are excluded.
- Final post-reference-controller .NET build and one final ASP.NET order integration regression remain release checks, because the first build attempt encountered a running executable file lock.
