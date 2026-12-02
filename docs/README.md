# ShipSure

**ML-Powered Delivery Risk Prediction and Logistics Intelligence Platform**

ShipSure is a portfolio project demonstrating a full-stack delivery-risk workflow. The current implementation combines a React + TypeScript frontend, an ASP.NET Core 10 Web API, a Python FastAPI inference service, and Supabase PostgreSQL persistence. The experimental scikit-learn model is trained on engineered features from the historical Olist Brazilian e-commerce dataset.

## Current architecture

```text
                   React + TypeScript dashboard
                      Vite development server
                          port 5173
                              |
                    Vite /api development proxy
                              |
                              v
                 ASP.NET Core Web API (.NET 10)
                         port 5001
                              |
                     named HttpClient: MLService
                              |
                              v
                    FastAPI inference service
                         port 8001
                       /predict (76 features)
                       /predict-order (order)
                              |
                   InferenceFeatureBuilder
                    76 engineered input features
                              |
                     packaged ML model
                              |
                     prediction response
                              v
                 ASP.NET Core + EF Core / Npgsql
                              |
                              v
                    Supabase PostgreSQL
                      prediction_records
                              |
                    history/detail responses
                              v
                   React result + history UI
```

ASP.NET Core supports both the compatibility feature-level contract (`POST /api/predictions`) and the order-level contract (`POST /api/predictions/order`). It also exposes Olist-backed reference-data search and a validated sample-order endpoint under `/api/reference/*`. The React dashboard now submits an order and its line items through the order-level route, displays the saved prediction result, and refreshes recent history. Both routes share backend validation and persistence logic. The order-level flow has been tested through React, ASP.NET Core, FastAPI, and Supabase. The 76 engineered input values themselves are not currently stored.

## Verified capabilities

- Inspection of all 9 Olist source CSVs and an order-level master dataset with 96,394 rows, 76 predictors, and the `is_late` target.
- Experimental model artifact at `ml-service/models/shipsure_delivery_risk_v1.joblib`.
- FastAPI inference service with health, metadata, docs, the compatibility `POST /predict` route, and the new order-level `POST /predict-order` route.
- Inference feature builder at `ml-service/app/inference_features.py`, initialized once at FastAPI startup and reused for order-level requests.
- Multi-case historical parity validation: 50 selected historical orders × 76 features, with zero mismatches against the training master dataset.
- Direct `/predict-order` API integration test: one historical order returned the same model probability and risk classification as local feature generation plus direct model inference.
- ASP.NET Core 10 controller-based API under `backend/ShipSure.Api`.
- `POST /api/predictions` calls FastAPI, validates the response, persists the prediction in Supabase, and returns the saved record.
- `GET /api/predictions?limit=20` returns recent predictions as a JSON array; `GET /api/predictions/{id}` retrieves one saved prediction.
- Supabase PostgreSQL connection through EF Core/Npgsql; initial migration applied and database health verified.
- API, ML-service, and database health endpoints.
- Olist reference-data API for customer, product, and seller search, including product-specific seller filtering and a historical sample order.
- React 19 + TypeScript dashboard built with Vite 8. It provides an order-entry form with multiple line items, client-side validation, prediction result display, service health, recent-record summaries, prediction history, and individual prediction details.
- React uses same-origin `/api/...` calls through the Vite development proxy to ASP.NET Core. It does not call FastAPI or Supabase directly.
- Frontend validation: `npm run lint` completed with 0 warnings and 0 errors; `npm run build` completed successfully.
- VS Code tasks start FastAPI, ASP.NET Core, and React together (`ShipSure: Start All`) and provide a separate prediction integration test task.

## Repository layout

```text
ShipSure/
├── .vscode/                    # VS Code task orchestration
├── backend/ShipSure.Api/       # ASP.NET Core API, EF Core and migrations
├── data/
│   ├── raw/                    # Original Olist CSVs (not committed)
│   ├── interim/
│   └── processed/              # Engineered master dataset
├── docs/                       # Project documentation
├── frontend/                   # React + TypeScript + Vite dashboard
│   └── src/
│       ├── services/api.ts      # Typed ASP.NET Core API client
│       ├── App.tsx              # Dashboard and prediction history UI
│       ├── App.css
│       └── index.css
├── ml-service/
│   ├── app/                    # FastAPI application
│   ├── models/                 # Packaged model artifact
│   ├── scripts/                # Data, training and test scripts
│   └── requirements.txt
└── tests/
```

## Local development services

| Service | Address | Purpose |
|---|---|---|
| React + Vite | `http://127.0.0.1:5173/` | Browser dashboard |
| FastAPI | `http://127.0.0.1:8001` | ML inference |
| FastAPI docs | `http://127.0.0.1:8001/docs` | Interactive ML API documentation |
| ASP.NET Core | `http://127.0.0.1:5001` | Main backend API |
| ASP.NET OpenAPI | `http://127.0.0.1:5001/openapi/v1.json` | Backend API description |
| API health | `http://127.0.0.1:5001/api/health` | API health |
| ML health via backend | `http://127.0.0.1:5001/api/health/ml-service` | FastAPI reachability/model health |
| Database health | `http://127.0.0.1:5001/api/health/database` | Supabase PostgreSQL connectivity |

Supabase is hosted and does not need a local process.

## Main backend endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/predictions` | Run inference from the pre-engineered 76-feature contract and save the result |
| POST | `/api/predictions/order` | Run order + items inference through FastAPI and save the result |
| GET | `/api/predictions?limit=20` | Return recent prediction history (JSON array) |
| GET | `/api/predictions/{id}` | Return one saved prediction or 404 |
| GET | `/api/health` | ASP.NET Core health |
| GET | `/api/health/ml-service` | FastAPI health through the backend |
| GET | `/api/health/database` | Supabase database connectivity |

## Frontend capabilities and current boundary

The current dashboard:

- checks ASP.NET Core, FastAPI/model-loaded state, and Supabase connectivity;
- accepts order reference, customer ID, purchase/approval timestamps, estimated delivery date, and one or more product/seller line items;
- validates required fields, date ordering, non-negative prices/freight, and the current 21-item UI limit before submission;
- submits order + items to `POST /api/predictions/order` through the ASP.NET Core API;
- displays the returned risk label, late-delivery score, threshold, model version, and saved prediction ID;
- refreshes the latest 20 prediction records after a successful submission and every 30 seconds, with a manual refresh action;
- calculates high-risk count, low-risk count, and average score across only the loaded records;
- displays prediction history and retrieves details by prediction ID.

The order form is integrated and was tested with a historical one-item Olist order. The UI displayed `LOW` risk and a 1.94% late-delivery probability, with a saved prediction ID. Customer, product, and seller identifiers must resolve against the static Olist reference data. The backend now provides searchable reference endpoints and a sample-order endpoint, but these endpoints are not yet wired into the React form; the UI still requires valid IDs to be entered. There is no live reference-data management. The displayed average score is descriptive for the latest records, not a model-performance or calibration metric.

## Start the local services

Open the repository root in VS Code. Press `Ctrl+Shift+P`, select **Tasks: Run Task**, and choose `ShipSure: Start All`. The task starts FastAPI, ASP.NET Core, and React in dedicated integrated terminals.

Select `ShipSure: Run Prediction Test` to run `ml-service/scripts/test_aspnet_prediction.py` using the project's virtual-environment Python executable.

Alternatively, see [PROJECT_SETUP.md](PROJECT_SETUP.md) for manual startup, User Secrets, and EF Core migration commands.

## Olist reference-data endpoints (backend)

ASP.NET Core forwards the following routes to the FastAPI reference router:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/reference/customers?q={query}&limit=10` | Search Olist customers by identifier or location text |
| GET | `/api/reference/products?q={query}&limit=10` | Search Olist products by identifier or category |
| GET | `/api/reference/sellers?q={query}&productId={productId}&limit=10` | Search sellers, optionally restricted to sellers associated with the selected product |
| GET | `/api/reference/sample-order` | Return a historical one-item order suitable for a local demo |

FastAPI startup reported 99,441 searchable customers, 32,951 products, and 3,095 sellers. The sample-order endpoint returned the previously validated historical order `eea15eff73fcb780a208b80fff38e457`. A product-specific seller query returned the expected seller ID, and the validation check confirmed `Selected seller found: True`. These are static Olist demonstration references, not a live catalogue. The React UI has not yet been connected to these endpoints.

## Project close-out boundary

The local portfolio MVP's core workflow is complete: React order entry → ASP.NET Core → FastAPI order-level feature generation/model inference → Supabase persistence → prediction result/history. The backend reference-data API adds a cleaner way for future UI work to select valid Olist identifiers. The current close-out deliberately stops before wiring those lookup routes into the React form, deployment, authentication, or operational model validation. These are excluded from the current portfolio MVP rather than treated as unfinished release blockers.

See [FINAL_HANDOFF.md](FINAL_HANDOFF.md) for the final local verification and GitHub publishing checklist.

## Important model limitations

The current model is experimental and based on historical Brazilian marketplace data from 2016–2018. It is not validated for current Indian logistics operations. The probability output should not be described as calibrated. There is also an unresolved point-in-time availability concern for estimated-lead-time features because the source data does not establish when estimates were created or updated.

See [ML_DOCUMENTATION.md](ML_DOCUMENTATION.md), [DATASET_PROFILE.md](DATASET_PROFILE.md), [DATABASE_DESIGN.md](DATABASE_DESIGN.md), and [PROJECT_STATUS.md](PROJECT_STATUS.md) before interpreting model results or the stored records.


## Latest inference milestone — 2026-12-02

- `ml-service/app/inference_features.py` generates the model's exact 76 ordered predictors from an order and its line items, using the Olist reference tables and processed geolocation reference.
- The feature builder loads its reference data once during FastAPI startup. The verified startup loaded 19,019 geographic references and 2,970 seller histories.
- `POST /predict-order` accepts `{ "order": {...}, "items": [...] }`, builds the features internally, and runs the packaged model. The existing `POST /predict` endpoint remains available for pre-engineered features.
- Multi-case parity: 50 historical orders checked across all 76 features; 0 mismatches (3,800 feature comparisons).
- Direct FastAPI test: a one-item historical order returned probability `0.019392`, threshold `0.135680`, and `LOW` risk; probability, classification, and model-version checks matched local inference.
- ASP.NET Core now exposes `POST /api/predictions/order`, forwards the order and items to FastAPI, and persists the saved prediction through the existing EF Core/Supabase path.
- End-to-end integration test passed on 2026-12-02: build succeeded; the same one-item Olist order returned score `0.019392`, threshold `0.135680`, LOW risk; prediction ID `95a08077-7e22-4504-8b0f-edec4f4f5e27` was retrieved successfully through `GET /api/predictions/{id}`.
- React order-entry UI implemented in `frontend/src/App.tsx`, with typed request support in `frontend/src/services/api.ts` and responsive styling in `frontend/src/App.css`. `index.css` remained unchanged.
- The form accepts order and timestamp details plus multiple product/seller line items, validates required values and date ordering, and calls `POST /api/predictions/order` through the Vite `/api` proxy.
- After success, the UI displays risk level, late-delivery probability, threshold, model version, and prediction ID, then refreshes recent history.
- Frontend validation on 2026-12-02: `npm run lint` reported 0 warnings and 0 errors; `npm run build` passed TypeScript compilation and Vite production bundling.
- Browser workflow verification: the historical one-item order produced a `LOW` result with 1.94% late-delivery probability; the UI reported that the prediction was saved and recent history refreshed. Prediction ID: `a0fc4647-82f2-4913-a973-bca6a11e5d6e`.
- The full order-level path is now implemented in the local portfolio MVP. Static Olist reference-data dependency, missing input snapshots, and production-readiness gaps remain.
