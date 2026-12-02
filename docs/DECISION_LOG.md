# ShipSure — Decision Log

**Last updated:** 2026-12-02

## D-001 — Project direction

**Decision:** Build ShipSure as an ML-powered delivery risk prediction and logistics intelligence portfolio project.  
**Rationale:** Demonstrates data preparation, ML experimentation, API integration, and full-stack engineering.

## D-002 — Backend and ML service split

**Decision:** Use ASP.NET Core for the main backend and Python FastAPI for model inference.  
**Rationale:** Keeps application/API responsibilities in C# while retaining the Python ML ecosystem.

## D-003 — Dataset

**Decision:** Use the Olist public Brazilian e-commerce dataset for the initial experiment.  
**Rationale:** It provides linked order, customer, item, payment, seller, product, review, and delivery information.  
**Caveat:** Its time period and geography limit external validity.

## D-004 — Late-delivery label

**Decision:** Label an order late only when its actual delivery calendar date is later than its estimated delivery calendar date. Same-calendar-day delivery is on time.  
**Rationale:** The target is based on calendar-date comparison rather than timestamp inequality.

## D-005 — Model threshold

**Decision:** Use a threshold around `0.13568` selected to fit an approximately 10% review-queue capacity.  
**Rationale:** A review-capacity framing is more actionable for the experiment than assuming 0.5 is appropriate.  
**Caveat:** The threshold depends on the validation setting and is not a universal operating policy.

## D-006 — Model artifact packaging

**Decision:** Package the estimator, ordered feature list, threshold, and validation metadata in `shipsure_delivery_risk_v1.joblib`.  
**Rationale:** Keeps inference schema and model metadata together to reduce training/serving mismatch.

## D-007 — FastAPI local port

**Decision:** Run FastAPI on `127.0.0.1:8001` in the local Windows development environment.  
**Rationale:** Port 8000 produced a Windows `WinError 10013`; port 8001 started and served requests successfully.

## D-008 — ASP.NET Core integration

**Decision:** Create a .NET 10 controller-based API and use a named `HttpClient` called `MLService` to forward prediction requests to FastAPI.  
**Rationale:** ASP.NET Core is the application API; FastAPI owns model inference.

## D-009 — Temporary prediction contract

**Decision:** Accept the full pre-engineered `features` dictionary in `POST /api/predictions`, with an optional `orderReference`.  
**Rationale:** Provides a narrow integration milestone without prematurely designing feature generation.  
**Follow-up:** Replace this with a business-facing input contract after designing a point-in-time-correct feature assembly process.

## D-010 — Supabase as hosted PostgreSQL

**Decision:** Use a separate Supabase project for ShipSure rather than a local PostgreSQL installation or sharing the SlotWise database.  
**Rationale:** Keeps project data, credentials, and migrations isolated while using hosted PostgreSQL.

## D-011 — Supabase connection mode and secret storage

**Decision:** Use the Supabase Session Pooler on port `5432` and store `ConnectionStrings:DefaultConnection` in ASP.NET Core User Secrets.  
**Rationale:** The .NET backend connects to the hosted database; credentials are kept out of tracked configuration and source control.

## D-012 — EF Core and Npgsql

**Decision:** Use EF Core 10 with `Npgsql.EntityFrameworkCore.PostgreSQL` `10.0.4`, EF Design `10.0.15`, and `dotnet-ef` `10.0.15`.  
**Rationale:** Provides the PostgreSQL provider, migration generation, and schema management for the .NET 10 API.

## D-013 — Minimal persisted prediction record

**Decision:** Initially persist only prediction output and core provenance in `prediction_records`; do not store the 76 engineered input values.  
**Rationale:** Keeps the portfolio MVP schema lean and avoids storing a large model-specific payload before audit/replay requirements are known.  
**Caveat:** Exact input replay/audit is not possible from the stored record alone; revisit if required.

## D-014 — Initial migration

**Decision:** Apply migration `20261128055113_InitialCreate` to the ShipSure Supabase project.  
**Rationale:** Establishes the first EF Core-managed table and migration history. The migration was applied and verified on 2026-11-28.

## D-015 — Persist only successful model responses

**Decision:** The prediction controller saves a record only after FastAPI returns a successful, minimally validated prediction response.  
**Rationale:** Avoids creating normal prediction-history records for failed inference requests. Database write failures are surfaced as errors rather than reported as successful persistence.

## D-016 — Prediction history API

**Decision:** Expose `GET /api/predictions?limit=N` and `GET /api/predictions/{id}`.  
**Rationale:** Supplies the React dashboard with recent history and detail retrieval. The limit is clamped to 1–100; the initial API returns the records as a JSON array.

## D-017 — Backend health checks

**Decision:** Expose `GET /api/health`, `/api/health/ml-service`, and `/api/health/database`.  
**Rationale:** Distinguishes API responsiveness from ML-service readiness and database connectivity.

## D-018 — Development CORS allowlist

**Decision:** Allow `http://localhost:5173` and `http://127.0.0.1:5173` in the local React development CORS policy.  
**Rationale:** Enables browser-based local React development while keeping the allowlist explicit. Production origins must be configured separately; CORS is not authentication.

## D-019 — VS Code task orchestration

**Decision:** Use VS Code tasks to start local services and run the prediction integration test.  
**Rationale:** Reduces manual terminal management. Supabase remains hosted and requires no local process.

## D-020 — React + TypeScript frontend

**Decision:** Use React 19, TypeScript, and Vite 8 for the first ShipSure browser UI; use Oxlint for linting.  
**Rationale:** Provides a typed client-side dashboard with a lightweight local development server and production build pipeline.

## D-021 — Vite development API proxy

**Decision:** Proxy frontend `/api` requests to the ASP.NET Core API at `http://127.0.0.1:5001` during Vite development.  
**Rationale:** Lets the browser use relative API paths and keeps the frontend from calling FastAPI or Supabase directly. The proxy is a development configuration; production routing must be configured for the deployment architecture.

## D-022 — Dashboard first, business prediction form later

**Decision:** Implement service-health monitoring, latest prediction summaries, recent history, and prediction details before a user-facing prediction form.  
**Rationale:** The current prediction API requires all 76 model-engineered features. A form should not expose that internal schema; first define a business-facing input contract and point-in-time-correct feature assembly.

## D-023 — One-command local startup

**Decision:** Use VS Code tasks to start FastAPI, ASP.NET Core, and React together in parallel. Each long-running task has a background problem matcher with begin and end patterns.  
**Rationale:** Makes the multi-service local workflow manageable and allows VS Code to detect when each service is ready. The combined startup was verified on 2026-11-28.


## D-024 — Additive order-level FastAPI endpoint

**Decision:** Add FastAPI `POST /predict-order` to accept an order and its items and generate the 76 predictors internally, while retaining `POST /predict` with its existing pre-engineered-feature contract.  
**Rationale:** Enables a business-shaped inference test without breaking the current ASP.NET Core integration. ASP.NET Core migration is a separate next milestone.

## D-025 — Initialize inference reference data once at startup

**Decision:** Construct one `InferenceFeatureBuilder` during FastAPI application startup and reuse it for `/predict-order` calls.  
**Rationale:** Avoids reloading and rebuilding Olist product/customer/seller/geolocation/history lookups for every HTTP request. This is appropriate for the current local demonstration; production data refresh and persistence strategy remain future design work.

## D-026 — Validate inference feature parity before backend migration

**Decision:** Require multi-case historical parity and a direct order-level API comparison before connecting ASP.NET Core to `/predict-order`.  
**Rationale:** Provides evidence that serving-time feature generation reproduces the existing model training schema and values over representative historical cases. The completed check covered 50 orders × 76 features with zero mismatches; the direct API check compared one historical order.


## D-027 — Add an ASP.NET Core order-level prediction route while retaining compatibility

**Decision:** Add `POST /api/predictions/order` accepting an `order` object and `items` array; forward it to FastAPI `/predict-order`. Keep the existing `POST /api/predictions` feature-level route unchanged.  
**Rationale:** Moves the backend toward an order-shaped integration contract without breaking existing callers or the dashboard's history/detail APIs. The new route maps `order.order_id` to the persisted order reference when supplied as a string.

## D-028 — Share prediction validation and persistence for both request types

**Decision:** Route feature-level and order-level prediction requests through one shared ASP.NET Core method for ML forwarding, response validation, `PredictionRecord` creation, and save.  
**Rationale:** Keeps persistence semantics consistent and avoids duplicating the database write path. The existing database schema already supports the result; no migration was required.

## D-029 — Verify the order-level backend flow before frontend work

**Decision:** Require a real Olist order to pass through ASP.NET Core → FastAPI → Supabase, then retrieve the saved prediction by ID before implementing the React submission UI.  
**Rationale:** Isolates and verifies backend request forwarding and persistence independently of frontend concerns. The 2026-12-02 test passed with prediction ID `95a08077-7e22-4504-8b0f-edec4f4f5e27`, score `0.019392`, threshold `0.135680`, and LOW risk.


## D-030 — React submits business-shaped order inputs

**Decision:** Add an order-entry form to the React dashboard that accepts order details and line items, then calls ASP.NET Core `POST /api/predictions/order`. Keep the model's 76 engineered predictors internal to FastAPI.
**Rationale:** Gives the portfolio MVP an end-user workflow while retaining separation between UI inputs, feature engineering, model inference, and persistence. The form displays the saved prediction and refreshes history after success.
**Validation:** Oxlint passed with 0 warnings/errors; TypeScript/Vite production build passed; browser submission of a historical one-item Olist order returned LOW risk (1.94% displayed) and a saved prediction ID.
**Caveat:** Users must currently provide valid identifiers from the static Olist reference data. This does not provide live catalogue lookup or prove suitability for current real-world logistics.


## D-031 — Add Olist-backed reference-data API for demonstration input

**Decision:** Provide customer, product, seller, and sample-order reference endpoints in FastAPI and forward them through ASP.NET Core under `/api/reference/*`. Seller search accepts an optional product ID and filters to known product/seller pairs.

**Rationale:** Avoids relying only on opaque reference IDs in manual test workflows and enforces a real product/seller association at the API boundary. Reference indexes are built once at FastAPI startup.

**Validation:** FastAPI startup reported 99,441 customer references, 32,951 products, and 3,095 sellers. Sample-order retrieval passed. Product-specific seller lookup for the sample order returned the expected seller; PowerShell printed `Selected seller found: True`. Python syntax compilation passed for `main.py` and `reference_data.py`.

**Close-out boundary:** These endpoints are not yet integrated into the React form. The backend lookup layer is accepted as a useful demo API; further UI work is deliberately excluded from this project close-out. Static Olist data is not a live catalogue.
