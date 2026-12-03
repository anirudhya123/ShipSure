# ShipSure — System Architecture

## 1. Overview

ShipSure is a three-tier application with a separately deployed machine-learning inference service and a managed PostgreSQL database.

## 2. Technology stack

| Layer | Technology | Deployment |
|---|---|---|
| Web client | React, TypeScript, Vite | Render Static Site (global) |
| Application API | ASP.NET Core 10, C# | Render Docker Web Service (Singapore) |
| ML API | Python, FastAPI, scikit-learn | Render Python Web Service (Singapore) |
| Persistence | PostgreSQL, EF Core, Npgsql | Supabase |

## 3. Request flow

1. The browser loads the React dashboard from the Render Static Site.
2. The frontend sends `/api/...` requests to the public ASP.NET Core API URL configured through `VITE_API_BASE_URL`.
3. ASP.NET Core handles application endpoints, health checks, and database access.
4. For order-level prediction, ASP.NET Core calls the FastAPI `/predict-order` operation through the ML service's HTTPS hostname.
5. FastAPI validates the order and item references, uses `InferenceFeatureBuilder` to create the exact 76-column feature frame, and evaluates the packaged model.
6. ASP.NET Core persists the prediction record in Supabase PostgreSQL and returns the response to the frontend.
7. The dashboard can refresh recent predictions and retrieve a prediction by ID.

## 4. ML service responsibilities

- Load and validate `shipsure_delivery_risk_v1.joblib` at startup.
- Validate model version, threshold, feature count, feature order, and estimator input schema.
- Initialize `InferenceFeatureBuilder` once during application startup.
- Load historical order, item, customer, product, seller, and geolocation references required by inference.
- Build compact customer, product, seller, and product–seller relationship indexes for reference routes.
- Expose health, model information, legacy feature prediction, order prediction, and reference data routes.

## 5. ASP.NET Core responsibilities

- Expose application and prediction APIs.
- Forward order-level prediction requests to FastAPI using the named `MLService` HttpClient.
- Persist returned prediction records using EF Core and Npgsql.
- Expose recent history and prediction-detail retrieval.
- Expose application, ML-service, and database health endpoints.
- Enforce CORS for the configured dashboard origin and local development origins.

## 6. Frontend responsibilities

- Render dashboard health indicators, summary information, recent prediction history, and prediction details.
- Collect order and item inputs.
- Search customer, product, and seller reference data through the ASP.NET API.
- Submit prediction requests and display returned risk information.

## 7. Runtime configuration

Production configuration is provided through Render environment variables; secrets are not stored in this documentation.

| Service | Variable | Purpose |
|---|---|---|
| Dashboard | `VITE_API_BASE_URL` | Public ASP.NET API hostname |
| ASP.NET API | `ConnectionStrings__DefaultConnection` | Supabase PostgreSQL connection string |
| ASP.NET API | `MLService__BaseUrl` | FastAPI external hostname |
| ASP.NET API | `MLService__TimeoutSeconds` | ML request timeout; configured as 120 seconds |
| ASP.NET API | `Frontend__Origin` | Deployed dashboard origin |
| ASP.NET API | `ASPNETCORE_ENVIRONMENT` | Production environment |
| ML API | `PYTHON_VERSION` | Python runtime version configured in Blueprint |

The ASP.NET application adds `https://` when the configured Render hostname does not include a URL scheme. The frontend uses an empty API base URL locally to retain the Vite `/api` development proxy.

## 8. Health endpoints

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | ASP.NET application health |
| `GET /api/health/ml-service` | ASP.NET-to-FastAPI connectivity |
| `GET /api/health/database` | Supabase PostgreSQL connectivity |
| `GET /health` | FastAPI model and feature-builder health |
| `GET /model-info` | Loaded model metadata |

## 9. Deployment topology notes

The frontend is a Render Static Site. The ASP.NET Core service is built from `backend/ShipSure.Api/Dockerfile`. The FastAPI service uses the Python runtime and `ml-service/requirements.txt`. Supabase remains the PostgreSQL provider.

The API calls FastAPI through its HTTPS external hostname configured by the Blueprint. This avoids relying on private networking between free Render web services. Free services may cold-start after inactivity; request timeout and health-check expectations should account for this.
