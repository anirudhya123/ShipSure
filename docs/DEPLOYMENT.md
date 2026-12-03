# ShipSure — Render Deployment Guide

## 1. Deployment state

As of 3 December 2026, the user confirmed that all three Render services were shown as deployed and that the hosted dashboard and health checks were working.

| Render service | Resource type | Region / placement reported | Status reported |
|---|---|---|---|
| `shipsure-dashboard-anirudhya` | Static Site | Global | Deployed |
| `shipsure-api-anirudhya` | Docker Web Service | Singapore | Deployed |
| `shipsure-ml-anirudhya` | Python Web Service | Singapore | Deployed |

Blueprint identifier shared by the user: `exs-dc8d58c9v7es738psomg`.

## 2. Public hostnames

- Dashboard: https://shipsure-dashboard-anirudhya.onrender.com
- ASP.NET Core API: https://shipsure-api-anirudhya.onrender.com
- FastAPI service: https://shipsure-ml-anirudhya.onrender.com

Confirm hostnames in the Render dashboard before sharing externally, as Render-generated service URLs are the source of truth.

## 3. Blueprint

The repository root contains `render.yaml`, which defines the three Render resources:

1. Python web service for FastAPI.
2. Docker web service for ASP.NET Core 10.
3. Static site for the React/Vite frontend.

The ASP.NET Dockerfile is in `backend/ShipSure.Api/Dockerfile`. The frontend build uses `npm ci && npm run build` and publishes `frontend/dist`. The Python service installs `ml-service/requirements.txt` and starts Uvicorn with `app.main:app`.

## 4. Environment configuration

The production deployment uses environment variables rather than committed credentials.

### ASP.NET Core service

| Environment variable | Purpose |
|---|---|
| `ConnectionStrings__DefaultConnection` | Supabase PostgreSQL connection string (secret) |
| `MLService__BaseUrl` | Render ML service external hostname |
| `MLService__TimeoutSeconds` | ML request timeout; configured as 120 seconds |
| `Frontend__Origin` | Static dashboard origin |
| `ASPNETCORE_ENVIRONMENT` | `Production` |
| `ASPNETCORE_URLS` | `http://0.0.0.0:10000` |

### React Static Site

| Environment variable | Purpose |
|---|---|
| `VITE_API_BASE_URL` | ASP.NET API hostname, without a required URL scheme |

### FastAPI service

| Environment variable | Purpose |
|---|---|
| `PYTHON_VERSION` | `3.14.10` as specified in the Blueprint |

## 5. Runtime data packaging

The ML service needs the packaged model and its runtime reference files. The selected committed reference data consists of:

- `data/raw/olist_orders_dataset.csv`
- `data/raw/olist_order_items_dataset.csv`
- `data/raw/olist_customers_dataset.csv`
- `data/raw/olist_products_dataset.csv`
- `data/raw/olist_sellers_dataset.csv`
- `data/processed/geolocation_reference.csv`

The model artifact is `ml-service/models/shipsure_delivery_risk_v1.joblib`.

Other raw source files, intermediate datasets, and experimental model artifacts are not required for the hosted inference runtime.

## 6. Networking and health checks

The React application calls ASP.NET Core through its public HTTPS endpoint. ASP.NET Core calls FastAPI using the ML service's external hostname and HTTPS. The API's named HttpClient timeout is set to 120 seconds to allow for a sleeping free service to wake and respond.

Health endpoints:

- `GET https://shipsure-api-anirudhya.onrender.com/api/health`
- `GET https://shipsure-api-anirudhya.onrender.com/api/health/ml-service`
- `GET https://shipsure-api-anirudhya.onrender.com/api/health/database`
- `GET https://shipsure-ml-anirudhya.onrender.com/health`

## 7. Free-service considerations

Render free web services may spin down after inactivity and experience cold starts. Local service files are not a durable storage layer. The model and inference references therefore need to be present in the service's deployed repository/build artifact. Supabase remains the persistent database.

This hosting configuration is intended for a portfolio demo and low-volume experimentation. It is not an uptime guarantee or a production service-level commitment.

## 8. Redeployment

The Render Blueprint is connected to the GitHub repository. To change application code or documentation:

1. Make and validate the change locally.
2. Commit and push to the configured GitHub branch.
3. Check the associated Render service's deployment events and logs.
4. Verify health endpoints and the live workflow after deployment.

Do not print or share the contents of secret environment variables while troubleshooting. Rotate the database password if it is ever exposed.
