# ShipSure — Local Project Setup

**Last updated:** 2026-12-02

## Prerequisites

- Windows 11 and PowerShell 5.1 (current development environment).
- .NET SDK 10.0.x; verified SDK `10.0.403`.
- Python 3.14.x with `venv` support; current environment uses Python 3.14.10.
- Node.js (current local setup previously verified as `24.11.2`) and npm.
- Git and VS Code (or another capable editor).
- A Supabase project for ShipSure.

## Repository root

```powershell
cd C:\Users\aniru\source\repos\ShipSure
```

## Python environment

Create the virtual environment only if it does not already exist:

```powershell
py -3.14 -m venv .\ml-service\.venv
```

Install dependencies:

```powershell
.\ml-service\.venv\Scripts\Activate.ps1
python -m pip install -r .\ml-service\requirements.txt
python -m pip check
```

## Frontend dependencies and checks

The React app is in `frontend/`, scaffolded with Vite's React + TypeScript template. Current declared versions include React `19.3.1`, Vite `8.4.0`, TypeScript `~7.0.2`, and Oxlint `1.94.0`.

Install dependencies if needed:

```powershell
cd .\frontend
npm install
```

Run lint and production build:

```powershell
npm run lint
npm run build
```

The verified v1.0 frontend check completed with zero Oxlint warnings/errors and a successful TypeScript/Vite production build.

## Start all services with VS Code Tasks

The repository's `.vscode/tasks.json` defines:

- `ShipSure: FastAPI` — starts Uvicorn through `ml-service/.venv/Scripts/python.exe` on port `8001`.
- `ShipSure: ASP.NET Core` — starts the backend on port `5001` and sets `ASPNETCORE_ENVIRONMENT=Development`.
- `ShipSure: React` — starts the Vite development server on port `5173`.
- `ShipSure: Start All` — starts all three local services in parallel in dedicated integrated terminals.
- `ShipSure: Run Prediction Test` — runs `ml-service/scripts/test_aspnet_prediction.py` using the virtual-environment Python executable.

In VS Code, open the repository root, press `Ctrl+Shift+P`, select **Tasks: Run Task**, and choose `ShipSure: Start All`. The verified startup output showed Vite ready at `http://127.0.0.1:5173/`, ASP.NET Core listening at `http://127.0.0.1:5001`, and Uvicorn reporting `Application startup complete` on port `8001`.

Stop long-running services with `Ctrl+C` in their task terminals or terminate the corresponding tasks. If the combined task has been restarted already, avoid launching duplicate copies on the same ports.

## Service addresses

| Service | Local address | Purpose |
|---|---|---|
| React + Vite | `http://127.0.0.1:5173/` | ShipSure dashboard |
| FastAPI | `http://127.0.0.1:8001` | ML inference |
| FastAPI docs | `http://127.0.0.1:8001/docs` | Interactive ML API documentation |
| ASP.NET Core | `http://127.0.0.1:5001` | Main application API |
| ASP.NET OpenAPI | `http://127.0.0.1:5001/openapi/v1.json` | Backend API description |
| API health | `http://127.0.0.1:5001/api/health` | ASP.NET Core liveness response |
| ML health via backend | `http://127.0.0.1:5001/api/health/ml-service` | FastAPI reachability/model health |
| Database health | `http://127.0.0.1:5001/api/health/database` | Supabase connection check |

Supabase PostgreSQL is hosted. No local PostgreSQL process or terminal is needed.

## Manual service startup (alternative)

### FastAPI manually

```powershell
.\ml-service\.venv\Scripts\Activate.ps1
python -m uvicorn app.main:app --app-dir ml-service --host 127.0.0.1 --port 8001 --reload
```

### ASP.NET Core manually

Run in a separate terminal:

```powershell
$env:ASPNETCORE_ENVIRONMENT = "Development"
dotnet run --project .\backend\ShipSure.Api\ShipSure.Api.csproj --urls http://127.0.0.1:5001
```

### React manually

Run in another terminal:

```powershell
cd .\frontend
npm run dev -- --host 127.0.0.1
```

## Frontend API proxy

`frontend/vite.config.ts` proxies `/api` to `http://127.0.0.1:5001` in development. The React API client uses relative paths such as `/api/health` and `/api/predictions`. Do not point the browser directly to FastAPI or Supabase.

## Supabase connection and secrets

The API uses Supabase Session Pooler and the Npgsql provider. The connection string is stored as a .NET User Secret under:

`ConnectionStrings:DefaultConnection`

Initialize User Secrets (only needed once per project):

```powershell
dotnet user-secrets init --project .\backend\ShipSure.Api\ShipSure.Api.csproj
```

Set the secret locally with the actual connection string using the secure local workflow provided during setup. Do not commit the connection string or paste the database password into source files, documentation, shell scripts, or chat. `appsettings.json` contains only non-secret configuration such as the FastAPI base URL.

## EF Core tools and migrations

Current package/tool versions:

- `Npgsql.EntityFrameworkCore.PostgreSQL`: `10.0.4`.
- `Microsoft.EntityFrameworkCore.Design`: `10.0.15`.
- `dotnet-ef`: `10.0.15`.

List migrations:

```powershell
dotnet ef migrations list --project .\backend\ShipSure.Api\ShipSure.Api.csproj --startup-project .\backend\ShipSure.Api\ShipSure.Api.csproj
```

Create a migration (when the model changes):

```powershell
dotnet ef migrations add <MigrationName> --project .\backend\ShipSure.Api\ShipSure.Api.csproj --startup-project .\backend\ShipSure.Api\ShipSure.Api.csproj --output-dir Data\Migrations
```

Apply pending migrations to Supabase (ensure the Development environment is selected so User Secrets are loaded):

```powershell
$env:ASPNETCORE_ENVIRONMENT = "Development"
dotnet ef database update --project .\backend\ShipSure.Api\ShipSure.Api.csproj --startup-project .\backend\ShipSure.Api\ShipSure.Api.csproj
```

The initial migration `20261128055113_InitialCreate` has already been applied. Do not rerun manual SQL to create the same table.

## Health and persistence checks

With local API and ML services running:

```powershell
Invoke-RestMethod http://127.0.0.1:5001/api/health
Invoke-RestMethod http://127.0.0.1:5001/api/health/ml-service
Invoke-RestMethod http://127.0.0.1:5001/api/health/database
```

Run an end-to-end prediction and persistence test:

```powershell
.\ml-service\.venv\Scripts\python.exe .\ml-service\scripts\test_aspnet_prediction.py
```

Retrieve recent history:

```powershell
Invoke-WebRequest "http://127.0.0.1:5001/api/predictions?limit=5" -UseBasicParsing | Select-Object -ExpandProperty Content
```

Retrieve one item by ID:

```powershell
$predictionId = "<prediction-guid>"
Invoke-RestMethod "http://127.0.0.1:5001/api/predictions/$predictionId"
```

The history endpoint returns a JSON array. Use `Invoke-WebRequest` and inspect `.Content` when you need to see the raw JSON text.

## Development CORS

ASP.NET Core currently allows the Vite development origins `http://localhost:5173` and `http://127.0.0.1:5173`. Vite proxies API calls during development. The CORS allowlist is a local development policy only. Update allowed origins deliberately for deployment; CORS is not authentication.

## Data placement

Place original Olist CSVs under `data/raw/`; raw data is excluded from Git by the repository ignore rules. The processed master dataset currently expected by test scripts is `data/processed/shipsure_master_dataset.csv`.

Do not commit or redistribute source data without checking its license and attribution requirements.


## Order-level FastAPI integration test

With the FastAPI task running on port `8001`, run the direct order-level inference test from the repository root in a separate terminal:

```powershell
.\ml-service\.venv\Scripts\python.exe .\ml-service\scripts\test_predict_order.py
```

The script selects a historical Olist order, builds the local 76-feature row, submits the order and items to FastAPI `POST /predict-order`, and checks that the API probability (rounded to six decimal places), risk classification, and model version match direct local inference. The verified run on 2026-12-02 passed.

At FastAPI startup, the console should report successful model loading and successful initialization of the inference feature builder. The builder reads reference data once at startup; it should not reload the Olist reference tables for each request.


## ASP.NET order-level integration test

The API exposes `POST /api/predictions/order`. It accepts an object with an `order` dictionary and a non-empty `items` array. The ASP.NET controller forwards this payload to FastAPI `/predict-order`, maps `order.order_id` to `PredictionRecord.OrderReference` when supplied as a string, and uses the same prediction persistence logic as the legacy feature-level endpoint.

After starting FastAPI and ASP.NET Core, run this integration test from the repository root in a separate terminal:

```powershell
.\ml-service\.venv\Scripts\python.exe .\ml-service\scripts\test_aspnet_order_integration.py
```

The script chooses a real historical Olist order, constructs the request payload from the local raw CSV reference data, sends it through ASP.NET Core, and retrieves the persisted result using `GET /api/predictions/{predictionId}`. The verified run on 2026-12-02 passed all steps. It returned prediction ID `95a08077-7e22-4504-8b0f-edec4f4f5e27`, model version `1.0.0`, score `0.019392`, threshold `0.135680`, and LOW risk.

For manual exploration, use the ASP.NET OpenAPI document at `http://127.0.0.1:5001/openapi/v1.json` or the Swagger UI if enabled in the current development setup. Paste JSON into the OpenAPI request-body editor, not directly into PowerShell. Raw JSON and a bare `POST URL` line are not PowerShell commands.


## React order-entry workflow

With all three local services running, open `http://127.0.0.1:5173/`. The dashboard includes an order-level prediction form. Provide:

- order reference and a customer ID known to the Olist customer lookup;
- purchase and approval timestamps plus estimated delivery date;
- one or more line items, each with a known Olist product ID and seller ID, price, and freight value.

The UI sends the order and items to ASP.NET Core `POST /api/predictions/order` through the Vite `/api` proxy. FastAPI resolves catalogue/geolocation/history features, generates the 76 model inputs, and returns the prediction. ASP.NET Core saves the prediction output to Supabase. On success, the UI displays the result and refreshes recent history. Do not enter model feature columns manually.

The current form uses static Olist CSV reference data. Unknown customer/product/seller IDs can fail lookup; catalogue search/autocomplete and live data management are not yet implemented.

The 2026-12-02 frontend checks passed: `npm run lint` reported 0 warnings and 0 errors, and `npm run build` passed TypeScript and Vite bundling. A browser submission of the historical one-item test order displayed LOW risk at 1.94% and reported successful history refresh.


## Olist reference-data routes

With FastAPI and ASP.NET Core running, these routes are available through the main API:

- `http://127.0.0.1:5001/api/reference/customers?q=rio&limit=10`
- `http://127.0.0.1:5001/api/reference/products?q=beleza&limit=10`
- `http://127.0.0.1:5001/api/reference/sellers?q=sao&limit=10`
- `http://127.0.0.1:5001/api/reference/sellers?q={seller-prefix}&productId={product-id}&limit=10`
- `http://127.0.0.1:5001/api/reference/sample-order`

The seller route's optional `productId` parameter limits candidates to sellers known to have sold the selected product in the Olist items data. These reference endpoints support the demo; the React form is not yet connected to them.

## Final close-out verification

Run from the repository root. Start the three VS Code tasks first, then execute the integration and Python checks:

```powershell
.\ml-service\.venv\Scripts\Activate.ps1
python -m py_compile .\ml-service\app\main.py .\ml-service\app\reference_data.py
python .\ml-service\scripts\test_aspnet_order_integration.py
```

Run the frontend checks:

```powershell
Push-Location .\frontend
npm run lint
npm run build
Pop-Location
```

After the integration test has completed, stop the ASP.NET Core task before running a clean backend build. This avoids the Windows executable-lock issue seen when the API process is still running:

```powershell
dotnet build .\backend\ShipSure.Api\ShipSure.Api.csproj
```

The project is ready for portfolio publishing when these checks pass. Refer to `FINAL_HANDOFF.md` for the remaining repository hygiene and screenshot checklist.
