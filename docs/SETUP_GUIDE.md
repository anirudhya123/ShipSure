# ShipSure — Local Setup Guide

## 1. Environment used for the completed project

| Component | Version / configuration recorded |
|---|---|
| OS | Windows 11 Home, 64-bit |
| Shell | Windows PowerShell 5.1 |
| .NET SDK | 10.0.403 |
| Python | 3.14.10 |
| FastAPI | 0.165.0 |
| Uvicorn | 0.54.0 |
| NumPy | 2.5.5 |
| pandas | 3.1.1 |
| scikit-learn | 1.9.1 |
| joblib | 1.6.0 |
| Git | 2.54.0.windows.1 |
| Vite | 8.4.0 |

Node.js version was not recorded in the final handoff. Use the repository's `frontend/package-lock.json` with `npm ci` to reproduce the dependency tree.

## 2. Clone the repository

```powershell
git clone https://github.com/anirudhya123/ShipSure.git
cd ShipSure
```

The repository contains the selected inference datasets and the final model artifact. The full original Olist source dataset and working environment are not required to be copied separately beyond the committed inference inputs.

## 3. Python ML service

Create/activate the project virtual environment and install the pinned inference dependencies:

```powershell
cd .\ml-service
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

From the `ml-service` directory, start the API:

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8001
```

Local endpoints:

- http://127.0.0.1:8001/health
- http://127.0.0.1:8001/docs

## 4. ASP.NET Core API

Open `backend/ShipSure.Api/ShipSure.Api.csproj` in Visual Studio or build it using the .NET 10 SDK.

Configure the following values for local execution without committing them:

- `ConnectionStrings:DefaultConnection`: Supabase PostgreSQL connection string.
- `MLService:BaseUrl`: `http://127.0.0.1:8001`.
- `MLService:TimeoutSeconds`: suitable local timeout (production is configured separately).

The API was run locally at `http://127.0.0.1:5001` during development. Use the existing launch profile or configure the local URL in the development environment.

## 5. React frontend

From `frontend`:

```powershell
npm ci
npm run dev
```

The Vite development proxy forwards `/api` requests to the local ASP.NET Core API at `http://127.0.0.1:5001`.

Local dashboard: http://127.0.0.1:5173

## 6. Local verification commands

```powershell
# Python syntax
& .\ml-service\.venv\Scripts\python.exe -m py_compile `
    .\ml-service\app\main.py `
    .\ml-service\app\reference_data.py `
    .\ml-service\app\inference_features.py

# Frontend checks
Push-Location .\frontend
npm run lint
npm run build
Pop-Location

# Backend build (stop the running API first if Windows locks the executable)
dotnet build .\backend\ShipSure.Api\ShipSure.Api.csproj
```

## 7. Security note

Do not commit `.env` files, connection strings, database passwords, access tokens, or local user-specific secrets. Use .NET user secrets or environment variables for local configuration and Render environment variables for hosted configuration.
