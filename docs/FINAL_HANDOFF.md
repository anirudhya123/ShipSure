# ShipSure — Final Handoff Checklist

**Release target:** Local portfolio MVP close-out
**Documentation version:** 1.4
**Date:** 2026-12-02

## 1. Scope is frozen

The project demonstrates the following complete workflow:

1. A user enters order and item details in the React dashboard.
2. React submits the order to ASP.NET Core.
3. ASP.NET Core forwards it to FastAPI.
4. FastAPI builds the model's 76 ordered predictors from static Olist reference data and runs the packaged estimator.
5. ASP.NET Core persists the prediction outcome to Supabase PostgreSQL.
6. React displays the result and refreshes prediction history.

The backend also exposes Olist customer/product/seller search and sample-order endpoints. They have been tested independently but have not been connected to the React form. Do not extend the project further just to add more features to this release.

## 2. Final local verification

Start the three VS Code services with `ShipSure: Start All`. From a separate PowerShell terminal at the repository root, run:

```powershell
.\ml-service\.venv\Scripts\Activate.ps1
python -m py_compile .\ml-service\app\main.py .\ml-service\app\reference_data.py
python .\ml-service\scripts\test_aspnet_order_integration.py
```

Then run frontend checks:

```powershell
Push-Location .\frontend
npm run lint
npm run build
Pop-Location
```

After the API integration test completes, stop the ASP.NET Core process/task and run:

```powershell
dotnet build .\backend\ShipSure.Api\ShipSure.Api.csproj
```

The API process must be stopped first if Windows reports that `ShipSure.Api.exe` is in use. No database migration is expected for this close-out.

## 3. Git and secret hygiene

Before pushing the repository:

- Confirm `.env`, `.venv`, `node_modules`, build outputs, local secrets, raw Olist data, processed personal/large datasets, and local user-specific configuration are excluded by `.gitignore`.
- Confirm the Supabase connection string/password exists only in local .NET User Secrets and is not staged.
- Confirm `data/raw/` contents are not staged. The dataset is third-party source material and should not be committed as a bundled private copy.
- Review `git status --short` and inspect staged files with `git diff --cached --stat` and `git diff --cached` before committing.
- Do not commit generated database exports, credentials, or local environment files.

## 4. Portfolio presentation

Capture screenshots from the working dashboard: the overall dashboard with service health/history, the order-entry form, and one saved prediction result. Use the historical sample order and make clear that it is a demo on old Brazilian marketplace data.

Suggested repository description:

> Full-stack delivery-risk prediction demo using React, ASP.NET Core, FastAPI, scikit-learn, and Supabase PostgreSQL. Implements order-level feature generation, prediction persistence, and a dashboard using the historical Olist dataset.

Suggested topics: `aspnet-core`, `dotnet`, `fastapi`, `scikit-learn`, `react`, `typescript`, `postgresql`, `machine-learning`, `logistics`, `full-stack`.

## 5. Claims and limitations to keep visible

- Dataset: Olist Brazilian e-commerce marketplace data from 2016–2018.
- Model: experimental; HistGradientBoostingClassifier; 76 engineered predictors.
- Validation metrics recorded in `ML_DOCUMENTATION.md`: average precision 0.1211, ROC-AUC 0.6765, Brier score 0.0550. These results are modest and do not establish operational suitability.
- The probability output must not be described as calibrated.
- The model has not been validated for Indian logistics or current operational data.
- Estimated-delivery feature point-in-time availability remains a caveat.
- Olist reference indexes are static demo data; reference endpoints are not a live catalogue.
- Authentication, authorization, production deployment, and operational monitoring are not implemented.
- Prediction records store outcomes/metadata, not full input snapshots.

## 6. Finish

Once the final local checks pass, commit the source and documentation, push the repository, add the screenshots, and stop the local services. Treat the project as completed. Any future deployment, live data, model research, or production security work should be a separate project decision—not an open-ended extension of this MVP.
