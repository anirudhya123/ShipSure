# ShipSure — Testing and Validation Record

**Final local verification:** 3 December 2026  
**Hosted verification:** 3 December 2026, as confirmed by the user

## 1. Local static/build checks

| Check | Result | Recorded detail |
|---|---|---|
| Python syntax compilation | PASS | `main.py`, `reference_data.py`, `inference_features.py` |
| Frontend lint | PASS | Oxlint: 0 warnings, 0 errors; 5 files |
| TypeScript / Vite build | PASS | Vite 8.4.0 production build completed |
| ASP.NET Core build | PASS | .NET 10 project build succeeded |
| Git staged diff check | PASS | `git diff --cached --check` produced no errors |

## 2. Order-level integration test

The test used a historical Olist order:

- Order reference: `eea15eff73fcb780a208b80fff38e457`
- Item count: 1
- Model version: `1.0.0`
- Returned probability: `0.019392`
- Threshold: `0.13568`
- Risk level: `LOW`

The ASP.NET API accepted the request, forwarded it to FastAPI, received the inference response, saved a prediction record to PostgreSQL, and retrieved the record by prediction ID.

The prediction identifier returned during the recorded integration run was `8f4bf4fe-93da-4a94-a248-9cef35a56b4c`.

This test validates the software integration path. It does not independently prove the model's future predictive performance.

## 3. Reference search validation

The product–seller relationship filter was tested using the sample historical order. The seller returned by the filtered seller search matched the seller associated with the product (`Selected seller found: True`).

## 4. Hosted verification

The user confirmed that all three Render resources were deployed:

- Static dashboard: deployed.
- ASP.NET Core Docker service: deployed.
- Python FastAPI service: deployed.

The user then confirmed that the live service checks and dashboard were working. The following endpoints form the deployed health-check set:

- API application health: `/api/health`
- API → ML service health: `/api/health/ml-service`
- Database health: `/api/health/database`
- ML service health: `/health`

## 5. What was not established

The final checks do not constitute load testing, security penetration testing, disaster recovery testing, a long-duration availability test, model drift monitoring, or independent external validation on current production logistics data. Those activities are outside the scope of this portfolio release.
