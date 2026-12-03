# ShipSure

## ML-Powered Delivery Risk Prediction and Logistics Intelligence Platform

**Release state: Deployed portfolio MVP**  
**Documentation release: v1.5 — Live Deployment Close-out**  
**Last updated: 3 December 2026**

[![Live dashboard](https://img.shields.io/badge/Live%20Demo-Open%20ShipSure-2ea44f)](https://shipsure-dashboard-anirudhya.onrender.com)

- **Live dashboard:** https://shipsure-dashboard-anirudhya.onrender.com
- **GitHub repository:** https://github.com/anirudhya123/ShipSure
- **ASP.NET Core API:** https://shipsure-api-anirudhya.onrender.com
- **FastAPI ML service:** https://shipsure-ml-anirudhya.onrender.com

The three Render services were reported as deployed, and the dashboard, service health checks, ML connectivity, and database health were confirmed working in the release verification performed on 3 December 2026. Render may change generated hostnames; use the service URLs shown in the Render dashboard if they differ.

---

## 1. Project overview

ShipSure is a full-stack portfolio application that estimates the risk of late delivery for an e-commerce order. It combines an order-level feature engineering pipeline and a trained scikit-learn model with a Python inference API, an ASP.NET Core API, a React dashboard, and PostgreSQL prediction history.

The project uses historical Brazilian e-commerce data from the Olist public dataset (2016–2018). It is a portfolio prototype and is not a production logistics decision system.

## 2. Live architecture

| Layer | Technology | Hosting |
|---|---|---|
| Dashboard | React, TypeScript, Vite | Render Static Site |
| Application API | C#, ASP.NET Core 10, EF Core | Render Docker Web Service |
| ML inference API | Python, FastAPI, scikit-learn | Render Python Web Service |
| Persistence | PostgreSQL | Supabase |

Request flow:

1. A user works in the React dashboard.
2. The dashboard sends API requests to the ASP.NET Core service.
3. ASP.NET Core validates and forwards order-level inference requests to FastAPI.
4. FastAPI builds the 76 model features from order and reference data and returns a risk estimate.
5. ASP.NET Core persists the prediction in Supabase PostgreSQL and returns the result to the dashboard.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

## 3. Main capabilities

- Order-level delivery-risk prediction.
- 76-feature inference pipeline.
- Customer, product, and seller reference search.
- Product–seller relationship validation.
- Historical seller-performance and geographic features.
- Prediction persistence in PostgreSQL.
- Recent prediction history and retrieval by prediction ID.
- Application, ML-service, and database health checks.

## 4. Machine-learning summary

The packaged model is a `HistGradientBoostingClassifier` with 76 ordered predictors.

| Validation measure | Recorded result |
|---|---:|
| Average Precision | 0.1211 |
| ROC-AUC | 0.6765 |
| Brier Score | 0.0550 |
| Risk threshold | 0.1356802968 |
| Packaged model version | 1.0.0 |

The threshold was selected to create a nominal top-10% high-risk review queue on the validation data. These are historical validation results. They do not establish performance on current, future, or non-Brazilian logistics data. A model score is an estimate, not a guarantee that an order will be late.

See [`docs/ML_DOCUMENTATION.md`](docs/ML_DOCUMENTATION.md) for the modelling notes.

## 5. Dataset

Source: [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).

The eligible modelling cohort contains 96,394 orders: 6,532 late and 89,862 on time (6.78% late). The runtime deployment package includes only the five raw reference/order files and the derived geolocation reference required by the current inference builder. Other source files and intermediate analysis outputs are not part of the runtime package.

Dataset attribution and licence information is in [`DATA_LICENSE.md`](DATA_LICENSE.md).

## 6. Repository layout

```text
ShipSure/
├── backend/ShipSure.Api/       # ASP.NET Core API and Dockerfile
├── frontend/                   # React + Vite application
├── ml-service/
│   ├── app/                     # FastAPI and inference feature builder
│   ├── models/                  # Versioned model artifact and model card
│   └── requirements.txt
├── data/
│   ├── raw/                     # Selected source data needed for inference
│   └── processed/               # Derived geolocation reference
├── docs/                        # Project, ML, deployment and handoff docs
├── DATA_LICENSE.md
└── render.yaml                  # Render Blueprint
```

## 7. Local development

The original local service addresses are:

| Service | Local URL |
|---|---|
| React / Vite | http://127.0.0.1:5173 |
| ASP.NET Core | http://127.0.0.1:5001 |
| FastAPI | http://127.0.0.1:8001 |
| FastAPI OpenAPI docs | http://127.0.0.1:8001/docs |

Use the instructions in [`docs/SETUP_GUIDE.md`](docs/SETUP_GUIDE.md). Local database and service settings must be supplied through local configuration or user secrets; do not commit credentials.

## 8. Verification and release status

The following checks were completed successfully during the final local verification:

- Python syntax compilation for the ML service.
- Historical order-level ASP.NET → FastAPI integration.
- Prediction save and retrieval from Supabase PostgreSQL.
- Product–seller relationship search validation.
- Frontend lint: 0 warnings and 0 errors.
- TypeScript and Vite production build.
- .NET 10 project build.
- Render deployment of all three services.
- Live health checks for the application, ML service, and database.

See [`docs/TESTING_AND_VALIDATION.md`](docs/TESTING_AND_VALIDATION.md) for detail.

## 9. Limitations

- The source dataset represents historical Brazilian e-commerce activity from 2016–2018.
- The model's validation performance is moderate and should not be overstated.
- The model has not been established as suitable for live Indian logistics operations.
- Reference data is static historical data packaged with the deployed ML service.
- Render free services may sleep when idle and exhibit cold starts. This is suitable for a portfolio demonstration, not an uptime-sensitive production deployment.
- The application is not presented as a production-hardened or commercially validated logistics product.

## 10. Project status

**ShipSure's portfolio MVP is deployed and the planned development scope is closed.** No retraining, new features, or infrastructure expansion is part of this release. Future work should be limited to maintenance, fixing verified defects, and updating hosting settings when required.

For the final handoff, see [`docs/FINAL_HANDOFF.md`](docs/FINAL_HANDOFF.md).
