# ShipSure — Technical Decision Log

## D-001 — Separate application API and ML inference service

**Decision:** Keep ASP.NET Core responsible for application/API orchestration and persistence, while Python/FastAPI owns model loading, feature generation, and inference.

**Reason:** Retain a .NET application backend while using the Python ML ecosystem for the trained estimator and feature pipeline.

## D-002 — Use historical Olist data

**Decision:** Use the Brazilian E-Commerce Public Dataset by Olist.

**Reason:** It provides historical order, item, customer, seller, product, and delivery information suitable for a retrospective delivery-risk classification prototype.

**Trade-off:** Results are specific to historical Brazilian marketplace data and are not evidence of performance on current Indian logistics operations.

## D-003 — Final model artifact

**Decision:** Package `shipsure_delivery_risk_v1.joblib`, using `HistGradientBoostingClassifier` and 76 ordered features.

**Reason:** It is the selected final model artifact from the documented experimentation and evaluation process.

**Trade-off:** Validation performance is moderate; no claim of production-grade accuracy is made.

## D-004 — Threshold for a nominal 10% review queue

**Decision:** Use threshold `0.1356802968373147`.

**Reason:** Chosen to create a nominal top-10% high-risk queue on validation data.

**Trade-off:** Queue share and error characteristics can change on other populations.

## D-005 — Supabase PostgreSQL for persistence

**Decision:** Use Supabase PostgreSQL with EF Core/Npgsql for prediction history.

**Reason:** Hosted relational persistence without operating a separate database server.

## D-006 — Render for application hosting

**Decision:** Deploy the React static site, ASP.NET Core Docker service, and Python FastAPI service on Render; retain Supabase for PostgreSQL.

**Reason:** Host all application tiers with one deployment platform and keep the managed database separate.

**Trade-off:** Free service cold starts and platform limits make this suitable for a portfolio demo, not an uptime-critical production workload.

## D-007 — Package only inference reference data

**Decision:** Commit five raw inference CSVs and the derived geolocation reference rather than every raw source file and intermediate dataset.

**Reason:** The current feature builder reads these specific files during inference; other files are not required by the hosted runtime.

## D-008 — Close project scope after live deployment

**Decision:** Treat the deployed full-stack application as the portfolio MVP and close planned development.

**Reason:** The core model inference, API integration, persistence, reference lookup, dashboard, and hosted deployment have been demonstrated.

**Out of scope:** Retraining, additional features, multi-region infrastructure, advanced monitoring, and production hardening.
