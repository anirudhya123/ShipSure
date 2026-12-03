# ShipSure — Session Log and Milestones

## 17 November 2026 — Dataset inspection

- Inspected all nine Olist source CSVs.
- Established the dataset inventory and initial row counts.

## 18–28 November 2026 — Model and application foundations

- Built and evaluated the delivery-risk modelling pipeline.
- Prepared the final model artifact and inference feature schema.
- Implemented the FastAPI service and packaged model validation.
- Built the ASP.NET Core API and Supabase persistence path.
- Built the React dashboard and production frontend build.

## 28 November–2 December 2026 — Order-level integration

- Added order-level inference feature generation.
- Validated historical feature parity across a 50-order sample: 3,800 feature values, zero mismatches.
- Added `/predict-order` to FastAPI and order-level request handling to ASP.NET Core.
- Verified a historical order prediction end to end, including database save and retrieval.
- Added customer, product, and seller reference search.
- Added product–seller relationship validation and sample historical order lookup.

## 3 December 2026 — Deployment and release close-out

- Prepared Render Blueprint for three services.
- Added the ASP.NET Core Dockerfile and production environment configuration.
- Configured the frontend to use a production API base URL while retaining the Vite local proxy.
- Included only the six inference dataset/reference files required by the feature builder.
- Validated Python syntax, frontend lint/build, and .NET build.
- Created and published the public GitHub repository: https://github.com/anirudhya123/ShipSure
- Deployed the React Static Site, ASP.NET Core Docker service, and Python FastAPI service on Render.
- Retained Supabase PostgreSQL for prediction persistence.
- User confirmed the hosted services and health checks were working.
- Prepared documentation release v1.5 and closed the planned portfolio MVP scope.
