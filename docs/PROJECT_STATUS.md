# ShipSure — Project Status

**Documentation release:** v1.5 — Live Deployment Close-out  
**Status date:** 3 December 2026  
**Overall status:** Deployed portfolio MVP; planned scope closed

## Summary

ShipSure progressed from dataset exploration and model development to a working full-stack application. The final application has been deployed to Render with Supabase PostgreSQL used for prediction persistence.

The user confirmed that all three Render services were shown as Deployed and that the live dashboard, API, ML service, and health checks were working.

## Delivered components

| Component | Status | Notes |
|---|---|---|
| Dataset preparation | Complete | Olist historical dataset; selected inference inputs included in deployment repository |
| ML model | Complete | HistGradientBoostingClassifier, 76 features, artifact version 1.0.0 |
| Inference feature builder | Complete | Builds one-row feature frame in the trained feature order |
| FastAPI service | Deployed | Model, feature builder, and reference endpoints |
| ASP.NET Core API | Deployed | Order prediction orchestration, history/detail endpoints, health endpoints |
| PostgreSQL persistence | Verified | Supabase; save and retrieve prediction tested |
| React dashboard | Deployed | Render Static Site |
| Reference search | Verified | Customers, products, sellers; product–seller relationship filter |
| GitHub repository | Published | https://github.com/anirudhya123/ShipSure |
| Render Blueprint | Created | Blueprint identifier recorded by user: `exs-dc8d58c9v7es738psomg` |

## Live service addresses

These are the hostnames associated with the deployed Render service names at release time. Confirm current hostnames from the Render dashboard if Render changes them.

- Dashboard: https://shipsure-dashboard-anirudhya.onrender.com
- ASP.NET Core API: https://shipsure-api-anirudhya.onrender.com
- FastAPI ML service: https://shipsure-ml-anirudhya.onrender.com

## Final verification

- Python syntax compilation: passed.
- Frontend lint: 0 warnings, 0 errors.
- TypeScript and Vite production build: passed.
- .NET 10 build: passed.
- Historical order integration: passed.
- Prediction persistence and retrieval: passed.
- Product–seller search validation: passed.
- User-confirmed hosted health checks: working.

## Closed scope

No additional model training, frontend features, architecture expansion, or infrastructure services are planned. Further changes should be limited to maintenance, verified bug fixes, and necessary hosting/configuration updates.

## Known limitations

- Historical Brazil-focused data (2016–2018).
- Moderate historical validation metrics; no claim of production accuracy.
- Static historical reference data.
- Render free-tier cold starts and availability limitations may apply.
- Not production-hardened for real logistics operations.
