# Documentation Update History

## Version 1.4 — 2026-12-02

Recorded the Olist reference-data API and froze the ShipSure local portfolio MVP scope for close-out.

- `README.md` — added reference-data endpoints, verified search-index counts, product/seller relationship check, and explicit frontend integration boundary.
- `ARCHITECTURE.md` — documented ASP.NET Core forwarding routes and FastAPI reference indexes.
- `PROJECT_STATUS.md` — recorded sample-order retrieval, product-specific seller filtering, project scope freeze, and outstanding final local verification.
- `PROJECT_SETUP.md` — documented reference routes and exact final Python, ASP.NET integration, frontend lint/build, and backend build commands.
- `DECISION_LOG.md` — added D-031 for the Olist-backed reference-data API and the deliberate close-out boundary.
- `SESSION_LOG.md` — recorded implementation and focused validation performed on 2026-12-02.
- `FINAL_HANDOFF.md` — added the release checklist for final verification, secrets/Git hygiene, screenshots, and repository publishing.
- `ML_DOCUMENTATION.md`, `DATABASE_DESIGN.md`, and `DATASET_PROFILE.md` — retained because the model, database schema, and underlying dataset facts did not change in this milestone.

The reference endpoints are backend capabilities; the React form is not yet connected to them. The v1.4 archive is a documentation package and does not modify the local repository. Extract it into the local `docs/` directory to update the user's local documentation. It contains no database password or full connection string. Final .NET build and order-level integration regression should be run from the local repository before tagging/publishing.


## Version 1.3 — 2026-12-02

Recorded the completed React order-entry workflow and browser-level submission through the verified ASP.NET Core → FastAPI → Supabase path.

- `README.md` — updated architecture, verified capabilities, frontend repository layout and order-entry behavior.
- `ARCHITECTURE.md` — updated React responsibilities to include the form, client validation, order-level submission, result display, and history refresh.
- `PROJECT_STATUS.md` — recorded frontend implementation, lint/build results, browser result, prediction ID, and remaining Olist reference-data limitations.
- `ML_DOCUMENTATION.md` — documented the UI integration as software workflow evidence, explicitly not as new model validation.
- `PROJECT_SETUP.md` — added order-entry usage requirements and the Olist identifier limitation.
- `DECISION_LOG.md` — recorded the decision to keep 76 model features internal and accept business-shaped order inputs in React.
- `SESSION_LOG.md` — recorded frontend changes and verification on 2026-12-02.
- `DATABASE_DESIGN.md` and `DATASET_PROFILE.md` — retained; no database schema or underlying source dataset facts changed. No EF Core migration was generated or applied.

The v1.3 archive contains the complete 10-file Markdown documentation set. Extract it into the local repository `docs/` directory to update local files; packaging this archive does not modify the user's PC. It contains no database password or full connection string.

## Version 1.2 — 2026-12-02

Recorded the verified order-level prediction flow through ASP.NET Core, FastAPI, Supabase persistence, and detail retrieval.

- `README.md` — updated current integration description, verified capabilities, endpoint list, frontend boundary, and latest milestone.
- `ARCHITECTURE.md` — updated the runtime path to include the ASP.NET order endpoint, FastAPI `/predict-order`, and shared persistence.
- `PROJECT_STATUS.md` — recorded the successful .NET build, new route, persisted prediction ID, retrieved record, and remaining dashboard work.
- `ML_DOCUMENTATION.md` — documented the order-level ASP.NET forwarding/persistence path and the integration evidence without conflating it with model validation.
- `PROJECT_SETUP.md` — added the repeatable ASP.NET order integration test command and usage notes.
- `DECISION_LOG.md` — recorded the additive backend contract, shared persistence logic, and test-before-frontend decision.
- `SESSION_LOG.md` — recorded the implementation and end-to-end verification.
- `DATABASE_DESIGN.md` and `DATASET_PROFILE.md` — retained; no database schema or source dataset facts changed. No EF Core migration was generated or applied.

The v1.2 archive contains the complete 10-file Markdown documentation set. Extract it into the local repository `docs/` directory to update local files; packaging this archive does not modify the user computer. It contains no database password or full connection string.

## Version 1.1 — 2026-12-02

Recorded the inference feature builder, multi-case historical feature parity, and direct FastAPI order-level prediction validation.

- `README.md` — described the additive `/predict-order` capability, current integration boundary, and completed inference milestone.
- `ARCHITECTURE.md` — documented the order-level feature assembly path and clarified that ASP.NET Core still uses the original `/predict` integration.
- `PROJECT_STATUS.md` — recorded the 50-order/76-feature parity result, API integration test, and next ASP.NET Core milestone.
- `ML_DOCUMENTATION.md` — documented input expectations, reference-data dependencies, feature parity evidence, startup caching, and scope limitations.
- `PROJECT_SETUP.md` — added the command for the direct order-level API test.
- `DECISION_LOG.md` — recorded decisions to add the order endpoint compatibly, initialize lookup data once, and validate parity before backend migration.
- `SESSION_LOG.md` — recorded the 2026-12-02 implementation and verification results.
- `DATABASE_DESIGN.md` and `DATASET_PROFILE.md` — retained because no database schema or source-dataset facts changed in this milestone.

The current FastAPI order-level route is verified directly, but has not yet been connected through ASP.NET Core or the React dashboard. The historical Olist lookups are demonstration data, not a live operational data store.

The v1.1 archive contains the complete Markdown documentation set. Extract it into the local repository's `docs/` folder to update local documentation; generating this archive does not modify files on the user's PC. The archive contains no database password or full connection string.


## Version 1.0 — 2026-11-28

Recorded the first React + TypeScript full-stack dashboard and verified one-command local service orchestration.

- `README.md` — updated the current architecture, repository layout, local service list, dashboard capabilities, and startup workflow.
- `PROJECT_STATUS.md` — recorded the React dashboard, health/history/detail features, clean lint/build results, browser verification, and all-three-service startup verification.
- `PROJECT_SETUP.md` — documented frontend tooling, lint/build commands, Vite proxy, manual React startup, and VS Code task orchestration for all three services.
- `ARCHITECTURE.md` — added the React client, Vite `/api` proxy, dashboard responsibilities, and all-three-service runtime flow.
- `DATABASE_DESIGN.md` — documented React's use of history/detail APIs and clarified that dashboard summaries cover only the latest 20 retrieved records.
- `DATASET_PROFILE.md` — clarified that the frontend displays persisted prediction outcomes and does not expose raw Olist records or feature data.
- `ML_DOCUMENTATION.md` — recorded dashboard presentation and clearly distinguished its descriptive summaries from model performance/calibration metrics.
- `DECISION_LOG.md` — added decisions for React/Vite/Oxlint, Vite API proxy, dashboard-first scope, and VS Code orchestration.
- `SESSION_LOG.md` — recorded frontend implementation, lint/build verification, browser observation, and combined service startup.
- `DOCUMENTATION_UPDATE.md` — recorded this release and preserved the v0.9 history.

The v1.0 archive contains 10 Markdown files. It is a generated documentation package; extracting it into the local repository is a separate user action. No database password or full connection string is included.

## Version 0.9 — 2026-11-28

Recorded the Supabase/EF Core implementation and verified prediction persistence milestone.

- `README.md` — updated architecture, backend/database capabilities, current endpoints, and local startup workflow.
- `PROJECT_STATUS.md` — recorded Supabase connection, applied migration, persistence implementation, exact verified prediction, history retrieval, and remaining frontend work.
- `PROJECT_SETUP.md` — documented VS Code task workflow, Supabase User Secrets, EF Core tooling/migrations, health checks, and persistence verification commands.
- `ARCHITECTURE.md` — updated the runtime flow to include EF Core and Supabase; documented create/history/detail routes and health checks.
- `DATABASE_DESIGN.md` — changed the status from proposed to implemented; recorded the `prediction_records` schema and migration verification.
- `DATASET_PROFILE.md` — retained the verified Olist dataset dimensions and target/feature caveats; no dataset facts changed in that milestone.
- `ML_DOCUMENTATION.md` — recorded the successful prediction request through ASP.NET Core, persistence response, and the limits of that test.
- `DECISION_LOG.md` — added decisions for Supabase isolation, Session Pooler, User Secrets, EF Core/Npgsql, minimal prediction persistence, history API, and VS Code task orchestration.
- `SESSION_LOG.md` — recorded the database setup and successful insert/history/detail retrieval checks.
- `DOCUMENTATION_UPDATE.md` — recorded the v0.9 release.

## Version 0.8 — 2026-11-28

Recorded the backend-readiness milestone after the initial ASP.NET Core → FastAPI prediction integration, health endpoints, and local CORS verification.

## Version 0.7 — 2026-11-28

Recorded the first end-to-end ASP.NET Core → FastAPI → model prediction request.
