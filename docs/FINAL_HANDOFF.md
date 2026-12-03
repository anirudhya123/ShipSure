# ShipSure — Final Handoff

**Release:** Documentation v1.5 — Live Deployment Close-out  
**Date:** 3 December 2026  
**Status:** Portfolio MVP deployed; planned scope closed

## 1. Links

- Live dashboard: https://shipsure-dashboard-anirudhya.onrender.com
- GitHub repository: https://github.com/anirudhya123/ShipSure
- Render dashboard: https://dashboard.render.com/

Service URLs:

- ASP.NET Core API: https://shipsure-api-anirudhya.onrender.com
- FastAPI ML service: https://shipsure-ml-anirudhya.onrender.com

## 2. What the project demonstrates

- C# and ASP.NET Core Web API development on .NET 10.
- Python machine-learning inference using scikit-learn.
- Order-level feature engineering with historical seller and geography references.
- API-to-API integration between .NET and FastAPI.
- PostgreSQL persistence using EF Core and Npgsql.
- React and TypeScript dashboard development.
- Service deployment with Render and managed database hosting with Supabase.
- End-to-end validation of prediction creation and retrieval.

## 3. Operational checklist

- Keep the GitHub repository as the source of truth.
- Keep database connection strings and any other credentials in Render's private environment configuration; never place them in README files, screenshots, or commits.
- Check Render service events/logs after a deployment.
- Test the dashboard and health endpoints after deployment or environment changes.
- If the Supabase password is rotated, update the ASP.NET service environment variable and redeploy/restart the service.
- Remember that free hosting may cold-start after inactivity.

## 4. Resume/project presentation

Suggested description:

> Built and deployed ShipSure, a full-stack delivery-risk prediction platform integrating a 76-feature scikit-learn model with a FastAPI inference service, ASP.NET Core 10 API, React dashboard, and Supabase PostgreSQL. Implemented order-level inference, reference validation, prediction history, and cloud deployment on Render.

Suggested caveat when discussing the model:

> The model was evaluated on historical Brazilian e-commerce data from 2016–2018. Its validation metrics are moderate, and it is presented as a portfolio prototype rather than a production-validated logistics model.

## 5. Scope closure

The planned project is complete. Do not add features merely to make the project larger. Further changes should be limited to verified defects, dependency/security maintenance, or necessary hosting configuration changes.
