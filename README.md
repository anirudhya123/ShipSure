# ShipSure
### ML-Powered Delivery Risk Prediction and Logistics Intelligence Platform

ShipSure is a full-stack machine learning application that predicts
the risk of late e-commerce deliveries using historical order,
product, customer, seller and geographic information.

## Architecture

- **Frontend:** React, TypeScript, Vite
- **Backend:** ASP.NET Core 10 Web API
- **Machine Learning:** Python, Scikit-learn, Pandas, NumPy
- **ML API:** FastAPI
- **Database:** Supabase PostgreSQL
- **ORM:** Entity Framework Core
- **Hosting:** Render

React communicates with ASP.NET Core, which forwards order-level
inference requests to the Python ML service. Prediction results
are persisted in PostgreSQL.

## Key Features

- Order-level delivery risk prediction
- 76-feature inference pipeline
- Historical seller performance and geographic features
- Product-seller relationship validation
- Customer, product and seller reference APIs
- Prediction history and individual prediction retrieval
- Application, ML service and database health checks

## Machine Learning

The final model uses `HistGradientBoostingClassifier`.

| Metric | Validation result |
|---|---:|
| Average Precision | 0.1211 |
| ROC-AUC | 0.6765 |
| Brier Score | 0.0550 |
| Features | 76 |
| Risk threshold | 0.13568 |

The model predicts late delivery when the actual delivery date
falls after the estimated delivery date.

The threshold was selected for a nominal 10% high-risk review queue
on validation data.

These results are historical validation results, not a guarantee
of performance on future or different logistics datasets.

## Dataset

Source: Brazilian E-Commerce Public Dataset by Olist.

https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

The project uses historical Brazilian e-commerce data from
2016–2018. Selected inference reference files are included in
the repository because the feature builder requires them at runtime.

Dataset attribution and licence information:
[DATA_LICENSE.md](DATA_LICENSE.md)

## Project Structure

```text
ShipSure/
├── backend/
│   └── ShipSure.Api/
├── frontend/
├── ml-service/
│   ├── app/
│   ├── models/
│   └── scripts/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── DATA_LICENSE.md
└── render.yaml