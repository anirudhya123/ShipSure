# ShipSure — Dataset Profile

**Last updated:** 2026-11-28

## Source

The project uses the public Brazilian Olist e-commerce dataset. The source archive contains nine CSV files covering customers, geolocation, order items, payments, reviews, orders, products, sellers, and related product/category translation data.

The data represents historical marketplace activity from approximately 2016–2018. It is not a current India logistics dataset.

## Processed modelling table

File: `data/processed/shipsure_master_dataset.csv`

| Property | Current value |
|---|---:|
| Rows | 96,394 |
| Columns | 78 |
| Order identifier | 1 |
| Predictor columns | 76 |
| Target column | `is_late` |
| Late orders | 6,532 |
| On-time / early orders | 89,862 |

The model artifact stores the 76 predictor names and their expected order.

## Target definition

An order is labelled late when its actual delivery calendar date is later than its estimated delivery calendar date. Delivery on the same calendar date is considered on time, even if the timestamps differ.

Only delivered orders can be assigned this actual-vs-estimated delivery outcome under the current target construction. This restriction can introduce selection bias and should be considered when interpreting model results.

## Feature availability concern

The current feature set includes estimated lead-time fields such as `estimated_lead_days_from_purchase` and `estimated_lead_days_from_approval`. The source data does not provide a reliable estimate-created/updated timestamp to establish exactly when the estimate became available. As a result, point-in-time leakage risk remains unresolved. A production-intended model would need a feature-availability audit and potentially revised feature definitions.

## Data handling

- Keep original source files in `data/raw/` and excluded from Git.
- Treat derived datasets as reproducible artifacts; do not publish raw source data without checking the dataset license and attribution rules.
- The dataset's Brazilian geography and historical time period limit external validity.
- The dataset is suitable for a portfolio experiment, not proof of performance on current delivery networks.

## Relationship to application persistence and frontend

The current application stores prediction outcomes and provenance in Supabase PostgreSQL. It does not store the source dataset row or the 76 engineered model inputs in `prediction_records`. A saved prediction therefore should not be interpreted as a persisted copy of the original Olist record.

The React dashboard currently presents stored prediction outcomes from the latest-history API response. It does not expose raw Olist records, raw source CSVs, or the model's feature matrix to end users. The frontend's dashboard statistics are computed over the most recent 20 saved prediction records returned by the API, not the complete dataset and not the model validation set.
