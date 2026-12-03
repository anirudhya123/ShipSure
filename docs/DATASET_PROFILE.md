# ShipSure — Dataset Profile

## 1. Source

Brazilian E-Commerce Public Dataset by Olist: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

The dataset represents Brazilian e-commerce activity from 2016–2018. It contains order, customer, product, seller, item, payment, review, and geographic information across its source CSV files.

See the root `DATA_LICENSE.md` for attribution and licence information.

## 2. Modelling cohort

The prepared eligible cohort contains 96,394 orders:

| Class | Orders | Share |
|---|---:|---:|
| Late | 6,532 | 6.78% |
| On time | 89,862 | 93.22% |
| Total | 96,394 | 100% |

The target represents whether the actual delivery calendar date is later than the estimated delivery calendar date. Orders without the required outcome information are not part of this eligible cohort.

## 3. Chronological evaluation context

The recorded chronological partition contains:

| Partition | Rows |
|---|---:|
| Train | 77,114 |
| Test / later partition | 19,280 |
| Total | 96,394 |

Recorded cutoff: `2018-05-26 19:38:18`.

Use the metrics in `ML_DOCUMENTATION.md` as historical validation results. They should not be represented as a guarantee of generalization to a different geography, time period, or operating environment.

## 4. Reference data required at inference time

The current inference builder reads five raw CSV files and one derived processed reference:

| Relative path | Approximate size at packaging |
|---|---:|
| `data/raw/olist_orders_dataset.csv` | 16.84 MB |
| `data/raw/olist_order_items_dataset.csv` | 14.72 MB |
| `data/raw/olist_customers_dataset.csv` | 8.62 MB |
| `data/raw/olist_products_dataset.csv` | 2.27 MB |
| `data/raw/olist_sellers_dataset.csv` | 0.17 MB |
| `data/processed/geolocation_reference.csv` | 2.08 MB |
| **Total** | **Approximately 44.70 MB** |

Other original source files and intermediate analysis tables are not required by the deployed runtime feature builder and were not included in the selected inference package.

## 5. Important interpretation limits

- The data is historical and Brazil-specific.
- Reference information is static and reflects the source period.
- A real-world deployment would require current, representative operational data and a fresh evaluation process.
- The project is a portfolio demonstration; it does not claim live logistics coverage or business impact.
