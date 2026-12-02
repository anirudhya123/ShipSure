

# ShipSure



ML-Powered Delivery Risk Prediction and Logistics Intelligence Platform.



## 1. Project Overview



ShipSure is a full-stack software application designed to

identify e-commerce orders that may experience delivery delays.



The project combines backend engineering and machine learning

to transform historical shipment data into actionable delivery

risk predictions.



The goal is to help logistics operators identify potentially

problematic orders before shipment dispatch.



## 2. Problem Statement



E-commerce businesses often discover delivery delays only

after an order has already entered the delivery process.



Late deliveries can lead to:



\- Customer dissatisfaction.

\- Order cancellations and refunds.

\- Increased customer support workload.

\- Reduced customer retention.

\- Operational inefficiencies.



ShipSure aims to identify potential delivery risks early

using historical order and shipment information.



## 3. Core Objectives



\- Develop a machine learning classification model.

\- Predict whether an eligible order is likely to be delivered late.

\- Build a RESTful backend using ASP.NET Core.

\- Integrate a separate Python machine learning service.

\- Store application and prediction data in PostgreSQL.

\- Build a dashboard for shipment risk analysis.

\- Evaluate model performance using appropriate ML metrics.



## 4. Technology Stack



| Component | Technology |

|---|---|

| Backend | C# / ASP.NET Core |

| Framework | .NET 10 |

| Machine Learning | Python |

| ML Libraries | Pandas, NumPy, Scikit-learn |

| ML Service | FastAPI |

| Database | PostgreSQL |

| ORM | Entity Framework Core |

| Frontend | React / TypeScript |

| Version Control | Git |



## 5. Dataset



Initial dataset:



Brazilian E-Commerce Public Dataset by Olist.



Source:

https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce



The dataset contains historical e-commerce orders,

customers, sellers, products, payments and delivery records.



The original dataset will remain locally stored and

will not be committed to the Git repository.



## 6. Machine Learning Approach



The initial ML task is binary classification:



\- Late delivery

\- On-time delivery



Candidate algorithms:



\- Logistic Regression

\- Random Forest

\- Gradient Boosting / CatBoost



Model selection will be based on actual experimental

results rather than assumptions.



Evaluation will include:



\- Precision

\- Recall

\- F1-score

\- PR-AUC

\- Brier Score



No model performance claims will be made until

the model has been trained and evaluated.



## 7. Project Architecture



The planned application consists of:



1\. React frontend.

2\. ASP.NET Core backend.

3\. Python-based ML service.

4\. PostgreSQL database.



The backend and ML service will communicate

through HTTP APIs.



## 8. Development Status



Current stage: Initial repository setup.



Completed:

\- Development environment audit.

\- Python 3.14 installation.

\- Initial project directory structure.

\- Git repository initialization.

\- Initial .gitignore configuration.



Pending:

\- Project documentation.

\- Python virtual environment.

\- ML data exploration pipeline.

\- ASP.NET Core solution.

\- ML model development.

\- Frontend development.

\- Service integration.



## 9. Development Principles



\- Keep backend and ML responsibilities separate.

\- Prevent data leakage during model development.

\- Use chronological model evaluation.

\- Maintain reproducible experiments.

\- Document important technical decisions.

\- Never invent model performance or business impact.

\- Verify features before marking them complete.



## 10. Project Status



ShipSure is currently under development.

The application and machine learning model

are not yet implemented.



