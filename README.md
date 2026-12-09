# Telecom Customer Churn Prediction

Predicting which Indian telecom customers are likely to leave their operator, using exploratory analysis and a Random Forest classifier.

## Problem Statement

Customer churn is one of the costliest problems for telecom operators: winning a new subscriber costs far more than keeping an existing one. This project asks:

1. **Who churns?** Which customer attributes (tenure, satisfaction, pricing, support contact, competitor offers) are associated with churn?
2. **Can we predict it?** Can a machine-learning model flag at-risk customers early enough for retention teams to act?

## Dataset

`data/indian_telecom_customers.csv` has **15,000 customers and 39 columns**, with no missing values. The target is `churn` (Yes/No).

| Group | Example columns |
|---|---|
| Demographics | age, gender, city, state, city_tier, profession, annual_income_lakhs |
| Household | is_married, has_children, num_dependents |
| Plan and billing | operator, plan_type, monthly_charges, is_prepaid, tenure_months, total_charges, payment_method, payment_delays_last_6m |
| Usage | data_usage_gb, voice_minutes, sms_count, has_internet, has_ott_bundle |
| Experience | support_calls_last_month, network_satisfaction, price_satisfaction, overall_satisfaction, competitor_offers_received, price_sensitivity_score |
| Context | is_festival_season, monsoon_impact |
| Target | churn |

## Approach

1. Load the data and check its structure and missing values.
2. Explore the data: churn balance, satisfaction vs churn, correlations, and churn rate by tenure and by satisfaction band.
3. Drop identifiers (`customer_id`, `name`, `phone`) and one-hot encode categorical features.
4. Split the data 80/20 (stratified, `random_state=42`).
5. Train a `RandomForestClassifier` with 200 trees.
6. Evaluate with accuracy, precision/recall, a confusion matrix and a ROC curve.

## Results

| Metric | Value |
|---|---|
| Accuracy | **69.8%** |
| Precision / Recall (churn class) | 0.70 / 0.67 |
| F1 (churn class) | 0.68 |
| ROC AUC | **0.777** |

Test set: 3,000 customers (1,529 non-churn, 1,471 churn).

## Key Findings

- **The classes are balanced** (about 50/50), so accuracy is a fair metric here.
- **New customers are the most likely to leave.** Churn is 59.5% in the first 6 months, 48.6% at 6-12 months, 47.2% at 12-24 months, and falls to about 36-39% beyond 24 months.
- **The riskiest segments are all new customers.** The top four segments are customers with 0-6 months of tenure (57-62% churn), whatever their satisfaction level.
- **Satisfaction alone did not separate churners.** Churn is about 47.5-50% in every overall-satisfaction band. Price satisfaction (corr 0.24) and network satisfaction (0.19) are more informative than overall satisfaction.
- **Other drivers:** competitor offers received (0.16), support calls last month (0.15) and tenure (0.13, longer tenure means lower churn).

### Caveats

- `churn_probability` is a column in the dataset and is **not** excluded from the model's features. It is the single most correlated feature (0.52), which likely inflates the model's performance. A next step is to remove it and retrain, to get a realistic estimate.
- The model is a baseline: no hyperparameter tuning, cross-validation or comparison with other algorithms.
- The data appears synthetic, so real-world performance may differ.

## Screenshots

| | |
|---|---|
| ![Churn distribution](images/01_churn_distribution.png) | ![Satisfaction vs churn](images/02_satisfaction_vs_churn.png) |
| ![Correlation heatmap](images/03_correlation_heatmap.png) | ![Churn by tenure](images/04_churn_by_tenure.png) |
| ![Churn by satisfaction](images/05_churn_by_satisfaction.png) | ![Confusion matrix](images/06_confusion_matrix.png) |
| ![ROC curve](images/07_roc_curve.png) | |

## Recommendations

- Put retention effort into the **first 6 months** (onboarding offers, proactive check-ins).
- Address **price perception** and **network quality**, which matter more than overall satisfaction scores.
- Watch customers who receive **competitor offers** or make **frequent support calls**.

## Project Structure

```
├── data/indian_telecom_customers.csv
├── images/                      # charts exported from the notebook
├── notebooks/Telecom_Customer_Churn_Prediction_Updated.ipynb
├── requirements.txt
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/Telecom_Customer_Churn_Prediction_Updated.ipynb
```

The notebook was written in Google Colab. Skip the `drive.mount` cell and read the CSV from `../data/indian_telecom_customers.csv` when running locally.

## Tech Stack

Python, pandas, NumPy, matplotlib, seaborn, scikit-learn.
