# Loan Default Prediction

A classification project using R and MySQL on ~89,000 Lending Club loan records, originally completed as academic coursework (UMBC) and extended afterward to deepen SQL analytics and machine learning skills.

---

## Project Goal

The core objective was to predict whether a borrower would default on a loan using demographic and financial features. The project covers the full analytical workflow: exploratory data analysis via descriptive statistics, linear regression to model loan amount, and a multi-model classification comparison for binary default prediction.

The SQL analytics layer and expanded model comparison were added after the course to practice window functions, CTEs, correlated subqueries, and iterative model improvement on a real dataset.

---

## Key Findings

**SQL Analytics:** Borrowers in the **top 25% of debt-to-income ratio** within their housing group default at **15.85%** compared to **11.43%** for the remaining 75% — a 38% relative increase in default risk. Surfaced using a chained CTE with a `NTILE` window function, not visible from descriptive statistics alone.

**Linear Regression:** Income, DTI, and credit history length are all statistically significant predictors of loan amount (p < 2e-16 for all three) but together explain only 13.85% of variance (R² = 0.1385). Expected — loan amount is influenced by many factors beyond the three features available in this dataset.

**Classification:** All four models struggled with the 88/12 class imbalance even after applying class weighting. XGBoost achieved the best Kappa (0.087) and was the most balanced performer. Feature importance analysis across Random Forest and XGBoost consistently identified `adjusted_annual_inc` and `bc_util` as the strongest default predictors — `bc_util` was not in the original feature set and emerged only after expanding to all available features.

**Feature Experiment:** Dropping `residence_property` (zero importance in both RF and XGBoost) produced small but consistent gains across Kappa, Recall, and F1, confirming that feature quality is the primary performance bottleneck rather than model configuration.

---

## Tech Stack

- **R** — descriptive statistics, linear regression, multi-model classification pipeline (e1071, caret, randomForest, xgboost), confusion matrix evaluation, 10-fold cross-validation
- **MySQL (via XAMPP)** — data storage and advanced SQL analytics
- **SQL features used** — window functions (`AVG OVER`, `RANK`, `NTILE`), chained CTEs, correlated subqueries, `CASE` statements

---

## Repository Structure

```
loan-default-prediction/
│
├── README.md
├── sql/
│   └── sql_analytics.sql          # Advanced SQL queries added post-course
├── r/
│   └── proj3_improved.R           # Full classification pipeline (all 4 models)
├── experiments/
│   └── xgboost_experiment.R       # Feature reduction experiment
└── data/
    ├── README.md                  # Dataset overview and local setup instructions
    └── schema.sql                 # MySQL table schema to recreate the database
```

---

## Features Used

| Feature | Description | Included |
|---|---|---|
| `loan_amnt` | Requested loan amount | ✓ |
| `adjusted_annual_inc` | Borrower annual income | ✓ |
| `dti` | Debt-to-income ratio | ✓ |
| `residence_property` | Housing situation (Own / Rent) | Dropped — zero importance |
| `months_since_first_credit` | Length of credit history in months | ✓ |
| `inq_last_6mths` | Credit inquiries in the last 6 months | ✓ |
| `open_acc` | Number of open credit accounts | ✓ |
| `bc_util` | Bankcard utilization rate | ✓ |
| `num_accts_ever_120_pd` | Accounts ever 120+ days past due | ✓ |
| `pub_rec_bankruptcies` | Number of public record bankruptcies | ✓ |
| `pct_loan_income` | Loan amount as % of income | Dropped — derived feature |

---

## Model Results

All models trained on 66,339 rows (75%), evaluated on 22,112 rows (25%), stratified by class. Metrics below are for the **minority class (default = 1)** — the meaningful target for credit risk.

| Model | Accuracy | Kappa | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Naive Bayes (baseline) | 87.22% | 0.007 | 22.00% | 0.79% | 1.53% |
| Logistic Regression | 57.58% | 0.082 | 16.74% | 60.01% | 26.17% |
| Random Forest | 80.87% | 0.039 | 16.43% | 12.88% | 14.44% |
| XGBoost (all features) | 62.07% | 0.087 | 17.17% | 53.01% | 25.94% |
| XGBoost (residence_property dropped) | 61.68% | **0.087** | 17.18% | **53.84%** | **26.05%** |

**Notes:**
- Naive Bayes collapsed to majority-class prediction despite Kappa optimization — a known failure mode on severely imbalanced data
- Random Forest underperformed XGBoost likely due to unreliable class weight passing through caret's wrapper
- Logistic Regression achieved the highest Recall (60%) but at the cost of a very high false positive rate
- XGBoost with `scale_pos_weight` was the most balanced performer and responded correctly to the feature experiment
- All Kappa values remain low — consistent with the limited predictive signal available in 10 features on an 88/12 imbalanced dataset

---

## Feature Importance

Both Random Forest and XGBoost agreed on feature rankings:

| Feature | RF Importance | XGBoost Gain |
|---|---|---|
| `adjusted_annual_inc` | 100.0 | 0.253 |
| `bc_util` | 92.2 | 0.183 |
| `dti` | 94.7 | 0.141 |
| `months_since_first_credit` | 87.2 | 0.138 |
| `loan_amnt` | 75.3 | 0.118 |
| `inq_last_6mths` | 11.7 | 0.075 |
| `open_acc` | 56.6 | 0.062 |
| `num_accts_ever_120_pd` | 13.5 | 0.020 |
| `pub_rec_bankruptcies` | 1.8 | 0.010 |
| `residence_property` | 0.0 | 0.024 |

---

## Database Setup

See `data/README.md` for full local setup instructions and `data/schema.sql` to recreate the database schema.

---

## What I Would Do Differently

- Apply SMOTE oversampling on the training set rather than class weighting alone — likely more effective for this level of imbalance
- Replace caret's Random Forest wrapper with a direct `randomForest()` call for more reliable class weight behavior
- Tune XGBoost hyperparameters (max_depth, eta, nrounds) systematically using grid search rather than fixed values
- Source a richer dataset — 10 features with an 88/12 imbalance is a genuine ceiling on what any model can achieve here
- Track experiments with MLflow rather than separate R scripts
