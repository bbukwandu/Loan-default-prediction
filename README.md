# Loan Default Prediction

A classification project using R and MySQL on ~89,000 Lending Club loan records, originally completed as academic coursework (UMBC) and extended afterward to deepen SQL and statistical analysis skills.

---

## Project Goal

The core objective was to predict whether a borrower would default on a loan using demographic and financial features. The project covers the full analytical workflow: exploratory data analysis via descriptive statistics, linear regression to model loan amount, and a Naive Bayes classifier for binary default prediction.

The SQL analytics layer was added after the course to practice window functions, CTEs, and correlated subqueries on a real dataset — skills not covered in the original assignment.

---

## Key Findings

**SQL Analytics:** Borrowers in the **top 25% of debt-to-income ratio** within their housing group default at **15.85%** compared to **11.43%** for the remaining 75% — a 38% relative increase in default risk. This was surfaced using a chained CTE with a `NTILE` window function, not visible from the original descriptive statistics alone.

**Linear Regression:** Income, DTI, and credit history length are all statistically significant predictors of loan amount (p < 2e-16 for all three), but together explain only 13.85% of variance (R² = 0.1385). This is expected — loan amount is determined by many factors beyond the three features available in this dataset.

**Naive Bayes Classifier:** Achieved 87.47% accuracy but a Kappa of 0, revealing the model predicted no defaults — identical to a majority-class baseline. This is a textbook outcome of Naive Bayes on an imbalanced dataset (~88/12 split): it optimizes for overall accuracy and learns that always predicting the majority class is the safest bet. Model replacement with logistic regression is in progress as the next commit.

---

## Tech Stack

- **R** — descriptive statistics, linear regression, Naive Bayes classification (e1071), confusion matrix, 10-fold cross-validation
- **MySQL (via XAMPP)** — data storage and advanced SQL analytics
- **SQL features used** — window functions (`AVG OVER`, `RANK`, `NTILE`), chained CTEs, correlated subqueries, `CASE` statements

---

## Repository Structure

```
loan-default-prediction/
│
├── README.md
├── sql/
│   └── sql_analytics.sql     # Advanced SQL queries added post-course
├── r/
│   └── proj3_improved.R      # Cleaned and improved classification pipeline
└── data/
    ├── README.md             # Dataset overview and local setup instructions
    └── schema.sql            # MySQL table schema to recreate the database
```

---

## Features Used

| Feature | Description |
|---|---|
| `loan_amnt` | Requested loan amount |
| `adjusted_annual_inc` | Borrower annual income |
| `pct_loan_income` | Loan amount as a percentage of income |
| `dti` | Debt-to-income ratio |
| `residence_property` | Housing situation (Own / Rent) |
| `months_since_first_credit` | Length of credit history in months |
| `inq_last_6mths` | Credit inquiries in the last 6 months |
| `open_acc` | Number of open credit accounts |
| `bc_util` | Bankcard utilization rate |
| `num_accts_ever_120_pd` | Accounts ever 120+ days past due |
| `pub_rec_bankruptcies` | Number of public record bankruptcies |

---

## Model Results

**Linear Regression**
- Target: `loan_amnt`
- Predictors: `adjusted_annual_inc`, `dti`, `months_since_first_credit`
- R²: 0.1385 — all predictors significant at p < 2e-16
- Interpretation: statistically valid but weak predictive power with only 3 features

**Naive Bayes Classifier (Baseline — in progress)**
- Train/test split: 75% / 25%, stratified by class
- Validation: 10-fold cross-validation, optimized for Kappa
- Accuracy: 87.47% | Kappa: 0 | Recall (defaults): 0%
- Outcome: model collapsed to majority-class prediction due to class imbalance
- Next step: replace with logistic regression

---

## Database Setup

See `data/README.md` for full local setup instructions and `data/schema.sql` to recreate the database schema.

---

## What I Would Do Differently

- Replace Naive Bayes with logistic regression as a proper interpretable baseline, then gradient boosting (XGBoost or LightGBM) for performance
- Apply SMOTE or class weighting to address the 88/12 class imbalance before training
- Build a proper train/validation/test split rather than a single train/test partition
- Track experiments with MLflow rather than manual print statements