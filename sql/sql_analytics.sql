-- ================================================
-- Loan Default Prediction: Advanced SQL Analytics
-- Bryan Ukwandu | UMBC CS 2026
-- Dataset: Lending Club (~89K records) in proj3.lending
-- ================================================

-- 1. Average DTI by housing group (window function)
-- Shows each borrower's DTI alongside the average DTI
-- of all borrowers with the same housing situation
SELECT
  loanID,
  loan_default,
  dti,
  residence_property,
  AVG(dti) OVER (PARTITION BY residence_property) AS avg_dti_by_housing,
  dti - AVG(dti) OVER (PARTITION BY residence_property) AS dti_vs_group
FROM lending
LIMIT 20;

-- 2. Default rate by DTI gap vs housing peers (subquery)
-- Across full 89K rows: do defaulters sit above their
-- housing group's average DTI? Answer: yes, by +1.49
SELECT
  loan_default,
  COUNT(*) AS count,
  ROUND(AVG(dti), 2) AS avg_dti,
  ROUND(AVG(dti - group_avg), 2) AS avg_gap_vs_housing_group
FROM (
  SELECT
    loan_default,
    dti,
    AVG(dti) OVER (PARTITION BY residence_property) AS group_avg
  FROM lending
) AS windowed
GROUP BY loan_default;

-- 3. DTI ranking within housing group (RANK window function)
-- Rank borrowers by DTI separately for Own vs Rent
-- RANK() skips numbers on ties; use DENSE_RANK() to avoid skipping
-- or ROW_NUMBER() for a unique number regardless of ties
SELECT
  loanID,
  loan_default,
  dti,
  residence_property,
  RANK() OVER (
    PARTITION BY residence_property
    ORDER BY dti DESC
  ) AS dti_rank_within_housing
FROM lending
LIMIT 20;

-- 4. Default rate: top 25% DTI vs remaining 75% (chained CTEs)
-- Finding: high-DTI quartile defaults at 15.85% vs 11.43%
-- for the rest -- a 38% relative increase in default risk
WITH ranked AS (
  SELECT
    loanID,
    loan_default,
    dti,
    residence_property,
    NTILE(4) OVER (
      PARTITION BY residence_property
      ORDER BY dti DESC
    ) AS dti_quartile
  FROM lending
),
labeled AS (
  SELECT
    loanID,
    loan_default,
    dti,
    residence_property,
    dti_quartile,
    CASE
      WHEN dti_quartile = 1 THEN 'top_25pct_dti'
      ELSE 'remaining_75pct'
    END AS risk_tier
  FROM ranked
)
SELECT
  risk_tier,
  COUNT(*) AS total_borrowers,
  SUM(loan_default) AS total_defaults,
  ROUND(AVG(loan_default) * 100, 2) AS default_rate_pct
FROM labeled
GROUP BY risk_tier;