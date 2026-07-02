# ============================================================
# Loan Default Prediction
# Bryan Ukwandu | UMBC CS 2026
# Dataset: Lending Club (~89K records) stored in proj3.lending
# ============================================================

# Run this line once to install required packages, then comment it out
# install.packages(c('tidyverse', 'ggplot2', 'caret', 'e1071', 'klaR', 'RMySQL'))

library(RMySQL)    # database connection
library(tidyverse) # data manipulation
library(ggplot2)   # plotting
library(caret)     # model training and cross-validation
library(e1071)     # Naive Bayes implementation
library(klaR)      # required by caret for Naive Bayes

# ============================================================
# DATABASE CONNECTION
# For local XAMPP with no password the defaults below work as-is.
# To use environment variables instead:
#   Sys.setenv(DB_USER = "root", DB_PASS = "")
# ============================================================
tryCatch({
  con <- dbConnect(MySQL(),
    user     = Sys.getenv("DB_USER", unset = "root"),
    password = Sys.getenv("DB_PASS", unset = ""),
    dbname   = "proj3",
    host     = "localhost"
  )
  message("Database connected successfully.")
}, error = function(e) {
  stop("Database connection failed. Is XAMPP running? Error: ", e$message)
})

dbListTables(con)
dbListFields(con, "lending")
loan_data <- dbGetQuery(con, "SELECT * FROM lending")

# ============================================================
# DESCRIPTIVE STATISTICS (SQL)
# Consolidated into a helper function — one query per column.
# R's summary() below covers the same ground natively;
# these SQL queries demonstrate MySQL aggregate functions alongside R.
# ============================================================
sql_stats <- function(col) {
  dbGetQuery(con, sprintf("
    SELECT
      ROUND(AVG(%s), 2)        AS mean,
      MIN(%s)                  AS min,
      MAX(%s)                  AS max,
      ROUND(VAR_POP(%s), 2)    AS variance,
      ROUND(STDDEV_POP(%s), 2) AS std_dev,
      (SELECT %s FROM lending GROUP BY %s ORDER BY COUNT(*) DESC LIMIT 1) AS mode
    FROM lending
  ", col, col, col, col, col, col, col))
}

cat("\n--- SQL Descriptive Stats: loan_amnt ---\n")
print(sql_stats("loan_amnt"))

cat("\n--- SQL Descriptive Stats: adjusted_annual_inc ---\n")
print(sql_stats("adjusted_annual_inc"))

cat("\n--- SQL Descriptive Stats: dti ---\n")
print(sql_stats("dti"))

# ============================================================
# DESCRIPTIVE STATISTICS (R)
# summary() gives min, Q1, median, mean, Q3, max in one call
# ============================================================
Mode <- function(x) {
  uniqx <- unique(x)
  uniqx[which.max(tabulate(match(x, uniqx)))]
}

cat("\n--- R Descriptive Stats: loan_amnt ---\n")
print(summary(loan_data$loan_amnt))
cat("SD:", round(sd(loan_data$loan_amnt), 2),
    "| Variance:", round(var(loan_data$loan_amnt), 2),
    "| Mode:", Mode(loan_data$loan_amnt), "\n")

cat("\n--- R Descriptive Stats: adjusted_annual_inc ---\n")
print(summary(loan_data$adjusted_annual_inc))
cat("SD:", round(sd(loan_data$adjusted_annual_inc), 2),
    "| Variance:", round(var(loan_data$adjusted_annual_inc), 2),
    "| Mode:", Mode(loan_data$adjusted_annual_inc), "\n")

cat("\n--- R Descriptive Stats: dti ---\n")
print(summary(loan_data$dti))
cat("SD:", round(sd(loan_data$dti), 2),
    "| Variance:", round(var(loan_data$dti), 2),
    "| Mode:", Mode(loan_data$dti), "\n")

# ============================================================
# LINEAR REGRESSION
# Predicting loan amount from income, DTI, and credit history
# ============================================================
cat("\n--- Linear Regression: loan_amnt ~ income + dti + credit_history ---\n")
reg_model <- lm(
  formula = loan_amnt ~ adjusted_annual_inc + dti + months_since_first_credit,
  data    = loan_data
)
print(summary(reg_model))

# ============================================================
# NAIVE BAYES CLASSIFIER
# Target: loan_default (binary: 0 = no default, 1 = default)
# Features: loan_amnt, adjusted_annual_inc, dti, months_since_first_credit
# Validation: 10-fold cross-validation on training set
# ============================================================
needed_data <- loan_data[, c(
  "loan_amnt", "adjusted_annual_inc", "dti",
  "months_since_first_credit", "loan_default"
)]
needed_data$loan_default <- as.factor(needed_data$loan_default)

# Class distribution — important to check given imbalanced default rate (~12%)
cat("\n--- Class distribution (% of total) ---\n")
print(round(prop.table(table(needed_data$loan_default)) * 100, 2))

# Reproducible train/test split (75/25, stratified by class)
set.seed(42)
indxTrain <- createDataPartition(y = needed_data$loan_default, p = 0.75, list = FALSE)
training  <- needed_data[indxTrain, ]
testing   <- needed_data[-indxTrain, ]

cat("Training rows:", nrow(training), "| Testing rows:", nrow(testing), "\n")

# Train with 10-fold cross-validation
x <- training[, -5]
y <- training$loan_default

model <- train(
  x, y,
  method     = "nb",
  trControl  = trainControl(method = "cv", number = 10),
  metric     = "Kappa"  # optimize for Kappa; prevents majority-class-only prediction
)

# Evaluate on held-out test set
cat("\n--- Confusion Matrix (Test Set) ---\n")
Predict <- predict(model, newdata = testing)
print(confusionMatrix(Predict, testing$loan_default, mode = "prec_recall"))

# ============================================================
# CLOSE DATABASE CONNECTION
# ============================================================
dbDisconnect(con)
message("Database connection closed.")
