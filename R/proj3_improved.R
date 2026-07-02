# ============================================================
# Loan Default Prediction
# Bryan Ukwandu | UMBC CS 2026
# Dataset: Lending Club (~89K records) stored in proj3.lending
# ============================================================

# Run this line once to install required packages, then comment it out
# install.packages(c('tidyverse', 'ggplot2', 'caret', 'e1071', 'klaR', 'RMySQL', 'randomForest', 'xgboost'))

library(RMySQL)       # database connection
library(tidyverse)    # data manipulation
library(ggplot2)      # plotting
library(caret)        # model training and cross-validation
library(e1071)        # Naive Bayes implementation
library(klaR)         # required by caret for Naive Bayes
library(randomForest) # Random Forest classifier
library(xgboost)      # XGBoost classifier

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
# CLASSIFICATION MODELS
# Target: loan_default (binary: 0 = no default, 1 = default)
# Features: all columns except loanID (identifier) and
#   pct_loan_income (derived from loan_amnt and adjusted_annual_inc
#   already in the model — adds no new information)
# ============================================================

# Convert residence_property (Own/Rent) to binary numeric:
# 1 = Own, 0 = Rent
# All four models require numeric input — text columns must be
# encoded before training. This is called dummy encoding.
loan_data$residence_property <- ifelse(loan_data$residence_property == "Own", 1, 0)

needed_data <- loan_data[, !names(loan_data) %in% c("loanID", "pct_loan_income")]
needed_data$loan_default <- as.factor(needed_data$loan_default)

cat("\n--- Features used for classification ---\n")
print(names(needed_data))

# Class distribution — important to check given imbalanced default rate (~12%)
cat("\n--- Class distribution (% of total) ---\n")
print(round(prop.table(table(needed_data$loan_default)) * 100, 2))

# Reproducible train/test split (75/25, stratified by class)
set.seed(42)
indxTrain <- createDataPartition(y = needed_data$loan_default, p = 0.75, list = FALSE)
training  <- needed_data[indxTrain, ]
testing   <- needed_data[-indxTrain, ]

cat("Training rows:", nrow(training), "| Testing rows:", nrow(testing), "\n")

# Shared setup for all models
# x = features (all columns except loan_default)
# y = target label
# cv_ctrl = 10-fold cross-validation optimizing for Kappa
target_col <- which(names(training) == "loan_default")
x          <- training[, -target_col]
y          <- training$loan_default
cv_ctrl <- trainControl(method = "cv", number = 10)

# Helper: prints confusion matrix and extracts key metrics into a named vector
# so we can build a comparison table at the end.
# positive = "1" explicitly sets default (class 1) as the positive class
# so Precision, Recall, and F1 all refer to default detection performance
evaluate_model <- function(model, test_data, label) {
  cat("\n--- Confusion Matrix:", label, "---\n")
  tc   <- which(names(test_data) == "loan_default")
  preds <- predict(model, newdata = test_data[, -tc])
  cm    <- confusionMatrix(preds, test_data$loan_default,
                           mode = "prec_recall", positive = "1")
  print(cm)

  c(
    Model     = label,
    Accuracy  = round(cm$overall["Accuracy"] * 100, 2),
    Kappa     = round(cm$overall["Kappa"], 4),
    Precision = round(cm$byClass["Precision"] * 100, 2),
    Recall    = round(cm$byClass["Recall"] * 100, 2),
    F1        = round(cm$byClass["F1"] * 100, 2)
  )
}

# ============================================================
# MODEL 1: NAIVE BAYES (BASELINE)
# Simple probabilistic classifier. Assumes all features are
# independent of each other — rarely true in real data.
# Included as the baseline to compare all other models against.
# ============================================================
cat("\n=== MODEL 1: Naive Bayes (Baseline) ===\n")
nb_model <- train(
  x, y,
  method    = "nb",
  trControl = cv_ctrl,
  metric    = "Kappa"
)
nb_results <- evaluate_model(nb_model, testing, "Naive Bayes")

# ============================================================
# MODEL 2: LOGISTIC REGRESSION
# Models the probability of default using a linear combination
# of features. More appropriate than Naive Bayes for correlated
# features (income and DTI are not independent). Coefficients
# are directly interpretable as log-odds.
# ============================================================
cat("\n=== MODEL 2: Logistic Regression ===\n")

# Class weights: give defaults (class 1) ~7x more importance
# to compensate for the 88/12 imbalance
model_weights <- ifelse(training$loan_default == 1,
                        (1 / table(training$loan_default)["1"]) * 0.5,
                        (1 / table(training$loan_default)["0"]) * 0.5)

lr_model <- train(
  x, y,
  method    = "glm",
  family    = "binomial",
  trControl = cv_ctrl,
  metric    = "Kappa",
  weights   = model_weights
)
lr_results <- evaluate_model(lr_model, testing, "Logistic Regression")

# Print coefficients — unlike the other models, logistic regression
# gives you directly readable feature weights
cat("\nLogistic Regression Coefficients (log-odds):\n")
print(summary(lr_model$finalModel)$coefficients)

# ============================================================
# MODEL 3: RANDOM FOREST
# Builds 500 decision trees, each on a random subset of rows
# and features, then takes a majority vote. The randomness
# forces trees to be different from each other — averaging
# diverse trees reduces overfitting.
# ntree = number of trees; more trees = more stable but slower
# ============================================================
cat("\n=== MODEL 3: Random Forest ===\n")
rf_model <- train(
  x, y,
  method    = "rf",
  trControl = cv_ctrl,
  metric    = "Kappa",
  ntree     = 500,
  classwt   = c("0" = 1, "1" = 7)  # upweight defaults by ~7x to match imbalance ratio
)
rf_results <- evaluate_model(rf_model, testing, "Random Forest")

# Feature importance — which variables mattered most across all trees
cat("\nRandom Forest Feature Importance:\n")
print(varImp(rf_model))

# ============================================================
# MODEL 4: XGBOOST
# Builds trees sequentially — each new tree corrects the errors
# of the previous ones (gradient boosting). Generally the
# strongest performer on tabular data.
#
# Key parameters:
#   nrounds = how many trees to build (boosting rounds)
#   max_depth = how deep each tree can grow (controls overfitting)
#   eta = learning rate — smaller = more conservative updates
#   scale_pos_weight = ratio of negatives to positives (~7 here)
#     this upweights the minority class (defaults) during training,
#     directly addressing the 88/12 class imbalance
# ============================================================
cat("\n=== MODEL 4: XGBoost ===\n")

# XGBoost needs numeric matrix input via xgb.DMatrix
# This explicitly controls data types and avoids version-specific type errors
tc_train   <- which(names(training) == "loan_default")
tc_test    <- which(names(testing) == "loan_default")
x_xgb      <- as.matrix(sapply(training[, -tc_train], as.numeric))
y_xgb      <- as.numeric(as.character(training$loan_default))
test_x_xgb <- as.matrix(sapply(testing[, -tc_test], as.numeric))
test_y_xgb <- as.numeric(as.character(testing$loan_default))

neg_count  <- sum(y_xgb == 0)
pos_count  <- sum(y_xgb == 1)
spw        <- round(neg_count / pos_count, 2)
cat("scale_pos_weight set to:", spw,
    "(ratio of non-defaults to defaults in training set)\n")

# Convert to DMatrix — XGBoost's optimized data structure
dtrain <- xgb.DMatrix(data = x_xgb, label = y_xgb)
dtest  <- xgb.DMatrix(data = test_x_xgb, label = test_y_xgb)

xgb_model <- xgb.train(
  params = list(
    objective        = "binary:logistic",
    eval_metric      = "logloss",
    max_depth        = 6,
    eta              = 0.1,
    scale_pos_weight = spw
  ),
  data    = dtrain,
  nrounds = 100,
  verbose = 0
)

# XGBoost returns probabilities — convert to 0/1 using 0.5 threshold
xgb_probs   <- predict(xgb_model, dtest)
xgb_preds   <- factor(ifelse(xgb_probs > 0.5, 1, 0), levels = c(0, 1))
test_labels  <- factor(test_y_xgb, levels = c(0, 1))

cat("\n--- Confusion Matrix: XGBoost ---\n")
xgb_cm <- confusionMatrix(xgb_preds, test_labels, mode = "prec_recall", positive = "1")
print(xgb_cm)

xgb_results <- c(
  Model     = "XGBoost",
  Accuracy  = round(xgb_cm$overall["Accuracy"] * 100, 2),
  Kappa     = round(xgb_cm$overall["Kappa"], 4),
  Precision = round(xgb_cm$byClass["Precision"] * 100, 2),
  Recall    = round(xgb_cm$byClass["Recall"] * 100, 2),
  F1        = round(xgb_cm$byClass["F1"] * 100, 2)
)

# Feature importance — how much each feature contributed across all trees
cat("\nXGBoost Feature Importance:\n")
print(xgb.importance(model = xgb_model))

# ============================================================
# MODEL COMPARISON TABLE
# Summarizes all four models side by side.
# Metrics are for the minority class (loan_default = 1).
# Kappa and F1 are the most meaningful here given class imbalance.
# ============================================================
cat("\n=== MODEL COMPARISON (metrics for default class) ===\n")
comparison <- as.data.frame(
  rbind(nb_results, lr_results, rf_results, xgb_results),
  stringsAsFactors = FALSE
)
rownames(comparison) <- NULL
print(comparison)

# ============================================================
# CLOSE DATABASE CONNECTION
# ============================================================
dbDisconnect(con)
message("Database connection closed.")
