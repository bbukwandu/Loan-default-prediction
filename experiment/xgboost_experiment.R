# ============================================================
# XGBoost Feature Experiment
# Bryan Ukwandu | UMBC CS 2026
# Testing whether dropping zero-importance features
# (residence_property) improves XGBoost performance
# Baseline comparison: full model Kappa = 0.0865, Recall = 53.01%
# ============================================================

library(RMySQL)
library(caret)
library(xgboost)

# Database connection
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

loan_data <- dbGetQuery(con, "SELECT * FROM lending")
dbDisconnect(con)
message("Database connection closed.")

# ============================================================
# FEATURE PREP
# Drop: loanID (identifier), pct_loan_income (derived),
#        residence_property (zero importance in prior run)
# ============================================================
loan_data$residence_property <- ifelse(loan_data$residence_property == "Own", 1, 0)

needed_data <- loan_data[, !names(loan_data) %in%
                           c("loanID", "pct_loan_income", "residence_property")]
needed_data$loan_default <- as.factor(needed_data$loan_default)

cat("Features used in this experiment:\n")
print(names(needed_data))

# Reproducible split — same seed as main script for fair comparison
set.seed(42)
indxTrain <- createDataPartition(y = needed_data$loan_default, p = 0.75, list = FALSE)
training  <- needed_data[indxTrain, ]
testing   <- needed_data[-indxTrain, ]

cat("Training rows:", nrow(training), "| Testing rows:", nrow(testing), "\n")

# ============================================================
# XGBOOST — reduced feature set
# ============================================================
tc_train   <- which(names(training) == "loan_default")
tc_test    <- which(names(testing) == "loan_default")

x_xgb      <- as.matrix(sapply(training[, -tc_train], as.numeric))
y_xgb      <- as.numeric(as.character(training$loan_default))
test_x_xgb <- as.matrix(sapply(testing[, -tc_test], as.numeric))
test_y_xgb <- as.numeric(as.character(testing$loan_default))

neg_count <- sum(y_xgb == 0)
pos_count <- sum(y_xgb == 1)
spw       <- round(neg_count / pos_count, 2)
cat("scale_pos_weight:", spw, "\n")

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

# Evaluate
xgb_probs   <- predict(xgb_model, dtest)
xgb_preds   <- factor(ifelse(xgb_probs > 0.5, 1, 0), levels = c(0, 1))
test_labels  <- factor(test_y_xgb, levels = c(0, 1))

cat("\n--- Confusion Matrix: XGBoost (residence_property dropped) ---\n")
print(confusionMatrix(xgb_preds, test_labels, mode = "prec_recall", positive = "1"))

cat("\nFeature Importance (reduced set):\n")
print(xgb.importance(model = xgb_model))

cat("\n--- Baseline comparison (full feature set) ---\n")
cat("Accuracy: 62.07% | Kappa: 0.0865 | Recall: 53.01% | F1: 25.94%\n")
