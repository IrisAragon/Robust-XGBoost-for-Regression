#--------------------------------------------------------------------------------------------------
#   Example of implementation of robust loss functions for regression in XGBoost
#   Tuning constants: defaults of robust_loss_functions.R (50% breakdown point, 95% efficiency)
#--------------------------------------------------------------------------------------------------

library(xgboost)
library(RobStatTM)
source("libraries.R")
source("robust_loss_functions.R")   # m_loss_huber, s_loss_tukey, tau_loss_tukey, mm_loss_tukey

# Number of training and test samples, and number of predictors
n_train <- 100
n_test <- 100
p <- 10

# Define the function g for generating the response variable
g <- function(x) {
  rowSums(x[, 1:5])
}

# Simulate predictor and response data
X_train <- matrix(rnorm(n_train*p), nrow = n_train, ncol = p)
X_test <- matrix(rnorm(n_test*p), nrow = n_test, ncol = p)
y_train <- g(X_train) + rnorm(n_train)
y_test <- g(X_test) + rnorm(n_test)

# Create the XGBoost training matrix
# `label` stores the target values for regression
dtrain <- xgb.DMatrix(X_train, label = y_train)

# Set a common initial prediction equal to the median response for all observations
initial_median_train <- rep(median(y_train), length(y_train))
initial_median_test  <- rep(median(y_train), nrow(X_test))

# Hyperparameters for the tree ensemble (training also starts at the median)
pars <- list(tree_method = "exact", max_depth = 1, base_score = median(y_train))

# XGB Quadratic (built-in, default, loss function)
xgb.quad.model <- xgb.train(data = dtrain, params = c(pars, list(objective = "reg:squarederror")), nrounds = 100)
xgb.quad.predictions <- predict(xgb.quad.model, X_test, base_margin = initial_median_test)

# XGB Pseudo-Huber (built-in loss function)
xgb.ph.model <- xgb.train(data = dtrain, params = c(pars, list(objective = "reg:pseudohubererror")), nrounds = 100)
xgb.ph.predictions <- predict(xgb.ph.model, X_test, base_margin = initial_median_test)

# M-XGBoost (only the scale has to be given)
mxg.model <- xgb.train(data = dtrain, objective = m_loss_huber(scale = mad(y_train)), params = pars, nrounds = 100)
mxg.predictions <- predict(mxg.model, X_test, base_margin = initial_median_test)

# S-XGBoost
sxg.model <- xgb.train(data = dtrain, objective = s_loss_tukey(), params = pars, nrounds = 100)
sxg.predictions <- predict(sxg.model, X_test, base_margin = initial_median_test)

# Tau^2-XGBoost
tauxg.model <- xgb.train(data = dtrain, objective = tau_loss_tukey(), params = pars, nrounds = 100)
tauxg.predictions <- predict(tauxg.model, X_test, base_margin = initial_median_test)

# MM-XGBoost: two-stage robust procedure
# First stage: fit a robust S-XGBoost model 
sxg.stage1 <- xgb.train(data = dtrain, objective = s_loss_tukey(), params = pars, nrounds = 50)
pred_train <- predict(sxg.stage1, X_train, base_margin = initial_median_train)

# Estimate the robust scale (M-scale, 50% breakdown point) from the stage-1 residuals
scale.mm <- scaleM(y_train - pred_train)

# Second stage: M-loss with Tukey with the scale fixed from the stage-1 predictions
dtrain2 <- xgb.DMatrix(X_train, label = y_train, base_margin = pred_train)
mmxg.model <- xgb.train(data = dtrain2, objective = mm_loss_tukey(scale = scale.mm), params = pars, nrounds = 50)
mm.predictions <- predict(mmxg.model, X_test, base_margin = predict(sxg.stage1, X_test, base_margin = initial_median_test))

# Compute the test RMSE for each method
rmse <- function(observed, predictions) sqrt(mean((observed - predictions)^2))

predictions <- list(xgb.quad.predictions, xgb.ph.predictions, mxg.predictions, sxg.predictions, tauxg.predictions, mm.predictions)

# Summarize the results in a comparison table
table_rmse <- data.frame(Method = c("XGB Quadratic", "XGB Pseudo-Huber", "M-XGBoost", "S-XGBoost", "Tau^2-XGBoost", "MM-XGBoost"),
                         RMSE = sapply(predictions, function(pr) rmse(y_test, pr)))
table_rmse