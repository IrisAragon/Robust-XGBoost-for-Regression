#=====================================================================================================
#   Simulation functions
#
#   1. g1(), g2(), g3()      : regression functions
#   2. gen_X()               : predictors with correlation structure S1, S2 or S3
#   3. contaminate_set()     : vertical outliers, good leverage points or bad leverage points
#   4. simulate_data()       : ONE replication: generate data, fit all models, test RMSE and runtime
#   5. run_simulation()      : M replications for every contamination type (with seeds)
#      summarise_simulation(): mean (SE) of the test RMSE and the runtime per model and contamination type
#   6. make_rmse_table(), make_runtime_table(): results as tables (models x contamination types)
#
#   Needs: libraries.R and robust_loss_functions.R
#=====================================================================================================


#-----------------------------------------------------------------
#   1. Regression functions (x = n x p matrix of predictors)
#-----------------------------------------------------------------

# g1: linear, depends on x1, ..., x5
g1 <- function(x) {
  rowSums(x[, 1:5])
}

# g2: non-linear, depends on x1, ..., x4 (x2, x4 in [1, 2])
g2 <- function(x) {
  5 * sqrt(x[,1]^2 + (x[,2]*x[,3] - 1/(x[,2]*x[,4]))^2)
}

# g3: non-linear with interactions, depends on x1, ..., x5
g3 <- function(x) {
  term1 <- rowSums(sapply(1:5, function(j) 1 + ((-1)^j) * 0.8*x[,j] + sin(6*x[,j])))
  term2 <- rowSums(1 + x[,1:3]/3)
  term1 * term2
}


#-----------------------------------------------------------------
#   2. Predictors X (n x p) with correlation structure
#      S1: independent U(0, 1)
#      S2: AR(1) correlation 0.8^|i - j| (Gaussian copula -> U(0, 1) margins)
#      S3: two blocks of correlated predictors (correlation 0.8), the rest independent
#      For g2, x2 and x4 are shifted to [1, 2].
#-----------------------------------------------------------------

gen_X <- function(n, p, structure = "S1", g_fun = "g1") {

  if (structure == "S1") {
    X <- matrix(runif(n*p), n, p)

    if (g_fun == "g2") {
      if (p >= 2) X[,2] <- runif(n, 1, 2)
      if (p >= 4) X[,4] <- runif(n, 1, 2)
    }

  } else if (structure == "S2") {
    rho <- 0.8
    R <- matrix(0, p, p)
    for (i in 1:p) {
      for (j in 1:p) {
        R[i, j] <- rho^abs(i - j)
      }
    }
    L <- chol(R)
    Z <- matrix(rnorm(n*p), n, p) %*% L
    X <- pnorm(Z)  # Gaussian copula -> U(0,1)

    if (g_fun == "g2") {
      X[, 2] <- 1 + X[, 2]
      X[, 4] <- 1 + X[, 4]
    }

  } else if (structure == "S3") {
    R <- diag(p)

    if (g_fun %in% c("g1", "g3")) {
      # block 1: x1, x2, x3 ; block 2: x4, x5
      R[1:3,1:3] <- 0.8
      diag(R[1:3,1:3]) <- 1
      R[4:5,4:5] <- 0.8
      diag(R[4:5,4:5]) <- 1

    } else if (g_fun == "g2") {
      # block 1: x1, x2 ; block 2: x3, x4
      R[1:2,1:2] <- 0.8
      diag(R[1:2,1:2]) <- 1
      R[3:4,3:4] <- 0.8
      diag(R[3:4,3:4]) <- 1
    }
    L <- chol(R)
    Z <- matrix(rnorm(n*p), n, p) %*% L
    X <- pnorm(Z)  # Gaussian copula -> U(0,1)
    if (g_fun == "g2") {
      X[, 2] <- 1 + X[, 2]
      X[, 4] <- 1 + X[, 4]
    }
  }
  return(X)
}


#-----------------------------------------------------------------
#   3. Contamination of a fraction cont_rate of the observations
#      vertical     : y + Cauchy noise (t-distribution with 1 df)
#      good leverage: X shifted far away (mean ~ N(10, 10), sd 10), y = g(X) + error
#      bad leverage : as good leverage, plus Cauchy noise on y
#      clean        : no contamination
#   NOTE: the unused objects (outlier_idx_2.1, mu_error_2.1, ...) must stay: they draw random
#   numbers, so removing them would change all later random numbers (and the results).
#-----------------------------------------------------------------

contaminate_set <- function(X, y, err, error_type, cont_rate, g_function,
                            mu_mu = 10, spread_mu = 10, spread_lev = 10) {

  n_set <- length(y)
  g <- switch(g_function, g1 = g1, g2 = g2, g3 = g3)

  n_outliers   <- round(cont_rate * n_set)
  n_outliers_1 <- floor(n_outliers / 2)
  n_outliers_2 <- n_outliers - n_outliers_1

  outlier_idx     <- sample(seq_along(y), n_outliers)
  outlier_idx_2.1 <- sample(seq_along(y), n_outliers_1)
  outlier_idx_2.2 <- sample(seq_along(y), n_outliers_2)

  mu_error     <- rnorm(n_outliers,   mu_mu, spread_mu)
  mu_error_2.1 <- rnorm(n_outliers_1, mu_mu, spread_mu)
  mu_error_2.2 <- rnorm(n_outliers_2, mu_mu, spread_mu)

  if (error_type == "vertical") {
    y[outlier_idx] <- y[outlier_idx] + rt(n_outliers, df = 1)

  } else if (error_type == "good leverage") {
    X[outlier_idx, ] <- X[outlier_idx, ] + rnorm(n_outliers, mu_error, spread_lev)
    y <- g(X) + err

  } else if (error_type == "bad leverage") {
    X[outlier_idx, ] <- X[outlier_idx, ] + rnorm(n_outliers, mu_error, spread_lev)
    y <- g(X) + err
    y[outlier_idx] <- y[outlier_idx] + rt(n_outliers, df = 1)
  }

  list(X = X, y = y)
}


#-----------------------------------------------------------------
#   4. One replication
#      - data: n_train + n_test observations, y = g(X) + N(0, 1) error
#      - only the training set is contaminated; the test set stays clean
#      - all models: depth d, nrounds.xg boosting rounds, starting value = median(y_train);
#        XGBoost models use the xgboost defaults learning rate 0.3, lambda = 1, gamma = 0
#      - MM-XGBoost and RRBoost: (1 - mm_rate) * nrounds.xg rounds in stage 1, the rest in stage 2
#      - SBoost / RRBoost: shrinkage 0.3, validation set = first n_val training observations
#      Returns one row per model: test RMSE and runtime (seconds).
#-----------------------------------------------------------------

simulate_data <- function(n_train = 700, n_val = 100, n_test = 300, p = 10, d = 1,
                          g_function = "g1", error_type = "clean", structure = "S1", cont_rate = 0.05,
                          b.m.hub, c.m.tuk, delta, c.tuk, kappa.tuk, nrounds.xg, mm_rate = 0.5,
                          model_names, sim_id) {

  # ---------------- data ----------------
  n <- n_train + n_test
  X <- gen_X(n, p, structure = structure, g_fun = g_function)
  error <- rnorm(n, mean = 0, sd = 1)
  y <- switch(g_function, g1 = g1(X) + error, g2 = g2(X) + error, g3 = g3(X) + error)

  idx_train <- 1:n_train
  idx_test  <- (n_train + 1):n
  X_test  <- X[idx_test, , drop = FALSE]
  y_test  <- y[idx_test]

  # contamination of the training set only
  cont    <- contaminate_set(X[idx_train, , drop = FALSE], y[idx_train], error[idx_train],
                             error_type, cont_rate, g_function)
  X_train <- cont$X
  y_train <- cont$y

  # validation set of SBoost / RRBoost = first n_val training observations
  X_val <- X_train[seq_len(n_val), , drop = FALSE]
  y_val <- y_train[seq_len(n_val)]

  # ---------------- set-up ----------------
  init_train <- rep(median(y_train), length(y_train))   # starting values (offset) for prediction
  init_test  <- rep(median(y_train), nrow(X_test))
  dtrain     <- xgb.DMatrix(X_train, label = y_train)

  n1 <- round((1 - mm_rate) * nrounds.xg)     # rounds of stage 1 (MM-XGBoost, RRBoost)
  n2 <- nrounds.xg - n1                       # rounds of stage 2

  pars <- list(tree_method = "exact", max_depth = d, base_score = median(y_train))

  # fit XGBoost with a built-in loss (e.g. "reg:squarederror") or a robust (custom) loss
  fit_xgboost <- function(objective, nrounds = nrounds.xg, data = dtrain) {
    if (is.character(objective))
      xgb.train(params = c(pars, list(objective = objective)), data = data, nrounds = nrounds, verbose = 0)
    else
      xgb.train(params = pars, objective = objective, data = data, nrounds = nrounds, verbose = 0)
  }
  
  pred_test <- function(model) predict(model, X_test, base_margin = init_test)

  preds <- list()   # test predictions per model
  times <- list()   # runtime per model (seconds)

  # ---------------- models ----------------
  # (the order of the models matters for the random numbers: do not change it)

  # XGBoost with squared error loss
  if ("XGB Quadratic" %in% model_names) {
    t <- system.time(fit <- fit_xgboost("reg:squarederror"))
    times$XGBQuad <- unname(t["elapsed"]); preds$XGBQuad <- pred_test(fit)
  }

  # XGBoost with pseudo-Huber loss
  if ("XGB Pseudo-Huber" %in% model_names) {
    t <- system.time(fit <- fit_xgboost("reg:pseudohubererror"))
    times$XGBPseudoHuber <- unname(t["elapsed"]); preds$XGBPseudoHuber <- pred_test(fit)
  }

  # M-XGBoost: Huber loss, scale fixed at the MAD of y_train
  if ("M-XGBoost" %in% model_names) {
    scale.mad <- mad(y_train)
    t <- system.time(fit <- fit_xgboost(m_loss_huber(scale.mad, b.m.hub)))
    times$MXGBoost <- unname(t["elapsed"]); preds$MXGBoost <- pred_test(fit)
  }

  # S-XGBoost
  if ("S-XGBoost" %in% model_names) {
    t <- system.time(fit <- fit_xgboost(s_loss_tukey(c.tuk, delta)))
    times$SXGBoost <- unname(t["elapsed"]); preds$SXGBoost <- pred_test(fit)
  }

  # tau^2-XGBoost
  if ("τ²-XGBoost" %in% model_names) {
    t <- system.time(fit <- fit_xgboost(tau_loss_tukey(c.tuk, c.m.tuk, delta, kappa.tuk)))
    times$TauXGBoost <- unname(t["elapsed"]); preds$TauXGBoost <- pred_test(fit)
  }

  # MM-XGBoost: stage 1 = S-XGBoost (n1 rounds); stage 2 = Tukey loss with the scale fixed at the
  # M-scale of the stage-1 residuals (n2 rounds), continuing from the stage-1 predictions
  if ("MM-XGBoost" %in% model_names) {
    t <- system.time({
      S1 <- fit_xgboost(s_loss_tukey(c.tuk, delta), nrounds = n1)
      pred_train <- predict(S1, X_train, base_margin = init_train)
      scale      <- scaleM(y_train - pred_train, delta = delta, tuning.chi = c.tuk)
      dtrain2    <- xgb.DMatrix(X_train, label = y_train, base_margin = pred_train)
      pred_test1 <- predict(S1, X_test, base_margin = init_test)
      S2 <- fit_xgboost(mm_loss_tukey(scale, c.m.tuk), nrounds = n2, data = dtrain2)
      preds$MMXGBoost <- predict(S2, X_test, base_margin = pred_test1)
    })
    times$MMXGBoost <- unname(t["elapsed"])
  }

  # comparison methods (RRBoost package, Ju and Salibián-Barrera): depth d, shrinkage 0.3
  if ("SBoost" %in% model_names) {
    t <- system.time({
      sboost <- Boost(x_train = X_train, y_train = y_train, x_val = X_val, y_val = y_val, x_test = X_test, y_test = y_test,
                      type = "SBoost", error = "rmse", niter = nrounds.xg, y_init = "median", max_depth = d,
                      control = Boost.control(shrinkage = 0.3, make_prediction = TRUE, cal_imp = FALSE, save_f = TRUE))
    })
    times$SBoost <- unname(t["elapsed"]); preds$SBoost <- sboost$f_t_test
  }

  if ("RRBoost" %in% model_names) {
    t <- system.time({
      rrboost <- Boost(x_train = X_train, y_train = y_train, x_val = X_val, y_val = y_val, x_test = X_test, y_test = y_test,
                       type = "RRBoost", error = c("rmse"), niter = nrounds.xg, y_init = "median", max_depth = d,
                       tree_init_provided = NULL,
                       control = Boost.control(n_init = n1, make_prediction = TRUE, shrinkage = 0.3, cal_imp = FALSE))
    })
    times$RRBoost <- unname(t["elapsed"]); preds$RRBoost <- rrboost$f_t_test
  }

  # ---------------- test RMSE and runtime ----------------
  data.frame(Simulation = sim_id, Model = names(preds),
             RMSE    = sapply(preds, function(pr) rmse(y_test, pr)),
             Runtime = unlist(times)[names(preds)],
             ErrorType = error_type, Structure = structure, row.names = NULL)
}


#-----------------------------------------------------------------
#   5. M replications for every contamination type
#      seed: replication i is generated after set.seed(seed + i), the same for every contamination
#            type (common random numbers). seed = NULL: no seed (not reproducible).
#      sims: which replications to run (default all). Running all at once or in pieces
#            (sims = 1:25, 26:50, ...) gives identical results; only the runtimes differ.
#      Returns list(raw = one row per replication x model x contamination type, summary = mean (SE)).
#-----------------------------------------------------------------

run_simulation <- function(M = 500, seed = NULL, sims = seq_len(M),
                           n_train = 700, n_val = 100, n_test = 300, p = 10, d = 1,
                           g_function = "g1", error_type = "clean", structure = "S1", cont_rate = 0.05,
                           b.m.hub, c.m.tuk, delta, c.tuk, kappa.tuk, nrounds.xg, mm_rate = 0.5,
                           model_names) {
  results <- list()
  for (et in error_type) {
    for (i in sims) {
      if (!is.null(seed)) set.seed(seed + i)
      cat("Contamination type:", et, "| Simulation", i, "of", M, "\n")
      results[[length(results) + 1]] <- simulate_data(
        n_train = n_train, n_val = n_val, n_test = n_test, p = p, d = d,
        g_function = g_function, error_type = et, structure = structure, cont_rate = cont_rate,
        b.m.hub = b.m.hub, c.m.tuk = c.m.tuk, delta = delta, c.tuk = c.tuk, kappa.tuk = kappa.tuk,
        nrounds.xg = nrounds.xg, mm_rate = mm_rate, model_names = model_names, sim_id = i)
    }
  }
  raw <- do.call(rbind, results)
  raw$NTrain <- n_train; raw$P <- p; raw$ContRate <- cont_rate
  summarise_simulation(raw)
}

# mean (SE) of the test RMSE and the runtime per model and contamination type
summarise_simulation <- function(raw) {
  mean_se <- function(x) c(mean = mean(x), se = sd(x) / sqrt(length(x)))
  rm <- do.call(data.frame, aggregate(RMSE ~ Model + ErrorType + Structure + NTrain + P + ContRate, data = raw, FUN = mean_se))
  rt <- do.call(data.frame, aggregate(Runtime ~ Model + ErrorType + Structure + NTrain + P + ContRate, data = raw, FUN = mean_se))
  names(rm)[7:8] <- c("RMSE_mean", "RMSE_se")
  names(rt)[7:8] <- c("Runtime_mean", "Runtime_se")
  list(raw = raw, summary = merge(rm, rt))
}


#-----------------------------------------------------------------
#   6. Tables: one row per model (in the order of model_order), one column per contamination type
#-----------------------------------------------------------------

model_display_names <- c(SBoost = "SBoost", RRBoost = "RRBoost",
                         XGBQuad = "XGB Quadratic", XGBPseudoHuber = "XGB Pseudo-Huber",
                         MXGBoost = "M-XGBoost", SXGBoost = "S-XGBoost",
                         TauXGBoost = "τ²-XGBoost", MMXGBoost = "MM-XGBoost")

error_display_names <- c("clean" = "Clean", "vertical" = "Vertical",
                         "good leverage" = "Good leverage", "bad leverage" = "Bad leverage")

to_wide <- function(df, value, model_order) {
  df$Model <- unname(model_display_names[as.character(df$Model)])
  w <- reshape(df[c("Model", "ErrorType", value)], idvar = "Model", timevar = "ErrorType", direction = "wide")
  names(w) <- sub(paste0("^", value, "\\."), "", names(w))
  names(w) <- ifelse(names(w) %in% names(error_display_names), error_display_names[names(w)], names(w))
  w <- w[order(factor(w$Model, levels = model_order)), c("Model", unname(error_display_names))]
  rownames(w) <- NULL
  w
}

# mean (SE) of the test RMSE
make_rmse_table <- function(summary_data, model_order) {
  summary_data$RMSE <- sprintf("%.2f (%.2f)", summary_data$RMSE_mean, summary_data$RMSE_se)
  to_wide(summary_data, "RMSE", model_order)
}

# mean runtime (seconds)
make_runtime_table <- function(summary_data, model_order) {
  to_wide(summary_data, "Runtime_mean", model_order)
}
