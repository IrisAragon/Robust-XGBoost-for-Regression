# Robust-XGBoost-for-Regression

This repository contains R code for robust loss functions in XGBoost and the code to reproduce the main simulation results of the paper.

The loss functions are derived from robust regression estimators (M, S, τ² and MM). For each loss, the gradient and Hessian with respect to the predictions are derived and implemented as a custom objective for the `xgb.train` function of the R package `xgboost`.

## Files

| File | Contents |
|---|---|
| `libraries.R` | the R packages that are used |
| `robust_loss_functions.R` | ρ-, ψ- and ψ'-functions (Huber, Tukey's bisquare), tuning constants, and the robust losses `m_loss_huber()`, `s_loss_tukey()`, `tau_loss_tukey()` and `mm_loss_tukey()` |
| `simulation_functions.R` | data generation (regression functions g1–g3, correlation structures S1–S3, contamination), one replication (`simulate_data()`), M replications (`run_simulation()`) and the result tables |
| `simulation_runs.R` | the main simulations of the paper |

## Using the robust losses

Each custom loss function can be passed to `xgb.train` in the parameter `objective`:

```r
source("libraries.R")
source("robust_loss_functions.R")

delta <- 0.5                          # breakdown point of the M-scale
c.tuk <- as.numeric(c_tukey(delta))   # tuning constant of Tukey's bisquare

dtrain <- xgb.DMatrix(X_train, label = y_train)
fit <- xgb.train(params = list(max_depth = 1, base_score = median(y_train)),
                 data = dtrain, nrounds = 100,
                 objective = s_loss_tukey(c.tuk, delta))     # S-XGBoost

pred <- predict(fit, X_test, base_margin = rep(median(y_train), nrow(X_test)))
```

M-XGBoost (`m_loss_huber`) and τ²-XGBoost (`tau_loss_tukey`) work the same way. MM-XGBoost is fitted in two stages, S-XGBoost followed by `mm_loss_tukey` with the scale fixed. See `simulate_data()` in `simulation_functions.R`.

## Reproducing the simulations

Set the working directory to this folder and run:

```r
source("simulation_runs.R")
```

The script contains two parts:

1. **Representative settings** (M = 1000 replications):
   - setting 1: g2, S3, p = 10, 5% contamination;
   - setting 2: g3, S2, p = 100, 20% contamination.
2. **All settings** (M = 500 replications): g1, g2, g3 × S1, S2, S3 × 5%, 20% contamination × p = 10, 100.

Each setting is run under four contamination types: clean, vertical outliers, good leverage points and bad leverage points. The script compares eight methods: SBoost, RRBoost, XGBoost with squared error and pseudo-Huber loss, M-XGBoost, S-XGBoost, τ²-XGBoost and MM-XGBoost. The output is the mean (SE) of the test RMSE and the mean runtime (in seconds) per method and contamination type.

**Reproducibility.** Replication *i* is generated after `set.seed(2026 + i)`. The results are therefore identical to those in the paper (which were computed in parallel on a computer cluster), except for the runtimes. A subset of replications gives exactly the same values as the corresponding replications of the full run. For example, `sims = 1:5` in `run_simulation()` gives replications 1–5.

**Runtime.** SBoost and RRBoost are slow (several minutes per replication on a laptop), so the full study takes a long time on a single computer. To run a part, shorten `p_values`, `g_functions`, `structures` or `cont_rates` in `simulation_runs.R`, or use `sims`.

## Software

The results in the paper were obtained with:

- R 4.5.1
- xgboost 3.2.1.1
- RobStatTM 1.0.11
- RRBoost 0.2
- Metrics 0.1.4