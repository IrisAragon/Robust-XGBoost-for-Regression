#=============================================================================================
#   Simulation study (main results of the paper)
#
#   Part 1: the two representative settings, M = 1000 replications
#     setting 1: g2, S3, p = 10,  5% contamination
#     setting 2: g3, S2, p = 100, 20% contamination
#   Part 2: all settings, M = 500 replications
#     regression function g1, g2, g3  x  correlation structure S1, S2, S3
#     x contamination rate 5%, 20%  x  p = 10 and p = 100   (e.g. run_g1_S1_0.05_p10)
#   Every run: 4 contamination types (clean, vertical, good leverage, bad leverage), n_train = 700,
#   n_test = 300, depth d = 1, 100 boosting rounds (50 + 50 for MM-XGBoost and RRBoost).
#
#   Reproducibility: replication i is generated after set.seed(seed + i), so these results are
#   identical to the ones in the paper (which were computed in parallel on a computer cluster);
#   only the runtimes differ. Use e.g. sims = 1:5 in run_simulation() for a quick check:
#   this gives exactly replications 1-5 of the full run.
#   Note: SBoost and RRBoost are slow (several minutes per replication on a laptop).
#=============================================================================================

source("libraries.R")
source("robust_loss_functions.R")
source("simulation_functions.R")

seed <- 2026
model_order <- c("SBoost", "RRBoost", "XGB Quadratic", "XGB Pseudo-Huber",
                 "M-XGBoost", "S-XGBoost", "τ²-XGBoost", "MM-XGBoost")
error_types <- c("clean", "vertical", "good leverage", "bad leverage")

# tuning constants: 95% efficiency under Gaussian errors (Huber b, Tukey c) and
# M-scale with a 50% breakdown point (delta = 0.5)
b.m.hub   <- 1.345
c.m.tuk   <- 4.685
delta     <- 0.5
c.tuk     <- as.numeric(c_tukey(delta))
kappa.tuk <- kappa_tukey(c.tuk)


#=============================================================================================
#   Part 1: representative settings (n_val = 500: validation set of SBoost / RRBoost)
#=============================================================================================

#----------------------------------------------------------------
#   Setting 1: g2, S3, p = 10, 5% contamination
#----------------------------------------------------------------
run_setting1 <- run_simulation(M = 1000, seed = seed,
                               n_train = 700, n_val = 500, n_test = 300, p = 10, d = 1,
                               g_function = "g2", structure = "S3", cont_rate = 0.05, error_type = error_types,
                               b.m.hub = b.m.hub, c.m.tuk = c.m.tuk, delta = delta, c.tuk = c.tuk, kappa.tuk = kappa.tuk,
                               nrounds.xg = 100, mm_rate = 0.5, model_names = model_order)

print(make_rmse_table(run_setting1$summary, model_order))      # mean (SE) of the test RMSE
print(make_runtime_table(run_setting1$summary, model_order))   # mean runtime (seconds)

#----------------------------------------------------------------
#   Setting 2: g3, S2, p = 100, 20% contamination
#----------------------------------------------------------------
run_setting2 <- run_simulation(M = 1000, seed = seed,
                               n_train = 700, n_val = 500, n_test = 300, p = 100, d = 1,
                               g_function = "g3", structure = "S2", cont_rate = 0.2, error_type = error_types,
                               b.m.hub = b.m.hub, c.m.tuk = c.m.tuk, delta = delta, c.tuk = c.tuk, kappa.tuk = kappa.tuk,
                               nrounds.xg = 100, mm_rate = 0.5, model_names = model_order)

print(make_rmse_table(run_setting2$summary, model_order))
print(make_runtime_table(run_setting2$summary, model_order))


#=============================================================================================
#   Part 2: all settings (n_val = 100: validation set of SBoost / RRBoost)
#   To run only a part, shorten the vectors below (e.g. p_values <- 10).
#=============================================================================================

p_values    <- c(10, 100)
g_functions <- c("g1", "g2", "g3")
structures  <- c("S1", "S2", "S3")
cont_rates  <- c(0.05, 0.2)

for (p in p_values) for (g in g_functions) for (st in structures) for (cr in cont_rates) {
  nm <- paste0("run_", g, "_", st, "_", cr, "_p", p)
  cat("\n#####", nm, "#####\n")
  run <- run_simulation(M = 500, seed = seed,
                        n_train = 700, n_val = 100, n_test = 300, p = p, d = 1,
                        g_function = g, structure = st, cont_rate = cr, error_type = error_types,
                        b.m.hub = b.m.hub, c.m.tuk = c.m.tuk, delta = delta, c.tuk = c.tuk, kappa.tuk = kappa.tuk,
                        nrounds.xg = 100, mm_rate = 0.5, model_names = model_order)
  print(make_rmse_table(run$summary, model_order))
  print(make_runtime_table(run$summary, model_order))
}
