#=====================================================================================================
#   Robust XGBoost for regression: rho-functions, tuning constants and custom loss functions
#
#   1. rho, psi = rho' and psi' for Huber's and Tukey's bisquare loss
#   2. tuning constants: c (breakdown point) and kappa (consistency) of Tukey's bisquare
#   3. custom objectives for xgboost (gradient and Hessian w.r.t. the predictions):
#        m_loss_huber()   : M-XGBoost   (Huber loss, fixed scale)
#        s_loss_tukey()   : S-XGBoost   (minimises the M-scale of the residuals)
#        tau_loss_tukey() : tau^2-XGBoost (minimises the squared tau-scale of the residuals)
#        mm_loss_tukey()  : stage 2 of MM-XGBoost (Tukey loss, scale fixed from stage 1)
#      Each returns a function(preds, dtrain) that can be passed as `objective` to xgb.train().
#
#   Default tuning constants: 50% breakdown point of the M-scale (delta = 0.5, c = c_tukey(0.5) = 1.548)
#   and 95% efficiency under Gaussian errors (Huber b = 1.345, Tukey c = 4.685).
#
#   Uses RobStatTM (scaleM, lmrobdet.control).
#=====================================================================================================


#-----------------------------------------------------------------
#   1. Rho, psi and psi' functions
#-----------------------------------------------------------------

# Huber with tuning constant b (for M-XGBoost)
rho_huber <- function(u, b) {
  rho_vals <- ifelse(abs(u) <= b, 0.5*u^2, b*(abs(u) - b/2))
  return(rho_vals)
}

psi_huber <- function(u, b) {
  psi_vals <- ifelse(abs(u) <= b, u, b * sign(u))
  return(psi_vals)
}

psi_prime_huber <- function(u, b) {
  psi_p_vals <- ifelse(abs(u) <= b, 1, 0)
  return(psi_p_vals)
}

# Tukey's bisquare with tuning constant c (for S-, tau^2- and MM-XGBoost)
rho_tukey <- function(u, c) {
  bound <- abs(u) <= c
  rho_vals <- ifelse(bound,  (u^2)/2 - (u^4)/(2*(c^2)) + (u^6)/(6*(c^4)), (c^2)/6)
  return(rho_vals)
}

psi_tukey <- function(u, c) {
  bound <- abs(u) <= c
  psi_vals <- ifelse(bound,  u - (2*u^3)/(c^2) + (u^5)/(c^4), 0)
  return(psi_vals)
}

psi_prime_tukey <- function(u, c) {
  bound <- abs(u) <= c
  psi_p_vals <- ifelse(bound, 1 - (6*u^2)/(c^2) + (5*u^4)/(c^4), 0)
  return(psi_p_vals)
}


#-----------------------------------------------------------------
#   2. Tuning constants of Tukey's bisquare
#-----------------------------------------------------------------

# tuning constant c of the M-scale for breakdown point delta (e.g. delta = 0.5 -> c = 1.548)
c_tukey <- function(delta = 0.5){
  tuning.chi = lmrobdet.control(family = "bisquare", bb = delta)$tuning.chi
  return(tuning.chi)
}

# kappa = E[rho_c(Z)], Z ~ N(0, 1): consistency constant of the tau-scale (numerical integration)
kappa_tukey <- function(c) {
  integrand <- function(x) rho_tukey(x, c) * dnorm(x)
  kappa <- 2*integrate(integrand, 0, Inf)$value
  return(kappa)
}


#-----------------------------------------------------------------
#   3. Custom loss functions for xgboost
#      errors = y - predictions, errors.s = errors / scale
#-----------------------------------------------------------------

#--- 3.1 M-XGBoost: Huber loss with a fixed scale (MAD of y) and tuning constant b ---
m_loss_huber <- function(scale, b = 1.345){
  function(preds, dtrain) {
    labels <- getinfo(dtrain, "label")
    errors <- labels - preds
    errors.s <- errors/scale

    grad <- - psi_huber(errors.s, b)*scale
    hess <- psi_prime_huber(errors.s, b)

    return(list(grad = grad, hess = hess))
  }}


#--- 3.2 S-XGBoost: minimises the M-scale of the residuals (Tukey's bisquare, constant c, breakdown point delta) ---
#    The scale is re-estimated in every boosting round.
s_loss_tukey <- function(c = 1.548, delta = 0.5){
  function(preds, dtrain) {
    labels <- getinfo(dtrain,"label")
    errors <- labels - preds

    n <- length(errors)
    scale <- RobStatTM::scaleM(errors, delta = delta, tuning.chi = c)
    errors.s <- errors/scale

    psi <- psi_tukey(errors.s, c)
    psi_prime <- psi_prime_tukey(errors.s, c)

    A <- sum(errors.s * psi)
    B <- sum(errors.s * (psi + errors.s * psi_prime))

    # derivatives of the M-scale w.r.t. the predictions
    grad.1 <- - psi / A
    hess.1 <- (psi_prime / (scale * A)) -
      (2 * psi_prime * psi * errors.s) / (scale * A^2) +
      (psi^2 / (scale * A^2)) * (B / A - 1)

    # derivatives of n * scale^2 / 2
    grad <- n*scale*grad.1
    hess <- n*scale*hess.1 + n*grad.1^2

    return(list(grad = grad, hess = hess))
  }
}


#--- 3.3 tau^2-XGBoost: minimises the squared tau-scale of the residuals ---
#    rho1 = Tukey's bisquare with constant c.tuk (M-scale, breakdown point delta, kappa.tuk = E[rho1(Z)])
#    rho  = Tukey's bisquare with constant c.m.tuk (efficiency)
tau_loss_tukey <- function(c.tuk = 1.548, c.m.tuk = 4.685, delta = 0.5, kappa.tuk = kappa_tukey(c.tuk)){
  force(kappa.tuk)   # compute kappa once, not in the first boosting round
  function(preds, dtrain) {
    labels <- getinfo(dtrain,"label")
    errors <- labels - preds

    n <- length(errors)
    scale <- RobStatTM::scaleM(errors, delta = delta, tuning.chi = c.tuk)
    errors.s <- errors/scale

    rho <- rho_tukey(errors.s, c.m.tuk)
    psi <- psi_tukey(errors.s, c.m.tuk)
    psi_prime <- psi_prime_tukey(errors.s, c.m.tuk)

    psi1 <- psi_tukey(errors.s, c.tuk)
    psi_prime1 <- psi_prime_tukey(errors.s, c.tuk)

    A <- sum(errors.s * psi)
    A1 <- sum(errors.s * psi1)
    B <- sum(errors.s * (psi + errors.s * psi_prime))
    B1 <- sum(errors.s * (psi1 + errors.s * psi_prime1))
    C <- sum(rho)

    # derivatives of the M-scale w.r.t. the predictions
    grad.sigma <- - psi1 / A1
    hess.sigma <- (psi_prime1 / (scale * A1)) -
      (2 * psi_prime1 * psi1 * errors.s) / (scale * A1^2) +
      (psi1^2 / (scale * A1^2)) * (B1 / A1 - 1)

    # derivatives of the squared tau-scale (scaled by n / (2 kappa) below)
    grad.1 <- (- psi1*scale/n)*(2*C/A1 - A/A1) - (psi*scale)/n
    hess.1 <- 1/n*(grad.sigma^2*(2*C+B-3*A) + hess.sigma*(2*scale*C - scale*A)
                   + grad.sigma*(2*psi_prime*errors.s - 2*psi) + psi_prime)

    grad <- (n/(2*kappa.tuk))*grad.1
    hess <- (n/(2*kappa.tuk))*hess.1

    return(list(grad = grad, hess = hess))
  }
}


#--- 3.4 MM-XGBoost, stage 2: Tukey loss with constant c and the scale fixed at the M-scale ---
#    of the stage-1 (S-XGBoost) residuals. Stage 1 = s_loss_tukey(), see simulate_data().
mm_loss_tukey <- function(scale, c = 4.685){
  function(preds, dtrain) {
    labels <- getinfo(dtrain, "label")
    errors <- labels - preds
    errors.s <- errors/scale

    grad <- - psi_tukey(errors.s, c)*scale
    hess <- psi_prime_tukey(errors.s, c)

    return(list(grad = grad, hess = hess))
  }}
