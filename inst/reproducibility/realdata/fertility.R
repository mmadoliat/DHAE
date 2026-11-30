#!/usr/bin/env Rscript
# U.S. fertility curves (Section 3.1): FPCA + VAR(1) versus FAE + VAR(1).
# R port of the paper's notebook "U.S. Fertility: FPCA and Functional Autoencoder".
#
#   Rscript fertility.R [--out=<dir>]
#
# Settings (paper / notebook):
#   training years 1933-2018, test years 2019-2023, K = 3 components;
#   ages rescaled to u in [0, 1]; trapezoidal weights on u;
#   FPCA: penalised cubic B-splines (weighted penalised least squares with a
#     second-difference penalty), mean of the smoothed curves, weighted SVD;
#     basis {22, 25} x penalty {1e-6, 1e-4, 1e-3, 1e-2} x VAR ridge chosen by
#     historical validation (cut-offs 2008 -> 2009-13 and 2013 -> 2014-18,
#     weights 0.35 / 0.65);
#   FAE: 22 quartic B-splines in and out, 22-100-3 encoder and 3-100-22 decoder,
#     ReLU hidden layers, linear latent/output layers, no bias terms, raw rates
#     (no centring or scaling), lambda = 0.008, Adam lr 3e-4, weight decay 1e-6,
#     full batch, 5000 epochs, N(0, 0.5^2) initial weights, seed 2026;
#   both: VAR(1) on standardised scores with ridge penalty (intercept 1e-8),
#     ridge in {0.05, 0.1, 0.3, 1} chosen on the same validation folds.
# Two additional analyses (not in the paper) quantify the dependence on the
# random initialisation of this small network:
#   * the FAE started from the initial weights that PyTorch draws for seed 2026
#     (fertility_torch_init_seed2026.csv, exported from the paper's notebook
#     code; 5,000 values, layout of DHAE::fae(init = ...));
#   * FAE forecasts for 19 further seeds (2001-2019), with the validated ridge.
# Outputs (in <out>, default ../results/realdata): fertility_results.csv,
# fertility_validation.csv, fertility_fae_seeds.csv, fertility_forecasts.csv,
# fertility_forecasts.pdf.

suppressPackageStartupMessages(library(DHAE))
args <- commandArgs(TRUE)
here <- local({
  a <- commandArgs(FALSE); f <- sub("^--file=", "", a[grep("^--file=", a)])
  if (length(f)) dirname(normalizePath(f[1L])) else getwd()
})
out <- sub("^--out=", "", grep("^--out=", args, value = TRUE))
out <- if (length(out)) out[1L] else file.path(here, "..", "results", "realdata")
dir.create(out, recursive = TRUE, showWarnings = FALSE)
t_start <- proc.time()[["elapsed"]]

X <- us_fertility                                   # years x ages
years <- as.integer(rownames(X))
ages <- as.numeric(colnames(X))
u <- (ages - min(ages)) / (max(ages) - min(ages))
K <- 3L
train <- years <= 2018
test <- years %in% 2019:2023
X_train <- X[train, ]
X_test <- X[test, ]
folds <- list(list(cut = 2008, fut = 2009:2013), list(cut = 2013, fut = 2014:2018))
fold_w <- c(0.35, 0.65)
ridges <- c(0.05, 0.10, 0.30, 1.0)
mse <- function(a, b) mean((a - b)^2)

fpca_fc <- function(Xh, h, nb, lam, ridge) {
  fpca_forecast(Xh, K = K, n_basis = nb, h = h, grid = u, degree = 3, smoothing = "penalized",
                lambda = lam, mean_curve = "smoothed", p = 1, ridge = ridge,
                ridge_intercept = 1e-8, standardize_scores = TRUE)$forecast
}
fae_cfg <- list(K = K, grid = u, n_basis = 22, degree = 4, hidden = 100, activation = "relu",
                bias = FALSE, lambda = 0.008, standardize = "none", center = FALSE,
                optimizer = "adam", lr = 3e-4, weight_decay = 1e-6, batch_size = NULL,
                epochs = 5000, val_split = NULL, init = "normal", init_sd = 0.5, seed = 2026)
fae_fc <- function(fit, h, ridge) {
  fae_forecast(fit, h = h, p = 1, ridge = ridge, ridge_intercept = 1e-8, standardize = TRUE)$forecast
}

# ---- historical validation ----------------------------------------------------
val <- list()
for (nb in c(22, 25)) for (lam in c(1e-6, 1e-4, 1e-3, 1e-2)) for (rg in ridges) {
  e <- vapply(folds, function(f) {
    mse(fpca_fc(X[years <= f$cut, ], length(f$fut), nb, lam, rg), X[years %in% f$fut, ])
  }, numeric(1))
  val[[length(val) + 1L]] <- data.frame(method = "FPCA", basis = nb, penalty = lam, ridge = rg,
                                        val_mse = sum(fold_w * e))
}
fae_fold <- lapply(folds, function(f) do.call(fae, c(list(X = X[years <= f$cut, ]), fae_cfg)))
for (rg in ridges) {
  e <- vapply(seq_along(folds), function(i) {
    mse(fae_fc(fae_fold[[i]], length(folds[[i]]$fut), rg), X[years %in% folds[[i]]$fut, ])
  }, numeric(1))
  val[[length(val) + 1L]] <- data.frame(method = "FAE", basis = 22, penalty = 0.008, ridge = rg,
                                        val_mse = sum(fold_w * e))
}
val <- do.call(rbind, val)
val <- val[order(val$method, val$val_mse), ]
utils::write.csv(val, file.path(out, "fertility_validation.csv"), row.names = FALSE)
best_fpca <- val[val$method == "FPCA", ][1L, ]
best_fae <- val[val$method == "FAE", ][1L, ]

# ---- final fits on 1933-2018, forecasts for 2019-2023 -----------------------------
h <- nrow(X_test)
fp_sel <- fpca_fc(X_train, h, best_fpca$basis, best_fpca$penalty, best_fpca$ridge)
fit <- do.call(fae, c(list(X = X_train), fae_cfg))
fa_sel <- fae_fc(fit, h, best_fae$ridge)
# the settings stated in the paper (22 basis functions, penalty 0.01, ridge 0.05)
fp_paper <- fpca_fc(X_train, h, 22, 0.01, 0.05)
fa_paper <- fae_fc(fit, h, 0.05)
vt <- mean((X_test - mean(X_test))^2)
res <- data.frame(
  method = c("FPCA + VAR(1)", "FAE + VAR(1)", "FPCA + VAR(1)", "FAE + VAR(1)"),
  settings = c(sprintf("validated: basis %d, penalty %g, ridge %g", best_fpca$basis, best_fpca$penalty, best_fpca$ridge),
               sprintf("validated: ridge %g", best_fae$ridge),
               "paper: basis 22, penalty 0.01, ridge 0.05", "paper: ridge 0.05"),
  MSE = c(mse(fp_sel, X_test), mse(fa_sel, X_test), mse(fp_paper, X_test), mse(fa_paper, X_test)),
  relMSE = c(rel_mse(fp_sel, X_test), rel_mse(fa_sel, X_test), rel_mse(fp_paper, X_test),
             rel_mse(fa_paper, X_test)),
  paper_MSE = c(6.604e-05, 8.99e-06, 6.604e-05, 8.99e-06),
  paper_relMSE = c(0.044822, 0.006101, 0.044822, 0.006101))
# FAE from the PyTorch seed-2026 initial weights (same data, settings and ridge)
init_file <- file.path(here, "fertility_torch_init_seed2026.csv")
if (file.exists(init_file)) {
  th0 <- scan(init_file, quiet = TRUE)
  fit_t <- do.call(fae, c(list(X = X_train), utils::modifyList(fae_cfg, list(init = th0))))
  fa_t <- fae_fc(fit_t, h, best_fae$ridge)
  res <- rbind(res, data.frame(method = "FAE + VAR(1)",
    settings = sprintf("validated ridge %g; initial weights of PyTorch seed 2026", best_fae$ridge),
    MSE = mse(fa_t, X_test), relMSE = rel_mse(fa_t, X_test), paper_MSE = 8.99e-06,
    paper_relMSE = 0.006101))
}
# seed sensitivity of the FAE forecast
seeds <- 2001:2019
sens <- data.frame(seed = c(2026, seeds), relMSE = NA_real_, MSE = NA_real_)
for (i in seq_len(nrow(sens))) {
  f <- if (sens$seed[i] == 2026) fit else do.call(fae, c(list(X = X_train), utils::modifyList(fae_cfg, list(seed = sens$seed[i]))))
  p <- fae_fc(f, h, best_fae$ridge)
  sens$MSE[i] <- mse(p, X_test)
  sens$relMSE[i] <- rel_mse(p, X_test)
}
utils::write.csv(sens, file.path(out, "fertility_fae_seeds.csv"), row.names = FALSE)
res <- rbind(res, data.frame(method = "FAE + VAR(1)",
  settings = sprintf("median over %d R seeds (range %.4f-%.4f)", nrow(sens), min(sens$relMSE), max(sens$relMSE)),
  MSE = stats::median(sens$MSE), relMSE = stats::median(sens$relMSE), paper_MSE = 8.99e-06,
  paper_relMSE = 0.006101))
res$reduction_vs_FPCA_pct <- ifelse(res$method == "FAE + VAR(1)", 100 * (1 - res$MSE / res$MSE[1]), NA_real_)
utils::write.csv(res, file.path(out, "fertility_results.csv"), row.names = FALSE)

fc <- expand.grid(age = ages, year = years[test])
fc$observed <- as.vector(t(X_test))
fc$FPCA <- as.vector(t(fp_sel))
fc$FAE <- as.vector(t(fa_sel))
utils::write.csv(fc[c("year", "age", "observed", "FPCA", "FAE")],
                 file.path(out, "fertility_forecasts.csv"), row.names = FALSE)

grDevices::pdf(file.path(out, "fertility_forecasts.pdf"), width = 14, height = 3.6)
op <- graphics::par(mfrow = c(1, h), mar = c(4, 4, 2.5, 0.5))
for (i in seq_len(h)) {
  graphics::plot(ages, X_test[i, ], pch = 16, cex = 0.5, col = "#004488", xlab = "Age",
                 ylab = if (i == 1) "Fertility rate" else "", main = years[test][i],
                 ylim = range(X_test, fp_sel, fa_sel))
  graphics::lines(ages, fp_sel[i, ], col = "#DDAA33", lty = 2, lwd = 2)
  graphics::lines(ages, fa_sel[i, ], col = "#BB5566", lwd = 2)
  if (i == 1) graphics::legend("topright", c("Observed", "FPCA + VAR(1)", "FAE + VAR(1)"),
                               col = c("#004488", "#DDAA33", "#BB5566"), pch = c(16, NA, NA),
                               lty = c(NA, 2, 1), bty = "n", cex = 0.8)
}
graphics::par(op)
grDevices::dev.off()

print(res, row.names = FALSE, digits = 4)
message(sprintf("FAE final fit: %.1f s; total %.1f s", fit$time[["total"]],
                proc.time()[["elapsed"]] - t_start))
