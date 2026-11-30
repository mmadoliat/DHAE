#!/usr/bin/env Rscript
# Metro Interstate Traffic Volume (Section 3.2): HAE + VAR versus HPCA + VAR.
# R port of the paper's notebook "Metro Interstate Traffic: HAE+VAR vs HPCA+VAR".
#
#   Rscript metro.R [--out=<dir>] [--seeds=1:10] [--workers=10]
#
# Data: 1,214 complete days; 24-hour log(1 + volume) curves standardised per
# hour and 49 nonfunctional variables standardised per column, both with the
# 1,207 pre-forecast days; the last 7 days (2018-09-24 ... 2018-09-30) are held
# out (DHAE::metro_traffic()).
# HAE (notebook settings): 16 cubic B-spline features on the hourly grid
#   (trapezoidal weights on [0, 1]), LayerNorm on the features and on the
#   concatenated 65-dimensional input, encoder 65-128-128-5 and decoder
#   5-128-128-65 with LayerNorm + GELU hidden layers and linear outputs,
#   PyTorch default initialisation, seed 776;
#   loss MSE_F + 0.70 MSE_N + 2e-4 x (squared second differences of the 16
#   output coefficients) + 1.5e-3 x (squared second differences of consecutive
#   latent vectors within a batch);
#   AdamW (lr 6.5e-4, weight decay 2.5e-5), gradient-norm clipping at 5,
#   chronological (unshuffled) batches of 16, up to 900 epochs;
#   validation on the last round(0.15 x 1207) = 181 pre-forecast days, score
#   MSE_F + MSE_N, checkpoints from epoch 50, patience 180 epochs, the best
#   checkpoint is kept (no refit).
# Latent dynamics: VAR with intercept on standardised latent scores, order by
#   AIC up to 21 (statsmodels conventions, DHAE::var_select()).
# HPCA: PCA of the concatenated standardised curves and variables, K = 5, same
#   VAR procedure (DHAE::hpca_forecast()).
# MSEs are on the standardised scales, as in Table 3 of the paper.
# Outputs (in <out>, default ../results/realdata): metro_table.csv,
# metro_weather29.csv, metro_details.csv, metro_hae_seeds.csv (if --seeds),
# metro_forecasts.csv, metro_hae_vs_hpca.pdf.

suppressPackageStartupMessages(library(DHAE))
args <- commandArgs(TRUE)
arg <- function(key, default = NULL) {
  hit <- grep(paste0("^--", key, "="), args, value = TRUE)
  if (length(hit)) sub(paste0("^--", key, "="), "", hit[1L]) else default
}
here <- local({
  a <- commandArgs(FALSE); f <- sub("^--file=", "", a[grep("^--file=", a)])
  if (length(f)) dirname(normalizePath(f[1L])) else getwd()
})
out <- arg("out", file.path(here, "..", "results", "realdata"))
dir.create(out, recursive = TRUE, showWarnings = FALSE)
t_start <- proc.time()[["elapsed"]]

m <- metro_traffic(horizon = 7)
tr <- !m$test
x_tr <- m$x[tr, ]; y_tr <- m$y[tr, ]
x_te <- m$x[m$test, ]; y_te <- m$y[m$test, ]
L <- sum(m$test)
n <- nrow(x_tr)
grid01 <- (0:23) / 23
mse <- function(a, b) mean((a - b)^2)

hae_args <- list(K = 5, grid = grid01, n_basis = 16, degree = 3, hidden = c(128, 128),
                 activation = "gelu", layer_norm = TRUE, feature_norm = TRUE, input_norm = TRUE,
                 bias = TRUE, lambda = 2e-4, gamma = 0.70, latent_lambda = 1.5e-3,
                 standardize = "none", center = FALSE, standardize_y = FALSE, epochs = 900,
                 batch_size = 16, shuffle = FALSE, optimizer = "adamw", lr = 6.5e-4,
                 weight_decay = 2.5e-5, clip_norm = 5, init = "torch",
                 n_train = n - round(0.15 * n), eval_every = 1, patience = 180, min_epoch = 50,
                 min_delta = 1e-7, val_gamma = 1, refit = FALSE)

run_hae <- function(seed) {
  fit <- do.call(hae, c(list(X = x_tr, Y = y_tr, seed = seed), hae_args))
  fc <- hae_forecast(fit, h = L, p = "aic", max_lag = 21, standardize = TRUE, ridge = 0)
  list(fit = fit, fc = fc,
       row = data.frame(seed = seed, best_epoch = fit$best_epoch, var_order = fc$var$p,
                        recon_F = mse(fit$fitted, x_tr), recon_N = mse(fit$fitted_y, y_tr),
                        fore_F = mse(fc$X, x_te), fore_N = mse(fc$Y, y_te),
                        time_s = fit$time[["total"]]))
}

# ---- HAE (seed 776, the notebook's seed) and HPCA -----------------------------------
main <- run_hae(776)
hp <- hpca_forecast(x_tr, y_tr, K = 5, h = L, p = "aic", max_lag = 21, standardize = FALSE,
                    standardize_scores = TRUE)
hp_row <- data.frame(recon_F = mse(hp$X_recon, x_tr), recon_N = mse(hp$Y_recon, y_tr),
                     fore_F = mse(hp$X_forecast, x_te), fore_N = mse(hp$Y_forecast, y_te))
mk <- function(h, a) c(h, a, 100 * (h - a) / h)
tab <- data.frame(
  component = c("Functional", "Nonfunctional", "Hybrid"),
  recon_HPCA = c(hp_row$recon_F, hp_row$recon_N, hp_row$recon_F + hp_row$recon_N),
  recon_HAE = c(main$row$recon_F, main$row$recon_N, main$row$recon_F + main$row$recon_N),
  fore_HPCA = c(hp_row$fore_F, hp_row$fore_N, hp_row$fore_F + hp_row$fore_N),
  fore_HAE = c(main$row$fore_F, main$row$fore_N, main$row$fore_F + main$row$fore_N),
  paper_recon_HPCA = c(0.1920, 0.6085, 0.8004), paper_recon_HAE = c(0.0664, 0.0735, 0.1399),
  paper_fore_HPCA = c(0.4479, 0.4086, 0.8565), paper_fore_HAE = c(0.2831, 0.3422, 0.6253))
tab$recon_reduction_pct <- 100 * (1 - tab$recon_HAE / tab$recon_HPCA)
tab$fore_reduction_pct <- 100 * (1 - tab$fore_HAE / tab$fore_HPCA)
utils::write.csv(tab, file.path(out, "metro_table.csv"), row.names = FALSE)

# ---- weather-only variables (29 of the 49) ------------------------------------------
wcols <- c(paste(rep(c("temp", "rain_1h", "snow_1h", "clouds_all"), each = 4),
                 c("mean", "min", "max", "std"), sep = "_"),
           "temp_range", "clouds_range", "rain_any", "snow_any",
           paste0("weather_", c("Clear", "Clouds", "Rain", "Mist", "Snow", "Drizzle", "Haze", "Fog", "Thunderstorm")))
wi <- match(wcols, colnames(m$y_raw))
per_var <- function(a, b) colMeans((a[, wi, drop = FALSE] - b[, wi, drop = FALSE])^2)
wv <- data.frame(variable = wcols,
                 HAE_recon = per_var(main$fit$fitted_y, y_tr), HPCA_recon = per_var(hp$Y_recon, y_tr),
                 HAE_fore = per_var(main$fc$Y, y_te), HPCA_fore = per_var(hp$Y_forecast, y_te))
utils::write.csv(wv, file.path(out, "metro_weather29.csv"), row.names = FALSE)
w29 <- data.frame(quantity = c("mean over the 29 weather variables", "contribution to the 49-variable MSE (sum / 49)"),
                  HPCA_recon = c(mean(wv$HPCA_recon), sum(wv$HPCA_recon) / 49),
                  HAE_recon = c(mean(wv$HAE_recon), sum(wv$HAE_recon) / 49),
                  HPCA_fore = c(mean(wv$HPCA_fore), sum(wv$HPCA_fore) / 49),
                  HAE_fore = c(mean(wv$HAE_fore), sum(wv$HAE_fore) / 49))

details <- rbind(
  data.frame(item = "complete days / pre-forecast / test", value = sprintf("%d / %d / %d", nrow(m$counts), n, L)),
  data.frame(item = "test dates", value = paste(format(range(m$dates[m$test])), collapse = " to ")),
  data.frame(item = "nonfunctional variables", value = as.character(ncol(m$y_raw))),
  data.frame(item = "HAE best epoch (validation checkpoint)", value = as.character(main$row$best_epoch)),
  data.frame(item = "HAE VAR order (AIC)", value = sprintf("%d (paper: 7)", main$row$var_order)),
  data.frame(item = "HPCA VAR order (AIC)", value = as.character(hp$var$p)),
  data.frame(item = "HPCA explained variance (K = 5)", value = sprintf("%.4f", hp$explained)),
  data.frame(item = "HAE training time (s)", value = sprintf("%.1f", main$row$time_s)),
  data.frame(item = "weather-29 HPCA / HAE recon (paper 0.2738 / 0.0514)",
             value = sprintf("mean %.4f / %.4f; sum/49 %.4f / %.4f", w29$HPCA_recon[1], w29$HAE_recon[1],
                             w29$HPCA_recon[2], w29$HAE_recon[2])),
  data.frame(item = "weather-29 HPCA / HAE forecast (paper 0.2784 / 0.2679)",
             value = sprintf("mean %.4f / %.4f; sum/49 %.4f / %.4f", w29$HPCA_fore[1], w29$HAE_fore[1],
                             w29$HPCA_fore[2], w29$HAE_fore[2])))
utils::write.csv(details, file.path(out, "metro_details.csv"), row.names = FALSE)

# ---- forecasts (counts) and figure ---------------------------------------------------
to_counts <- function(xs) pmax(expm1(sweep(sweep(xs, 2, m$x_scale, "*"), 2, m$x_center, "+")), 0)
obs <- m$counts[m$test, ]
fc_hae <- to_counts(main$fc$X); fc_hp <- to_counts(hp$X_forecast)
fcd <- data.frame(date = rep(format(m$dates[m$test]), each = 24), hour = rep(0:23, L),
                  observed = as.vector(t(obs)), HAE = as.vector(t(fc_hae)), HPCA = as.vector(t(fc_hp)))
utils::write.csv(fcd, file.path(out, "metro_forecasts.csv"), row.names = FALSE)
grDevices::pdf(file.path(out, "metro_hae_vs_hpca.pdf"), width = 14, height = 6)
op <- graphics::par(mfrow = c(2, 4), mar = c(4, 4, 2.5, 0.5))
for (i in seq_len(L)) {
  graphics::plot(0:23, obs[i, ], pch = 16, cex = 0.6, col = "#004488", ylim = range(obs, fc_hae, fc_hp),
                 xlab = "Hour", ylab = if (i %in% c(1, 5)) "Traffic volume" else "",
                 main = format(m$dates[m$test][i], "%a %Y-%m-%d"))
  graphics::lines(0:23, fc_hp[i, ], col = "#DDAA33", lty = 2, lwd = 2)
  graphics::lines(0:23, fc_hae[i, ], col = "#BB5566", lwd = 2)
}
graphics::plot.new()
graphics::legend("center", c("Observed", "HPCA + VAR", "HAE + VAR"), col = c("#004488", "#DDAA33", "#BB5566"),
                 pch = c(16, NA, NA), lty = c(NA, 2, 1), lwd = 2, bty = "n")
graphics::par(op)
grDevices::dev.off()

# ---- optional: HAE seed sensitivity ----------------------------------------------------
seeds <- arg("seeds")
if (!is.null(seeds)) {
  seeds <- eval(parse(text = seeds))
  nw <- as.integer(arg("workers", min(length(seeds), max(1L, parallel::detectCores() - 1L))))
  Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1")
  cl <- parallel::makePSOCKcluster(nw)
  invisible(parallel::clusterEvalQ(cl, suppressPackageStartupMessages(library(DHAE))))
  parallel::clusterExport(cl, c("x_tr", "y_tr", "x_te", "y_te", "L", "hae_args", "run_hae", "mse"))
  rows <- parallel::parLapplyLB(cl, seeds, function(s) run_hae(s)$row)
  parallel::stopCluster(cl)
  sens <- do.call(rbind, c(list(main$row), rows))
  sens$fore_F_reduction_pct <- 100 * (1 - sens$fore_F / hp_row$fore_F)
  sens$fore_N_reduction_pct <- 100 * (1 - sens$fore_N / hp_row$fore_N)
  utils::write.csv(sens, file.path(out, "metro_hae_seeds.csv"), row.names = FALSE)
  print(summary(sens[c("recon_F", "recon_N", "fore_F", "fore_N", "var_order")]))
}

print(tab, digits = 4, row.names = FALSE)
print(details, row.names = FALSE)
message(sprintf("total %.1f s", proc.time()[["elapsed"]] - t_start))
