# Simulation benchmarks of the paper (ports of sim_core.py) ------------------

.latent_A <- function(d, latent_rho = 0) {
  A <- matrix(c(0.60, 0.05, 0.00, 0.00, 0.00,
                0.00, 0.72, 0.06, 0.00, 0.00,
                0.00, 0.00, 0.66, 0.05, 0.00,
                0.00, 0.00, 0.00, 0.68, 0.06,
                0.03, 0.00, 0.00, 0.00, 0.62), 5L, 5L, byrow = TRUE)[seq_len(d), seq_len(d), drop = FALSE]
  if (latent_rho > 0) diag(A) <- latent_rho
  A
}

# One step of the nonlinear latent process for a matrix of states `Z`
# (one path per row, 5 columns); `t` is the 0-based time index of the new
# state and `N` the series length (drift uses tau = t / (N - 1)).
.latent_step <- function(Z, t, A, Eps, N, nonlin_scale, drift_coef, clip_value) {
  tau <- t / max(N - 1, 1)
  drift <- c(-0.25 * (tau - 0.5), 1.1 * (tau - 0.5), 0.25 * sin(2 * pi * tau),
             0.2 * sin(pi * tau), 0.15 * cos(2 * pi * tau))
  z1 <- Z[, 1]; z2 <- Z[, 2]; z3 <- Z[, 3]; z4 <- Z[, 4]; z5 <- Z[, 5]
  G <- cbind(0.10 * tanh(z2) - 0.04 * tanh(0.8 * z1 * z2),
             0.18 * tanh(z3) + 0.04 * tanh(z1^2),
             -0.10 * tanh(z1) + 0.08 * tanh(0.8 * z4),
             0.08 * sin(pmin(pmax(z2, -3), 3)) + 0.04 * tanh(0.6 * z3 * z4),
             0.06 * tanh(0.8 * z5) + 0.03 * tanh(0.6 * z2 * z3))
  out <- tcrossprod(Z, A) + nonlin_scale * G + rep(drift_coef * drift, each = nrow(Z)) + Eps
  pmin(pmax(out, -clip_value), clip_value)
}

#' Trend path of the nonlinear benchmark
#'
#' \code{"det"}: the linear trend \eqn{2(t-1)/(N-1) - 1};
#' \code{"ar1"}: a stationary AR(1) path \eqn{\xi_t = \rho\xi_{t-1} + e_t}
#' with marginal SD \code{trend_sd}; \code{"det+ar1"}: their sum (the
#' paper's design). The AR(1) part uses its own random stream
#' (\code{seed + 555}), as in the Python code.
#'
#' @param N Series length.
#' @param mode \code{"det"}, \code{"ar1"} or \code{"det+ar1"}.
#' @param rho,sd AR(1) coefficient and marginal standard deviation.
#' @param seed Seed of the data set.
#' @return Numeric vector of length \code{N}.
#' @examples
#' plot(sim_trend_path(500, seed = 1), type = "l")
#' @export
sim_trend_path <- function(N, mode = c("det+ar1", "det", "ar1"), rho = 0.99, sd = 0.4,
                           seed = 1) {
  tp <- .trend_parts(N, match.arg(mode), rho, sd, seed)
  tp$det + tp$ar
}

.trend_parts <- function(N, mode, rho, sd, seed) {
  det <- if (mode %in% c("det", "det+ar1")) seq(-1, 1, length.out = N) else numeric(N)
  ar <- if (mode %in% c("ar1", "det+ar1")) {
    .with_seed(as.integer(seed) + 555L, {
      tr <- numeric(N)
      tr[1L] <- sd * stats::rnorm(1L)
      e <- sd * sqrt(1 - rho^2) * stats::rnorm(N)
      if (N > 1L) for (t in 2:N) tr[t] <- rho * tr[t - 1L] + e[t]
      tr
    })
  } else numeric(N)
  list(det = det, ar = ar)
}

.sig <- function(x) 1 / (1 + exp(-x))

# Nonlinear amplitude-phase decoder: latent matrix Z (n x 5), trend tr (n).
.decoder_nonlinear <- function(Z, J, tr, shift_scale, dilation_scale, warp_scale,
                               peak_width, shoulder_width, tail_strength,
                               trend_scale, latent_gain) {
  N <- nrow(Z)
  u <- seq(0, 1, length.out = J)
  tr <- trend_scale * tr
  Z <- latent_gain * Z
  z1 <- Z[, 1] - 0.2 * tr
  z2 <- Z[, 2] + 1.0 * tr
  z3 <- Z[, 3]; z4 <- Z[, 4]; z5 <- Z[, 5]
  amp <- 0.07 + 0.07 * .sig(z1 - 0.6 * z2)
  sh_amp <- 0.16 * .sig(1.1 * z4 + 0.5 * z5)
  tail_amp <- tail_strength * .sig(1.1 * z5 + 0.5 * z4)
  shift <- shift_scale * tanh(1.4 * z2 - 0.7 * z3 + 0.3 * z1 * z4)
  dil <- 1 + dilation_scale * tanh(1.1 * z3 + 0.3 * z5)
  bump <- exp(-0.5 * ((u - 0.48) / 0.16)^2) * sin(pi * (u - 0.15))
  lw <- outer(warp_scale * tanh(1.3 * z4 - 0.6 * z2 + 0.2 * z1 * z5), bump)
  U <- matrix(u, N, J, byrow = TRUE)
  us <- 0.5 + (U - shift + lw - 0.5) / dil
  us <- pmin(pmax(us, -0.2), 1.2)
  main <- exp(-0.5 * ((us - 0.38) / peak_width)^2)
  shoulder <- exp(-0.5 * ((us - 0.58) / shoulder_width)^2)
  tail <- .sig((us - 0.62) / 0.04) * exp(-pmax(us - 0.62, 0) / 0.13)
  X <- amp * main + (sh_amp * amp) * shoulder + tail_amp * tail
  pmax(X, 0)
}

#' Nonlinear amplitude--phase simulation benchmark
#'
#' Port of the nonlinear benchmark of the paper (Appendix; \code{simulate()}
#' with \code{map_mode = "nonlinear"} in the Python code). A 5-dimensional
#' latent process
#' \eqn{h_t = clip_{[-c, c]}(A h_{t-1} + g(h_{t-1}) + 0.05 d_t + \varepsilon_t)}
#' drives three templates (main peak, shoulder, tail) through nonlinear
#' amplitude coefficients and a warping function with shift, dilation and
#' local deformation; a trend \eqn{\tau_t} (deterministic + AR(1)) enters the
#' amplitude and shift. Gaussian measurement noise with SD \code{noise_sd} is
#' added on the grid.
#'
#' The structural defaults are the paper's design (\code{shift_scale = 0.5},
#' \code{peak_width = 0.10}, trend \code{"det+ar1"} with \eqn{\rho = 0.99} and
#' SD 0.4, \eqn{\sigma_h = 0.028}). The default measurement noise is the
#' revised design, \eqn{\sigma_\eta = 0.010 \approx 0.30 \times 0.0334}, where
#' 0.0334 is the median clean-curve SD over 1,000 replications (see
#' \code{\link{sim_noise_sd}}); the earlier draft of the paper used 0.0017. Random numbers come from R's generator
#' with separate streams for the latent process (\code{seed}), the trend
#' (\code{seed + 555}) and the noise (\code{seed + 999}); the data are
#' therefore distributionally, not bit-wise, identical to the Python
#' generator.
#'
#' @param N Number of curves.
#' @param J Number of grid points.
#' @param seed Integer seed.
#' @param noise_sd Measurement-noise SD \eqn{\sigma_\eta} (absolute).
#' @param sigma_h Latent innovation SD \eqn{\sigma_h}.
#' @param d Latent dimension (the nonlinear map uses all five coordinates, so
#'   only \code{d = 5} is supported).
#' @param shift_scale,dilation_scale,warp_scale Phase-variation scales.
#' @param peak_width,shoulder_width Template widths.
#' @param tail_strength Amplitude scale of the tail template.
#' @param trend_mode,trend_rho,trend_sd,trend_scale Trend settings, see
#'   \code{\link{sim_trend_path}}.
#' @param clip_value Clipping bound of the latent process.
#' @param latent_rho If positive, replaces the diagonal of \eqn{A}.
#' @param nonlin_scale Scale of the nonlinear term \eqn{g}.
#' @param drift_coef Scale of the deterministic drift \eqn{d_t}.
#' @param latent_gain Multiplier applied to the latent state in the decoder.
#' @param age_range The returned grid is
#'   \code{seq(age_range[1], age_range[2], length.out = J)} (the Python code
#'   labels the grid with ages 15--49; the curves themselves are defined on
#'   [0, 1]).
#' @return A list with \code{grid}, \code{X} (noisy curves, \code{N x J}),
#'   \code{X_clean}, \code{latent} (\code{N x 5}), \code{trend} and its
#'   components \code{trend_det}, \code{trend_ar}, the transition matrix
#'   \code{A} and \code{params} (all generator arguments, used by
#'   \code{\link{sim_oracle_forecast}}).
#' @examples
#' sim <- sim_nonlinear(N = 100, seed = 1)
#' matplot(sim$grid, t(sim$X_clean[1:20, ]), type = "l", lty = 1)
#' @export
sim_nonlinear <- function(N = 500, J = 100, seed = 1, noise_sd = 0.010, sigma_h = 0.028,
                          d = 5, shift_scale = 0.5, dilation_scale = 0.18,
                          warp_scale = 0.08, peak_width = 0.10, shoulder_width = 0.12,
                          tail_strength = 0.012, trend_mode = "det+ar1", trend_rho = 0.99,
                          trend_sd = 0.4, trend_scale = 1, clip_value = 2, latent_rho = 0,
                          nonlin_scale = 1, drift_coef = 0.05, latent_gain = 1,
                          age_range = c(15, 49)) {
  if (d != 5) stop("The nonlinear benchmark requires d = 5.", call. = FALSE)
  trend_mode <- match.arg(trend_mode, c("det+ar1", "det", "ar1"))
  params <- as.list(environment())
  N <- as.integer(N); J <- as.integer(J); seed <- as.integer(seed)
  A <- .latent_A(d, latent_rho)
  Z <- .with_seed(seed, {
    Z <- matrix(0, N, d)
    Z[1L, ] <- sigma_h * stats::rnorm(d)
    if (N > 1L) for (t in 2:N) {
      eps <- matrix(sigma_h * stats::rnorm(d), 1L)
      Z[t, ] <- .latent_step(Z[t - 1L, , drop = FALSE], t - 1L, A, eps, N, nonlin_scale,
                             drift_coef, clip_value)
    }
    Z
  })
  tp <- .trend_parts(N, trend_mode, trend_rho, trend_sd, seed)
  tr <- tp$det + tp$ar
  Xc <- .decoder_nonlinear(Z, J, tr, shift_scale, dilation_scale, warp_scale, peak_width,
                           shoulder_width, tail_strength, trend_scale, latent_gain)
  noise <- .with_seed(seed + 999L, stats::rnorm(N * J))
  Xn <- Xc + noise_sd * matrix(noise, N, J)
  params$type <- "nonlinear"
  list(grid = seq(age_range[1], age_range[2], length.out = J), X = Xn, X_clean = Xc,
       latent = Z, trend = tr, trend_det = tp$det, trend_ar = tp$ar, A = A, params = params)
}

#' Linear low-rank simulation benchmark
#'
#' Port of the linear benchmark of the paper (\code{_linear_benchmark()} in
#' the Python code). A stable VAR(1) latent process
#' \eqn{h_t = A h_{t-1} + \varepsilon_t} with \eqn{A_{ij} \sim N(0, a\_sd^2)}
#' rescaled to spectral radius \code{target_rho} (exactly when
#' \code{exact_rho = TRUE}, otherwise only if it exceeds it) is simulated
#' with \code{burnin} discarded initial steps; the clean curves are
#' \eqn{x_t = \Phi W_2' W_1' h_t} with Gaussian weights \eqn{W_1}
#' (\code{d x hidden}), \eqn{W_2} (\code{hidden x n_basis}) of SD
#' \code{weight_sd} and \code{n_basis} cubic B-splines \eqn{\Phi}, plus
#' Gaussian measurement noise. Streams: \code{seed} (\eqn{A}, latent path),
#' \code{seed + 7} (weights), \code{seed + 999} (noise). The default noise is
#' the revised design, \eqn{\sigma_\eta = 0.14 \approx 0.30 \times 0.464}
#' (median clean-curve SD over 1,000 replications); the earlier draft of the
#' paper used 0.0275.
#'
#' @param N Number of curves.
#' @param J Number of grid points on [0, 1].
#' @param seed Integer seed.
#' @param noise_sd Measurement-noise SD (absolute).
#' @param sigma_h Latent innovation SD.
#' @param d Latent dimension.
#' @param target_rho Target spectral radius of \eqn{A}.
#' @param exact_rho Logical; always rescale to \code{target_rho}.
#' @param burnin Number of discarded initial steps.
#' @param n_basis Number of cubic B-splines of the curve map.
#' @param weight_sd SD of the map weights.
#' @param hidden Inner dimension of the linear map.
#' @param a_sd SD of the entries of \eqn{A} before rescaling.
#' @return A list with \code{grid}, \code{X}, \code{X_clean}, \code{latent},
#'   \code{A}, the map \code{W1}, \code{W2}, \code{basis} and \code{params}.
#' @examples
#' sim <- sim_linear(N = 100, seed = 1)
#' max(Mod(eigen(sim$A)$values))
#' @export
sim_linear <- function(N = 500, J = 100, seed = 1, noise_sd = 0.14, sigma_h = 0.028,
                       d = 5, target_rho = 0.98, exact_rho = TRUE, burnin = 300,
                       n_basis = 12, weight_sd = 0.8, hidden = 20, a_sd = 0.15) {
  params <- as.list(environment())
  N <- as.integer(N); J <- as.integer(J); seed <- as.integer(seed); d <- as.integer(d)
  sim <- .with_seed(seed, {
    A <- matrix(stats::rnorm(d * d), d, d, byrow = TRUE) * a_sd
    rho <- max(Mod(eigen(A, only.values = TRUE)$values))
    if ((exact_rho || rho > target_rho) && rho > 1e-12) A <- A * (target_rho / rho)
    Tb <- N + as.integer(burnin)
    Z <- matrix(0, Tb, d)
    Z[1L, ] <- sigma_h * stats::rnorm(d)
    if (Tb > 1L) for (t in 2:Tb) Z[t, ] <- drop(A %*% Z[t - 1L, ]) + sigma_h * stats::rnorm(d)
    list(A = A, Z = Z[(as.integer(burnin) + 1L):Tb, , drop = FALSE])
  })
  W <- .with_seed(seed + 7L, {
    W1 <- matrix(stats::rnorm(d * hidden), d, hidden, byrow = TRUE) * weight_sd
    W2 <- matrix(stats::rnorm(hidden * n_basis), hidden, n_basis, byrow = TRUE) * weight_sd
    list(W1 = W1, W2 = W2)
  })
  Bg <- bspline_basis(n_basis, J)
  Xc <- sim$Z %*% W$W1 %*% W$W2 %*% t(Bg)
  noise <- .with_seed(seed + 999L, stats::rnorm(N * J))
  Xn <- Xc + noise_sd * matrix(noise, N, J)
  params$type <- "linear"
  list(grid = seq(0, 1, length.out = J), X = Xn, X_clean = Xc, latent = sim$Z, A = sim$A,
       W1 = W$W1, W2 = W$W2, basis = Bg, params = params)
}

#' Oracle forecasts for the simulation benchmarks
#'
#' Conditional-mean forecasts of the noise-free curves given the true state
#' of the data-generating process at the forecast origin (the last training
#' time \code{origin}):
#' \itemize{
#'   \item linear benchmark: exact, \eqn{E(x_{T+l} \mid h_T) =
#'     \Phi W_2' W_1' A^l h_T};
#'   \item nonlinear benchmark: Monte Carlo average over \code{n_mc} paths
#'     that start from the true latent state \eqn{h_T} and the true AR(1)
#'     trend state \eqn{\xi_T}, propagate the latent recursion (innovations,
#'     drift, nonlinearity and clipping) and the AR(1) trend fluctuation (the
#'     deterministic linear trend is known), and decode every path.
#' }
#'
#' @param sim Output of \code{\link{sim_linear}} or \code{\link{sim_nonlinear}}.
#' @param L Forecast horizon.
#' @param origin Index of the forecast origin (default \code{nrow(sim$X) - L}).
#' @param n_mc Number of Monte Carlo paths (nonlinear benchmark).
#' @param seed Seed of the Monte Carlo stream.
#' @return An \code{L x J} matrix of oracle forecasts.
#' @examples
#' s <- sim_nonlinear(N = 200, J = 40, seed = 1)
#' o <- sim_oracle_forecast(s, L = 5, n_mc = 200)
#' rel_mse(o, s$X_clean[196:200, ])
#' @export
sim_oracle_forecast <- function(sim, L = 5, origin = nrow(sim$X) - L, n_mc = 2000, seed = 1) {
  pr <- sim$params
  if (identical(pr$type, "linear")) {
    h <- sim$latent[origin, ]
    H <- t(vapply(seq_len(L), function(l) {
      for (i in seq_len(l)) h <- drop(sim$A %*% h)
      h
    }, numeric(ncol(sim$latent))))
    return(H %*% sim$W1 %*% sim$W2 %*% t(sim$basis))
  }
  N <- nrow(sim$X)
  J <- ncol(sim$X)
  .with_seed(seed, {
    Z <- matrix(sim$latent[origin, ], n_mc, ncol(sim$latent), byrow = TRUE)
    ar <- rep(sim$trend_ar[origin], n_mc)
    use_ar <- pr$trend_mode %in% c("ar1", "det+ar1")
    out <- matrix(0, L, J)
    for (l in seq_len(L)) {
      r <- origin + l                                   # 1-based row of the new state
      Eps <- matrix(pr$sigma_h * stats::rnorm(n_mc * 5L), n_mc, 5L)
      Z <- .latent_step(Z, r - 1L, sim$A, Eps, N, pr$nonlin_scale, pr$drift_coef, pr$clip_value)
      if (use_ar) ar <- pr$trend_rho * ar + pr$trend_sd * sqrt(1 - pr$trend_rho^2) * stats::rnorm(n_mc)
      det <- if (pr$trend_mode %in% c("det", "det+ar1")) -1 + (r - 1) * (2 / (N - 1)) else 0
      tr <- det + if (use_ar) ar else 0
      Xp <- .decoder_nonlinear(Z, J, tr, pr$shift_scale, pr$dilation_scale, pr$warp_scale,
                               pr$peak_width, pr$shoulder_width, pr$tail_strength,
                               pr$trend_scale, pr$latent_gain)
      out[l, ] <- colMeans(Xp)
    }
    out
  })
}

#' Measurement-noise SD as a multiple of the clean-curve SD
#'
#' Computes \eqn{c \times} a summary (default: the median over seeds) of the
#' clean-curve SD (population SD over all entries of the noise-free curves)
#' of a benchmark. The revised simulation design uses \eqn{c = 0.30} with the
#' medians over 1,000 replications of the generators (about 0.464 linear and
#' 0.0334 nonlinear), rounded to \eqn{\sigma_\eta = 0.14} and 0.010.
#'
#' @param scenario \code{"nonlinear"} or \code{"linear"}.
#' @param ratio Multiplier \eqn{c}.
#' @param seeds Seeds of the generated data sets.
#' @param stat Summary over seeds (default \code{stats::median}).
#' @param ... Further generator arguments (e.g. \code{N}, \code{J}).
#' @return The noise SD, with attribute \code{clean_sd} (per-seed SDs).
#' @examples
#' sim_noise_sd("nonlinear", seeds = 1:3, N = 200)
#' @export
sim_noise_sd <- function(scenario = c("nonlinear", "linear"), ratio = 0.30,
                         seeds = 40001:40020, stat = stats::median, ...) {
  scenario <- match.arg(scenario)
  gen <- if (scenario == "nonlinear") sim_nonlinear else sim_linear
  sds <- vapply(seeds, function(s) .sd_pop(gen(seed = s, noise_sd = 0, ...)$X_clean), numeric(1))
  structure(ratio * stat(sds), clean_sd = sds)
}
