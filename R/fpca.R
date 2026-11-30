# Linear baselines: FPCA + VAR and hybrid PCA + VAR ---------------------------

#' FPCA + VAR forecasting baseline
#'
#' With the defaults this is the FPCA pipeline of the paper's simulation
#' study (\code{fpca_B()} in the Python code): the curves are projected by
#' least squares onto \code{n_basis} cubic B-splines, centred by the mean of
#' the smoothed curves, decomposed by a singular value decomposition of the
#' centred curves weighted by the square roots of the trapezoidal weights,
#' the first \code{K} scores are modelled by a ridge VAR(1) (ridge
#' \eqn{10^{-6}}), and reconstructions and forecasts add back the
#' \emph{raw} sample mean curve.
#'
#' The U.S. fertility analysis instead uses \code{smoothing = "penalized"}
#' (weighted penalised least squares with second-difference penalty
#' \code{lambda}), \code{mean_curve = "smoothed"} and a standardised ridge
#' VAR(1).
#'
#' @param X Matrix of training curves (one per row, chronological).
#' @param K Number of principal components.
#' @param n_basis Number of B-spline functions.
#' @param h Forecast horizon.
#' @param grid Observation grid (default \code{seq(0, 1, length.out = J)});
#'   the trapezoidal weights are computed on it.
#' @param degree B-spline degree.
#' @param smoothing \code{"ls"} (ordinary least-squares projection) or
#'   \code{"penalized"} (weighted penalised least squares).
#' @param lambda Second-difference penalty for \code{smoothing = "penalized"}.
#' @param mean_curve Mean added back to reconstructions and forecasts:
#'   \code{"raw"} (sample mean of \code{X}) or \code{"smoothed"}.
#' @param p,ridge,ridge_intercept,max_lag VAR settings, see
#'   \code{\link{var_fit}}.
#' @param standardize_scores Logical; standardise the scores before the VAR.
#' @return A list with \code{recon} (fitted curves), \code{forecast}
#'   (\code{h x J}), \code{scores} (\code{n x K}), \code{harmonics}
#'   (\code{K x J}, unit \eqn{L^2} norm), \code{mean}, \code{var} and
#'   \code{smoothed} (the smoothed curves).
#' @examples
#' sim <- sim_nonlinear(N = 200, seed = 5)
#' fp <- fpca_forecast(sim$X[1:195, ], K = 5, n_basis = 12, h = 5, grid = sim$grid)
#' rel_mse(fp$recon, sim$X_clean[1:195, ])
#' rel_mse(fp$forecast, sim$X_clean[196:200, ])
#' @export
fpca_forecast <- function(X, K, n_basis, h = 1, grid = NULL, degree = 3,
                          smoothing = c("ls", "penalized"), lambda = 0,
                          mean_curve = c("raw", "smoothed"), p = 1, ridge = 1e-6,
                          ridge_intercept = ridge, standardize_scores = FALSE,
                          max_lag = 10) {
  X <- .as_matrix(X, "X")
  smoothing <- match.arg(smoothing)
  mean_curve <- match.arg(mean_curve)
  n <- nrow(X)
  J <- ncol(X)
  if (is.null(grid)) grid <- seq(0, 1, length.out = J)
  w <- trapezoid_weights(grid)
  Phi <- bspline_basis(n_basis, grid, degree)
  if (smoothing == "ls") {
    S <- Phi %*% solve(crossprod(Phi), t(Phi))
    Xs <- tcrossprod(X, S)
  } else {
    D2 <- .d2_matrix(n_basis)
    A <- crossprod(Phi, w * Phi) + lambda * crossprod(D2) + 1e-10 * diag(n_basis)
    C <- t(solve(A, crossprod(Phi, w * t(X))))
    Xs <- tcrossprod(C, Phi)
  }
  mu_raw <- colMeans(X)
  mu_s <- colMeans(Xs)
  Xc <- sweep(Xs, 2L, mu_s)
  sw <- sqrt(w)
  sv <- svd(sweep(Xc, 2L, sw, "*"), nu = 0L, nv = K)
  phi <- t(sv$v[, seq_len(K), drop = FALSE]) / rep(sw, each = K)
  phi <- phi / sqrt(rowSums(phi^2 * rep(w, each = K)))
  H <- sweep(Xc, 2L, w, "*") %*% t(phi)
  colnames(H) <- paste0("PC", seq_len(K))
  mu <- if (mean_curve == "raw") mu_raw else mu_s
  recon <- sweep(H %*% phi, 2L, mu, "+")
  vf <- var_fit(H, p = p, ridge = ridge, ridge_intercept = ridge_intercept,
                standardize = standardize_scores, max_lag = max_lag)
  Hf <- var_forecast(vf, h = h)
  fore <- sweep(Hf %*% phi, 2L, mu, "+")
  list(recon = recon, forecast = fore, scores = H, harmonics = phi, mean = mu,
       var = vf, smoothed = Xs, score_forecast = Hf)
}

#' Hybrid PCA + VAR forecasting baseline (HPCA)
#'
#' The linear counterpart of the \code{\link{hae}} used in the paper: the
#' functional and nonfunctional components are standardised column-wise
#' (means and population SDs of the training sample), concatenated, and
#' analysed by principal component analysis (column-centred SVD). The first
#' \code{K} score series are modelled by a VAR whose order is selected by
#' AIC on standardised scores (as in the paper's Metro code), forecasts are
#' mapped back through the loadings and split into the two components.
#'
#' @param X Matrix of curves (one per row).
#' @param Y Matrix of nonfunctional variables (rows aligned with \code{X}).
#' @param K Number of components.
#' @param h Forecast horizon.
#' @param p VAR order or criterion (default \code{"aic"}), see
#'   \code{\link{var_fit}}.
#' @param max_lag Largest VAR order considered.
#' @param standardize Logical; standardise the columns of \code{X} and
#'   \code{Y} before the PCA (outputs are returned on the original scale; the
#'   standardised versions are returned as well).
#' @param standardize_scores Logical; standardise the scores before the VAR.
#' @param ridge Ridge penalty of the VAR.
#' @return A list with \code{X_recon}, \code{Y_recon}, \code{X_forecast},
#'   \code{Y_forecast} (original scale), the standardised counterparts
#'   (suffix \code{_std}), \code{scores}, \code{loadings},
#'   \code{explained} (proportion of variance) and \code{var}.
#' @examples
#' sim <- sim_nonlinear(N = 150, J = 30, seed = 6)
#' Y <- cbind(rowMeans(sim$X), apply(sim$X, 1, max))
#' hp <- hpca_forecast(sim$X[1:145, ], Y[1:145, ], K = 3, h = 5, max_lag = 4)
#' dim(hp$X_forecast); dim(hp$Y_forecast)
#' @export
hpca_forecast <- function(X, Y, K, h = 1, p = "aic", max_lag = 21, standardize = TRUE,
                          standardize_scores = TRUE, ridge = 0) {
  X <- .as_matrix(X, "X")
  Y <- .as_matrix(Y, "Y")
  if (nrow(X) != nrow(Y)) stop("`X` and `Y` must have the same number of rows.", call. = FALSE)
  J <- ncol(X)
  q <- ncol(Y)
  if (standardize) {
    xc <- colMeans(X); xs <- .col_sd_pop(X, xc)
    yc <- colMeans(Y); ys <- .col_sd_pop(Y, yc)
  } else {
    xc <- rep(0, J); xs <- rep(1, J); yc <- rep(0, q); ys <- rep(1, q)
  }
  Zm <- cbind(sweep(sweep(X, 2L, xc), 2L, xs, "/"), sweep(sweep(Y, 2L, yc), 2L, ys, "/"))
  cm <- colMeans(Zm)
  Zc <- sweep(Zm, 2L, cm)
  sv <- svd(Zc, nu = 0L, nv = K)
  V <- sv$v[, seq_len(K), drop = FALSE]
  S <- Zc %*% V
  colnames(S) <- paste0("PC", seq_len(K))
  rec <- sweep(tcrossprod(S, V), 2L, cm, "+")
  vf <- var_fit(S, p = p, ridge = ridge, standardize = standardize_scores, max_lag = max_lag)
  Sf <- var_forecast(vf, h = h)
  fo <- sweep(tcrossprod(Sf, V), 2L, cm, "+")
  ix <- seq_len(J)
  iy <- J + seq_len(q)
  back <- function(M, c0, s0) sweep(sweep(M, 2L, s0, "*"), 2L, c0, "+")
  list(X_recon = back(rec[, ix, drop = FALSE], xc, xs),
       Y_recon = back(rec[, iy, drop = FALSE], yc, ys),
       X_forecast = back(fo[, ix, drop = FALSE], xc, xs),
       Y_forecast = back(fo[, iy, drop = FALSE], yc, ys),
       X_recon_std = rec[, ix, drop = FALSE], Y_recon_std = rec[, iy, drop = FALSE],
       X_forecast_std = fo[, ix, drop = FALSE], Y_forecast_std = fo[, iy, drop = FALSE],
       scores = S, score_forecast = Sf, loadings = V,
       explained = sum(sv$d[seq_len(K)]^2) / sum(sv$d^2), var = vf,
       center = list(x = xc, y = yc), scale = list(x = xs, y = ys))
}

#' Relative mean squared error
#'
#' \deqn{relMSE = \frac{\frac{1}{|I| J}\sum_{t \in I}\|\hat x_t - x_t\|^2}{
#'   Var(x^{ref})},}{relMSE = mean((xhat - xref)^2) / var(xref),}
#' where the denominator is the empirical (population) variance over all
#' entries of the reference sample, as in equation (3) of the paper.
#'
#' @param xhat Fitted or forecasted values (matrix or vector).
#' @param xref Reference values of the same dimension.
#' @return A single number.
#' @examples
#' x <- matrix(rnorm(20), 4)
#' rel_mse(x + 0.1, x)
#' @export
rel_mse <- function(xhat, xref) {
  xhat <- as.numeric(xhat)
  xref <- as.numeric(xref)
  if (length(xhat) != length(xref)) stop("`xhat` and `xref` differ in size.", call. = FALSE)
  mean((xhat - xref)^2) / max(mean((xref - mean(xref))^2), 1e-300)
}
