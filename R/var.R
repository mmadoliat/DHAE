# Vector autoregression for latent series --------------------------------------

.var_design <- function(Z, p, start = p + 1L) {
  n <- nrow(Z)
  rows <- start:n
  X <- matrix(1, length(rows), 1L)
  if (p > 0L) {
    X <- cbind(X, do.call(cbind, lapply(seq_len(p), function(i) Z[rows - i, , drop = FALSE])))
  }
  list(X = X, Y = Z[rows, , drop = FALSE])
}

.var_solve <- function(X, Y, ridge, ridge_intercept) {
  if (ridge == 0 && ridge_intercept == 0) {
    B <- qr.coef(qr(X), Y)
    B[is.na(B)] <- 0
    B
  } else {
    pen <- c(ridge_intercept, rep(ridge, ncol(X) - 1L))
    solve(crossprod(X) + diag(pen, ncol(X)), crossprod(X, Y))
  }
}

#' Select the order of a VAR model by an information criterion
#'
#' Reproduces \code{statsmodels.tsa.api.VAR.select_order()} with an
#' intercept: every order \eqn{q = 0, \dots, \code{max\_lag}} is fitted by
#' least squares on the same estimation sample (the last
#' \eqn{n - \code{max\_lag}} observations) and
#' \deqn{AIC(q) = \log|\hat\Sigma_q| + 2(qK^2 + K)/n_{obs},}
#' with \eqn{\hat\Sigma_q} the maximum-likelihood residual covariance;
#' BIC, HQIC and FPE are defined as in statsmodels.
#'
#' @param H Numeric matrix (time x variables).
#' @param max_lag Largest order considered.
#' @param standardize Logical; standardise the columns first
#'   (population SD), as the paper's Metro code does.
#' @return A list with \code{selected} (named integer vector of the orders
#'   minimising each criterion) and \code{table} (criteria by order).
#' @examples
#' set.seed(1)
#' H <- matrix(0, 300, 2)
#' for (t in 3:300) H[t, ] <- 0.5 * H[t - 1, ] - 0.3 * H[t - 2, ] + rnorm(2)
#' var_select(H, max_lag = 6)$selected
#' @export
var_select <- function(H, max_lag = 10, standardize = FALSE) {
  H <- .as_matrix(H, "H")
  n <- nrow(H)
  K <- ncol(H)
  max_lag <- as.integer(max_lag)
  if ((n - K - 1L) %/% (1L + K) < max_lag) stop("`max_lag` is too large for the series length.", call. = FALSE)
  Z <- if (standardize) .standardize_cols(H)$Z else H
  nobs <- n - max_lag
  tab <- data.frame(lag = 0:max_lag, aic = NA_real_, bic = NA_real_, hqic = NA_real_, fpe = NA_real_)
  for (q in 0:max_lag) {
    d <- .var_design(Z, q, start = max_lag + 1L)
    B <- .var_solve(d$X, d$Y, 0, 0)
    R <- d$Y - d$X %*% B
    S <- crossprod(R) / nobs
    ld <- as.numeric(determinant(S, logarithm = TRUE)$modulus)
    free <- q * K^2 + K
    df_model <- K * q + 1
    df_resid <- nobs - df_model
    tab[q + 1L, 2:5] <- c(ld + 2 * free / nobs, ld + log(nobs) * free / nobs,
                          ld + 2 * log(log(nobs)) * free / nobs,
                          ((nobs + df_model) / df_resid)^K * exp(ld))
  }
  sel <- vapply(c("aic", "bic", "hqic", "fpe"), function(cr) tab$lag[which.min(tab[[cr]])], integer(1))
  list(selected = sel, table = tab)
}

.standardize_cols <- function(H) {
  mu <- colMeans(H)
  s <- sqrt(colMeans(sweep(H, 2L, mu)^2))
  s <- pmax(s, 1e-8)
  list(Z = sweep(sweep(H, 2L, mu), 2L, s, "/"), mu = mu, sd = s)
}

#' Fit a (ridge-regularised) VAR model with intercept
#'
#' Fits \eqn{h_t = \mu + \sum_{i=1}^q A_i h_{t-i} + \varepsilon_t} by
#' (ridge) least squares. With \code{ridge > 0} the coefficient matrix solves
#' \eqn{(X'X + D)B = X'Y} with \eqn{D = diag(ridge\_intercept, ridge, \dots)},
#' which with the defaults reproduces \code{fit_var1()} of the paper's
#' simulation code (ridge \eqn{10^{-6}} on every coefficient). The U.S.
#' fertility analysis uses \code{standardize = TRUE},
#' \code{ridge_intercept = 1e-8}.
#'
#' @param H Numeric matrix (time x variables).
#' @param p VAR order, or one of \code{"aic"}, \code{"bic"}, \code{"hqic"},
#'   \code{"fpe"} to select it with \code{\link{var_select}} (an order of 0 is
#'   replaced by 1).
#' @param ridge Ridge penalty on the lag coefficients.
#' @param ridge_intercept Ridge penalty on the intercept.
#' @param standardize Logical; fit on columns standardised to mean 0 and
#'   population SD 1 (forecasts are returned on the original scale).
#' @param max_lag Largest order considered when \code{p} is a criterion.
#' @return An object of class \code{"dhae_var"} with the intercept
#'   \code{intercept}, the list of lag matrices \code{A}, residual covariance
#'   \code{sigma}, the order \code{p} and the information needed by
#'   \code{\link{var_forecast}}.
#' @examples
#' set.seed(2)
#' H <- matrix(0, 200, 2)
#' for (t in 2:200) H[t, ] <- c(0.1, -0.2) + 0.7 * H[t - 1, ] + rnorm(2, sd = 0.1)
#' fit <- var_fit(H, p = 1)
#' fit$A[[1]]
#' var_forecast(fit, h = 3)
#' @export
var_fit <- function(H, p = 1, ridge = 0, ridge_intercept = ridge, standardize = FALSE,
                    max_lag = 10) {
  H <- .as_matrix(H, "H")
  n <- nrow(H)
  K <- ncol(H)
  selection <- NULL
  if (is.character(p)) {
    crit <- match.arg(p, c("aic", "bic", "hqic", "fpe"))
    selection <- var_select(H, max_lag = max_lag, standardize = standardize)
    p <- max(1L, selection$selected[[crit]])
  }
  p <- as.integer(p)
  if (p < 1L || n <= p + 1L) stop("Series too short for the requested VAR order.", call. = FALSE)
  if (standardize) {
    st <- .standardize_cols(H)
    Z <- st$Z; mu <- st$mu; sdv <- st$sd
  } else {
    Z <- H; mu <- rep(0, K); sdv <- rep(1, K)
  }
  d <- .var_design(Z, p)
  B <- .var_solve(d$X, d$Y, ridge, ridge_intercept)
  R <- d$Y - d$X %*% B
  nobs <- nrow(d$Y)
  A <- lapply(seq_len(p), function(i) t(B[1L + (i - 1L) * K + seq_len(K), , drop = FALSE]))
  structure(list(intercept = B[1L, ], A = A, p = p, K = K, coef = B,
                 sigma = crossprod(R) / max(nobs - (K * p + 1L), 1L),
                 sigma_mle = crossprod(R) / nobs, residuals = R, nobs = nobs,
                 ridge = ridge, ridge_intercept = ridge_intercept,
                 standardize = standardize, center = mu, scale = sdv,
                 last = Z[(n - p + 1L):n, , drop = FALSE], selection = selection,
                 colnames = colnames(H)),
            class = "dhae_var")
}

#' Recursive multi-step VAR forecasts
#'
#' @param object A \code{"dhae_var"} fit from \code{\link{var_fit}}.
#' @param h Forecast horizon.
#' @param newdata Optional matrix of recent observations (original scale)
#'   used as the conditioning history; by default the end of the fitted
#'   series.
#' @param ... Unused.
#' @return An \code{h x K} matrix of forecasts on the original scale.
#' @examples
#' fit <- var_fit(matrix(cumsum(rnorm(100)), 50, 2), p = 1)
#' var_forecast(fit, h = 2)
#' @export
var_forecast <- function(object, h = 1, newdata = NULL) {
  K <- object$K
  p <- object$p
  if (is.null(newdata)) {
    hist <- object$last
  } else {
    newdata <- .as_matrix(newdata, "newdata")
    if (nrow(newdata) < p) stop("`newdata` must have at least p rows.", call. = FALSE)
    hist <- sweep(sweep(newdata[(nrow(newdata) - p + 1L):nrow(newdata), , drop = FALSE],
                        2L, object$center), 2L, object$scale, "/")
  }
  state <- hist[rev(seq_len(p)), , drop = FALSE]     # row i = lag i
  out <- matrix(0, h, K)
  for (s in seq_len(h)) {
    z <- object$intercept
    for (i in seq_len(p)) z <- z + drop(object$A[[i]] %*% state[i, ])
    out[s, ] <- z
    state <- rbind(z, state[-p, , drop = FALSE])
  }
  out <- sweep(sweep(out, 2L, object$scale, "*"), 2L, object$center, "+")
  colnames(out) <- object$colnames
  out
}

#' @rdname var_forecast
#' @export
predict.dhae_var <- function(object, h = 1, newdata = NULL, ...) {
  var_forecast(object, h = h, newdata = newdata)
}

#' @export
print.dhae_var <- function(x, ...) {
  cat(sprintf("VAR(%d) with intercept for %d series, %d observations%s%s\n", x$p, x$K, x$nobs,
              if (x$ridge > 0 || x$ridge_intercept > 0) sprintf(", ridge %g", x$ridge) else "",
              if (x$standardize) ", standardised" else ""))
  invisible(x)
}
