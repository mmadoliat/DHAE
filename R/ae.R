# Functional and hybrid autoencoders -----------------------------------------

.fit_ae <- function(X, Y, K, grid, n_basis, degree, basis_in, basis_out,
                    weights, hidden, hidden_dec, activation, layer_norm,
                    feature_norm, input_norm, bias, lambda, gamma,
                    latent_lambda, standardize, center, standardize_y,
                    epochs, batch_size, shuffle, optimizer, lr, weight_decay,
                    betas, eps, clip_norm, init, init_sd, val_split, n_train,
                    eval_every, patience, min_epoch, min_delta, val_gamma,
                    refit, seed, verbose, call, class) {
  t_start <- proc.time()[["elapsed"]]
  old_mp <- .fast_matprod()
  on.exit(options(matprod = old_mp), add = TRUE)

  X <- .as_matrix(X, "X")
  n <- nrow(X)
  J <- ncol(X)
  has_y <- !is.null(Y)
  if (has_y) {
    Y <- .as_matrix(Y, "Y")
    if (nrow(Y) != n) stop("`X` and `Y` must have the same number of rows.", call. = FALSE)
  }
  p <- if (has_y) ncol(Y) else 0L
  K <- as.integer(K)
  if (is.null(grid)) grid <- seq(0, 1, length.out = J)
  grid <- as.numeric(grid)
  if (length(grid) != J) stop("`grid` must have length ncol(X).", call. = FALSE)
  if (is.null(weights)) weights <- trapezoid_weights(grid)
  if (is.null(basis_in)) basis_in <- bspline_basis(n_basis, grid, degree)
  if (is.null(basis_out)) basis_out <- bspline_basis(n_basis, grid, degree)
  basis_in <- as.matrix(basis_in)
  basis_out <- as.matrix(basis_out)
  if (nrow(basis_in) != J || nrow(basis_out) != J) {
    stop("Basis matrices must have ncol(X) rows.", call. = FALSE)
  }
  Mi <- ncol(basis_in)
  Mo <- ncol(basis_out)
  standardize <- match.arg(standardize, c("scalar", "pointwise", "none"))
  optimizer <- match.arg(optimizer, c("adam", "adamw"))
  if (!is.numeric(init)) init <- match.arg(init, c("normal", "torch"))
  hidden <- as.integer(hidden)
  hidden_dec <- as.integer(hidden_dec)

  # Chronological training / validation split.
  if (!is.null(n_train)) {
    n_tr <- as.integer(n_train)
  } else if (!is.null(val_split) && val_split < 1) {
    n_tr <- max(8L, min(as.integer(floor(val_split * n)), n - 1L))
  } else {
    n_tr <- n
  }
  if (n_tr < 2L || n_tr > n) stop("Invalid training-block size.", call. = FALSE)
  use_val <- n_tr < n
  tb <- seq_len(n_tr)

  # Standardisation from the chronological training block only.
  x_center <- if (center) colMeans(X[tb, , drop = FALSE]) else rep(0, J)
  Xc <- sweep(X, 2L, x_center)
  x_scale <- switch(standardize,
    scalar = sqrt(mean(Xc[tb, , drop = FALSE]^2)),
    pointwise = .col_sd_pop(Xc[tb, , drop = FALSE], rep(0, J)),
    none = 1)
  Xs <- if (length(x_scale) == 1L) Xc / x_scale else sweep(Xc, 2L, x_scale, "/")
  if (has_y) {
    if (standardize_y) {
      y_center <- colMeans(Y[tb, , drop = FALSE])
      y_scale <- .col_sd_pop(Y[tb, , drop = FALSE], y_center)
    } else {
      y_center <- rep(0, p)
      y_scale <- rep(1, p)
    }
    Ys <- sweep(sweep(Y, 2L, y_center), 2L, y_scale, "/")
  } else {
    y_center <- y_scale <- NULL
    Ys <- NULL
  }

  Pin <- weights * basis_in                     # J x Mi feature map
  Fall <- Xs %*% Pin
  XBall <- Xs %*% basis_out
  D2 <- .d2_matrix(Mo)
  loss <- list(J = J, lambda = lambda, gamma = gamma, latent_lambda = latent_lambda,
               D2 = D2, Q = crossprod(basis_out) + lambda * J * crossprod(D2))
  net <- .build_net(Mi, p, K, Mo, hidden, hidden_dec, activation, bias = bias,
                    layer_norm = layer_norm, feature_norm = feature_norm,
                    input_norm = input_norm)
  opt <- list(optimizer = optimizer, lr = lr, weight_decay = weight_decay,
              betas = betas, eps = eps, clip_norm = clip_norm, init = init,
              init_sd = init_sd, batch_size = batch_size, shuffle = shuffle,
              eval_every = as.integer(eval_every), patience = patience,
              min_epoch = min_epoch, min_delta = min_delta,
              val_gamma = val_gamma, refit = refit,
              fast = isTRUE(getOption("DHAE.fast", TRUE)))
  rows <- function(A, i) if (is.null(A)) NULL else A[i, , drop = FALSE]

  t0 <- proc.time()[["elapsed"]]
  if (use_val) {
    vb <- (n_tr + 1L):n
    tr <- .ae_train(net, list(F = Fall[tb, , drop = FALSE], XB = XBall[tb, , drop = FALSE],
                              Y = rows(Ys, tb)),
                    epochs, opt, loss, seed,
                    val = list(F = Fall[vb, , drop = FALSE], X = Xs[vb, , drop = FALSE],
                               Y = rows(Ys, vb)),
                    basis_out = basis_out, verbose = verbose)
    t_val <- proc.time()[["elapsed"]] - t0
    best_epoch <- tr$best_epoch
    history <- tr$history
    if (refit) {
      t1 <- proc.time()[["elapsed"]]
      rf <- .ae_train(net, list(F = Fall, XB = XBall, Y = Ys), best_epoch, opt, loss,
                      seed, val = NULL)
      theta <- rf$theta
      t_refit <- proc.time()[["elapsed"]] - t1
    } else {
      theta <- tr$theta
      t_refit <- 0
    }
  } else {
    tr <- .ae_train(net, list(F = Fall, XB = XBall, Y = Ys), epochs, opt, loss, seed,
                    val = NULL)
    theta <- tr$theta
    best_epoch <- tr$best_epoch
    history <- NULL
    t_val <- proc.time()[["elapsed"]] - t0
    t_refit <- 0
  }

  P <- .unpack(theta, net)
  fw <- .ae_forward(P, net, Fall, Ys, keep = FALSE)
  so <- .split_out(fw$out, net)
  fitted_x <- .unscale_x(tcrossprod(so$coef, basis_out), x_center, x_scale)
  fitted_y <- if (has_y) .unscale_y(so$y, y_center, y_scale) else NULL
  H <- fw$H
  colnames(H) <- paste0("h", seq_len(K))

  obj <- list(
    call = call, K = K, J = J, p = p, Mi = Mi, Mo = Mo, n = n, n_train = n_tr,
    grid = grid, weights = weights, basis_in = basis_in, basis_out = basis_out,
    feature_map = Pin, net = net, theta = theta,
    x_center = x_center, x_scale = x_scale, y_center = y_center, y_scale = y_scale,
    latent = H, fitted = fitted_x, fitted_y = fitted_y, coef = so$coef,
    best_epoch = best_epoch, history = history,
    settings = list(hidden = hidden, hidden_dec = hidden_dec, activation = activation,
                    layer_norm = layer_norm, feature_norm = feature_norm,
                    input_norm = input_norm, bias = bias, lambda = lambda,
                    gamma = gamma, latent_lambda = latent_lambda,
                    standardize = standardize, center = center,
                    standardize_y = standardize_y, epochs = epochs,
                    batch_size = batch_size, shuffle = shuffle,
                    optimizer = optimizer, lr = lr, weight_decay = weight_decay,
                    betas = betas, eps = eps, clip_norm = clip_norm, init = init,
                    init_sd = init_sd, val_split = val_split, eval_every = eval_every,
                    patience = patience, min_epoch = min_epoch, min_delta = min_delta,
                    val_gamma = val_gamma, refit = refit, seed = seed),
    time = c(validation = t_val, refit = t_refit,
             total = proc.time()[["elapsed"]] - t_start)
  )
  class(obj) <- c(class, "dhae_ae")
  obj
}

.unscale_x <- function(Xs, center, scale) {
  if (length(scale) == 1L) sweep(Xs * scale, 2L, center, "+")
  else sweep(sweep(Xs, 2L, scale, "*"), 2L, center, "+")
}
.unscale_y <- function(Ys, center, scale) sweep(sweep(Ys, 2L, scale, "*"), 2L, center, "+")
.scale_x <- function(X, object) {
  Xc <- sweep(X, 2L, object$x_center)
  if (length(object$x_scale) == 1L) Xc / object$x_scale else sweep(Xc, 2L, object$x_scale, "/")
}

#' Functional autoencoder (FAE)
#'
#' Fits the functional autoencoder of Section 2.1 of the paper: a fixed
#' feature layer \eqn{f_{tm} = \sum_j \omega_j x_t(s_j)\phi^{(I)}_m(s_j)}, a
#' multilayer-perceptron encoder to a \code{K}-dimensional latent vector, a
#' multilayer-perceptron decoder to output-basis coefficients
#' \eqn{b_t}, and the fixed recovery layer
#' \eqn{\hat x_t = \Phi^{(O)} b_t}. The loss is the mean squared error over
#' curves and grid points plus \code{lambda} times the mean over curves of the
#' summed squared second differences of \eqn{b_t}.
#'
#' Training uses Adam (L2 weight decay added to the gradient, as in
#' \code{torch.optim.Adam}) or AdamW (decoupled weight decay), mini-batches
#' reshuffled every epoch, and \eqn{N(0, \code{init\_sd}^2)} weights with zero
#' biases (\code{init = "normal"}) or PyTorch's default uniform initialisation
#' (\code{init = "torch"}). Gradients are computed by hand-written
#' backpropagation in vectorised R.
#'
#' Before training the curves are centred at each grid point and divided by
#' one scalar standard deviation (\code{standardize = "scalar"}), both
#' computed on the chronological training block. With a validation split the
#' first \code{floor(val_split * n)} curves are used for training and the rest
#' for validation; the validation MSE is evaluated at epoch 1, every
#' \code{eval_every} epochs and at the last epoch. With \code{refit = TRUE}
#' (the procedure of the paper's simulation study) the network is then
#' re-initialised with the same seed and trained on all curves for the best
#' number of epochs; with \code{refit = FALSE} the best checkpoint is kept.
#'
#' @param X Numeric matrix of curves, one curve per row (\code{n x J}),
#'   in chronological order.
#' @param K Latent dimension.
#' @param grid Observation grid (length \code{J}); defaults to
#'   \code{seq(0, 1, length.out = J)}. The B-spline bases are placed on the
#'   range of the grid and the integration weights are computed on it.
#' @param n_basis Number of B-spline functions used for both the input
#'   feature layer and the output recovery layer.
#' @param degree B-spline degree.
#' @param basis_in,basis_out Optional \code{J x M} basis matrices overriding
#'   the B-spline defaults.
#' @param weights Integration weights \eqn{\omega_j}; default
#'   \code{trapezoid_weights(grid)}.
#' @param hidden Integer vector of encoder hidden-layer widths.
#' @param hidden_dec Decoder hidden-layer widths (default: \code{rev(hidden)}).
#' @param activation Hidden-layer activation: \code{"tanh"}, \code{"relu"},
#'   \code{"gelu"} (exact, erf-based), \code{"sigmoid"} or \code{"identity"}.
#'   Latent and output layers are linear.
#' @param layer_norm Logical; apply layer normalisation (with learnable gain
#'   and shift) after each hidden linear layer, before the activation.
#' @param feature_norm Logical; layer-normalise the functional features.
#' @param bias Logical; include bias vectors in all linear layers.
#' @param lambda Smoothness penalty on the output coefficients.
#' @param latent_lambda Optional penalty on squared second differences of
#'   consecutive latent vectors within a mini-batch (used by the paper's
#'   Metro code; 0 = off).
#' @param standardize \code{"scalar"} (centre per grid point, divide by one
#'   scalar SD), \code{"pointwise"} (divide by per-grid-point SD) or
#'   \code{"none"}.
#' @param center Logical; centre the curves at each grid point.
#' @param epochs Maximum number of epochs.
#' @param batch_size Mini-batch size (\code{NULL} = full batch).
#' @param shuffle Logical; reshuffle the mini-batches every epoch
#'   (\code{FALSE} = chronological batches).
#' @param optimizer \code{"adam"} or \code{"adamw"}.
#' @param lr Learning rate.
#' @param weight_decay Weight decay (L2 for Adam, decoupled for AdamW); it is
#'   applied to all parameters, as in PyTorch when all parameters are passed
#'   to the optimiser.
#' @param betas,eps Adam constants.
#' @param clip_norm Maximum global gradient norm (\code{Inf} = no clipping).
#' @param init \code{"normal"} or \code{"torch"} (see Details), or a numeric
#'   vector of initial parameter values in the internal layout (advanced; for
#'   example to start from weights exported from another implementation: per
#'   layer, encoder then decoder, the weight matrix stored as
#'   \code{in x out} in column-major order, followed by the bias).
#' @param init_sd Standard deviation of the normal initialisation.
#' @param val_split Fraction of curves in the chronological training block
#'   (\code{NULL} or 1 = no validation, train for \code{epochs}).
#' @param n_train Optional explicit size of the training block (overrides
#'   \code{val_split}).
#' @param eval_every Validation frequency in epochs.
#' @param patience Stop after this many evaluations without improvement
#'   (\code{Inf} = run all epochs).
#' @param min_epoch First epoch eligible as best epoch.
#' @param min_delta Minimum decrease of the validation score that counts as
#'   an improvement.
#' @param refit Logical; refit on all curves for the best number of epochs
#'   (\code{TRUE}) or keep the best checkpoint (\code{FALSE}).
#' @param seed Integer seed for initialisation and mini-batch order (the
#'   global random-number stream is left untouched).
#' @param verbose Logical; print validation progress.
#' @return An object of class \code{c("fae", "dhae_ae")}: a list with the
#'   latent series \code{latent} (\code{n x K}), the fitted curves
#'   \code{fitted} (original scale), output coefficients \code{coef}, the
#'   selected \code{best_epoch}, the validation \code{history}, the
#'   standardisation constants, the basis matrices, the flat parameter vector
#'   \code{theta}, the settings and timings. Use \code{\link{encode}},
#'   \code{\link{decode}}, \code{predict()} and \code{\link{fae_forecast}}.
#' @seealso \code{\link{hae}}, \code{\link{fae_forecast}},
#'   \code{\link{fpca_forecast}}
#' @examples
#' sim <- sim_nonlinear(N = 120, J = 40, seed = 1)
#' fit <- fae(sim$X[1:115, ], K = 3, grid = sim$grid, n_basis = 10,
#'            hidden = 16, epochs = 20, batch_size = 32, eval_every = 5,
#'            seed = 1)
#' fit
#' dim(fit$latent)
#' fc <- fae_forecast(fit, h = 5)
#' rel_mse(fc$forecast, sim$X_clean[116:120, ])
#' @export
fae <- function(X, K = 3, grid = NULL, n_basis = 12, degree = 3,
                basis_in = NULL, basis_out = NULL, weights = NULL,
                hidden = 128, hidden_dec = rev(hidden), activation = "tanh",
                layer_norm = FALSE, feature_norm = FALSE, bias = TRUE,
                lambda = 2e-4, latent_lambda = 0,
                standardize = c("scalar", "pointwise", "none"), center = TRUE,
                epochs = 1500, batch_size = 64, shuffle = TRUE,
                optimizer = c("adam", "adamw"), lr = 7e-4, weight_decay = 1e-6,
                betas = c(0.9, 0.999), eps = 1e-8, clip_norm = Inf,
                init = c("normal", "torch"), init_sd = 0.06,
                val_split = 0.85, n_train = NULL, eval_every = 25,
                patience = Inf, min_epoch = 1, min_delta = 0, refit = TRUE,
                seed = 743, verbose = FALSE) {
  .fit_ae(X = X, Y = NULL, K = K, grid = grid, n_basis = n_basis, degree = degree,
          basis_in = basis_in, basis_out = basis_out, weights = weights,
          hidden = hidden, hidden_dec = hidden_dec, activation = activation,
          layer_norm = layer_norm, feature_norm = feature_norm, input_norm = FALSE,
          bias = bias, lambda = lambda, gamma = 0, latent_lambda = latent_lambda,
          standardize = standardize, center = center, standardize_y = FALSE,
          epochs = epochs, batch_size = batch_size, shuffle = shuffle,
          optimizer = optimizer, lr = lr, weight_decay = weight_decay,
          betas = betas, eps = eps, clip_norm = clip_norm, init = init,
          init_sd = init_sd, val_split = val_split, n_train = n_train,
          eval_every = eval_every, patience = patience, min_epoch = min_epoch,
          min_delta = min_delta, val_gamma = 0, refit = refit, seed = seed,
          verbose = verbose, call = match.call(), class = "fae")
}

#' Hybrid autoencoder (HAE)
#'
#' Fits the hybrid autoencoder of Section 2.4 of the paper. The functional
#' features \eqn{f_t} of the curve \eqn{x_t} (as in \code{\link{fae}}) are
#' concatenated with the nonfunctional vector \eqn{y_t \in R^p}; a shared
#' encoder maps \eqn{[f_t; y_t]} to the latent vector \eqn{h_t}, and a shared
#' decoder returns \eqn{[b_t; \hat y_t]}. The loss is
#' \deqn{\frac{1}{T}\sum_t \Big\{\frac{1}{J}\|x_t - \hat x_t\|^2 +
#'   \frac{\gamma}{p}\|y_t - \hat y_t\|^2 + \lambda P(b_t)\Big\}}{
#'   mean_t [ ||x_t - xhat_t||^2 / J + gamma ||y_t - yhat_t||^2 / p + lambda P(b_t) ]}
#' (plus the optional \code{latent_lambda} term). All optimisation options
#' are those of \code{\link{fae}}.
#'
#' @inheritParams fae
#' @param Y Numeric matrix of nonfunctional variables (\code{n x p}), rows
#'   aligned with \code{X}.
#' @param gamma Weight \eqn{\gamma} of the nonfunctional reconstruction error.
#' @param input_norm Logical; layer-normalise the concatenated encoder input.
#' @param standardize_y Logical; standardise each column of \code{Y} with the
#'   mean and SD of the chronological training block.
#' @param val_gamma Weight of the nonfunctional MSE in the validation score
#'   (1 = unweighted sum of functional and nonfunctional MSE).
#' @return An object of class \code{c("hae", "dhae_ae")}; in addition to the
#'   components of a \code{\link{fae}} fit it contains \code{fitted_y}.
#' @seealso \code{\link{hae_forecast}}, \code{\link{hpca_forecast}}
#' @examples
#' set.seed(1)
#' sim <- sim_nonlinear(N = 100, J = 30, seed = 2)
#' Y <- cbind(rowMeans(sim$X), sim$latent[, 1:2] + rnorm(200, sd = 0.01))
#' fit <- hae(sim$X[1:95, ], Y[1:95, ], K = 3, grid = sim$grid, n_basis = 8,
#'            hidden = 16, epochs = 15, batch_size = 32, eval_every = 5)
#' fc <- hae_forecast(fit, h = 5)
#' str(fc[c("X", "Y")])
#' @export
hae <- function(X, Y, K = 5, grid = NULL, n_basis = 12, degree = 3,
                basis_in = NULL, basis_out = NULL, weights = NULL,
                hidden = 128, hidden_dec = rev(hidden), activation = "tanh",
                layer_norm = FALSE, feature_norm = FALSE, input_norm = FALSE,
                bias = TRUE, lambda = 2e-4, gamma = 1, latent_lambda = 0,
                standardize = c("scalar", "pointwise", "none"), center = TRUE,
                standardize_y = TRUE,
                epochs = 1500, batch_size = 64, shuffle = TRUE,
                optimizer = c("adam", "adamw"), lr = 7e-4, weight_decay = 1e-6,
                betas = c(0.9, 0.999), eps = 1e-8, clip_norm = Inf,
                init = c("normal", "torch"), init_sd = 0.06,
                val_split = 0.85, n_train = NULL, eval_every = 25,
                patience = Inf, min_epoch = 1, min_delta = 0, val_gamma = 1,
                refit = TRUE, seed = 743, verbose = FALSE) {
  if (missing(Y) || is.null(Y)) stop("`Y` is required; use fae() for functional data only.", call. = FALSE)
  .fit_ae(X = X, Y = Y, K = K, grid = grid, n_basis = n_basis, degree = degree,
          basis_in = basis_in, basis_out = basis_out, weights = weights,
          hidden = hidden, hidden_dec = hidden_dec, activation = activation,
          layer_norm = layer_norm, feature_norm = feature_norm,
          input_norm = input_norm, bias = bias, lambda = lambda, gamma = gamma,
          latent_lambda = latent_lambda, standardize = standardize, center = center,
          standardize_y = standardize_y, epochs = epochs, batch_size = batch_size,
          shuffle = shuffle, optimizer = optimizer, lr = lr,
          weight_decay = weight_decay, betas = betas, eps = eps,
          clip_norm = clip_norm, init = init, init_sd = init_sd,
          val_split = val_split, n_train = n_train, eval_every = eval_every,
          patience = patience, min_epoch = min_epoch, min_delta = min_delta,
          val_gamma = val_gamma, refit = refit, seed = seed, verbose = verbose,
          call = match.call(), class = "hae")
}

#' Encode curves (and nonfunctional vectors) to latent vectors
#'
#' @param object A fitted \code{\link{fae}} or \code{\link{hae}} model.
#' @param X Matrix of curves on the original scale (one per row).
#' @param Y For \code{hae} models, the matching nonfunctional matrix.
#' @param ... Unused.
#' @return Matrix of latent vectors (\code{nrow(X) x K}).
#' @examples
#' sim <- sim_nonlinear(N = 60, J = 30, seed = 3)
#' fit <- fae(sim$X, K = 2, grid = sim$grid, n_basis = 8, hidden = 8,
#'            epochs = 5, val_split = NULL)
#' H <- encode(fit, sim$X[1:3, ])
#' Xhat <- decode(fit, H)
#' dim(Xhat)
#' @export
encode <- function(object, ...) UseMethod("encode")

#' @rdname encode
#' @export
encode.dhae_ae <- function(object, X, Y = NULL, ...) {
  X <- .as_matrix(X, "X")
  if (ncol(X) != object$J) stop("`X` must have ", object$J, " columns.", call. = FALSE)
  Fb <- .scale_x(X, object) %*% object$feature_map
  Ys <- NULL
  if (object$p > 0L) {
    if (is.null(Y)) stop("`Y` is required for a hybrid model.", call. = FALSE)
    Y <- .as_matrix(Y, "Y")
    Ys <- sweep(sweep(Y, 2L, object$y_center), 2L, object$y_scale, "/")
  }
  P <- .unpack(object$theta, object$net)
  e <- .mlp_forward(P$enc, .encoder_input(P, object$net, Fb, Ys), object$net, keep = FALSE)
  H <- e$out
  colnames(H) <- paste0("h", seq_len(object$K))
  H
}

.encoder_input <- function(P, net, Fb, Ys) {
  U <- Fb
  if (net$feature_norm) U <- .ln_forward(U, P$fn$g, P$fn$b, net$ln_eps)$y
  if (net$p > 0L) U <- cbind(U, Ys)
  if (net$input_norm) U <- .ln_forward(U, P$inn$g, P$inn$b, net$ln_eps)$y
  U
}

#' Decode latent vectors
#'
#' Maps latent vectors through the fitted decoder and the recovery layer.
#'
#' @param object A fitted \code{\link{fae}} or \code{\link{hae}} model.
#' @param H Matrix of latent vectors (one per row).
#' @param ... Unused.
#' @return For an FAE, the matrix of curves on the original scale. For an
#'   HAE, a list with components \code{X} (curves), \code{Y} (nonfunctional
#'   vectors, original scale) and \code{coef} (output-basis coefficients on
#'   the standardised scale).
#' @examples
#' sim <- sim_nonlinear(N = 60, J = 30, seed = 3)
#' fit <- fae(sim$X, K = 2, grid = sim$grid, n_basis = 8, hidden = 8,
#'            epochs = 5, val_split = NULL)
#' decode(fit, fit$latent[1:2, , drop = FALSE])[, 1:5]
#' @export
decode <- function(object, ...) UseMethod("decode")

#' @rdname decode
#' @export
decode.dhae_ae <- function(object, H, ...) {
  H <- .as_matrix(H, "H")
  if (ncol(H) != object$K) stop("`H` must have ", object$K, " columns.", call. = FALSE)
  P <- .unpack(object$theta, object$net)
  out <- .mlp_forward(P$dec, H, object$net, keep = FALSE)$out
  so <- .split_out(out, object$net)
  Xh <- .unscale_x(tcrossprod(so$coef, object$basis_out), object$x_center, object$x_scale)
  if (object$p == 0L) return(Xh)
  list(X = Xh, Y = .unscale_y(so$y, object$y_center, object$y_scale), coef = so$coef)
}

#' Reconstruct curves with a fitted autoencoder
#'
#' @param object A fitted \code{\link{fae}} or \code{\link{hae}} model.
#' @param newdata Optional matrix of curves; if missing, the training
#'   reconstructions are returned.
#' @param newY For \code{hae} models, the nonfunctional matrix matching
#'   \code{newdata}.
#' @param ... Unused.
#' @return Reconstructed curves (FAE) or a list with \code{X} and \code{Y}
#'   (HAE), on the original scale.
#' @examples
#' sim <- sim_nonlinear(N = 60, J = 30, seed = 3)
#' fit <- fae(sim$X, K = 2, grid = sim$grid, n_basis = 8, hidden = 8,
#'            epochs = 5, val_split = NULL)
#' rel_mse(predict(fit), sim$X_clean)
#' @export
predict.dhae_ae <- function(object, newdata = NULL, newY = NULL, ...) {
  if (is.null(newdata)) {
    if (object$p == 0L) return(object$fitted)
    return(list(X = object$fitted, Y = object$fitted_y))
  }
  res <- decode(object, encode(object, newdata, newY))
  if (object$p == 0L) res else res[c("X", "Y")]
}

#' @export
fitted.dhae_ae <- function(object, ...) {
  if (object$p == 0L) object$fitted else list(X = object$fitted, Y = object$fitted_y)
}

#' @export
print.dhae_ae <- function(x, ...) {
  s <- x$settings
  type <- if (x$p > 0L) "Hybrid autoencoder (HAE)" else "Functional autoencoder (FAE)"
  enc <- paste(c(x$Mi + x$p, s$hidden, x$K), collapse = "-")
  dec <- paste(c(x$K, s$hidden_dec, x$Mo + x$p), collapse = "-")
  cat(type, "\n")
  cat(sprintf("  curves: %d x %d grid points%s\n", x$n, x$J,
              if (x$p > 0L) sprintf(", nonfunctional dimension p = %d", x$p) else ""))
  cat(sprintf("  basis: %d input / %d output functions; encoder %s, decoder %s, %s%s\n",
              x$Mi, x$Mo, enc, dec, s$activation, if (s$layer_norm) " + LayerNorm" else ""))
  cat(sprintf("  %s, lr %g, weight decay %g, batch %s, lambda %g\n", s$optimizer, s$lr,
              s$weight_decay, if (is.null(s$batch_size)) "full" else s$batch_size, s$lambda))
  if (x$n_train < x$n) {
    cat(sprintf("  training block %d curves; best epoch %d (%s)\n", x$n_train, x$best_epoch,
                if (s$refit) "refitted on all curves" else "best checkpoint"))
  } else {
    cat(sprintf("  trained on all %d curves for %d epochs\n", x$n, x$best_epoch))
  }
  cat(sprintf("  elapsed %.1f s\n", x$time[["total"]]))
  invisible(x)
}

#' @export
summary.dhae_ae <- function(object, ...) {
  print(object)
  cat("  latent series (column SDs):",
      paste(format(apply(object$latent, 2L, stats::sd), digits = 3), collapse = " "), "\n")
  if (!is.null(object$history)) {
    hb <- object$history[object$history$epoch == object$best_epoch, , drop = FALSE]
    if (nrow(hb)) cat("  validation score at best epoch:", format(hb$score, digits = 4), "\n")
  }
  invisible(object)
}

#' Forecast with a functional autoencoder and latent VAR dynamics
#'
#' Fits a VAR(\code{p}) model to the latent series of a fitted
#' \code{\link{fae}} (or \code{\link{hae}}) model, forecasts \code{h} steps
#' ahead recursively and decodes the forecasted latent vectors.
#'
#' @param object A fitted \code{\link{fae}} model (or \code{\link{hae}} for
#'   \code{hae_forecast}).
#' @param h Forecast horizon.
#' @param p VAR order (integer) or an information criterion
#'   (\code{"aic"}, \code{"bic"}, \code{"hqic"}, \code{"fpe"}) used to select
#'   it up to \code{max_lag}.
#' @param ridge,ridge_intercept Ridge penalties of the VAR (see
#'   \code{\link{var_fit}}); the defaults match the paper's simulation
#'   (\eqn{10^{-6}} on all coefficients including the intercept).
#' @param standardize Logical; standardise the latent series before fitting
#'   the VAR.
#' @param max_lag Largest order considered when \code{p} is a criterion.
#' @return For \code{fae_forecast}, a list with \code{forecast}
#'   (\code{h x J} curves), \code{latent} (\code{h x K}) and \code{var} (the
#'   fitted \code{\link{var_fit}} object). For \code{hae_forecast}, a list
#'   with \code{X}, \code{Y}, \code{latent} and \code{var}.
#' @examples
#' sim <- sim_linear(N = 80, J = 30, seed = 4)
#' fit <- fae(sim$X[1:75, ], K = 3, n_basis = 8, hidden = 8, epochs = 10,
#'            val_split = NULL)
#' fc <- fae_forecast(fit, h = 5)
#' dim(fc$forecast)
#' @export
fae_forecast <- function(object, h = 1, p = 1, ridge = 1e-6, ridge_intercept = ridge,
                         standardize = FALSE, max_lag = 10) {
  if (!inherits(object, "dhae_ae")) stop("`object` must be a fitted fae() or hae() model.", call. = FALSE)
  vf <- var_fit(object$latent, p = p, ridge = ridge, ridge_intercept = ridge_intercept,
                standardize = standardize, max_lag = max_lag)
  Hf <- var_forecast(vf, h = h)
  dec <- decode(object, Hf)
  if (object$p == 0L) return(list(forecast = dec, latent = Hf, var = vf))
  list(X = dec$X, Y = dec$Y, latent = Hf, var = vf)
}

#' @rdname fae_forecast
#' @export
hae_forecast <- function(object, h = 1, p = 1, ridge = 1e-6, ridge_intercept = ridge,
                         standardize = FALSE, max_lag = 10) {
  if (!inherits(object, "hae")) stop("`object` must be a fitted hae() model.", call. = FALSE)
  fae_forecast(object, h = h, p = p, ridge = ridge, ridge_intercept = ridge_intercept,
               standardize = standardize, max_lag = max_lag)
}
