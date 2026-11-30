# Pure-R autoencoder engine with hand-written backpropagation ---------------
#
# Data layout: one observation per row. All trainable parameters live in one
# flat numeric vector `theta`; `net$specs` records where each weight matrix,
# bias, or LayerNorm gain/shift is stored. This makes the Adam update a single
# vectorised operation and keeps the inner loop free of list bookkeeping.

.activation <- function(name) {
  name <- match.arg(name, c("tanh", "relu", "gelu", "identity", "sigmoid"))
  switch(name,
    # 1 - 2/(exp(2z) + 1) equals tanh(z) to ~3e-16 and is ~30% faster than
    # the C library tanh on Windows (overflow gives exactly +/-1).
    tanh = list(name = name, f = function(z) 1 - 2 / (exp(2 * z) + 1),
                d = function(z, a) 1 - a * a),
    relu = list(name = name, f = function(z) z * (z > 0),
                d = function(z, a) z > 0),
    gelu = list(name = name, f = function(z) z * stats::pnorm(z),
                d = function(z, a) stats::pnorm(z) + z * stats::dnorm(z)),
    identity = list(name = name, f = function(z) z,
                    d = function(z, a) 1),
    sigmoid = list(name = name, f = function(z) 1 / (1 + exp(-z)),
                   d = function(z, a) a * (1 - a)))
}

# Build the parameter layout -------------------------------------------------
.build_net <- function(Mi, p, K, Mo, hidden_enc, hidden_dec, activation,
                       bias = TRUE, layer_norm = FALSE, feature_norm = FALSE,
                       input_norm = FALSE, ln_eps = 1e-5) {
  d_in <- Mi + p
  d_out <- Mo + p
  specs <- list()
  add <- function(path, nr, nc, kind, fan_in = NA_real_) {
    specs[[length(specs) + 1L]] <<- list(path = path, dim = c(nr, nc),
                                         kind = kind, fan_in = fan_in)
  }
  skel <- list()
  if (feature_norm) {
    add(c("fn", "g"), Mi, 1L, "g"); add(c("fn", "b"), Mi, 1L, "be")
    skel$fn <- list(g = NULL, b = NULL)
  }
  if (input_norm) {
    add(c("inn", "g"), d_in, 1L, "g"); add(c("inn", "b"), d_in, 1L, "be")
    skel$inn <- list(g = NULL, b = NULL)
  }
  dims <- list(enc = c(d_in, hidden_enc, K), dec = c(K, hidden_dec, d_out))
  for (part in c("enc", "dec")) {
    dd <- dims[[part]]
    nl <- length(dd) - 1L
    skel[[part]] <- stats::setNames(vector("list", nl), as.character(seq_len(nl)))
    for (l in seq_len(nl)) {
      lab <- as.character(l)
      skel[[part]][[lab]] <- list(W = NULL)
      add(c(part, lab, "W"), dd[l], dd[l + 1L], "W", dd[l])
      if (bias) add(c(part, lab, "b"), dd[l + 1L], 1L, "b", dd[l])
      if (layer_norm && l < nl) {
        add(c(part, lab, "g"), dd[l + 1L], 1L, "g")
        add(c(part, lab, "be"), dd[l + 1L], 1L, "be")
      }
    }
  }
  off <- 0L
  for (i in seq_along(specs)) {
    k <- as.integer(prod(specs[[i]]$dim))
    specs[[i]]$from <- off + 1L
    specs[[i]]$to <- off + k
    off <- off + k
  }
  list(specs = specs, skeleton = skel, n_par = off, Mi = Mi, p = p, K = K,
       Mo = Mo, hidden_enc = hidden_enc, hidden_dec = hidden_dec,
       act = .activation(activation), activation = activation, bias = bias,
       layer_norm = layer_norm, feature_norm = feature_norm,
       input_norm = input_norm, ln_eps = ln_eps)
}

.unpack <- function(theta, net) {
  P <- net$skeleton
  for (s in net$specs) {
    v <- theta[s$from:s$to]
    if (s$kind == "W") dim(v) <- s$dim
    P[[s$path]] <- v
  }
  P
}

.pack <- function(G, net) {
  unlist(lapply(net$specs, function(s) G[[s$path]]), use.names = FALSE)
}

.init_theta <- function(net, init = c("normal", "torch"), init_sd = 0.06) {
  init <- match.arg(init)
  theta <- numeric(net$n_par)
  for (s in net$specs) {
    k <- s$to - s$from + 1L
    bound <- if (is.finite(s$fan_in)) 1 / sqrt(s$fan_in) else NA_real_
    theta[s$from:s$to] <- switch(s$kind,
      W = if (init == "normal") stats::rnorm(k, 0, init_sd) else stats::runif(k, -bound, bound),
      b = if (init == "normal") numeric(k) else stats::runif(k, -bound, bound),
      g = rep(1, k),
      be = numeric(k))
  }
  theta
}

# LayerNorm (row-wise, biased variance, learnable affine) ---------------------
.ln_forward <- function(Z, g, be, eps) {
  n <- nrow(Z)
  Zc <- Z - rowMeans(Z)
  rs <- 1 / sqrt(rowMeans(Zc * Zc) + eps)
  xh <- Zc * rs
  list(y = xh * rep(g, each = n) + rep(be, each = n), xh = xh, rs = rs)
}

.ln_backward <- function(dy, lc, g) {
  n <- nrow(dy)
  dxh <- dy * rep(g, each = n)
  list(dx = lc$rs * (dxh - rowMeans(dxh) - lc$xh * rowMeans(dxh * lc$xh)),
       dg = colSums(dy * lc$xh), db = colSums(dy))
}

# MLP forward/backward ----------------------------------------------------------
# A layer with a narrow input folds its bias into an augmented product
# (cbind(A, 1) %*% rbind(W, b)); otherwise the bias is added to the output.
.mlp_forward <- function(layers, A, net, keep = TRUE) {
  nl <- length(layers)
  cache <- if (keep) vector("list", nl) else NULL
  act <- net$act
  for (l in seq_len(nl)) {
    L <- layers[[l]]
    b <- L$b
    aug <- FALSE
    if (is.null(b)) {
      Z <- A %*% L$W
    } else if (ncol(A) * 4L <= ncol(L$W)) {
      aug <- TRUE
      A <- cbind(A, 1)
      Z <- A %*% rbind(L$W, b)
    } else if (ncol(L$W) <= 32L) {
      Z <- A %*% L$W + rep(b, each = nrow(A))
    } else {
      Z <- A %*% L$W + tcrossprod(rep.int(1, nrow(A)), b)
    }
    if (l < nl) {
      lc <- NULL
      if (net$layer_norm) {
        lc <- .ln_forward(Z, L$g, L$be, net$ln_eps)
        Z <- lc$y
      }
      Pz <- NULL
      if (act$name == "gelu") {            # keep Phi(z) for the backward pass
        Pz <- stats::pnorm(Z)
        An <- Z * Pz
      } else {
        An <- act$f(Z)
      }
      if (keep) cache[[l]] <- list(A = A, aug = aug, Z = Z, Aout = An, ln = lc, P = Pz)
      A <- An
    } else {
      if (keep) cache[[l]] <- list(A = A, aug = aug)
      A <- Z
    }
  }
  list(out = A, cache = cache)
}

.mlp_backward <- function(layers, cache, dOut, net, need_dinput) {
  nl <- length(layers)
  grads <- stats::setNames(vector("list", nl), as.character(seq_len(nl)))
  act <- net$act
  dA <- NULL
  dZ <- dOut
  for (l in nl:1L) {
    L <- layers[[l]]
    cc <- cache[[l]]
    g <- list()
    if (l < nl) {
      dZ <- if (is.null(cc$P)) dA * act$d(cc$Z, cc$Aout) else dA * (cc$P + cc$Z * stats::dnorm(cc$Z))
      if (net$layer_norm) {
        lb <- .ln_backward(dZ, cc$ln, L$g)
        dZ <- lb$dx
        g$g <- lb$dg
        g$be <- lb$db
      }
    }
    if (cc$aug) {
      gWa <- crossprod(cc$A, dZ)
      d_in <- nrow(L$W)
      g$W <- gWa[seq_len(d_in), , drop = FALSE]
      g$b <- gWa[d_in + 1L, ]
    } else {
      g$W <- crossprod(cc$A, dZ)
      if (!is.null(L$b)) g$b <- colSums(dZ)
    }
    if (l > 1L || need_dinput) dA <- tcrossprod(dZ, L$W)
    grads[[l]] <- g
  }
  list(grads = grads, dinput = dA)
}

# Full autoencoder forward pass. `Fb`: functional features (n x Mi);
# `Yb`: nonfunctional block (n x p) or NULL.
.ae_forward <- function(P, net, Fb, Yb = NULL, keep = TRUE) {
  U <- Fb
  cf <- NULL
  ci <- NULL
  if (net$feature_norm) {
    cf <- .ln_forward(U, P$fn$g, P$fn$b, net$ln_eps)
    U <- cf$y
  }
  if (net$p > 0L) U <- cbind(U, Yb)
  if (net$input_norm) {
    ci <- .ln_forward(U, P$inn$g, P$inn$b, net$ln_eps)
    U <- ci$y
  }
  e <- .mlp_forward(P$enc, U, net, keep)
  d <- .mlp_forward(P$dec, e$out, net, keep)
  list(H = e$out, out = d$out, e = e$cache, d = d$cache, cf = cf, ci = ci)
}

.split_out <- function(out, net) {
  if (net$p > 0L) {
    list(coef = out[, seq_len(net$Mo), drop = FALSE],
         y = out[, net$Mo + seq_len(net$p), drop = FALSE])
  } else {
    list(coef = out, y = NULL)
  }
}

# Gradient of the training loss on one mini-batch --------------------------------
# Loss = (1/(nJ)) sum ||x - Phi_out b||^2 + lambda (1/n) sum ||D2 b||^2
#      + gamma (1/(np)) sum ||y - yhat||^2
#      + latent_lambda * mean((h_{t+2} - 2 h_{t+1} + h_t)^2)   (within batch)
# The functional part is computed in coefficient space:
#   d/db = (2/(nJ)) (b Q - x Phi_out),  Q = Phi_out' Phi_out + lambda J D2'D2.
.ae_grad <- function(theta, net, Fb, XBb, Yb, loss) {
  P <- .unpack(theta, net)
  fw <- .ae_forward(P, net, Fb, Yb, keep = TRUE)
  n <- nrow(Fb)
  so <- .split_out(fw$out, net)
  dout <- (so$coef %*% loss$Q - XBb) * (2 / (n * loss$J))
  if (net$p > 0L) dout <- cbind(dout, (so$y - Yb) * (2 * loss$gamma / (n * net$p)))
  bd <- .mlp_backward(P$dec, fw$d, dout, net, TRUE)
  dH <- bd$dinput
  if (loss$latent_lambda > 0 && n >= 3L) {
    H <- fw$H
    i1 <- seq_len(n - 2L)
    D <- H[i1 + 2L, , drop = FALSE] - 2 * H[i1 + 1L, , drop = FALSE] + H[i1, , drop = FALSE]
    D <- D * (2 * loss$latent_lambda / ((n - 2L) * ncol(H)))
    dH[i1, ] <- dH[i1, ] + D
    dH[i1 + 1L, ] <- dH[i1 + 1L, ] - 2 * D
    dH[i1 + 2L, ] <- dH[i1 + 2L, ] + D
  }
  need_in <- net$feature_norm || net$input_norm
  be <- .mlp_backward(P$enc, fw$e, dH, net, need_in)
  G <- list(enc = be$grads, dec = bd$grads)
  if (need_in) {
    dU <- be$dinput
    if (net$input_norm) {
      lb <- .ln_backward(dU, fw$ci, P$inn$g)
      dU <- lb$dx
      G$inn <- list(g = lb$dg, b = lb$db)
    }
    if (net$feature_norm) {
      lb <- .ln_backward(dU[, seq_len(net$Mi), drop = FALSE], fw$cf, P$fn$g)
      G$fn <- list(g = lb$dg, b = lb$db)
    }
  }
  .pack(G, net)
}

# Fast path ---------------------------------------------------------------------
# For the architecture used in the simulation study and the fertility analysis
# (one hidden layer in encoder and decoder, no normalisation layers) the
# gradient is computed with plain local variables; biases of the two wide
# layers are folded into augmented inputs whose ones-column is precomputed.
.fast_index <- function(net) {
  if (net$layer_norm || net$feature_norm || net$input_norm) return(NULL)
  if (length(net$hidden_enc) != 1L || length(net$hidden_dec) != 1L) return(NULL)
  get <- function(path) {
    for (s in net$specs) if (identical(s$path, path)) return(s$from:s$to)
    NULL
  }
  d_in <- net$Mi + net$p
  H1 <- net$hidden_enc
  H2 <- net$hidden_dec
  K <- net$K
  W1 <- get(c("enc", "1", "W")); b1 <- get(c("enc", "1", "b"))
  W2 <- get(c("enc", "2", "W")); b2 <- get(c("enc", "2", "b"))
  W3 <- get(c("dec", "1", "W")); b3 <- get(c("dec", "1", "b"))
  W4 <- get(c("dec", "2", "W")); b4 <- get(c("dec", "2", "b"))
  bias <- net$bias
  aug <- function(W, b, nr, nc) {
    if (bias) as.vector(rbind(matrix(W, nr, nc), b)) else W
  }
  list(bias = bias, d_in = d_in, H1 = H1, H2 = H2, K = K,
       W1a = aug(W1, b1, d_in, H1), d1 = c(d_in + bias, H1),
       W2 = W2, b2 = b2, d2 = c(H1, K),
       W3a = aug(W3, b3, K, H2), d3 = c(K + bias, H2),
       W4 = W4, b4 = b4, d4 = c(H2, net$Mo + net$p))
}

# `U1b`: encoder input rows (features, nonfunctional block and, with biases,
# a trailing column of ones).
.ae_grad_fast <- function(theta, ix, net, U1b, XBb, Yb, loss) {
  act <- net$act
  n <- nrow(U1b)
  W1a <- theta[ix$W1a]; dim(W1a) <- ix$d1
  W2 <- theta[ix$W2]; dim(W2) <- ix$d2
  W3a <- theta[ix$W3a]; dim(W3a) <- ix$d3
  W4 <- theta[ix$W4]; dim(W4) <- ix$d4
  Z1 <- U1b %*% W1a
  A1 <- act$f(Z1)
  H <- A1 %*% W2
  if (ix$bias) H <- H + rep(theta[ix$b2], each = n)
  H1 <- if (ix$bias) cbind(H, 1) else H
  Z3 <- H1 %*% W3a
  A3 <- act$f(Z3)
  Out <- A3 %*% W4
  if (ix$bias) Out <- Out + rep(theta[ix$b4], each = n)
  Mo <- net$Mo
  if (net$p > 0L) {
    dOut <- cbind((Out[, seq_len(Mo), drop = FALSE] %*% loss$Q - XBb) * (2 / (n * loss$J)),
                  (Out[, Mo + seq_len(net$p), drop = FALSE] - Yb) * (2 * loss$gamma / (n * net$p)))
  } else {
    dOut <- (Out %*% loss$Q - XBb) * (2 / (n * loss$J))
  }
  g <- numeric(length(theta))
  g[ix$W4] <- crossprod(A3, dOut)
  if (ix$bias) g[ix$b4] <- colSums(dOut)
  dZ3 <- tcrossprod(dOut, W4) * act$d(Z3, A3)
  g[ix$W3a] <- crossprod(H1, dZ3)
  dH <- tcrossprod(dZ3, if (ix$bias) W3a[seq_len(ix$K), , drop = FALSE] else W3a)
  if (loss$latent_lambda > 0 && n >= 3L) {
    i1 <- seq_len(n - 2L)
    D <- H[i1 + 2L, , drop = FALSE] - 2 * H[i1 + 1L, , drop = FALSE] + H[i1, , drop = FALSE]
    D <- D * (2 * loss$latent_lambda / ((n - 2L) * ncol(H)))
    dH[i1, ] <- dH[i1, ] + D
    dH[i1 + 1L, ] <- dH[i1 + 1L, ] - 2 * D
    dH[i1 + 2L, ] <- dH[i1 + 2L, ] + D
  }
  g[ix$W2] <- crossprod(A1, dH)
  if (ix$bias) g[ix$b2] <- colSums(dH)
  dZ1 <- tcrossprod(dH, W2) * act$d(Z1, A1)
  g[ix$W1a] <- crossprod(U1b, dZ1)
  g
}

# Loss value (used for monitoring and for the finite-difference test).
.ae_loss <- function(theta, net, Fb, Xb, Yb, loss, basis_out) {
  P <- .unpack(theta, net)
  fw <- .ae_forward(P, net, Fb, Yb, keep = FALSE)
  so <- .split_out(fw$out, net)
  xhat <- tcrossprod(so$coef, basis_out)
  val <- mean((xhat - Xb)^2)
  if (loss$lambda > 0 && net$Mo >= 3L) {
    val <- val + loss$lambda * mean(rowSums(tcrossprod(so$coef, loss$D2)^2))
  }
  if (net$p > 0L) val <- val + loss$gamma * mean((so$y - Yb)^2)
  n <- nrow(Fb)
  if (loss$latent_lambda > 0 && n >= 3L) {
    H <- fw$H
    i1 <- seq_len(n - 2L)
    D <- H[i1 + 2L, , drop = FALSE] - 2 * H[i1 + 1L, , drop = FALSE] + H[i1, , drop = FALSE]
    val <- val + loss$latent_lambda * mean(D^2)
  }
  val
}

# Validation metrics: functional MSE, nonfunctional MSE, early-stopping score.
.ae_val <- function(theta, net, val, basis_out, val_gamma) {
  P <- .unpack(theta, net)
  fw <- .ae_forward(P, net, val$F, val$Y, keep = FALSE)
  so <- .split_out(fw$out, net)
  mf <- mean((tcrossprod(so$coef, basis_out) - val$X)^2)
  mn <- if (net$p > 0L) mean((so$y - val$Y)^2) else NA_real_
  c(score = mf + if (net$p > 0L) val_gamma * mn else 0, mse_f = mf, mse_n = mn)
}

# Training loop -------------------------------------------------------------------
# Returns the final (or best-checkpoint) parameters, the best epoch and the
# validation history. With `val = NULL` it simply trains for `n_epochs`.
.ae_train <- function(net, data, n_epochs, opt, loss, seed, val = NULL,
                      basis_out = NULL, verbose = FALSE) {
  .with_seed(seed, {
    theta <- if (is.numeric(opt$init)) {
      if (length(opt$init) != net$n_par) stop("`init` must have length ", net$n_par, ".", call. = FALSE)
      as.numeric(opt$init)
    } else {
      .init_theta(net, opt$init, opt$init_sd)
    }
    n <- nrow(data$F)
    bs <- if (is.null(opt$batch_size)) n else min(as.integer(opt$batch_size), n)
    starts <- seq.int(1L, n, by = bs)
    ends <- pmin(starts + bs - 1L, n)
    m <- numeric(length(theta))
    v <- numeric(length(theta))
    b1 <- opt$betas[1L]; b2 <- opt$betas[2L]
    lr <- opt$lr; wd <- opt$weight_decay; eps <- opt$eps
    adamw <- identical(opt$optimizer, "adamw")
    clip <- opt$clip_norm
    has_y <- net$p > 0L
    ix <- if (isTRUE(opt$fast)) .fast_index(net) else NULL
    if (!is.null(ix)) {
      U1 <- if (has_y) cbind(data$F, data$Y) else data$F
      if (ix$bias) U1 <- cbind(U1, 1)
    }
    step <- 0L
    best <- Inf; best_ep <- NA_integer_; best_theta <- theta; bad <- 0L
    hist <- list()
    last_ep <- 0L
    for (ep in seq_len(n_epochs)) {
      ord <- if (isTRUE(opt$shuffle)) sample.int(n) else seq_len(n)
      for (bi in seq_along(starts)) {
        idx <- ord[starts[bi]:ends[bi]]
        Yb <- if (has_y) data$Y[idx, , drop = FALSE] else NULL
        g <- if (is.null(ix)) {
          .ae_grad(theta, net, data$F[idx, , drop = FALSE], data$XB[idx, , drop = FALSE], Yb, loss)
        } else {
          .ae_grad_fast(theta, ix, net, U1[idx, , drop = FALSE], data$XB[idx, , drop = FALSE], Yb, loss)
        }
        if (is.finite(clip)) {
          gn <- sqrt(sum(g * g))
          if (gn + 1e-6 > clip) g <- g * (clip / (gn + 1e-6))
        }
        step <- step + 1L
        if (wd > 0) {
          if (adamw) theta <- theta * (1 - lr * wd) else g <- g + wd * theta
        }
        # torch.optim.Adam / AdamW update (bias-corrected moments)
        m <- m + (1 - b1) * (g - m)
        v <- v + (1 - b2) * (g * g - v)
        theta <- theta - (lr / (1 - b1^step)) * m / (sqrt(v) * (1 / sqrt(1 - b2^step)) + eps)
      }
      last_ep <- ep
      if (!is.null(val) && (ep == 1L || ep %% opt$eval_every == 0L || ep == n_epochs)) {
        vm <- .ae_val(theta, net, val, basis_out, opt$val_gamma)
        if (!is.finite(vm[["score"]])) {
          warning("Non-finite validation loss at epoch ", ep, "; training stopped.", call. = FALSE)
          break
        }
        hist[[length(hist) + 1L]] <- c(epoch = ep, vm)
        if (ep >= opt$min_epoch) {
          if (vm[["score"]] < best - opt$min_delta) {
            best <- vm[["score"]]; best_ep <- ep; bad <- 0L
            if (!opt$refit) best_theta <- theta
          } else {
            bad <- bad + 1L
          }
        }
        if (verbose && (ep == 1L || ep %% (10L * opt$eval_every) == 0L)) {
          message(sprintf("epoch %5d  val score %.6g  (best %.6g at %s)", ep,
                          vm[["score"]], best, best_ep))
        }
        if (bad >= opt$patience) break
      }
    }
    if (!all(is.finite(theta))) stop("Training diverged (non-finite parameters).", call. = FALSE)
    history <- if (length(hist)) as.data.frame(do.call(rbind, hist)) else NULL
    if (is.null(val)) {
      best_ep <- last_ep
      best_theta <- theta
    } else if (is.na(best_ep)) {
      best_ep <- last_ep
      best_theta <- theta
    }
    list(theta = if (is.null(val) || opt$refit) theta else best_theta,
         best_epoch = as.integer(best_ep), last_epoch = last_ep,
         history = history, steps = step)
  })
}
