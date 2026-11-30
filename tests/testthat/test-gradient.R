# Finite-difference check of the hand-written backpropagation.
fd_check <- function(net, Mo = 6, J = 15, n = 7, latent_lambda = 0.4, seed = 1) {
  set.seed(seed)
  Bout <- bspline_basis(Mo, J)
  D2 <- DHAE:::.d2_matrix(Mo)
  loss <- list(J = J, lambda = 0.3, gamma = 0.7, latent_lambda = latent_lambda, D2 = D2,
               Q = crossprod(Bout) + 0.3 * J * crossprod(D2))
  Fb <- matrix(rnorm(n * net$Mi), n)
  Xb <- matrix(rnorm(n * J), n)
  Yb <- if (net$p > 0) matrix(rnorm(n * net$p), n) else NULL
  theta <- DHAE:::.init_theta(net, "torch") + rnorm(net$n_par, sd = 0.05)
  g <- DHAE:::.ae_grad(theta, net, Fb, Xb %*% Bout, Yb, loss)
  h <- 1e-6
  num <- vapply(seq_along(theta), function(i) {
    e <- numeric(length(theta)); e[i] <- h
    (DHAE:::.ae_loss(theta + e, net, Fb, Xb, Yb, loss, Bout) -
       DHAE:::.ae_loss(theta - e, net, Fb, Xb, Yb, loss, Bout)) / (2 * h)
  }, numeric(1))
  # fast path (single hidden layer, no normalisation) must agree as well
  ix <- DHAE:::.fast_index(net)
  if (!is.null(ix)) {
    U1 <- if (net$p > 0) cbind(Fb, Yb) else Fb
    if (ix$bias) U1 <- cbind(U1, 1)
    gf <- DHAE:::.ae_grad_fast(theta, ix, net, U1, Xb %*% Bout, Yb, loss)
    expect_equal(gf, g, tolerance = 1e-12)
  }
  max(abs(g - num)) / max(abs(num))
}

test_that("FAE gradient (tanh, biases) matches finite differences", {
  net <- DHAE:::.build_net(6, 0, 3, 6, 9L, 9L, "tanh")
  expect_lt(fd_check(net, latent_lambda = 0), 1e-7)
})

test_that("FAE gradient (ReLU, no biases) matches finite differences", {
  net <- DHAE:::.build_net(7, 0, 2, 7, 10L, 10L, "relu", bias = FALSE)
  expect_lt(fd_check(net, Mo = 7, latent_lambda = 0), 1e-6)
})

test_that("HAE gradient (GELU, LayerNorm, input norms, latent penalty) matches finite differences", {
  net <- DHAE:::.build_net(6, 4, 3, 6, c(8L, 7L), c(7L, 8L), "gelu", layer_norm = TRUE,
                           feature_norm = TRUE, input_norm = TRUE)
  expect_lt(fd_check(net), 1e-7)
})

test_that("HAE gradient (sigmoid, wide layers, augmented biases) matches finite differences", {
  net <- DHAE:::.build_net(3, 2, 2, 5, 40L, 40L, "sigmoid")
  expect_lt(fd_check(net, Mo = 5), 1e-7)
})
