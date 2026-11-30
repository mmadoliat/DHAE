test_that("fae fits, is reproducible and exposes encode/decode/predict", {
  sim <- sim_nonlinear(N = 70, J = 30, seed = 1)
  args <- list(X = sim$X[1:65, ], K = 2, grid = sim$grid, n_basis = 8, hidden = 12,
               epochs = 12, batch_size = 16, eval_every = 4, seed = 5)
  f1 <- do.call(fae, args)
  f2 <- do.call(fae, args)
  expect_s3_class(f1, "fae")
  expect_identical(f1$theta, f2$theta)
  expect_equal(dim(f1$latent), c(65L, 2L))
  expect_true(f1$best_epoch %in% c(1L, 4L, 8L, 12L))
  expect_equal(f1$n_train, 55L)
  expect_equal(predict(f1, sim$X[1:65, ]), f1$fitted, tolerance = 1e-10)
  expect_equal(decode(f1, encode(f1, sim$X[1:65, ])), f1$fitted, tolerance = 1e-10)
  fc <- fae_forecast(f1, h = 5)
  expect_equal(dim(fc$forecast), c(5L, 30L))
  # the global RNG stream is not touched
  set.seed(9); a <- runif(1); set.seed(9); invisible(do.call(fae, args)); expect_identical(runif(1), a)
})

test_that("fae options: no validation, adamw, relu without bias, layer norm, full batch", {
  sim <- sim_linear(N = 50, J = 20, seed = 2)
  f <- fae(sim$X, K = 2, n_basis = 6, hidden = c(8, 6), activation = "relu", bias = FALSE,
           layer_norm = TRUE, optimizer = "adamw", init = "torch", batch_size = NULL,
           epochs = 6, val_split = NULL, standardize = "pointwise", clip_norm = 1)
  expect_equal(f$best_epoch, 6L)
  expect_null(f$history)
  expect_true(all(is.finite(f$fitted)))
  g <- fae(sim$X, K = 2, n_basis = 6, hidden = 8, epochs = 6, n_train = 40, refit = FALSE,
           min_epoch = 2, eval_every = 1, patience = 2)
  expect_lte(max(g$history$epoch), 6)
})

test_that("training reduces the loss on a simple problem", {
  sim <- sim_nonlinear(N = 120, J = 30, seed = 4)
  f0 <- fae(sim$X, K = 3, grid = sim$grid, n_basis = 10, hidden = 32, epochs = 1, val_split = NULL,
            batch_size = 32, lr = 3e-3)
  f1 <- fae(sim$X, K = 3, grid = sim$grid, n_basis = 10, hidden = 32, epochs = 60, val_split = NULL,
            batch_size = 32, lr = 3e-3)
  expect_lt(rel_mse(f1$fitted, sim$X_clean), rel_mse(f0$fitted, sim$X_clean))
})

test_that("hae fits hybrid data and forecasts both components", {
  sim <- sim_nonlinear(N = 60, J = 20, seed = 6)
  Y <- cbind(a = rowMeans(sim$X), b = sim$latent[, 1])
  h <- hae(sim$X[1:55, ], Y[1:55, ], K = 3, grid = sim$grid, n_basis = 7, hidden = c(10, 10),
           activation = "gelu", layer_norm = TRUE, feature_norm = TRUE, input_norm = TRUE,
           optimizer = "adamw", init = "torch", latent_lambda = 1e-3, gamma = 0.7,
           epochs = 8, batch_size = 16, shuffle = FALSE, eval_every = 1, refit = FALSE,
           clip_norm = 5, seed = 1)
  expect_s3_class(h, "hae")
  expect_equal(dim(h$fitted_y), c(55L, 2L))
  pr <- predict(h, sim$X[1:55, ], Y[1:55, ])
  expect_equal(pr$X, h$fitted, tolerance = 1e-10)
  expect_equal(pr$Y, h$fitted_y, tolerance = 1e-10)
  fc <- hae_forecast(h, h = 5, p = "aic", max_lag = 3, ridge = 0)
  expect_equal(dim(fc$X), c(5L, 20L))
  expect_equal(dim(fc$Y), c(5L, 2L))
  expect_error(hae(sim$X), "required")
  expect_error(hae_forecast(fae(sim$X, K = 2, n_basis = 6, hidden = 4, epochs = 2, val_split = NULL)))
})
