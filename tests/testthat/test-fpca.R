test_that("fpca_forecast reproduces sim_core.fpca_B", {
  X <- read_ref("fpca_X.csv")
  u <- read_ref("fpca_grid.csv")[, 1]
  fp <- fpca_forecast(X, K = 3, n_basis = 8, h = 5, grid = u)
  expect_equal(unname(fp$recon), read_ref("fpca_recon_K3_B8.csv"), tolerance = 1e-10)
  expect_equal(unname(fp$forecast), read_ref("fpca_fore_K3_B8.csv"), tolerance = 1e-10)
  w <- trapezoid_weights(u)
  expect_equal(unname(fp$harmonics %*% (w * t(fp$harmonics))), diag(3), tolerance = 1e-10)
})

test_that("penalised FPCA and HPCA behave sensibly", {
  sim <- sim_nonlinear(N = 80, J = 25, seed = 3)
  fp <- fpca_forecast(sim$X, K = 3, n_basis = 10, h = 2, smoothing = "penalized", lambda = 0.01,
                      mean_curve = "smoothed", standardize_scores = TRUE, ridge = 0.05,
                      ridge_intercept = 1e-8)
  expect_equal(dim(fp$forecast), c(2L, 25L))
  Y <- cbind(rowMeans(sim$X), apply(sim$X, 1, max))
  hp <- hpca_forecast(sim$X, Y, K = 27, h = 3, p = 1)
  # with all components the reconstruction is exact
  expect_equal(hp$X_recon, sim$X, tolerance = 1e-8, ignore_attr = TRUE)
  expect_equal(hp$Y_recon, Y, tolerance = 1e-8, ignore_attr = TRUE)
  hp3 <- hpca_forecast(sim$X, Y, K = 3, h = 3, max_lag = 3)
  expect_equal(dim(hp3$Y_forecast), c(3L, 2L))
  expect_lt(hp3$explained, 1)
})

test_that("rel_mse uses the population variance of the reference", {
  x <- matrix(1:6, 2)
  expect_equal(rel_mse(x + 1, x), 1 / mean((x - mean(x))^2))
})
