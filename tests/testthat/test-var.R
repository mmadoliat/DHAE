test_that("ridge VAR(1) matches sim_core.fit_var1/forecast_var1", {
  H <- read_ref("var_H.csv")
  expect_equal(unname(var_forecast(var_fit(H, 1, ridge = 1e-6), 4)), read_ref("var_fore.csv"), tolerance = 1e-12)
})

test_that("var_select reproduces statsmodels VAR.select_order", {
  H <- read_ref("varsel_H.csv")
  ics <- utils::read.csv(ref_path("varsel_ics.csv"))
  vs <- var_select(H, max_lag = 8, standardize = TRUE)
  expect_equal(as.matrix(vs$table[, c("aic", "bic", "hqic", "fpe")]),
               as.matrix(ics[, c("aic", "bic", "hqic", "fpe")]), tolerance = 1e-10, ignore_attr = TRUE)
  expect_equal(unname(vs$selected), c(2L, 1L, 2L, 2L))
  fit <- var_fit(H, p = "aic", max_lag = 8, standardize = TRUE)
  expect_equal(fit$p, 2L)
  expect_equal(unname(var_forecast(fit, 5)), read_ref("varsel_fore.csv"), tolerance = 1e-10)
})

test_that("unpenalised VAR equals lm() and forecasts recursively", {
  set.seed(4)
  H <- matrix(0, 120, 2)
  for (t in 3:120) H[t, ] <- 0.3 + 0.5 * H[t - 1, ] - 0.2 * H[t - 2, ] + rnorm(2)
  fit <- var_fit(H, p = 2)
  X <- cbind(H[2:119, ], H[1:118, ])
  cf <- coef(lm(H[3:120, ] ~ X))
  expect_equal(unname(fit$coef), unname(cf), tolerance = 1e-10)
  f1 <- fit$intercept + fit$A[[1]] %*% H[120, ] + fit$A[[2]] %*% H[119, ]
  f2 <- fit$intercept + fit$A[[1]] %*% f1 + fit$A[[2]] %*% H[120, ]
  expect_equal(unname(var_forecast(fit, 2)), unname(rbind(t(f1), t(f2))), tolerance = 1e-12)
  expect_equal(var_forecast(fit, 2, newdata = H), var_forecast(fit, 2))
})
