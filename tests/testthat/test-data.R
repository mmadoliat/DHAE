test_that("us_fertility has the documented shape", {
  expect_equal(dim(us_fertility), c(91L, 42L))
  expect_equal(rownames(us_fertility)[c(1, 91)], c("1933", "2023"))
  expect_true(all(us_fertility >= 0 & us_fertility < 1))
})

test_that("metro_traffic reproduces the paper's daily hybrid data", {
  m <- metro_traffic()
  expect_equal(dim(m$counts), c(1214L, 24L))
  expect_equal(ncol(m$y_raw), 49L)
  expect_equal(sum(!m$test), 1207L)
  expect_equal(format(range(m$dates[m$test])), c("2018-09-24", "2018-09-30"))
  expect_equal(sum(grepl("^holiday_", colnames(m$y_raw))), 11L)
  expect_equal(colMeans(m$x[!m$test, ]), rep(0, 24), tolerance = 1e-10, ignore_attr = TRUE)
})
