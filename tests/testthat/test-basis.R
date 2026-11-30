test_that("bspline_basis matches the Python implementation", {
  expect_equal(unname(bspline_basis(12, 100)), read_ref("bspline_12_100_3.csv"), tolerance = 1e-14)
  expect_equal(unname(bspline_basis(22, 42, degree = 4)), read_ref("bspline_22_42_4.csv"), tolerance = 1e-14)
  # the basis depends on the grid only through its affine rescaling
  expect_equal(bspline_basis(12, seq(15, 49, length.out = 100)), bspline_basis(12, 100), tolerance = 1e-12)
})

test_that("bspline_basis is a partition of unity and validates input", {
  for (deg in 1:4) expect_equal(rowSums(bspline_basis(9, 57, deg)), rep(1, 57), tolerance = 1e-13)
  expect_error(bspline_basis(3, 10, degree = 3))
})

test_that("trapezoid_weights integrates linear functions exactly", {
  x <- sort(c(0, runif(20), 1))
  w <- trapezoid_weights(x)
  expect_equal(sum(w), 1)
  expect_equal(sum(w * (2 * x + 1)), 2)
  expect_error(trapezoid_weights(1))
})
