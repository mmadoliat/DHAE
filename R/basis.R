#' Clamped B-spline basis with equally spaced interior knots
#'
#' Evaluates the \code{n_basis} B-spline basis functions of degree
#' \code{degree} on \code{grid}. The knot sequence is clamped (the boundary
#' knots are repeated \code{degree + 1} times) and the
#' \code{n_basis - degree - 1} interior knots are equally spaced on the range
#' of the grid. This is a direct port of \code{bspline_basis()} in the Python
#' simulation code of the paper (Cox--de Boor recursion with half-open
#' intervals and the right end point assigned to the last function), so both
#' implementations return the same matrix up to floating-point rounding.
#'
#' @param n_basis Number of basis functions (at least \code{degree + 1}).
#' @param grid Numeric vector of evaluation points, or a single integer
#'   \code{J}, in which case \code{seq(0, 1, length.out = J)} is used.
#' @param degree Spline degree (3 = cubic).
#' @param range Optional numeric vector of length 2 giving the domain on which
#'   the knots are placed; defaults to \code{range(grid)}.
#' @return A \code{length(grid)} x \code{n_basis} matrix.
#' @seealso \code{\link{trapezoid_weights}}
#' @examples
#' Phi <- bspline_basis(12, 100)
#' dim(Phi)
#' range(rowSums(Phi))   # partition of unity
#' @export
bspline_basis <- function(n_basis, grid, degree = 3L, range = NULL) {
  if (length(grid) == 1L) grid <- seq(0, 1, length.out = as.integer(grid))
  grid <- as.numeric(grid)
  n_basis <- as.integer(n_basis)
  p <- as.integer(degree)
  if (n_basis < p + 1L) stop("`n_basis` must be at least `degree + 1`.", call. = FALSE)
  if (is.null(range)) range <- base::range(grid)
  a <- range[1L]; b <- range[2L]
  if (!(b > a)) stop("The grid must contain at least two distinct points.", call. = FALSE)
  tau <- (grid - a) / (b - a)
  tau[abs(tau - 1) < 1e-14] <- 1
  J <- length(tau)
  n_int <- max(n_basis - p - 1L, 0L)
  interior <- if (n_int > 0L) seq(0, 1, length.out = n_int + 2L)[-c(1L, n_int + 2L)] else numeric(0)
  knots <- c(rep(0, p + 1L), interior, rep(1, p + 1L))
  N <- matrix(0, n_basis, J)
  for (i in seq_len(n_basis)) N[i, ] <- as.numeric(tau >= knots[i] & tau < knots[i + 1L])
  N[n_basis, tau == 1] <- 1
  if (p > 0L) {
    for (k in seq_len(p)) {
      Nn <- matrix(0, n_basis, J)
      for (i in seq_len(n_basis)) {
        dl <- knots[i + k] - knots[i]
        left <- if (dl > 0) (tau - knots[i]) / dl * N[i, ] else 0
        right <- 0
        if (i + 1L <= n_basis) {
          dr <- knots[i + k + 1L] - knots[i + 1L]
          if (dr > 0) right <- (knots[i + k + 1L] - tau) / dr * N[i + 1L, ]
        }
        Nn[i, ] <- left + right
      }
      N <- Nn
    }
  }
  t(N)
}

#' Trapezoidal quadrature weights
#'
#' Weights \eqn{\omega_j} such that \eqn{\sum_j \omega_j f(s_j)} is the
#' trapezoidal approximation of \eqn{\int f(s)\,ds} on the (possibly unequally
#' spaced) grid \eqn{s_1 < \dots < s_J}.
#'
#' @param x Increasing numeric vector of grid points (length at least 2).
#' @return Numeric vector of weights, same length as \code{x}.
#' @examples
#' w <- trapezoid_weights(seq(0, 1, length.out = 11))
#' sum(w)   # length of the interval
#' @export
trapezoid_weights <- function(x) {
  x <- as.numeric(x)
  J <- length(x)
  if (J < 2L) stop("`x` must have at least two points.", call. = FALSE)
  dx <- diff(x)
  w <- numeric(J)
  w[1L] <- dx[1L] / 2
  w[J] <- dx[J - 1L] / 2
  if (J > 2L) w[2:(J - 1L)] <- (x[3:J] - x[1:(J - 2L)]) / 2
  w
}

# Second-order difference matrix ((M - 2) x M).
.d2_matrix <- function(M) {
  if (M < 3L) return(matrix(0, 0L, M))
  diff(diag(M), differences = 2L)
}
