# Internal helpers ---------------------------------------------------------

# Evaluate `code` with a local R random-number stream. The global RNG state is
# restored afterwards, so fitting a model never perturbs the user's stream.
.with_seed <- function(seed, code) {
  if (is.null(seed)) return(force(code))
  withr::with_seed(seed, code, .rng_kind = "Mersenne-Twister",
                   .rng_normal_kind = "Inversion",
                   .rng_sample_kind = "Rejection")
}

# Population (ddof = 0) standard deviation of all entries.
.sd_pop <- function(x) sqrt(mean((x - mean(x))^2))

# Column-wise population standard deviation; zero/near-zero columns get 1
# (as sklearn's StandardScaler does).
.col_sd_pop <- function(X, center = colMeans(X)) {
  s <- sqrt(colMeans(sweep(X, 2L, center)^2))
  s[!is.finite(s) | s < 10 * .Machine$double.eps] <- 1
  s
}

.as_matrix <- function(X, name = "X") {
  if (is.data.frame(X)) X <- as.matrix(X)
  if (is.null(dim(X))) X <- matrix(X, nrow = 1L)
  if (!is.numeric(X)) stop("`", name, "` must be numeric.", call. = FALSE)
  if (anyNA(X)) stop("`", name, "` contains missing values.", call. = FALSE)
  storage.mode(X) <- "double"
  X
}

# Fit-time option: skip R's NaN pre-scan before BLAS calls (faster for the
# many small products in the training loop). Restored on exit by the caller.
.fast_matprod <- function() {
  old <- getOption("matprod")
  options(matprod = getOption("DHAE.matprod", "blas"))
  old
}
