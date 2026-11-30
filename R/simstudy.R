# Simulation study helpers ---------------------------------------------------

#' Simulation designs and FAE candidate configurations
#'
#' \code{sim_design()} returns the generator and its arguments for the two
#' benchmarks (Appendix A of the paper): \code{"nonlinear"}
#' (\code{\link{sim_nonlinear}} with \code{shift_scale = 0.5},
#' \code{peak_width = 0.10}, trend \code{"det+ar1"}, \eqn{\rho = 0.99}, SD
#' 0.4) and \code{"linear"} (\code{\link{sim_linear}} with \eqn{d = 5},
#' spectral radius 0.98 exactly, 300 burn-in steps); both with
#' \eqn{N = 500}, \eqn{J = 100}, \eqn{\sigma_h = 0.028}. The measurement
#' noise is either the revised design (\code{noise = "revised"}, default:
#' \eqn{\sigma_\eta \approx 0.30 \times} median clean-curve SD, i.e. 0.010
#' nonlinear and 0.14 linear) or the earlier draft's values
#' (\code{noise = "original"}: 0.0017 and 0.0275); \code{noise_sd} overrides
#' both.
#'
#' \code{fae_candidates()} returns the four FAE candidate configurations
#' (C1--C4: learning rate, initialisation SD and smoothness penalty; all with
#' 1500 epochs, batch 64, weight decay \eqn{10^{-6}}, one tanh hidden layer
#' of 128 units, evaluation every 25 epochs) among which one is selected per
#' benchmark and \eqn{(K, B)} on pilot replications;
#' \code{fae_choice_paper()} returns the selection used in the earlier draft of
#' the paper for its grid \eqn{B \in \{10, 20, 30, 40, 50\}} (the revised study
#' selects configurations with \file{inst/reproducibility/simulation/tune_fae.R}).
#'
#' @param scenario \code{"nonlinear"} or \code{"linear"}.
#' @param noise_sd Optional absolute measurement-noise SD.
#' @param noise \code{"revised"} or \code{"original"} (ignored when
#'   \code{noise_sd} is given).
#' @param ... Further generator arguments overriding the design.
#' @return \code{sim_design()}: a list with \code{generator} (function name),
#'   \code{args} and \code{scenario}. \code{fae_candidates()}: a named list of
#'   argument lists for \code{\link{fae}}. \code{fae_choice_paper()}: a data
#'   frame with columns \code{K}, \code{B}, \code{cand}.
#' @examples
#' str(sim_design("linear"))
#' sim_design("nonlinear", noise = "original")$args$noise_sd
#' names(fae_candidates())
#' head(fae_choice_paper())
#' @export
sim_design <- function(scenario = c("nonlinear", "linear"), noise_sd = NULL,
                       noise = c("revised", "original"), ...) {
  scenario <- match.arg(scenario)
  noise <- match.arg(noise)
  d <- if (scenario == "nonlinear") {
    list(generator = "sim_nonlinear",
         args = list(N = 500, J = 100, noise_sd = if (noise == "revised") 0.010 else 0.0017,
                     sigma_h = 0.028, shift_scale = 0.5, peak_width = 0.10,
                     trend_mode = "det+ar1", trend_rho = 0.99, trend_sd = 0.4))
  } else {
    list(generator = "sim_linear",
         args = list(N = 500, J = 100, noise_sd = if (noise == "revised") 0.14 else 0.0275,
                     sigma_h = 0.028, d = 5, target_rho = 0.98, exact_rho = TRUE,
                     burnin = 300, n_basis = 12))
  }
  if (!is.null(noise_sd)) d$args$noise_sd <- noise_sd
  extra <- list(...)
  if (length(extra)) d$args[names(extra)] <- extra
  d$scenario <- scenario
  d
}

#' @rdname sim_design
#' @export
fae_candidates <- function() {
  base <- list(epochs = 1500, batch_size = 64, hidden = 128, activation = "tanh",
               weight_decay = 1e-6, val_split = 0.85, eval_every = 25)
  mk <- function(lr, init_sd, lambda) utils::modifyList(base, list(lr = lr, init_sd = init_sd, lambda = lambda))
  list(C1 = mk(7e-4, 0.06, 2e-4), C2 = mk(1.5e-3, 0.06, 2e-4),
       C3 = mk(1.5e-3, 0.06, 1e-5), C4 = mk(7e-4, 0.15, 2e-4))
}

#' @rdname sim_design
#' @export
fae_choice_paper <- function() {
  ch <- c("3,10" = "C3", "3,20" = "C1", "3,30" = "C4", "3,40" = "C1", "3,50" = "C4",
          "5,10" = "C3", "5,20" = "C1", "5,30" = "C4", "5,40" = "C1", "5,50" = "C1",
          "7,10" = "C3", "7,20" = "C1", "7,30" = "C1", "7,40" = "C1", "7,50" = "C1")
  kb <- do.call(rbind, strsplit(names(ch), ","))
  data.frame(K = as.integer(kb[, 1]), B = as.integer(kb[, 2]), cand = unname(ch),
             stringsAsFactors = FALSE)
}

# Resolve the FAE configuration for one (K, B) cell (and scenario).
.cell_config <- function(cfg, K, B, scenario = NULL) {
  cands <- fae_candidates()
  if (is.null(cfg)) return(c(list(cand = "C1"), cands$C1))
  if (is.function(cfg)) cfg <- cfg(K, B)
  if (is.data.frame(cfg)) {
    r <- cfg[cfg$K == K & cfg$B == B, , drop = FALSE]
    if (!is.null(scenario) && "scenario" %in% names(r)) r <- r[r$scenario == scenario, , drop = FALSE]
    if (!nrow(r)) stop("No FAE configuration for K = ", K, ", B = ", B, ".", call. = FALSE)
    cfg <- as.character(r$cand[1L])
  }
  if (is.character(cfg) && length(cfg) == 1L) {
    if (!cfg %in% names(cands)) stop("Unknown candidate '", cfg, "'.", call. = FALSE)
    return(c(list(cand = cfg), cands[[cfg]]))
  }
  if (is.list(cfg)) {
    if (!is.null(scenario) && !is.null(cfg[[scenario]])) return(.cell_config(cfg[[scenario]], K, B))
    key <- paste(K, B, sep = ",")
    if (!is.null(cfg[[key]])) return(.cell_config(cfg[[key]], K, B))
    if (all(names(cfg) %in% c("cand", names(formals(fae))))) {
      cand <- if (is.null(cfg$cand)) "custom" else cfg$cand
      base <- if (cand %in% names(cands)) cands[[cand]] else list()
      return(c(list(cand = cand), utils::modifyList(base, cfg[setdiff(names(cfg), "cand")])))
    }
  }
  stop("Cannot interpret `fae_config_by_KB` for K = ", K, ", B = ", B, ".", call. = FALSE)
}

#' One replication of the FPCA-versus-FAE simulation study
#'
#' Generates one data set of the chosen benchmark (seed \code{seed}), holds
#' out the last \code{L} curves, and for every \eqn{(K, B)} in the grids fits
#' FPCA + VAR(1) (\code{\link{fpca_forecast}}) and FAE + VAR(1)
#' (\code{\link{fae}} with the cell's configuration, then
#' \code{\link{fae_forecast}} with ridge \eqn{10^{-6}}) to the \emph{same}
#' training curves. Reconstruction errors are relMSEs of the fitted training
#' curves and forecasting errors relMSEs of the \code{L} forecasts, both
#' against the noise-free curves. The oracle forecast
#' (\code{\link{sim_oracle_forecast}}) is computed once per data set.
#'
#' @param scenario \code{"nonlinear"} or \code{"linear"}.
#' @param seed Data seed.
#' @param K_grid,B_grid Latent and basis dimensions.
#' @param noise Absolute measurement-noise SD (\code{NULL} = the revised
#'   design of \code{\link{sim_design}}).
#' @param fae_config_by_KB FAE configuration: \code{NULL} (candidate C1
#'   everywhere), a candidate name, a list of \code{\link{fae}} arguments, a
#'   named list keyed \code{"K,B"} or by scenario, a data frame with columns
#'   \code{K}, \code{B}, \code{cand} (and optionally \code{scenario}), or a
#'   function \code{function(K, B)} returning any of these.
#' @param L Forecast horizon (number of held-out curves).
#' @param design Optional list of generator arguments overriding
#'   \code{\link{sim_design}}.
#' @param fae_seed Seed of the FAE fits (default: the data seed).
#' @param oracle Logical; compute the oracle forecast.
#' @param n_mc Monte Carlo paths of the nonlinear oracle.
#' @param verbose Logical.
#' @return A data frame with one row per \eqn{(K, B)}: \code{scenario},
#'   \code{seed}, \code{K}, \code{B}, \code{cand}, \code{noise_sd},
#'   \code{FPCA_recon}, \code{FAE_recon}, \code{FPCA_fore}, \code{FAE_fore},
#'   \code{ORACLE_fore}, \code{best_epoch}, \code{clean_sd} (population SD of
#'   all noise-free curves of the data set), \code{var_ref_train},
#'   \code{var_ref_test} (the relMSE denominators), \code{time_fpca},
#'   \code{time_fae} (seconds).
#' @examples
#' cfg <- list(epochs = 10, hidden = 8, batch_size = 64, eval_every = 5)
#' run_sim_replication("nonlinear", seed = 1, K_grid = 3, B_grid = 8,
#'                     fae_config_by_KB = cfg, design = list(N = 120, J = 40),
#'                     n_mc = 100)
#' @export
run_sim_replication <- function(scenario = c("nonlinear", "linear"), seed, K_grid = c(3, 5, 7),
                                B_grid = c(8, 10, 12, 14, 16), noise = NULL,
                                fae_config_by_KB = NULL, L = 5, design = NULL,
                                fae_seed = seed, oracle = TRUE, n_mc = 2000, verbose = FALSE) {
  scenario <- match.arg(scenario)
  des <- sim_design(scenario, noise_sd = noise)
  if (!is.null(design)) des$args[names(design)] <- design
  gen <- match.fun(des$generator)
  dat <- do.call(gen, c(list(seed = seed), des$args))
  N <- nrow(dat$X)
  itr <- seq_len(N - L)
  ite <- (N - L + 1L):N
  Xtr <- dat$X[itr, , drop = FALSE]
  vpop <- function(x) mean((x - mean(x))^2)
  orc <- if (oracle) {
    rel_mse(sim_oracle_forecast(dat, L = L, n_mc = n_mc, seed = seed + 4242L), dat$X_clean[ite, ])
  } else NA_real_
  rows <- list()
  for (K in K_grid) for (B in B_grid) {
    t0 <- proc.time()[["elapsed"]]
    fp <- fpca_forecast(Xtr, K = K, n_basis = B, h = L, grid = dat$grid, ridge = 1e-6)
    t_fp <- proc.time()[["elapsed"]] - t0
    cc <- .cell_config(fae_config_by_KB, K, B, scenario)
    args <- cc[setdiff(names(cc), "cand")]
    t0 <- proc.time()[["elapsed"]]
    fit <- do.call(fae, c(list(X = Xtr, K = K, n_basis = B, grid = dat$grid, seed = fae_seed), args))
    fc <- fae_forecast(fit, h = L, p = 1, ridge = 1e-6)
    t_fae <- proc.time()[["elapsed"]] - t0
    rows[[length(rows) + 1L]] <- data.frame(
      scenario = scenario, seed = seed, K = K, B = B, cand = cc$cand,
      noise_sd = des$args$noise_sd,
      FPCA_recon = rel_mse(fp$recon, dat$X_clean[itr, ]),
      FAE_recon = rel_mse(fit$fitted, dat$X_clean[itr, ]),
      FPCA_fore = rel_mse(fp$forecast, dat$X_clean[ite, ]),
      FAE_fore = rel_mse(fc$forecast, dat$X_clean[ite, ]),
      ORACLE_fore = orc, best_epoch = fit$best_epoch,
      clean_sd = sqrt(vpop(dat$X_clean)), var_ref_train = vpop(dat$X_clean[itr, ]),
      var_ref_test = vpop(dat$X_clean[ite, ]), time_fpca = t_fp, time_fae = t_fae,
      stringsAsFactors = FALSE)
    if (verbose) message(sprintf("%s seed %d K=%d B=%d: FAE %.1fs", scenario, seed, K, B, t_fae))
  }
  do.call(rbind, rows)
}
