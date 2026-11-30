#' DHAE: functional and hybrid autoencoders with latent VAR dynamics
#'
#' The package implements the forecasting framework of Pourmoshir, Haghbin
#' and Maadooliat, "Hybrid Autoencoders with Shared Temporal Latent Dynamics
#' for Forecasting":
#' \itemize{
#'   \item \code{\link{fae}}: functional autoencoder with fixed B-spline
#'     feature and recovery layers; \code{\link{fae_forecast}} fits a VAR to
#'     the latent series and decodes the forecasts.
#'   \item \code{\link{hae}}: hybrid autoencoder for curves plus
#'     nonfunctional vectors with a shared latent space;
#'     \code{\link{hae_forecast}}.
#'   \item Baselines \code{\link{fpca_forecast}} and
#'     \code{\link{hpca_forecast}}; VAR utilities \code{\link{var_fit}},
#'     \code{\link{var_forecast}}, \code{\link{var_select}}.
#'   \item Simulation benchmarks \code{\link{sim_nonlinear}},
#'     \code{\link{sim_linear}} and the replication runner
#'     \code{\link{run_sim_replication}}.
#'   \item Data: \code{\link{us_fertility}} and
#'     \code{\link{metro_traffic}} (UCI Metro Interstate Traffic Volume).
#' }
#' The networks are trained in pure R (vectorised matrix code with
#' hand-written backpropagation); no compiled code or deep-learning library
#' is required. Scripts reproducing the paper are installed in
#' \code{system.file("reproducibility", package = "DHAE")}.
#'
#' @keywords internal
"_PACKAGE"
