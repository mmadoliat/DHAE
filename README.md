# DHAE

Functional and hybrid autoencoders with latent VAR dynamics for forecasting, in pure R.

`DHAE` implements the methods of *Hybrid Autoencoders with Shared Temporal Latent Dynamics for
Forecasting* (Mobina Pourmoshir, Hossein Haghbin, Mehdi Maadooliat):

* **FAE** (`fae()`): functional autoencoder with a fixed B-spline feature layer
  $f_{tm} = \sum_j \omega_j x_t(s_j)\phi_m(s_j)$, multilayer-perceptron encoder and decoder,
  and a fixed B-spline recovery layer, trained on a penalised reconstruction loss.
* **Latent dynamics** (`fae_forecast()`, `var_fit()`, `var_forecast()`, `var_select()`):
  VAR($q$) with intercept and optional ridge penalty on the latent series; order selection by
  AIC/BIC/HQIC/FPE with statsmodels conventions; recursive multi-step forecasts decoded to curves.
* **HAE** (`hae()`, `hae_forecast()`): hybrid autoencoder for curves observed together with a
  vector of nonfunctional variables, with a shared latent space and a shared decoder.
* **Baselines**: `fpca_forecast()` (B-spline FPCA + VAR) and `hpca_forecast()` (hybrid PCA + VAR).
* **Simulation benchmarks** of the paper: `sim_linear()`, `sim_nonlinear()`,
  `sim_oracle_forecast()`, `sim_noise_sd()`, `sim_design()`, `run_sim_replication()`.
* **Data**: `us_fertility` and `metro_traffic()` (UCI Metro Interstate Traffic Volume, CC BY 4.0).

The networks are trained with hand-written backpropagation in vectorised R (Adam with PyTorch
semantics, AdamW, mini-batches, layer normalisation, gradient clipping, chronological early
stopping); no compiler, Python or deep-learning library is needed.

The Python implementation that preceded this package is preserved on the branch
[`DHAE-claude`](https://github.com/mmadoliat/DHAE/tree/DHAE-claude).

## Installation

```r
# install.packages("remotes")
remotes::install_github("mmadoliat/DHAE", build_vignettes = TRUE)
```

or, from a clone of the repository, `R CMD build DHAE && R CMD INSTALL DHAE_0.1.0.tar.gz`.

## Example

```r
library(DHAE)
sim <- sim_nonlinear(N = 500, seed = 1)
Xtr <- sim$X[1:495, ]
fit <- fae(Xtr, K = 5, grid = sim$grid, n_basis = 12)    # paper's simulation settings (~25 s)
fc  <- fae_forecast(fit, h = 5)                           # VAR(1) on the latent series
rel_mse(fc$forecast, sim$X_clean[496:500, ])
fp  <- fpca_forecast(Xtr, K = 5, n_basis = 12, h = 5, grid = sim$grid)
rel_mse(fp$forecast, sim$X_clean[496:500, ])
```

See `vignette("DHAE")` for a short tour including a hybrid example.

## Reproducibility

Scripts reproducing the paper are installed in `system.file("reproducibility", package = "DHAE")`
(source: [`inst/reproducibility`](inst/reproducibility)):

* `simulation/tune_fae.R`, `simulation/run_simulation.R`, `simulation/summarize_simulation.R`,
  `simulation/make_paper_tables_figures.R`: the simulation study of Appendix A (parallel PSOCK
  runner; one configuration list at the top of `run_simulation.R`). The results reported in the
  paper (100 replications, both benchmarks) and the LaTeX/pgfplots sources of Tables A1-A4 and
  Figures A1-A2 are in `inst/reproducibility/results/simulation`;
* `realdata/fertility.R`, `realdata/metro.R`: the two real-data analyses; their outputs are in
  `inst/reproducibility/results/realdata`.

## Validation

The R implementation was checked against the Python/PyTorch code used for the paper:
B-spline bases, FPCA + VAR(1) and VAR order selection agree to machine precision; started
from the same initial weights, the R FAE reproduces the PyTorch training trajectory and the
paper's fertility forecast error (relMSE 0.006102 vs 0.006101); simulation generators are
distributionally equivalent; the Metro preprocessing reproduces the notebook's 1,214 days and
49 variables. Hand-written gradients are tested against finite differences.

## License

GPL-3. The Metro Interstate Traffic Volume data (Hogue, 2019, UCI Machine Learning Repository,
doi:10.24432/C5X60B) are distributed under CC BY 4.0. The fertility rates correspond to the
Human Fertility Database series for the U.S.A.; please cite the HFD when using them.
