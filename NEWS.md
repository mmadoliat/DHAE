# DHAE 0.1.0

* First release of the R package, replacing the Python package `hybridae` (kept on the
  branch `DHAE-claude`).
* `fae()`, `hae()`: functional and hybrid autoencoders trained in pure R (hand-written
  backpropagation; Adam/AdamW; tanh, ReLU, GELU, sigmoid, identity; optional layer
  normalisation; chronological early stopping with refit or best checkpoint).
* `fae_forecast()`, `hae_forecast()`, `var_fit()`, `var_forecast()`, `var_select()`.
* Baselines `fpca_forecast()` and `hpca_forecast()`; metric `rel_mse()`.
* Simulation benchmarks `sim_linear()`, `sim_nonlinear()`, oracle forecasts
  `sim_oracle_forecast()`, `sim_noise_sd()`, designs `sim_design()`, `fae_candidates()`,
  `fae_choice_paper()`, and the replication runner `run_sim_replication()`.
* Data `us_fertility` and the Metro loader `metro_traffic()`.
* Reproducibility scripts in `inst/reproducibility`.
