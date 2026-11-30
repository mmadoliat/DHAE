# Reproducibility files

Scripts that reproduce the analyses of *Hybrid Autoencoders with Shared Temporal Latent
Dynamics for Forecasting* with the `DHAE` package. Install the package first
(`R CMD INSTALL DHAE_<version>.tar.gz`, or `remotes::install_github("mmadoliat/DHAE")`),
then run the scripts from any directory, e.g. `Rscript inst/reproducibility/realdata/fertility.R`.
All outputs are written below `inst/reproducibility/results/` (override with `--out=<dir>`).

```
simulation/
  run_simulation.R        CONFIG list at the top (single source of truth) + parallel runner
  tune_fae.R              FAE candidate selection on pilot replications -> fae_choice.csv
  summarize_simulation.R  summary.csv, LaTeX tables, boxplot data and boxplots.pdf
  make_paper_tables_figures.R  Tables A1-A4 and Figures A1-A2 of the paper (LaTeX/pgfplots)
realdata/
  fertility.R             Section 3.1 (U.S. fertility, FPCA vs FAE)
  fertility_torch_init_seed2026.csv   initial FAE weights drawn by PyTorch for seed 2026
  metro.R                 Section 3.2 (Metro traffic, HPCA vs HAE)
results/
  realdata/               outputs of fertility.R and metro.R (see below)
  simulation/             results of the simulation study reported in Appendix A of the paper
```

## Simulation study

The design is set in the `CONFIG` list at the top of `simulation/run_simulation.R`:

| setting | value |
|---|---|
| benchmarks | `linear` (`sim_linear()`), `nonlinear` (`sim_nonlinear()`), N = 500, J = 100, L = 5 |
| measurement noise | absolute SDs `noise_sd` per benchmark: 0.14 (linear) and 0.010 (nonlinear), about 0.30 x the median SD of the noise-free curves over 1,000 replications (0.464 and 0.0334; `sim_noise_sd()`) |
| grids | K in {3, 5, 7}, B in {8, 10, 12, 14, 16} |
| replications | R = 100, evaluation seeds 20001-20100; pilot seeds 90001-90006 (tuning only) |
| FAE | B-128-K / K-128-B, tanh, Adam (wd 1e-6), batch 64, <= 1500 epochs, validation every 25 epochs on the last 15 % of the training curves, refit on all 495 curves for the best number of epochs; candidate C1-C4 (`fae_candidates()`) selected per benchmark and (K, B) |
| FPCA | `fpca_forecast()`: least-squares B-spline projection, weighted SVD, raw-mean add-back |
| VAR | VAR(1) with intercept, ridge 1e-6 (both methods) |
| oracle | `sim_oracle_forecast()`: exact conditional mean (linear); Monte Carlo mean over 2000 paths given the true latent and AR(1)-trend states at the forecast origin (nonlinear) |

```
Rscript simulation/tune_fae.R                 # 2 x 15 x 4 x 6 = 720 fits  -> results/simulation/fae_choice.csv
Rscript simulation/run_simulation.R           # 2 x 100 x 15 = 3000 cells  -> results/simulation/sim_results_all.csv
Rscript simulation/summarize_simulation.R     # tables and figures
Rscript simulation/make_paper_tables_figures.R  # Tables A1-A4, Figures A1-A2 (pgfplots) -> results/simulation/paper/
```

Command-line overrides (`--seeds=20001:20010`, `--scenarios=linear`, `--K=5`, `--B=12`,
`--workers=8`, `--choice=C1`, `--out=<dir>`) are available for partial or smoke runs. Every
(benchmark, seed, K, B) cell is one task of a PSOCK cluster (`parallel::parLapplyLB`) and writes
its own CSV under `results/simulation/raw/`, so interrupted runs can be resumed by rerunning the
same command.

Run time (Windows, 24 logical cores, 22 workers): one FAE fit with the paper's settings takes
about 20 s on an idle core. The results in `results/simulation/` took 18 min (tuning, 720 fits)
and 66 min (evaluation, 3000 cells) with R 4.5.3 and DHAE 0.1.0.

Included results (`results/simulation/`): `fae_choice.csv` and `tuning_summary.csv` (tuning),
`sim_results_all.csv` (all 3000 cells), `summary.csv`, `run_info.txt`, and `paper/` (the LaTeX
tables, pgfplots figures and theoretical floors used in Appendix A of the paper). The per-task
raw CSVs are not version-controlled; rerunning the scripts recreates them.

Output columns of `sim_results_all.csv`: `scenario, seed, K, B, cand, noise_sd, FPCA_recon,
FAE_recon, FPCA_fore, FAE_fore, ORACLE_fore, best_epoch, clean_sd, var_ref_train, var_ref_test,
time_fpca, time_fae, time_task` (relMSE against the noise-free curves; `var_ref_*` are the relMSE
denominators of the training and test blocks).

## Real data

`realdata/fertility.R` (about 2 min) and `realdata/metro.R` (about 3 min; `--seeds=1:10` adds a
seed-sensitivity analysis of the HAE) reproduce Sections 3.1 and 3.2 of the revised paper with the settings stated in
the paper and in the original notebooks (see the headers of the scripts). Results:

* `fertility_results.csv`: FPCA and FAE forecast MSE / relMSE for 2019-2023 next to the paper's
  values; `fertility_validation.csv` (historical validation of the FPCA basis, penalty and VAR
  ridge and of the FAE ridge); `fertility_fae_seeds.csv` (FAE for 20 seeds);
  `fertility_forecasts.csv` / `.pdf`.
* `metro_table.csv` (Table 3 of the revised paper: reconstruction and forecast MSE, HPCA vs HAE, next to
  the paper's values), `metro_details.csv` (VAR orders, best epoch, weather-only contributions),
  `metro_weather29.csv`, `metro_hae_seeds.csv`, `metro_forecasts.csv` / `metro_hae_vs_hpca.pdf`.

The deterministic parts (FPCA, HPCA, VAR selection) reproduce the paper's numbers. The neural
networks depend on the random initialisation; R and PyTorch draw different initial weights for
the same seed, so single-seed results differ. Starting the R FAE from the weights PyTorch draws
for seed 2026 (`fertility_torch_init_seed2026.csv`) reproduces the paper's fertility FAE result.
