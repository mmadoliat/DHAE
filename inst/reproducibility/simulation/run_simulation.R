#!/usr/bin/env Rscript
# Simulation study: FPCA + VAR(1) versus FAE + VAR(1) (and the oracle forecast)
# on the linear and nonlinear amplitude-phase benchmarks.
#
#   Rscript run_simulation.R                                   # full design below
#   Rscript run_simulation.R --seeds=20001 --choice=C1         # smoke run, fixed config
#   Rscript run_simulation.R --scenarios=linear --seeds=20001:20010 --workers=8
#
# Command-line overrides: --seeds, --pilot_seeds, --scenarios, --K, --B,
# --workers, --out, --choice (R expressions / comma lists).
#
# Every (scenario, seed, K, B) cell is one task on a PSOCK cluster
# (parallel::parLapplyLB); each writes
#   <out_dir>/raw/<scenario>/K<K>_B<B>/seed<seed>.csv
# so the run is restartable (finished tasks are skipped). At the end the raw
# files are combined into <out_dir>/cells/<scenario>_K<K>_B<B>.csv and
# <out_dir>/sim_results_all.csv. Requires the DHAE package to be installed.

## ---- CONFIG: single source of truth (also read by tune_fae.R and
## ---- summarize_simulation.R) ----------------------------------------------------
CONFIG <- list(
  scenarios = list(
    # Measurement noise sigma_eta = 0.30 x the median SD of the noise-free curves
    # (median over 1,000 replications of the generators: 0.464 linear, 0.0334
    # nonlinear; see DHAE::sim_noise_sd()), rounded to 0.14 and 0.010.
    # `design` may override any generator argument (see DHAE::sim_design()).
    linear    = list(noise_sd = 0.14,  design = list()),
    nonlinear = list(noise_sd = 0.010, design = list())
  ),
  K_grid = c(3, 5, 7),
  B_grid = c(8, 10, 12, 14, 16),
  R = 100,
  eval_seeds = 20001:20100,          # evaluation replications (the first R are used)
  pilot_seeds = 90001:90006,         # FAE tuning only (tune_fae.R)
  L = 5,                             # held-out curves (N = 500, J = 100 from sim_design())
  n_mc = 2000,                       # Monte Carlo paths of the nonlinear oracle
  candidates = c("C1", "C2", "C3", "C4"),   # names in DHAE::fae_candidates()
  choice_by_scenario = TRUE,         # tune separately for each benchmark and (K, B)
  fae_choice = "fae_choice.csv",     # written by tune_fae.R into out_dir, or a candidate name
  fae_seed = "data",                 # "data": FAE seed = data seed; or an integer
  n_workers = max(1L, parallel::detectCores() - 2L),
  out_dir = NULL                     # NULL: <this folder>/../results/simulation
)
## ---- end CONFIG ---------------------------------------------------------------------

.script_dir <- function() {
  a <- commandArgs(FALSE)
  f <- sub("^--file=", "", a[grep("^--file=", a)])
  if (length(f)) dirname(normalizePath(f[1L])) else getwd()
}

parse_config <- function(cfg = CONFIG, args = commandArgs(TRUE)) {
  get <- function(key) {
    hit <- grep(paste0("^--", key, "="), args, value = TRUE)
    if (length(hit)) sub(paste0("^--", key, "="), "", hit[1L]) else NULL
  }
  ev <- function(x) eval(parse(text = x))
  if (!is.null(x <- get("seeds"))) { cfg$eval_seeds <- ev(x); cfg$R <- length(cfg$eval_seeds) }
  if (!is.null(x <- get("pilot_seeds"))) cfg$pilot_seeds <- ev(x)
  if (!is.null(x <- get("scenarios"))) cfg$scenarios <- cfg$scenarios[strsplit(x, ",")[[1L]]]
  if (!is.null(x <- get("K"))) cfg$K_grid <- ev(x)
  if (!is.null(x <- get("B"))) cfg$B_grid <- ev(x)
  if (!is.null(x <- get("workers"))) cfg$n_workers <- as.integer(x)
  if (!is.null(x <- get("out"))) cfg$out_dir <- x
  if (!is.null(x <- get("choice"))) cfg$fae_choice <- x
  if (is.null(cfg$out_dir)) cfg$out_dir <- file.path(.script_dir(), "..", "results", "simulation")
  cfg$out_dir <- normalizePath(cfg$out_dir, winslash = "/", mustWork = FALSE)
  cfg
}

# Execute tasks (data frame with scenario, seed, K, B, cand, file) on a PSOCK
# cluster. Each task runs DHAE::run_sim_replication() for one (K, B) cell and
# writes one CSV (atomically, via a temporary file); errors go to <file>.err.
run_files <- function(todo, cfg, oracle = TRUE) {
  todo <- todo[!file.exists(todo$file), , drop = FALSE]
  if (!nrow(todo)) {
    message("all tasks already done")
    return(invisible(logical(0)))
  }
  nw <- max(1L, min(cfg$n_workers, nrow(todo)))
  message(sprintf("%s: %d tasks to run on %d workers", format(Sys.time()), nrow(todo), nw))
  for (d in unique(dirname(todo$file))) dir.create(d, recursive = TRUE, showWarnings = FALSE)
  # one BLAS thread per worker (inherited by the workers started below)
  Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1", MKL_NUM_THREADS = "1")
  one <- function(tk, cfg, oracle) {
    sc <- cfg$scenarios[[tk$scenario]]
    fs <- if (identical(cfg$fae_seed, "data")) tk$seed else as.integer(cfg$fae_seed)
    t0 <- proc.time()[["elapsed"]]
    res <- tryCatch(
      DHAE::run_sim_replication(tk$scenario, seed = tk$seed, K_grid = tk$K, B_grid = tk$B,
                                noise = sc$noise_sd, fae_config_by_KB = tk$cand, L = cfg$L,
                                design = if (length(sc$design)) sc$design else NULL,
                                fae_seed = fs, oracle = oracle, n_mc = cfg$n_mc),
      error = function(e) e)
    if (inherits(res, "error")) {
      writeLines(conditionMessage(res), sub("\\.csv$", ".err", tk$file))
      return(FALSE)
    }
    res$time_task <- proc.time()[["elapsed"]] - t0
    tmp <- paste0(tk$file, ".tmp")
    utils::write.csv(res, tmp, row.names = FALSE)
    file.rename(tmp, tk$file)
  }
  tl <- split(todo, seq_len(nrow(todo)))
  if (nw > 1L) {
    cl <- parallel::makePSOCKcluster(nw)
    on.exit(parallel::stopCluster(cl), add = TRUE)
    invisible(parallel::clusterEvalQ(cl, suppressPackageStartupMessages(library(DHAE))))
    ok <- parallel::parLapplyLB(cl, tl, one, cfg = cfg, oracle = oracle)
  } else {
    ok <- lapply(tl, one, cfg = cfg, oracle = oracle)
  }
  ok <- unlist(ok)
  message(sprintf("%s: %d of %d tasks succeeded", format(Sys.time()), sum(ok), length(ok)))
  invisible(ok)
}

read_raw <- function(files) {
  files <- files[file.exists(files)]
  if (!length(files)) return(NULL)
  do.call(rbind, lapply(files, utils::read.csv, stringsAsFactors = FALSE))
}

load_choice <- function(cfg) {
  ch <- cfg$fae_choice
  if (ch %in% names(DHAE::fae_candidates())) return(ch)
  path <- if (file.exists(ch)) ch else file.path(cfg$out_dir, ch)
  if (!file.exists(path)) {
    stop("FAE choice file '", path, "' not found: run tune_fae.R first, or pass ",
         "--choice=C1 (a candidate name) for a run with one fixed configuration.", call. = FALSE)
  }
  utils::read.csv(path, stringsAsFactors = FALSE)
}

main <- function() {
  suppressPackageStartupMessages(library(DHAE))
  cfg <- parse_config()
  dir.create(cfg$out_dir, recursive = TRUE, showWarnings = FALSE)
  choice <- load_choice(cfg)
  seeds <- utils::head(cfg$eval_seeds, cfg$R)
  tasks <- expand.grid(scenario = names(cfg$scenarios), seed = seeds, K = cfg$K_grid,
                       B = cfg$B_grid, stringsAsFactors = FALSE)
  tasks$cand <- vapply(seq_len(nrow(tasks)), function(i) {
    DHAE:::.cell_config(choice, tasks$K[i], tasks$B[i], tasks$scenario[i])$cand
  }, "")
  tasks$file <- file.path(cfg$out_dir, "raw", tasks$scenario, sprintf("K%d_B%d", tasks$K, tasks$B),
                          sprintf("seed%d.csv", tasks$seed))
  tasks <- tasks[order(tasks$seed, tasks$scenario, -tasks$B, tasks$K), ]
  t0 <- Sys.time()
  run_files(tasks, cfg, oracle = TRUE)
  res <- read_raw(tasks$file)
  if (is.null(res)) stop("No results were produced.", call. = FALSE)
  dir.create(file.path(cfg$out_dir, "cells"), showWarnings = FALSE)
  for (key in unique(paste(res$scenario, res$K, res$B))) {
    r <- res[paste(res$scenario, res$K, res$B) == key, ]
    utils::write.csv(r[order(r$seed), ],
                     file.path(cfg$out_dir, "cells", sprintf("%s_K%d_B%d.csv", r$scenario[1], r$K[1], r$B[1])),
                     row.names = FALSE)
  }
  utils::write.csv(res, file.path(cfg$out_dir, "sim_results_all.csv"), row.names = FALSE)
  writeLines(c(sprintf("finished: %s", format(Sys.time())),
               sprintf("wall time of this invocation: %.1f min",
                       as.numeric(difftime(Sys.time(), t0, units = "mins"))),
               sprintf("rows: %d (expected %d)", nrow(res), nrow(tasks)),
               sprintf("median / max FAE time per cell: %.1f / %.1f s",
                       stats::median(res$time_fae), max(res$time_fae)),
               sprintf("workers: %d; R %s; DHAE %s", cfg$n_workers, getRversion(),
                       utils::packageVersion("DHAE"))),
             file.path(cfg$out_dir, "run_info.txt"))
  message("Results in ", cfg$out_dir)
}

if (!isTRUE(getOption("dhae.config_only"))) main()
