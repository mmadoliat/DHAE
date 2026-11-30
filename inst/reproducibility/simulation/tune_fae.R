#!/usr/bin/env Rscript
# FAE configuration selection on pilot replications.
#
# For every benchmark, (K, B) cell and candidate configuration (CONFIG$candidates,
# see DHAE::fae_candidates()) the FAE is fitted to the pilot data sets
# (CONFIG$pilot_seeds, never used for evaluation). The selected candidate
# minimises the mean over pilot seeds of
#     log(FAE reconstruction relMSE) + log(FAE forecast relMSE),
# separately for each benchmark (CONFIG$choice_by_scenario = TRUE) or pooled over
# the benchmarks (FALSE, as in the paper's original study).
#
#   Rscript tune_fae.R                 # uses CONFIG at the top of run_simulation.R
#   Rscript tune_fae.R --workers=20
#
# Output (in CONFIG$out_dir): tuning/raw/... (one CSV per task),
# tuning_results.csv, tuning_summary.csv and fae_choice.csv (read by
# run_simulation.R).

.this_dir <- local({
  a <- commandArgs(FALSE)
  f <- sub("^--file=", "", a[grep("^--file=", a)])
  if (length(f)) dirname(normalizePath(f[1L])) else getwd()
})
options(dhae.config_only = TRUE)
source(file.path(.this_dir, "run_simulation.R"))
options(dhae.config_only = FALSE)

suppressPackageStartupMessages(library(DHAE))
cfg <- parse_config(CONFIG)
dir.create(cfg$out_dir, recursive = TRUE, showWarnings = FALSE)
tasks <- expand.grid(scenario = names(cfg$scenarios), seed = cfg$pilot_seeds, K = cfg$K_grid,
                     B = cfg$B_grid, cand = cfg$candidates, stringsAsFactors = FALSE)
tasks$file <- file.path(cfg$out_dir, "tuning", "raw", tasks$scenario,
                        sprintf("K%d_B%d", tasks$K, tasks$B),
                        sprintf("%s_seed%d.csv", tasks$cand, tasks$seed))
tasks <- tasks[order(tasks$seed, tasks$scenario, -tasks$B, tasks$K, tasks$cand), ]
t0 <- Sys.time()
run_files(tasks, cfg, oracle = FALSE)
res <- read_raw(tasks$file)
if (is.null(res) || nrow(res) < nrow(tasks)) {
  stop("Some tuning tasks failed (see *.err files under ", file.path(cfg$out_dir, "tuning"), ").",
       call. = FALSE)
}
utils::write.csv(res, file.path(cfg$out_dir, "tuning_results.csv"), row.names = FALSE)

res$crit <- log(res$FAE_recon) + log(res$FAE_fore)
by <- if (isTRUE(cfg$choice_by_scenario)) c("scenario", "K", "B", "cand") else c("K", "B", "cand")
summ <- stats::aggregate(res[c("crit", "FAE_recon", "FAE_fore", "FPCA_recon", "FPCA_fore", "best_epoch")],
                         res[by], mean)
names(summ)[names(summ) == "crit"] <- "criterion"
summ <- summ[do.call(order, summ[by]), ]
utils::write.csv(summ, file.path(cfg$out_dir, "tuning_summary.csv"), row.names = FALSE)
grp <- setdiff(by, "cand")
choice <- do.call(rbind, lapply(split(summ, summ[grp], drop = TRUE), function(d) d[which.min(d$criterion), ]))
if (!isTRUE(cfg$choice_by_scenario)) {
  choice <- do.call(rbind, lapply(names(cfg$scenarios), function(s) cbind(scenario = s, choice)))
}
choice <- choice[order(choice$scenario, choice$K, choice$B), c("scenario", "K", "B", "cand", "criterion")]
utils::write.csv(choice, file.path(cfg$out_dir, "fae_choice.csv"), row.names = FALSE)
print(choice, row.names = FALSE)
message(sprintf("tuning wall time: %.1f min; choice written to %s",
                as.numeric(difftime(Sys.time(), t0, units = "mins")),
                file.path(cfg$out_dir, "fae_choice.csv")))
