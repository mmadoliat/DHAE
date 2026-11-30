#!/usr/bin/env Rscript
# Summaries of the simulation study (reads CONFIG from run_simulation.R).
#
#   Rscript summarize_simulation.R
#
# Writes into CONFIG$out_dir:
#   summary.csv          mean, SD, median of every relMSE by benchmark x K x B,
#                        FAE win rates, oracle forecast relMSE, mean relMSE denominators
#   table_recon.tex      reconstruction relMSE, mean (SD), paper layout
#   table_forecast.tex   forecasting relMSE, mean (SD), paper layout (+ oracle row)
#   boxplot_data.csv     long format: scenario, seed, K, B, method, task, relMSE
#   boxplots.pdf         2 x 2 panels (reconstruction / forecast x benchmark), log axis

.this_dir <- local({
  a <- commandArgs(FALSE)
  f <- sub("^--file=", "", a[grep("^--file=", a)])
  if (length(f)) dirname(normalizePath(f[1L])) else getwd()
})
options(dhae.config_only = TRUE)
source(file.path(.this_dir, "run_simulation.R"))
options(dhae.config_only = FALSE)
cfg <- parse_config(CONFIG)

path <- file.path(cfg$out_dir, "sim_results_all.csv")
if (!file.exists(path)) stop("Run run_simulation.R first (", path, " not found).", call. = FALSE)
res <- utils::read.csv(path, stringsAsFactors = FALSE)
scen_order <- intersect(c("linear", "nonlinear"), unique(res$scenario))

# ---- summary table -------------------------------------------------------------
key <- c("scenario", "K", "B")
stat <- function(f) stats::aggregate(res[c("FPCA_recon", "FAE_recon", "FPCA_fore", "FAE_fore",
                                           "ORACLE_fore", "best_epoch", "clean_sd",
                                           "var_ref_train", "var_ref_test", "time_fae")],
                                     res[key], f)
mn <- stat(mean); sdv <- stat(stats::sd); md <- stat(stats::median)
summ <- mn[key]
for (v in c("FPCA_recon", "FAE_recon", "FPCA_fore", "FAE_fore", "ORACLE_fore")) {
  summ[[paste0(v, "_mean")]] <- mn[[v]]
  summ[[paste0(v, "_sd")]] <- sdv[[v]]
  summ[[paste0(v, "_median")]] <- md[[v]]
}
win <- stats::aggregate(cbind(FAE_wins_recon = res$FAE_recon < res$FPCA_recon,
                              FAE_wins_fore = res$FAE_fore < res$FPCA_fore), res[key], mean)
summ <- merge(summ, win, by = key)
summ$n_rep <- stats::aggregate(res$seed, res[key], length)$x
summ$best_epoch_mean <- mn$best_epoch
summ$clean_sd_mean <- mn$clean_sd
summ$var_ref_train_mean <- mn$var_ref_train
summ$var_ref_test_mean <- mn$var_ref_test
summ$time_fae_mean <- mn$time_fae
if ("cand" %in% names(res)) summ <- merge(summ, unique(res[c(key, "cand")]), by = key)
summ <- summ[order(match(summ$scenario, scen_order), summ$B, summ$K), ]
utils::write.csv(summ, file.path(cfg$out_dir, "summary.csv"), row.names = FALSE)

# ---- LaTeX tables (rows: benchmark x B; columns: K x {FPCA, FAE}) ------------------
# 4 decimals; values below 1e-3 in scientific notation (avoids "0.0000" entries)
fmt <- function(x) {
  vapply(x, function(v) {
    if (!is.finite(v)) return("--")
    if (v == 0 || abs(v) >= 1e-3) return(sprintf("%.4f", v))
    e <- floor(log10(abs(v)))
    sprintf("$%.2f{\\times}10^{%d}$", v / 10^e, e)
  }, "")
}
latex_table <- function(task, caption, label, oracle = FALSE) {
  Ks <- sort(unique(summ$K))
  out <- c("\\begin{table}[!t]", "\\centering", sprintf("\\caption{%s}", caption),
           sprintf("\\label{%s}", label), "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
           sprintf("\\begin{tabular}{@{}ll%s@{}}", strrep("c", 2 * length(Ks))), "\\toprule",
           paste0("\\multirow{2}{*}{Scenario} & \\multirow{2}{*}{$B$} & ",
                  paste(sprintf("\\multicolumn{2}{c}{$K=%d$}", Ks), collapse = " & "), " \\\\"),
           paste(sprintf("\\cmidrule(lr){%d-%d}", 3 + 2 * (seq_along(Ks) - 1), 4 + 2 * (seq_along(Ks) - 1)),
                 collapse = ""),
           paste0("& & ", paste(rep("FPCA & FAE", length(Ks)), collapse = " & "), " \\\\"), "\\midrule")
  for (s in scen_order) {
    Bs <- sort(unique(summ$B[summ$scenario == s]))
    for (i in seq_along(Bs)) {
      cells <- character(0)
      for (k in Ks) {
        r <- summ[summ$scenario == s & summ$B == Bs[i] & summ$K == k, ]
        if (!nrow(r)) { cells <- c(cells, "--", "--"); next }
        m <- c(r[[paste0("FPCA_", task, "_mean")]], r[[paste0("FAE_", task, "_mean")]])
        sd <- c(r[[paste0("FPCA_", task, "_sd")]], r[[paste0("FAE_", task, "_sd")]])
        txt <- sprintf("%s (%s)", fmt(m), fmt(sd))
        best <- which.min(m)
        txt[best] <- sprintf("\\textbf{%s}", txt[best])
        cells <- c(cells, txt)
      }
      lead <- if (i == 1L) sprintf("\\multirow{%d}{*}{%s}", length(Bs),
                                   paste0(toupper(substr(s, 1, 1)), substring(s, 2))) else ""
      out <- c(out, paste0(lead, " & $", Bs[i], "$ & ", paste(cells, collapse = " & "), " \\\\"))
    }
    if (oracle) {
      o <- res[res$scenario == s, c("seed", "ORACLE_fore")]
      o <- o[!duplicated(o$seed), "ORACLE_fore"]
      out <- c(out, sprintf("& \\multicolumn{%d}{l}{Oracle (true state at the origin): %s (%s)} \\\\",
                            1 + 2 * length(Ks), fmt(mean(o)), fmt(stats::sd(o))))
    }
    if (s != utils::tail(scen_order, 1)) out <- c(out, "\\midrule")
  }
  c(out, "\\bottomrule", "\\end{tabular}", "\\end{table}")
}
nrep <- max(summ$n_rep)
writeLines(latex_table("recon", sprintf(paste(
  "Reconstruction accuracy of FPCA and FAE under the linear and nonlinear amplitude--phase",
  "simulation benchmarks. Entries report the mean relMSE across %d simulation replications,",
  "with standard deviations in parentheses."), nrep), "tab:sim_fae_fpca"),
  file.path(cfg$out_dir, "table_recon.tex"))
writeLines(latex_table("fore", sprintf(paste(
  "Out-of-sample forecasting accuracy of FPCA+VAR and FAE+VAR under the linear and nonlinear",
  "amplitude--phase simulation benchmarks. Entries report the mean relMSE across %d simulation",
  "replications, with standard deviations in parentheses, over the %d held-out curves. The oracle",
  "row gives the conditional-mean forecast given the true latent state at the forecast origin."),
  nrep, cfg$L), "tab:sim_fae_fpca2", oracle = TRUE),
  file.path(cfg$out_dir, "table_forecast.tex"))

# ---- boxplot data and figure -------------------------------------------------------
long <- rbind(
  data.frame(res[c("scenario", "seed", "K", "B")], method = "FPCA", task = "recon", relMSE = res$FPCA_recon),
  data.frame(res[c("scenario", "seed", "K", "B")], method = "FAE", task = "recon", relMSE = res$FAE_recon),
  data.frame(res[c("scenario", "seed", "K", "B")], method = "FPCA", task = "forecast", relMSE = res$FPCA_fore),
  data.frame(res[c("scenario", "seed", "K", "B")], method = "FAE", task = "forecast", relMSE = res$FAE_fore))
orc <- res[!duplicated(res[c("scenario", "seed")]), ]
long <- rbind(long, data.frame(orc[c("scenario", "seed")], K = NA, B = NA, method = "ORACLE",
                               task = "forecast", relMSE = orc$ORACLE_fore))
utils::write.csv(long, file.path(cfg$out_dir, "boxplot_data.csv"), row.names = FALSE)

grDevices::pdf(file.path(cfg$out_dir, "boxplots.pdf"), width = 11, height = 8)
op <- graphics::par(mfrow = c(2, length(scen_order)), mar = c(5, 4.5, 3, 1))
panel <- 0L
for (task in c("recon", "forecast")) for (s in scen_order) {
  panel <- panel + 1L
  d <- long[long$scenario == s & long$task == task & long$method != "ORACLE", ]
  d$grp <- factor(sprintf("K%d B%d %s", d$K, d$B, d$method),
                  levels = unlist(lapply(sort(unique(d$K)), function(k) unlist(lapply(sort(unique(d$B)),
                    function(b) sprintf("K%d B%d %s", k, b, c("FPCA", "FAE")))))))
  graphics::boxplot(relMSE ~ grp, data = d, log = "y", las = 2, cex.axis = 0.6, outline = TRUE,
                    col = rep(c("grey80", "#5B8DB8"), length.out = nlevels(d$grp)), xlab = "",
                    ylab = "relMSE (log scale)",
                    main = sprintf("(%s) %s, %s", letters[panel],
                                   if (task == "recon") "reconstruction" else "forecasting", s))
  if (task == "forecast") {
    o <- long$relMSE[long$scenario == s & long$method == "ORACLE"]
    graphics::abline(h = stats::median(o), lty = 2, col = "firebrick")
  }
}
graphics::par(op)
grDevices::dev.off()
message("Summaries written to ", cfg$out_dir)
