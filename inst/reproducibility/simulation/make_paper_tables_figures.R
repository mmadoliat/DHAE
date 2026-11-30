#!/usr/bin/env Rscript
# Tables and figures of the simulation appendix (Appendix A of the manuscript),
# written as LaTeX/pgfplots source so that they can be \input into the paper.
#
#   Rscript make_paper_tables_figures.R            # after tune_fae.R and run_simulation.R
#
# Reads CONFIG (top of run_simulation.R), <out_dir>/sim_results_all.csv and
# <out_dir>/fae_choice.csv. Writes into <out_dir>/paper/:
#   theory_floors.csv      in-sample linear floors R_{K,B} and basis floors R_{beta,B}
#                          of the noise-free training curves (Proposition 3)
#   gaussian_factors.csv   Proposition 2 factors 1 + sigma^2/nu_d and d sigma^2/R_* for the
#                          linear benchmark (noise sigma_eta and sigma_eta/6, i.e. ~5% noise)
#   table_candidates.tex   Table A1 (candidate FAE configurations and the selection)
#   table_recon.tex        Table A2 (reconstruction relMSE, mean (SD))
#   table_forecast.tex     Table A3 (forecast relMSE, mean (SD), oracle row)
#   table_theory.tex       Table A4 (theory-predicted vs simulated reconstruction relMSE)
#   sim_examples.tex       Figure A1 (pgfplots; needs \usepgfplotslibrary{groupplots})
#   sim_boxplots.tex       Figure A2 (pgfplots; needs groupplots and statistics libraries)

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
pdir <- file.path(cfg$out_dir, "paper"); dir.create(pdir, recursive = TRUE, showWarnings = FALSE)
res <- utils::read.csv(file.path(cfg$out_dir, "sim_results_all.csv"), stringsAsFactors = FALSE)
choice <- utils::read.csv(file.path(cfg$out_dir, "fae_choice.csv"), stringsAsFactors = FALSE)
Kg <- cfg$K_grid; Bg <- cfg$B_grid; J <- 100L; L <- cfg$L
scen <- c("linear", "nonlinear"); cap1 <- function(s) paste0(toupper(substr(s, 1, 1)), substring(s, 2))
g6 <- function(v) sprintf("%.6g", v)
f4 <- function(v) sprintf("%.4f", v)

## ---- theoretical floors on the noise-free training curves --------------------------
floor_one <- function(sc, s) {
  d <- if (sc == "linear") sim_linear(seed = s, noise_sd = 0) else sim_nonlinear(seed = s, noise_sd = 0)
  X <- d$X_clean; Xtr <- X[seq_len(nrow(X) - L), , drop = FALSE]
  Tn <- nrow(Xtr); Jn <- ncol(Xtr)
  S <- crossprod(sweep(Xtr, 2, colMeans(Xtr))) / Tn
  v <- mean((Xtr - mean(Xtr))^2)
  row <- data.frame(scenario = sc, seed = s, var_tr = v)
  for (B in Bg) {
    Phi <- bspline_basis(B, d$grid)
    P <- Phi %*% solve(crossprod(Phi), t(Phi)); PSP <- P %*% S %*% P
    ev <- sort(eigen((PSP + t(PSP)) / 2, symmetric = TRUE, only.values = TRUE)$values, decreasing = TRUE)
    bf <- sum(diag(S)) - sum(diag(PSP))
    row[[paste0("basis_B", B)]] <- bf / (Jn * v)
    for (K in Kg) row[[paste0("floor_K", K, "_B", B)]] <- (bf + sum(ev[-seq_len(K)])) / (Jn * v)
  }
  row
}
seeds <- sort(unique(res$seed))
fl <- do.call(rbind, c(lapply(seeds, function(s) floor_one("linear", s)),
                       lapply(seeds, function(s) floor_one("nonlinear", s))))
utils::write.csv(fl, file.path(pdir, "theory_floors.csv"), row.names = FALSE)

## ---- Proposition 2 factors for the linear benchmark (population covariance) ----------
p2 <- function(s, sig) {
  d <- sim_linear(seed = s, noise_sd = 0); A <- d$A; dd <- nrow(A)
  S <- matrix(solve(diag(dd^2) - kronecker(A, A), as.vector(d$params$sigma_h^2 * diag(dd))), dd, dd)
  Lm <- d$basis %*% t(d$W2) %*% t(d$W1)
  nu <- sort(eigen(Lm %*% S %*% t(Lm), symmetric = TRUE, only.values = TRUE)$values, decreasing = TRUE)[1:dd]
  data.frame(seed = s, sigma_eta = sig, nu_d = nu[dd], factor = 1 + sig^2 / nu[dd],
             exact_ratio = dd / sum(nu / (nu + sig^2)), nu_d_below_sigma2 = nu[dd] < sig^2)
}
sig_lin <- cfg$scenarios$linear$noise_sd
gf <- do.call(rbind, c(lapply(seeds, p2, sig = sig_lin), lapply(seeds, p2, sig = sig_lin / 6)))
utils::write.csv(gf, file.path(pdir, "gaussian_factors.csv"), row.names = FALSE)

## ---- Table A1 ------------------------------------------------------------------------
cands <- rbind(c("C1", "$7\\times10^{-4}$", "0.06", "$2\\times10^{-4}$"),
               c("C2", "$1.5\\times10^{-3}$", "0.06", "$2\\times10^{-4}$"),
               c("C3", "$1.5\\times10^{-3}$", "0.06", "$10^{-5}$"),
               c("C4", "$7\\times10^{-4}$", "0.15", "$2\\times10^{-4}$"))
tl <- c("\\begin{tabular}{@{}lccc@{\\hspace{1.2cm}}llccccc@{}}", "\\toprule",
        paste0("Candidate & Learning rate & Init.\\ SD & $\\lambda$ & Benchmark & $K$ & $B=", Bg[1], "$ & ",
               paste(Bg[-1], collapse = " & "), " \\\\"), "\\midrule")
i <- 0L
for (s in scen) for (K in Kg) {
  i <- i + 1L
  sel <- vapply(Bg, function(B) choice$cand[choice$scenario == s & choice$K == K & choice$B == B], "")
  left <- if (i <= nrow(cands)) paste(cands[i, ], collapse = " & ") else " & & & "
  tl <- c(tl, paste0(left, " & ", if (K == Kg[1]) cap1(s) else "", " & ", K, " & ", paste(sel, collapse = " & "), " \\\\"))
}
writeLines(c(tl, "\\bottomrule", "\\end{tabular}"), file.path(pdir, "table_candidates.tex"))

## ---- Tables A2 and A3 ----------------------------------------------------------------
sim_table <- function(metric, caption, label, oracle = FALSE) {
  out <- c("\\begin{table}[!t]", "\\centering", paste0("\\caption{", caption, "}"), paste0("\\label{", label, "}"),
           "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}", "\\renewcommand{\\arraystretch}{1.1}", "\\resizebox{\\textwidth}{!}{%",
           "\\begin{tabular}{@{}llcccccc@{}}", "\\toprule",
           paste0("\\multirow{2}{*}{Scenario} & \\multirow{2}{*}{$B$} & ",
                  paste(sprintf("\\multicolumn{2}{c}{$K=%d$}", Kg), collapse = " & "), " \\\\"),
           "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}", "& & FPCA & FAE & FPCA & FAE & FPCA & FAE \\\\", "\\midrule")
  for (si in seq_along(scen)) {
    d <- res[res$scenario == scen[si], ]
    for (j in seq_along(Bg)) {
      cells <- character(0)
      for (K in Kg) {
        sub <- d[d$K == K & d$B == Bg[j], ]
        m <- c(mean(sub[[paste0("FPCA_", metric)]]), mean(sub[[paste0("FAE_", metric)]]))
        sdv <- c(stats::sd(sub[[paste0("FPCA_", metric)]]), stats::sd(sub[[paste0("FAE_", metric)]]))
        txt <- sprintf("%.4f (%.4f)", m, sdv)
        best <- round(m, 4) == min(round(m, 4))
        txt[best] <- paste0("\\textbf{", txt[best], "}")
        cells <- c(cells, txt)
      }
      first <- if (j == 1L) paste0("\\multirow{", length(Bg), "}{*}{", cap1(scen[si]), "}") else ""
      out <- c(out, paste0(first, " & $", Bg[j], "$ & ", paste(cells, collapse = " & "), " \\\\"))
    }
    if (oracle) {
      o <- d$ORACLE_fore[!duplicated(d$seed)]
      out <- c(out, "\\cmidrule(l){2-8}", paste0(" & Oracle & \\multicolumn{6}{c}{", sprintf("%.4f (%.4f)", mean(o), stats::sd(o)), "} \\\\"))
    }
    out <- c(out, if (si == 1L) "\\midrule" else "\\bottomrule")
  }
  c(out, "\\end{tabular}%", "}", "\\end{table}")
}
bold_note <- "the smaller mean in each pair is in bold (both when they agree to four decimals)."
writeLines(sim_table("recon", paste0("Reconstruction accuracy of FPCA and FAE under the linear and nonlinear amplitude--phase simulation benchmarks. Entries report the mean relMSE across ", length(seeds), " simulation replications, with standard deviations in parentheses; ", bold_note), "tab:sim_fae_fpca"),
           file.path(pdir, "table_recon.tex"))
writeLines(sim_table("fore", paste0("Out-of-sample forecasting accuracy of FPCA+VAR and FAE+VAR under the linear and nonlinear amplitude--phase simulation benchmarks. Entries report the mean relMSE across ", length(seeds), " simulation replications, with standard deviations in parentheses; ", bold_note, " Forecasting errors are evaluated over the five held-out curves. The rows labelled Oracle give the relMSE of the oracle forecast that uses the true latent state at the forecast origin (Proposition~\\ref{prop:fore}(c)), which does not depend on $K$ or $B$."), "tab:sim_fae_fpca2", oracle = TRUE),
           file.path(pdir, "table_forecast.tex"))

## ---- Table A4 ------------------------------------------------------------------------
M <- merge(res, fl, by = c("scenario", "seed"))
Bt <- 12
tt <- c("\\begin{table}[!t]", "\\centering",
        paste0("\\caption{Theoretical reference values (Proposition~\\ref{prop:floor} and Remark~\\ref{rem:noise}) and simulated reconstruction relMSE for $B=", Bt, "$, averaged over the ", length(seeds), " replications. $R_{K,B}$ is the in-sample linear floor of the noise-free training curves, $K\\sigma_\\eta^2/\\{J\\operatorname{Var}(\\mathbf x^{\\mathrm{ref}})\\}$ the noise term of a rank-$K$ projection, and $R_{\\beta,B}$ the basis floor that binds every reconstruction in the span of the $B$ output basis functions, including the FAE. FPCA is predicted to attain approximately $R_{K,B}$ plus the noise term.}"),
        "\\label{tab:sim_theory}", "\\small", "\\begin{tabular}{@{}llcccccc@{}}", "\\toprule",
        "Benchmark & $K$ & $R_{K,B}$ & Noise term & Predicted FPCA & FPCA & FAE & $R_{\\beta,B}$ \\\\", "\\midrule")
for (si in seq_along(scen)) {
  for (K in Kg) {
    g <- M[M$scenario == scen[si] & M$K == K & M$B == Bt, ]
    sig <- cfg$scenarios[[scen[si]]]$noise_sd
    flo <- g[[paste0("floor_K", K, "_B", Bt)]]; nz <- K * sig^2 / (J * g$var_tr)
    lead <- if (K == Kg[1]) paste0("\\multirow{3}{*}{", cap1(scen[si]), "}") else ""
    tt <- c(tt, paste0(lead, " & ", K, " & ", f4(max(mean(flo), 0)), " & ", f4(mean(nz)), " & ", f4(mean(flo + nz)), " & ",
                       f4(mean(g$FPCA_recon)), " & ", f4(mean(g$FAE_recon)), " & ", f4(max(mean(g[[paste0("basis_B", Bt)]]), 0)), " \\\\"))
  }
  tt <- c(tt, if (si == 1L) "\\midrule" else "\\bottomrule")
}
writeLines(c(tt, "\\end{tabular}", "\\end{table}"), file.path(pdir, "table_theory.tex"))

## ---- Figure A2: boxplots ----------------------------------------------------------------
FP <- c("3" = "F5C9A6", "5" = "E0773A", "7" = "9C4317"); FA <- c("3" = "B9DED7", "5" = "3C9D90", "7" = "15544B")
rgbspec <- function(h) sprintf("{rgb,255:red,%d;green,%d;blue,%d}", strtoi(substr(h, 1, 2), 16L), strtoi(substr(h, 3, 4), 16L), strtoi(substr(h, 5, 6), 16L))
bstats <- function(x) {
  x <- sort(x); q <- stats::quantile(x, c(.25, .5, .75), names = FALSE, type = 7); iqr <- q[3] - q[1]
  lo <- min(x[x >= q[1] - 1.5 * iqr]); hi <- max(x[x <= q[3] + 1.5 * iqr])
  list(q = q, lo = lo, hi = hi, out = x[x < lo | x > hi])
}
nB <- length(Bg)
fig <- c("% Generated by make_paper_tables_figures.R -- pgfplots boxplots of relMSE (log scale)", "\\begin{tikzpicture}",
         "\\begin{groupplot}[group style={group size=2 by 2, horizontal sep=0.35cm, vertical sep=1.05cm, y descriptions at=edge left},",
         sprintf("  width=7.4cm, height=5.2cm, ymode=log, log basis y=10, xmin=0.45, xmax=%s,", g6(nB + 0.55)),
         paste0("  xtick={", paste(seq_len(nB), collapse = ","), "}, xticklabels={", paste(Bg, collapse = ","), "},"),
         "  tick label style={font=\\scriptsize}, label style={font=\\small}, title style={font=\\small, yshift=-0.6ex},",
         "  ymajorgrids, major grid style={draw=black!10}, boxplot/draw direction=y, boxplot/box extend=0.11, boxplot/whisker extend=0.06,",
         "  log ticks with fixed point, every axis plot/.append style={line width=0.35pt}]")
offs <- seq(-2.5, 2.5, length.out = 6) * 0.135
titles <- c(recon_linear = "(a) Reconstruction, linear", recon_nonlinear = "(b) Reconstruction, nonlinear",
            fore_linear = "(c) Forecast, linear", fore_nonlinear = "(d) Forecast, nonlinear")
oracle_med <- vapply(scen, function(s) { d <- res[res$scenario == s, ]; stats::median(d$ORACLE_fore[!duplicated(d$seed)]) }, 0)
for (metric in c("recon", "fore")) {
  cols <- c(paste0("FPCA_", metric), paste0("FAE_", metric))
  ymin <- min(res[cols]) / 1.4; ymax <- max(res[cols]) * 1.4
  for (s in scen) {
    d <- res[res$scenario == s, ]
    opts <- c(sprintf("title={%s}", titles[[paste0(metric, "_", s)]]), sprintf("ymin=%s, ymax=%s", g6(ymin), g6(ymax)))
    if (s == "linear") opts <- c(opts, "ylabel={relMSE (log scale)}")
    if (metric == "fore") opts <- c(opts, "xlabel={Basis dimension $B$}")
    fig <- c(fig, paste0("\\nextgroupplot[", paste(opts, collapse = ", "), "]"))
    for (i in seq_len(nB - 1)) fig <- c(fig, sprintf("\\draw[black!12] (axis cs:%s,%s) -- (axis cs:%s,%s);", g6(i + 0.5), g6(ymin), g6(i + 0.5), g6(ymax)))
    series <- c(lapply(Kg, function(K) list(m = "FPCA", K = K, col = FP[[as.character(K)]])),
                lapply(Kg, function(K) list(m = "FAE", K = K, col = FA[[as.character(K)]])))
    for (bi in seq_along(Bg)) for (si in seq_along(series)) {
      se <- series[[si]]; x <- d[d$K == se$K & d$B == Bg[bi], paste0(se$m, "_", metric)]
      if (!length(x)) next
      b <- bstats(x); pos <- bi + offs[si]
      fig <- c(fig, sprintf("\\addplot[boxplot prepared={lower whisker=%s, lower quartile=%s, median=%s, upper quartile=%s, upper whisker=%s, draw position=%.3f}, draw=black!80, fill=%s, mark=+, mark size=0.9pt, mark options={black!60}] coordinates {%s};",
                            g6(b$lo), g6(b$q[1]), g6(b$q[2]), g6(b$q[3]), g6(b$hi), pos, rgbspec(se$col),
                            paste(sprintf("(0,%s)", g6(b$out)), collapse = " ")))
    }
    if (metric == "fore")
      fig <- c(fig, sprintf("\\addplot[densely dashed, line width=0.6pt, black!70, forget plot] coordinates {(0.45,%s) (%s,%s)};",
                            g6(oracle_med[[s]]), g6(nB + 0.55), g6(oracle_med[[s]])))
  }
}
sw <- function(h) sprintf("\\tikz\\draw[draw=black!80, fill=%s] (0,0) rectangle (0.32,0.18);", rgbspec(h))
fig <- c(fig, "\\end{groupplot}",
         "\\matrix[matrix of nodes, anchor=north, nodes={font=\\scriptsize, anchor=west, inner sep=1.5pt}, column sep=2pt, row sep=1pt] at ($(group c1r2.south)!0.5!(group c2r2.south)+(0,-0.95cm)$) {",
         paste0(paste(sprintf("%s & FPCA, $K=%d$", vapply(Kg, function(K) sw(FP[[as.character(K)]]), ""), Kg), collapse = " & "),
                " & \\tikz\\draw[densely dashed, line width=0.6pt, black!70] (0,0.09) -- (0.45,0.09); & oracle forecast (median) \\\\"),
         paste0(paste(sprintf("%s & FAE, $K=%d$", vapply(Kg, function(K) sw(FA[[as.character(K)]]), ""), Kg), collapse = " & "), " & &  \\\\"),
         "};", "\\end{tikzpicture}")
writeLines(fig, file.path(pdir, "sim_boxplots.tex"))

## ---- Figure A1: example curves ------------------------------------------------------------
idx <- c(1, 100, 200, 300, 400, 495); s0 <- seeds[1]
vir <- c("471265", "3E4989", "2A758E", "1E9E88", "51C468", "BDDE26")
ex <- c(sprintf("%% Generated from DHAE::sim_linear/sim_nonlinear (seed %d)", s0), "\\begin{tikzpicture}",
        "\\begin{groupplot}[group style={group size=2 by 1, horizontal sep=1.9cm}, width=7.4cm, height=5.0cm,",
        "  tick label style={font=\\scriptsize}, scaled y ticks=false, yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=2}, label style={font=\\small}, title style={font=\\small, yshift=-0.6ex}, every axis plot/.append style={line width=0.7pt}]")
for (s in scen) {
  d <- if (s == "linear") sim_linear(seed = s0, noise_sd = cfg$scenarios$linear$noise_sd) else sim_nonlinear(seed = s0, noise_sd = cfg$scenarios$nonlinear$noise_sd)
  ttl <- if (s == "linear") "(a) Linear benchmark" else "(b) Nonlinear amplitude--phase benchmark"
  ex <- c(ex, sprintf("\\nextgroupplot[title={%s}, xlabel={$s$}, ylabel={$X_t(s)$}, xmin=%s, xmax=%s]", ttl, g6(min(d$grid)), g6(max(d$grid))))
  ex <- c(ex, paste0("\\addplot[only marks, mark=*, mark size=0.55pt, black!45, forget plot] coordinates {",
                     paste(sprintf("(%s,%s)", sprintf("%.4g", d$grid), sprintf("%.5g", d$X[idx[length(idx)], ])), collapse = " "), "};"))
  for (k in seq_along(idx))
    ex <- c(ex, paste0("\\addplot[color=", rgbspec(vir[k]), ", forget plot] coordinates {",
                       paste(sprintf("(%s,%s)", sprintf("%.4g", d$grid), sprintf("%.5g", d$X_clean[idx[k], ])), collapse = " "), "};"))
}
ex <- c(ex, "\\end{groupplot}",
        sprintf("\\node[anchor=north, font=\\scriptsize, align=center] at ($(group c1r1.south)!0.5!(group c2r1.south)+(0,-1.0cm)$) {Noise-free curves at $t=%s$ (dark to light); grey dots: observed curve at $t=%d$};",
                paste(idx, collapse = ","), idx[length(idx)]),
        "\\end{tikzpicture}")
writeLines(ex, file.path(pdir, "sim_examples.tex"))
message("LaTeX tables and pgfplots figures written to ", pdir)
