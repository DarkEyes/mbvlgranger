# Baselines from the R package VLTimeCausality (CRAN) on the pairs listed in manifest.csv.
#
# Run from a terminal, in a new R session:   Rscript run_vl.R
# No path needs editing. The script finds its own folder.
#
# Methods (the same calls as in the benchmark of the paper, mb_vlgc_benchmark/run_r.R):
#   VLGC  Variable-Lag Granger causality          VLGrangerFunc(Y, X, maxLag)$XgCsY
#   TE    transfer entropy                        RTransferEntropy::transfer_entropy(x = X, y = Y, nboot = 0),
#                                                 yes if TE(X -> Y) / TE(Y -> X) > 1
#   VLTE  Variable-Lag transfer entropy           VLTransferEntropy(Y, X, maxLag)$XgCsY_trns
# maxLag is the maximum delay of the pair in manifest.csv. Every method of the paper gets the same maximum delay.
# Each pair is tested in both directions: fwd is "x causes y" (the true direction), rev is "y causes x".
#
# Outputs, in this folder:
#   vl_results.csv   one row per pair. It is saved after every pair. A restarted run skips the finished pairs.
#   vl_timing.txt    seconds per pair and the projected time of the full run
#   vl_session.txt   R version and package versions

root <- local({
  a <- commandArgs(FALSE)
  f <- sub("^--file=", "", a[grep("^--file=", a)])
  if (length(f) > 0) return(dirname(normalizePath(f[1])))
  for (i in rev(seq_len(sys.nframe()))) {
    o <- sys.frame(i)$ofile
    if (!is.null(o)) return(dirname(normalizePath(o)))
  }
  getwd()
})

if (!requireNamespace("VLTimeCausality", quietly = TRUE))
  install.packages("VLTimeCausality", repos = "https://cloud.r-project.org")
suppressPackageStartupMessages(library(VLTimeCausality))

man <- read.csv(file.path(root, "manifest.csv"), stringsAsFactors = FALSE, colClasses = "character")
out_file <- file.path(root, "vl_results.csv")
res <- if (file.exists(out_file)) read.csv(out_file, stringsAsFactors = FALSE, colClasses = "character") else NULL
done <- if (is.null(res)) character(0) else res$id

writeLines(c(R.version.string,
             paste("VLTimeCausality", as.character(utils::packageVersion("VLTimeCausality"))),
             paste("RTransferEntropy", as.character(utils::packageVersion("RTransferEntropy"))),
             paste("dtw", as.character(utils::packageVersion("dtw")))),
           file.path(root, "vl_session.txt"))

# Run one call. Return its value, its error message (empty if none), and its running time in seconds.
safe <- function(f) {
  t0 <- proc.time()[["elapsed"]]
  err <- ""
  val <- withCallingHandlers(
    tryCatch(f(), error = function(e) { err <<- conditionMessage(e); NULL }),
    warning = function(w) invokeRestart("muffleWarning"))
  list(val = val, err = err, sec = proc.time()[["elapsed"]] - t0)
}
pick <- function(v, k) if (is.null(v) || is.null(v[[k]]) || length(v[[k]]) == 0) NA else v[[k]][[1]]

# All three methods for the question "does X cause Y?".
one <- function(Y, X, H, seed) {
  set.seed(seed)
  a <- safe(function() VLGrangerFunc(Y = Y, X = X, maxLag = H))
  b <- safe(function() {
    fit <- RTransferEntropy::transfer_entropy(x = X, y = Y, nboot = 0, quiet = TRUE)
    as.numeric(fit$coef[1] / fit$coef[2])
  })
  set.seed(seed + 1L)
  d <- safe(function() VLTransferEntropy(Y = Y, X = X, maxLag = H))
  te_ratio <- if (is.null(b$val)) NA else b$val
  c(vlgc = pick(a$val, "XgCsY"), vlgc_ftest = pick(a$val, "XgCsY_ftest"), vlgc_bic = pick(a$val, "XgCsY_BIC"),
    vlgc_p = pick(a$val, "p.val"), vlgc_ratio = pick(a$val, "BICDiffRatio"),
    vlgc_delay = if (is.null(a$val)) NA else pick(a$val$follOut, "optDelay"),
    te = !is.na(te_ratio) && te_ratio > 1, te_ratio = te_ratio,
    vlte = pick(d$val, "XgCsY_trns"), vlte_ratio = as.numeric(pick(d$val, "TEratio")),
    vlgc_sec = round(a$sec, 2), te_sec = round(b$sec, 2), vlte_sec = round(d$sec, 2),
    vlgc_err = a$err, te_err = b$err, vlte_err = d$err)
}

todo <- which(!(man$id %in% done))
cat(sprintf("%d pairs in manifest.csv, %d already finished, %d to run\n", nrow(man), length(done), length(todo)))
for (k in seq_along(todo)) {
  i <- todo[k]
  dat <- read.csv(file.path(root, "data", man$file[i]))
  H <- as.integer(man$max_delay[i])
  t0 <- proc.time()[["elapsed"]]
  fwd <- one(Y = dat$y, X = dat$x, H = H, seed = 1000L + 2L * i)
  rev <- one(Y = dat$x, X = dat$y, H = H, seed = 500000L + 2L * i)
  sec <- proc.time()[["elapsed"]] - t0
  names(fwd) <- paste0(names(fwd), "_fwd")
  names(rev) <- paste0(names(rev), "_rev")
  row <- c(id = man$id[i], group = man$group[i], family = man$family[i], n = man$n[i], max_delay = man$max_delay[i],
           fwd, rev, seconds = round(sec, 1))
  res <- rbind(res, as.data.frame(as.list(as.character(row)), col.names = names(row), stringsAsFactors = FALSE))
  write.csv(res, out_file, row.names = FALSE)
  cat(sprintf("%4d of %d  %-28s VLGC %s/%s  TE %s/%s  VLTE %s/%s  %.1f s\n", k, length(todo), man$id[i],
              fwd[["vlgc_fwd"]], rev[["vlgc_rev"]], fwd[["te_fwd"]], rev[["te_rev"]],
              fwd[["vlte_fwd"]], rev[["vlte_rev"]], sec))
  flush.console()
}

# Running time per pair, and the projected time of the full run (420 simulation pairs and 270 CAMELS pairs).
if (!is.null(res)) {
  s <- as.numeric(res$seconds)
  per <- tapply(s, res$group, mean)
  lines <- c("Mean seconds per pair (both directions, three methods), by group:",
             sprintf("  %-8s %8.1f s  (%d pairs)", names(per), per, as.integer(table(res$group)[names(per)])))
  if (all(c("sim", "camels") %in% names(per)))
    lines <- c(lines, sprintf("Projected time of the full run on one core: %.0f minutes",
                              (420 * per[["sim"]] + 270 * per[["camels"]]) / 60))
  errs <- unlist(res[, grep("_err_", names(res)), drop = FALSE])
  lines <- c(lines, sprintf("Calls with an error: %d of %d", sum(errs != "" & !is.na(errs)), length(errs)))
  writeLines(lines, file.path(root, "vl_timing.txt"))
  cat(lines, sep = "\n")
}
