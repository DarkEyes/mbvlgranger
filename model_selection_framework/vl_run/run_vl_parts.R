# Baselines from the R package VLTimeCausality (CRAN) on the pairs listed in manifest.csv.
#
# The same run as run_vl.R, split into parts that can run at the same time in several terminals.
# Run from a terminal:   Rscript run_vl_parts.R K N     (part K of N, for example 1 4, 2 4, 3 4, and 4 4)
# Part K takes the pairs whose row number in manifest.csv leaves the remainder K - 1 after division by N.
# Hence, no two parts take the same pair. Stop a running run_vl.R before starting the parts.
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
#   vl_results_partK.csv   one row per pair of part K. It is saved after every pair.
#                          A restarted part skips every pair that is finished in vl_results.csv or in any part file.
#   vl_session.txt         R version and package versions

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
args <- commandArgs(TRUE)
K <- if (length(args) >= 1) as.integer(args[1]) else 1L
N <- if (length(args) >= 2) as.integer(args[2]) else 1L
stopifnot(!is.na(K), !is.na(N), N >= 1, K >= 1, K <= N)
out_file <- file.path(root, sprintf("vl_results_part%d.csv", K))
res <- if (file.exists(out_file)) read.csv(out_file, stringsAsFactors = FALSE, colClasses = "character") else NULL
done <- character(0)
for (f in list.files(root, pattern = "^vl_results.*\\.csv$", full.names = TRUE))
  done <- c(done, read.csv(f, stringsAsFactors = FALSE, colClasses = "character")$id)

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

todo <- which(!(man$id %in% done) & (seq_len(nrow(man)) - 1L) %% N == K - 1L)
cat(sprintf("Part %d of %d: %d pairs in manifest.csv, %d already finished in all files, %d to run in this part\n",
            K, N, nrow(man), length(unique(done)), length(todo)))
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

cat(sprintf("Part %d of %d is finished.\n", K, N))
