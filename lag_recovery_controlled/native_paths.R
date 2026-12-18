# Reconstruct the original native R broadband DTW path for each frozen case.
args <- commandArgs(trailingOnly=TRUE)
out <- args[[1L]]
stopifnot(packageVersion("VLTimeCausality") == "0.1.5")
following <- getFromNamespace("followingRelation", "VLTimeCausality")
inputs <- subset(read.csv(file.path(out, "inputs.csv")), condition == "frozen")
old <- read.csv(gzfile("lag_recovery_final/native_vlgc.csv.gz"))
stopifnot(identical(unname(tools::md5sum(inputs$source_file)), inputs$source_md5))
sink <- gzfile(file.path(out, "native_paths.csv.gz"), "wt")
writeLines("case,peak,source_one_based,target_one_based", sink)
for (i in seq_len(nrow(inputs))) {
  row <- inputs[i, ]
  d <- R.matlab::readMat(row$source_file)
  x <- as.vector(d$x)
  y <- as.vector(d$y)
  fit <- following(Y=y, X=x, timeLagWindow=row$max_lag)
  ref <- old[old$dataset_id == row$case, ]
  stopifnot(length(y) == nrow(ref), all(fit$optDelay == ref$ccf_peak),
            all(as.vector(fit$optIndexVec) == ref$selected))
  if (fit$optDelay < 0L) {
    pairs <- data.frame(row$case, fit$optDelay, NA_integer_, NA_integer_)
  } else {
    cross <- stats::ccf(y, x, lag.max=row$max_lag, plot=FALSE)
    anchor <- which.max(abs(cross$acf))
    stopifnot(as.vector(cross$lag)[[anchor]] == fit$optDelay)
    signed_x <- if (cross$acf[[anchor]] < 0) -x else x
    alignment <- dtw::dtw(y, signed_x, step.pattern=dtw::symmetric2,
                          window.type="sakoechiba", window.size=fit$optDelay)
    pairs <- data.frame(row$case, fit$optDelay, alignment$index2, alignment$index1)
  }
  write.table(pairs, sink, sep=",", row.names=FALSE, col.names=FALSE, quote=FALSE)
}
close(sink)
cat("Verified installed R CCF peaks and hybrid exports for", nrow(inputs), "frozen cases. dtw",
    as.character(packageVersion("dtw")), "\n")
