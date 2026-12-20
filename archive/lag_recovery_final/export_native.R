# Export only the installed R VLGC alignment. Its order and first X term are
# determined by followingRelation and the existing VLGrangerFunc branch logic.
root <- "lag_recovery_final"
stopifnot(packageVersion("VLTimeCausality") == "0.1.5")
following <- getFromNamespace("followingRelation", "VLTimeCausality")
inputs <- read.csv(file.path(root, "inputs.csv"))
stopifnot(identical(unname(tools::md5sum(inputs$path)), inputs$md5))
sink <- gzfile(file.path(root, "native_vlgc.csv.gz"), "wt")
writeLines("dataset_id,t,ccf_peak,fit_order,selected,effective", sink)
for (i in seq_len(nrow(inputs))) {
  row <- inputs[i, ]
  d <- R.matlab::readMat(row$path)
  n <- length(d$x)
  fit <- following(Y=as.vector(d$y), X=as.vector(d$x), timeLagWindow=row$max_lag)
  peak <- fit$optDelay
  order <- max(1, peak)
  selected <- as.vector(fit$optIndexVec)
  t <- seq_len(n) - 1L
  effective <- if (peak == 0) c(NA, selected[-n] + 1) else selected
  # Negative peaks leave nX as a constant zero vector in the installed R route.
  if (peak < 0) {
    stopifnot(all(fit$nX == 0))
  } else {
    signed_x <- as.vector(d$x) * if (fit$optCor < 0) -1 else 1
    stopifnot(identical(signed_x[t - selected + 1L], fit$nX))
  }
  effective[t < order | peak < 0] <- NA
  write.table(data.frame(row$dataset_id, t, peak, order, selected, effective),
              sink, sep=",", row.names=FALSE, col.names=FALSE, quote=FALSE)
}
close(sink)
cat("Exported native R alignments for", nrow(inputs), "datasets\n")
