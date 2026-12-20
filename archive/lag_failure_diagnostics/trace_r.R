# Read-only diagnostic probes of installed VLTimeCausality 0.1.5.
library(VLTimeCausality)
out <- "lag_failure_diagnostics"
inventory <- read.csv("mb_vlgc_benchmark/dataset_hashes.csv")
inventory <- subset(inventory, regime %in% c("basic", "variable"))
files <- file.path("vlgranger_test_data", inventory$filename)
stopifnot(nrow(inventory) == 60L, identical(unname(tools::md5sum(files)), inventory$md5))
rows <- list()
traces <- list()
record <- function(file, method, fit, n) {
  s0 <- sum(fit$H0$residuals^2)
  s1 <- sum(fit$H1$residuals^2)
  used <- length(fit$H1$residuals)
  data.frame(filename=file, method=method, n=n, p=fit$maxLag, n_used=used, rss0=s0, rss1=s1,
             rank0=fit$H0$rank, rank1=fit$H1$rank, bic0=fit$BIC_H0, bic1=fit$BIC_H1,
             ratio=fit$BICDiffRatio, f=fit$ftest, f_p=fit$p.val, bic_prefers_h1=fit$XgCsY_BIC,
             predicted=fit$XgCsY, f_df_num=fit$maxLag, f_df_den=n-2*fit$maxLag-1)
}
for (i in seq_along(files)) {
  data <- R.matlab::readMat(files[i])
  x <- as.vector(data$x)
  y <- as.vector(data$y)
  n <- length(y)
  t <- seq_len(n)
  vl <- VLGrangerFunc(Y=y, X=x, maxLag=25)
  gc <- GrangerFunc(Y=y, X=x, maxLag=25)
  rows[[i]] <- rbind(record(inventory$filename[i], "VLGC", vl, n),
                     record(inventory$filename[i], "GC", gc, n))
  a <- vl$follOut
  cc <- a$optDelay
  raw <- mapped <- rep(NA_integer_, n)
  corrected <- a$optIndexVec
  aligned <- a$nX
  sign_x <- if (a$optCor < 0) -1 else 1
  path_length <- 0L
  positional_mismatch <- NA_integer_
  if (cc >= 0) {
    x_work <- sign_x*x
    path <- dtw::dtw(x=y, y=x_work, window.type="sakoechiba", window.size=cc)
    path_length <- length(path$index1)
    positional_mismatch <- sum(path$index1[t] != t)
    raw <- t - path$index2[t]
    # Matches the notebook's last-X-index-per-Y-index policy; changes only lookup.
    by_y <- tapply(path$index2, path$index1, tail, n=1)
    stopifnot(identical(as.integer(names(by_y)), t))
    mapped <- t - as.integer(by_y)
    mapped_source <- t - mapped
    fixed_source <- t - cc
    use_mapped <- fixed_source < 1 | (fixed_source >= 1 &
      abs(y - x_work[mapped_source]) < abs(y - x_work[pmax(1, fixed_source)]))
    corrected <- ifelse(use_mapped, mapped, cc)
    aligned <- x_work[t-corrected]
    stopifnot(isTRUE(all.equal(a$nX, x_work[t-a$optIndexVec])))
  }
  traces[[i]] <- data.frame(filename=inventory$filename[i], t=t-1L, cc=cc, cc_cor=a$optCor,
    path_length=path_length, positional_mismatch=positional_mismatch, raw_dtw=raw,
    grouped_dtw=mapped, selected=as.vector(a$optIndexVec), corrected=corrected,
    aligned=a$nX, corrected_aligned=aligned)
}
write.csv(do.call(rbind,rows),file.path(out,"r_models.csv"),row.names=FALSE)
write.csv(do.call(rbind,traces),file.path(out,"r_trajectories.csv"),row.names=FALSE)
