# Reuse the original audit's bootstrap configuration for new series only.
out <- "synthetic_revision/full_benchmark"
jobs <- subset(read.csv(file.path(out,"jobs.csv")), method == "GG (bootstrap)")
stopifnot(nrow(jobs) == 210L, identical(unname(tools::md5sum(jobs$path)), jobs$md5))
options(warn=1)
RNGkind("Mersenne-Twister", "Inversion", "Rejection")
invisible(loadNamespace("grangers"))
invisible(loadNamespace("R.matlab"))
print(sessionInfo())
checkpoint <- file.path(out, "bootstrap_checkpoint")
dir.create(checkpoint, showWarnings=FALSE)
evaluate <- function(i) {
  d <- jobs[i,]
  seed <- 20261207L + d$rng_index
  path <- file.path(checkpoint, paste0(d$filename, ".", d$md5, ".", seed, ".rds"))
  if (file.exists(path)) return(readRDS(path))
  data <- R.matlab::readMat(d$path)
  x <- as.vector(data$x)
  y <- as.vector(data$y)
  warnings <- character()
  error <- NA_character_
  set.seed(seed)
  fit <- tryCatch(withCallingHandlers({
    value <- grangers::Granger.inference.unconditional(
      x=x,y=y,ic.chosen="SC",max.lag=25,plot=FALSE,type.chosen="const",p=0,
      nboots=199,conf=.95,bp=NULL,ts_boot=1)
    if (!is.list(value)) stop(as.character(value))
    if (!isTRUE(value$stat_yes == 1)) stop("No stationary bootstrap fits returned")
    required <- c("freq_max_x.to.y","freq_max_y.to.x","freq_x.to.y","freq_y.to.x",
                  "quantile_unconditional_causality_x.to.y","quantile_unconditional_causality_y.to.x",
                  "q_max_x","q_max_y","non_stationarity_rate","delay_mean")
    stopifnot(all(required %in% names(value)),all(is.finite(unlist(value[required]))),
              value$nboots == 199,value$n == length(x),value$confidence_level == .95)
    value
  },warning=function(w) {
    warnings <<- c(warnings,conditionMessage(w))
    invokeRestart("muffleWarning")
  }),error=function(e) {error <<- conditionMessage(e); NULL})
  row <- data.frame(cohort=d$cohort,filename=d$filename,method=d$method,
    predicted=if(is.null(fit)) NA else length(fit$freq_max_x.to.y)>0,
    error=error,seed=seed,
    threshold=if(is.null(fit)) NA_real_ else unname(fit$q_max_y),
    significant_frequencies=if(is.null(fit)) NA_character_ else paste(fit$freq_max_x.to.y,collapse=";"),
    warning_count=length(warnings),warnings=paste(unique(warnings),collapse=" | "))
  temp <- paste0(path, ".tmp")
  saveRDS(row,temp)
  stopifnot(file.rename(temp,path))
  cat(format(Sys.time()),d$filename,row$predicted,error,"\n")
  flush.console()
  row
}
rows <- parallel::mclapply(seq_len(nrow(jobs)),evaluate,mc.cores=8,mc.set.seed=FALSE)
stopifnot(all(vapply(rows,is.data.frame,logical(1))))
write.csv(do.call(rbind,rows),file.path(out,"bootstrap_predictions.csv"),row.names=FALSE)
