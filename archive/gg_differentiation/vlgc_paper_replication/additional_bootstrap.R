# Native bootstrap audit configuration, at the paper example's 0.2N search.
out <- "gg_differentiation/vlgc_paper_replication"
all <- read.csv(file.path(out,"dataset_hashes.csv"))
inputs <- all[all$version=="original_200",]
scaled <- all[all$version=="scaled" & all$n==min(all$n[all$version=="scaled"]),]
# One prespecified shortest scaled timing probe; it is not included in full-cohort metrics.
inputs <- rbind(inputs,head(scaled,1L))
stopifnot(nrow(inputs)==61,identical(unname(tools::md5sum(inputs$path)),inputs$md5))
invisible(loadNamespace("grangers"))
invisible(loadNamespace("R.matlab"))
RNGkind("Mersenne-Twister","Inversion","Rejection")

evaluate <- function(i) {
  d <- inputs[i,]
  data <- R.matlab::readMat(d$path)
  seed <- 20261207L+i
  set.seed(seed)
  cutoff <- as.integer(round(d$n*.2))
  err <- NA_character_; messages <- character()
  t <- proc.time()[["elapsed"]]
  if(d$version=="scaled") setTimeLimit(elapsed=180,transient=TRUE)
  fit <- tryCatch(withCallingHandlers({
    result <- grangers::Granger.inference.unconditional(x=as.vector(data$x),y=as.vector(data$y),
       ic.chosen="SC",max.lag=cutoff,type.chosen="const",p=0,plot=FALSE,nboots=199,conf=.95,bp=NULL,ts_boot=1)
    stopifnot(is.list(result),result$stat_yes==1, is.finite(result$q_max_y))
    result
  },warning=function(w){messages <<- c(messages,conditionMessage(w));invokeRestart("muffleWarning")}),
    error=function(e){err <<- conditionMessage(e);NULL})
  setTimeLimit(cpu=Inf,elapsed=Inf)
  pred <- if(is.null(fit)) NA else length(fit$freq_max_x.to.y)>0L
  elapsed <- proc.time()[["elapsed"]]-t
  cat(i,d$version,d$filename,pred,elapsed,err,"\n");flush.console()
  data.frame(version=d$version,filename=d$filename,method="GG bootstrap",fraction=.2,max_lag=cutoff,
    predicted=pred,error=err,seed=seed,runtime_sec=elapsed,
    value=if(is.null(fit)) NA_real_ else unname(fit$q_max_y),
    warnings=paste(unique(messages),collapse=" | "))
}
a <- parallel::mclapply(seq_len(nrow(inputs)),evaluate,mc.cores=4L,mc.set.seed=FALSE)
stopifnot(all(vapply(a,is.data.frame,logical(1))))
write.csv(do.call(rbind,a),file.path(out,"additional_bootstrap_predictions.csv"),row.names=FALSE)
