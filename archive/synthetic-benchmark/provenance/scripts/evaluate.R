out <- "gg_differentiation/vlgc_paper_replication"
inputs <- read.csv(file.path(out,"dataset_hashes.csv"))
stopifnot(nrow(inputs)==120L,identical(unname(tools::md5sum(inputs$path)),inputs$md5))
invisible(lapply(c("VLTimeCausality","R.matlab"),loadNamespace))
print(sessionInfo())
fractions <- c(.1,.2,.3,.4)

evaluate <- function(i) {
  d <- inputs[i,]
  mat <- R.matlab::readMat(d$path)
  x <- as.vector(mat$x)
  y <- as.vector(mat$y)
  stopifnot(length(y)==d$n,length(x)==d$n)
  rows <- list()
  for (fraction in fractions) {
    ceiling_lag <- as.integer(round(fraction*d$n))
    for (method in c("VLGC","GC")) {
      warning_strings <- character()
      error <- NA_character_
      p <- NA_integer_
      elapsed <- system.time({
        result <- tryCatch(withCallingHandlers({
          if (method=="VLGC") {
            fit <- VLTimeCausality::VLGrangerFunc(Y=y,X=x,maxLag=ceiling_lag,alpha=.05,gamma=.5,
                                                 autoLagflag=TRUE)
            p <- fit$maxLag
          } else {
            # The package's automatic GC uses CCF without honoring maxLag.
            # Use its same order rule within the requested paper horizon.
            cc <- ccf(y,x,lag.max=ceiling_lag,plot=FALSE)
            p <- max(1L,as.integer(cc$lag[which.max(abs(cc$acf))]))
            if (d$n <= 3L*p+1L) stop("Fixed-lag regression has insufficient residual degrees of freedom")
            fit <- VLTimeCausality::GrangerFunc(Y=y,X=x,maxLag=p,alpha=.05,gamma=.5,autoLagflag=FALSE)
          }
          stopifnot(is.finite(fit$BICDiffRatio),fit$H1$df.residual>0L)
          if (method=="GC") {
            rank_diff <- fit$H1$rank-fit$H0$rank
            stopifnot(rank_diff>0L)
            rss0 <- sum(resid(fit$H0,type="response")^2)
            rss1 <- sum(resid(fit$H1,type="response")^2)
            stopifnot(rss1>0)
            statistic <- max(0,rss0-rss1)/rank_diff/(rss1/fit$H1$df.residual)
            pval <- pf(statistic,rank_diff,fit$H1$df.residual,lower.tail=FALSE)
            pred <- pval < .05
            score <- -log10(max(pval,.Machine$double.xmin))
          } else {
            pval <- fit$p.val
            pred <- fit$XgCsY
            score <- fit$BICDiffRatio
          }
          stopifnot(!is.na(pred))
          list(predicted=pred,score=score,p_value=pval,bic_ratio=fit$BICDiffRatio,
               bic_decision=fit$XgCsY,package_f_decision=fit$XgCsY_ftest,n_used=length(fit$H1$residuals),
               residual_df=fit$H1$df.residual)
        }, warning=function(w) {
          warning_strings <<- c(warning_strings, conditionMessage(w)); invokeRestart("muffleWarning")
        }),error=function(e) {
          error <<- conditionMessage(e)
          list(predicted=NA,score=NA_real_,p_value=NA_real_,bic_ratio=NA_real_,bic_decision=NA,
               package_f_decision=NA,n_used=NA_integer_,residual_df=NA_integer_)
        })
      })[["elapsed"]]
      rows[[length(rows)+1]] <- as.data.frame(c(list(version=d$version,filename=d$filename,
        method=method,fraction=fraction,max_lag=ceiling_lag,fit_order=p),result,
        list(error=error,warnings=paste(unique(warning_strings),collapse=" | "),runtime_sec=elapsed)))
    }
  }
  if(i%%10==0) {cat("R",i,"of",nrow(inputs),"\n"); flush.console()}
  do.call(rbind,rows)
}
results <- parallel::mclapply(seq_len(nrow(inputs)),evaluate,mc.cores=4L,mc.set.seed=FALSE)
stopifnot(all(vapply(results,is.data.frame,logical(1))))
write.csv(do.call(rbind,results),file.path(out,"r_predictions.csv"),row.names=FALSE)
