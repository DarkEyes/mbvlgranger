out <- "gg_differentiation/vlgc_paper_replication"
data <- read.csv(file.path(out,"dataset_hashes.csv"))
stopifnot(identical(unname(tools::md5sum(data$path)),data$md5))
frequency <- (1:49)/100
alpha <- .05
for(expr in parse("granger_geweke_bc_audit/run.R")) {
  if(is.call(expr) && identical(expr[[1]],as.name("<-")) &&
      as.character(expr[[2]])[1] %in% c("restriction_basis","test_equation")) eval(expr)
}
invisible(lapply(c("R.matlab","grangers","VLTimeCausality","RTransferEntropy","vars"),loadNamespace))
print(sessionInfo())

# Same SC criterion as vars::VARselect, with a common shortened sample and
# nested lag columns in one QR. The leading intercept spans the same designs.
sc_order <- function(x,y,cap) {
  grid <- embed(cbind(x,y),cap+1L)
  response <- grid[,1:2]
  design <- cbind(1,grid[,-(1:2)])
  decomp <- qr(design)
  if(decomp$rank<ncol(design))
    return(as.integer(vars::VARselect(cbind(x,y),lag.max=cap,type="const")$selection[["SC(n)"]]))
  stopifnot(identical(decomp$pivot,seq_len(ncol(design))))
  z <- qr.qty(decomp,response)
  suffix <- function(a) rev(cumsum(rev(a)))
  idx <- 2L+2L*seq_len(cap)
  cov_x <- suffix(z[,1]^2)[idx]/nrow(design)
  cov_y <- suffix(z[,2]^2)[idx]/nrow(design)
  cov_xy <- suffix(z[,1]*z[,2])[idx]/nrow(design)
  as.integer(which.min(log(cov_x*cov_y-cov_xy^2)+log(nrow(design))/nrow(design)*(4*seq_len(cap)+2)))
}
evaluate <- function(i) {
  d <- data[i,]
  mat <- R.matlab::readMat(d$path)
  x <- as.vector(mat$x)
  y <- as.vector(mat$y)
  max_lag <- as.integer(round(.2*d$n))
  rows <- list()
  for (method in c("TE","VLTE","GG analytical")) {
    err <- NA_character_; messages <- character(); fit_order <- NA_integer_; value <- NA_real_
    started <- proc.time()[["elapsed"]]
    prediction <- tryCatch(withCallingHandlers({
      set.seed(20201207L+2L*i+as.integer(method=="VLTE"))
      result <- switch(method,
        "TE"={
          fit <- RTransferEntropy::transfer_entropy(x=x,y=y,nboot=0,quiet=TRUE)
          value <- fit$coef[1]/fit$coef[2]
          !is.na(value)&&value>1
        },
        "VLTE"={
          fit <- VLTimeCausality::VLTransferEntropy(Y=y,X=x,maxLag=max_lag)
          value <- fit$TEratio
          fit$XgCsY_trns
        },
        "GG analytical"={
          p <- sc_order(x,y,max_lag)
          if(d$version=="original_200" || d$n<650L) {
            native_p <- as.integer(vars::VARselect(cbind(x,y),lag.max=max_lag,type="const")$selection[["SC(n)"]])
            stopifnot(identical(p,native_p))
          }
          spectrum <- grangers::Granger.unconditional(x=x,y=y,ic.chosen="SC",max.lag=max_lag,
                                                      type.chosen="const",p=p,plot=FALSE)
          fit <- vars::VAR(cbind(x,y),p=p,type="const")
          fit_order <- fit$p
          stopifnot(all(is.finite(spectrum$Unconditional_causality_x.to.y)),
                    isTRUE(all.equal(unname(vars::roots(fit)),unname(spectrum$roots),tolerance=1e-12)))
          test <- test_equation(fit$varresult$y,as.integer(fit$p))
          value <- min(test$p_adjusted)
          any(test$reject)
        })
      stopifnot(is.logical(result),length(result)==1L,!is.na(result))
      result
    },warning=function(w){messages <<- c(messages,conditionMessage(w));invokeRestart("muffleWarning")}),
      error=function(e){err <<- conditionMessage(e);NA})
    rows[[method]] <- data.frame(version=d$version,filename=d$filename,method=method,max_lag=max_lag,
      fraction=.2,fit_order=fit_order,predicted=prediction,value=value,error=err,
      runtime_sec=proc.time()[["elapsed"]]-started,warnings=paste(unique(messages),collapse=" | "))
    cat(d$version,d$filename,method,prediction,err,"\n");flush.console()
  }
  do.call(rbind,rows)
}
ans <- parallel::mclapply(seq_len(nrow(data)),evaluate,mc.cores=5L,mc.set.seed=FALSE)
stopifnot(all(vapply(ans,is.data.frame,logical(1))))
write.csv(do.call(rbind,ans),file.path(out,"additional_r_predictions.csv"),row.names=FALSE)
