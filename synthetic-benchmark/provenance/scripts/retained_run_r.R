out <- "synthetic_revision/full_benchmark"
jobs <- read.csv(file.path(out,"jobs.csv"))
r_methods <- c("GC","VLGC (original)","VLGC (corrected)","TE","VLTE","GG (analytical BC)")
jobs <- jobs[jobs$method %in% r_methods,]
input <- unique(jobs[,c("cohort","filename","path","md5","n","rng_index")])
stopifnot(identical(unname(tools::md5sum(input$path)),input$md5))
frequency <- (1:49)/100
alpha <- .05
max_lag <- 25L
RNGkind("Mersenne-Twister", "Inversion", "Rejection")
invisible(lapply(c("R.matlab","grangers","VLTimeCausality","RTransferEntropy"),loadNamespace))
print(sessionInfo())

# Import the existing pilot's test definitions and isolated VLGC correction.
for (expr in parse("synthetic_revision/pilot_r.R")) {
  if (is.call(expr) && identical(expr[[1]],as.name("for"))) {eval(expr); break}
}
expressions <- parse("synthetic_revision/pilot_r.R")
first <- which(vapply(expressions,function(e) is.call(e) && identical(e[[1]],as.name("<-")) &&
  identical(e[[2]],as.name("original")),logical(1)))
last <- which(vapply(expressions,function(e) is.call(e) && identical(e[[1]],as.name("<-")) &&
  identical(e[[2]],as.name("predictions")),logical(1)))
for (expr in expressions[first:(last-1L)]) eval(expr)
stopifnot(is.function(corrected),is.function(test_equation))

evaluate <- function(i) {
  d <- input[i,]
  mat <- R.matlab::readMat(d$path)
  X <- as.vector(mat$x)
  Y <- as.vector(mat$y)
  stopifnot(length(X)==d$n,length(Y)==d$n)
  seed <- 20261206L+2L*d$rng_index
  methods <- jobs$method[jobs$filename==d$filename & jobs$cohort==d$cohort]
  one <- function(method) {
    set.seed(seed+as.integer(method=="VLTE"))
    warnings <- character()
    error <- NA_character_
    fit_order <- NA_integer_
    p_value <- bic_ratio <- NA_real_
    prediction <- tryCatch(withCallingHandlers({
      prediction <- switch(method,
        "GC"=VLTimeCausality::GrangerFunc(Y=Y,X=X,maxLag=25)$XgCsY,
        "VLGC (original)"={
          fit <- original(Y=Y,X=X,maxLag=25)
          fit_order <- fit$maxLag
          bic_ratio <- fit$BICDiffRatio
          fit$XgCsY
        },
        "VLGC (corrected)"={
          fit <- corrected(Y=Y,X=X,maxLag=25)
          fit_order <- fit$maxLag
          bic_ratio <- fit$BICDiffRatio
          fit$XgCsY
        },
        "TE"={
          fit <- RTransferEntropy::transfer_entropy(x=X,y=Y,nboot=0,quiet=TRUE)
          ratio <- fit$coef[1]/fit$coef[2]
          !is.na(ratio)&&ratio>1
        },
        "VLTE"=VLTimeCausality::VLTransferEntropy(Y=Y,X=X,maxLag=25)$XgCsY_trns,
        "GG (analytical BC)"={
          spectrum <- grangers::Granger.unconditional(x=X,y=Y,ic.chosen="SC",max.lag=25,
                        type.chosen="const",p=0,plot=FALSE)
          stopifnot(is.list(spectrum),all(is.finite(spectrum$Unconditional_causality_x.to.y)))
          fit <- vars::VAR(cbind(x=X,y=Y),ic="SC",lag.max=25,type="const")
          stopifnot(isTRUE(all.equal(unname(vars::roots(fit)),unname(spectrum$roots),tolerance=1e-12)))
          fit_order <- fit$p
          test <- test_equation(fit$varresult$y,as.integer(fit$p))
          p_value <- min(test$p_adjusted)
          any(test$reject)
        })
      stopifnot(is.logical(prediction),length(prediction)==1L,!is.na(prediction))
      prediction
    },warning=function(w) {
      warnings <<- c(warnings,conditionMessage(w)); invokeRestart("muffleWarning")
    }),error=function(e) {error <<- conditionMessage(e); NA})
    cat(d$cohort,d$filename,method,prediction,error,"\n")
    flush.console()
    data.frame(cohort=d$cohort,filename=d$filename,method=method,predicted=prediction,error=error,
               p_value=p_value,bic_ratio=bic_ratio,fit_order=fit_order,
               seed=if(method %in% c("TE","VLTE")) seed+as.integer(method=="VLTE") else NA_integer_,
               warning_count=length(warnings),warnings=paste(unique(warnings),collapse=" | "))
  }
  do.call(rbind,lapply(methods,one))
}
rows <- parallel::mclapply(seq_len(nrow(input)),evaluate,mc.cores=4,mc.set.seed=FALSE)
stopifnot(all(vapply(rows,is.data.frame,logical(1))))
rows <- do.call(rbind,rows)
stopifnot(nrow(rows)==nrow(jobs))
write.csv(rows,file.path(out,"r_predictions.csv"),row.names=FALSE)
