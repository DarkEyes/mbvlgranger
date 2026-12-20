# Run in the extension directory. Source only frozen analytical helpers.
jobs <- read.csv("inputs.csv")
stopifnot(identical(unname(tools::md5sum(jobs$path)),jobs$md5))
config <- jsonlite::fromJSON("config.json")
frequency <- (1:49)/100
alpha <- config$alpha
RNGkind("Mersenne-Twister","Inversion","Rejection")
invisible(lapply(c("VLTimeCausality","RTransferEntropy","vars","R.matlab","grangers"),loadNamespace))
print(sessionInfo())

take_definitions <- function(path, names) {
  for (expr in parse(path)) {
    if (is.call(expr) && identical(expr[[1]], as.name("<-")) &&
        is.symbol(expr[[2]]) && as.character(expr[[2]]) %in% names)
      eval(expr,.GlobalEnv)
  }
}
take_definitions("sources/granger_geweke_bc_audit/run.R", c("restriction_basis","test_equation"))
take_definitions("sources/gg_differentiation/vlgc_paper_replication/additional.R", "sc_order")
methods <- c("VLGC (original)","GC","TE","VLTE","GG-BC")
dir.create("r_paths",showWarnings=FALSE)
dir.create("bc_frequencies",showWarnings=FALSE)
dir.create("r_checkpoint",showWarnings=FALSE)
one <- function(i) {
  d <- jobs[i,]
  checkpoint <- file.path("r_checkpoint",paste0(d$filename,".csv"))
  if (file.exists(checkpoint)) return(read.csv(checkpoint))
  payload <- R.matlab::readMat(d$path)
  x <- as.vector(payload$x)
  y <- as.vector(payload$y)
  h <- d$horizon
  stopifnot(length(x)==d$n,length(y)==d$n)
  path <- data.frame(target=seq_along(x)-1L)
  rows <- lapply(methods,function(method) {
    error <- NA_character_
    messages <- character()
    order <- anchor <- dtw_bound <- embedding <- residual_df <- NA_integer_
    score <- NA_real_
    started <- proc.time()[["elapsed"]]
    seed <- config$te_seed_base + 2L*d$rng_index+as.integer(method=="VLTE")
    set.seed(seed)
    predicted <- tryCatch(withCallingHandlers({
      ans <- switch(method,
        "VLGC (original)"={
          fit <- VLTimeCausality::VLGrangerFunc(Y=y,X=x,maxLag=h)
          order <- fit$maxLag
          score <- fit$BICDiffRatio
          anchor <- fit$follOut$optDelay
          if(anchor>=0L) dtw_bound <- anchor
          path$vlgc_hybrid <<- drop(fit$follOut$optIndexVec)
          residual_df <- fit$H1$df.residual
          fit$XgCsY
        },
        "GC"={
          fit <- VLTimeCausality::GrangerFunc(Y=y,X=x,maxLag=25L)
          order <- fit$maxLag
          score <- fit$BICDiffRatio
          residual_df <- fit$H1$df.residual
          fit$XgCsY
        },
        "TE"={
          fit <- RTransferEntropy::transfer_entropy(x=x,y=y,nboot=0,quiet=TRUE)
          score <- fit$coef[1]/fit$coef[2]
          embedding <- 1L
          !is.na(score) && score>1
        },
        "VLTE"={
          fit <- VLTimeCausality::VLTransferEntropy(Y=y,X=x,maxLag=h)
          score <- fit$TEratio
          anchor <- fit$follOut$optDelay
          if(anchor>=0L) dtw_bound <- anchor
          embedding <- max(1L,min(anchor,20L))
          path$vlte_hybrid <<- drop(fit$follOut$optIndexVec)
          fit$XgCsY_trns
        },
        "GG-BC"={
          order <- sc_order(x,y,h)
          if (d$n<650L) {
            native <- as.integer(vars::VARselect(cbind(x,y),lag.max=h,type="const")$selection[["SC(n)"]])
            stopifnot(identical(order,native))
          }
          spectrum <- grangers::Granger.unconditional(x=x,y=y,ic.chosen="SC",
                                           max.lag=h,type.chosen="const",p=order,plot=FALSE)
          fit <- vars::VAR(cbind(x,y),p=order,type="const")
          stopifnot(all(is.finite(spectrum$Unconditional_causality_x.to.y)),
                    isTRUE(all.equal(unname(vars::roots(fit)),unname(spectrum$roots),tolerance=1e-12)))
          residual_df <- df.residual(fit$varresult$y)
          test <- test_equation(fit$varresult$y,as.integer(order))
          write.csv(test,file.path("bc_frequencies",paste0(d$filename,".csv")),row.names=FALSE)
          score <- min(test$p_adjusted)
          any(test$reject)
        })
      stopifnot(is.logical(ans),length(ans)==1L,!is.na(ans))
      ans
    },warning=function(w) {
      messages <<- c(messages,conditionMessage(w))
      invokeRestart("muffleWarning")
    }),error=function(e) {
      error <<- conditionMessage(e)
      NA
    })
    effective_horizon <- switch(method,"GC"=ceiling(.20*d$n),"TE"=NA_integer_,h)
    data.frame(filename=d$filename,case=d$case,cohort=d$cohort,method=method,predicted=predicted,
               error=error,warnings=paste(unique(messages),collapse=" | "),fit_order=order,
               score=score,search_horizon=effective_horizon,anchor=anchor,dtw_bound=dtw_bound,
               embedding_order=embedding,residual_df=residual_df,
               evaluation_seed=if(method %in% c("TE","VLTE")) seed else NA_integer_,
               runtime_sec=proc.time()[["elapsed"]]-started)
  })
  write.csv(path,file.path("r_paths",paste0(d$filename,".csv")),row.names=FALSE)
  answer <- do.call(rbind,rows)
  write.csv(answer,paste0(checkpoint,".tmp"),row.names=FALSE)
  stopifnot(file.rename(paste0(checkpoint,".tmp"),checkpoint))
  cat(i,nrow(jobs),d$filename,sum(is.na(answer$predicted)),"failures\n")
  flush.console()
  answer
}
result <- parallel::mclapply(seq_len(nrow(jobs)),one,mc.cores=4L,mc.set.seed=FALSE)
stopifnot(all(vapply(result,is.data.frame,logical(1))))
write.csv(do.call(rbind,result),"r_predictions.csv",row.names=FALSE)
