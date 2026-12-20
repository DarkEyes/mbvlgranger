# Reuse the frozen analytical test, SC selector and corrected comparator.
out <- "variable_lag_proportion"
cfg <- jsonlite::fromJSON(file.path(out, "config.json"))
inputs <- read.csv(file.path(out, "datasets.csv"))
stopifnot(identical(unname(tools::md5sum(inputs$path)), inputs$md5))
invisible(lapply(c("VLTimeCausality", "RTransferEntropy", "grangers", "vars", "R.matlab"),
                 loadNamespace))
print(sessionInfo())
alpha <- cfg$alpha
gamma <- cfg$gamma
horizon <- cfg$max_lag
frequency <- (1:49) / 100
load_assignments <- function(path, names) {
  expressions <- as.list(parse(path))
  assigned <- vapply(expressions, function(expr) {
    if (is.call(expr) && identical(expr[[1]], as.name("<-")) && is.symbol(expr[[2]]))
      as.character(expr[[2]]) else ""
  }, character(1))
  stopifnot(all(names %in% assigned))
  for (expr in expressions[assigned %in% names]) eval(expr, envir = globalenv())
}
load_assignments("granger_geweke_bc_audit/run.R", c("restriction_basis", "test_equation"))
load_assignments(file.path(cfg$reference, "additional.R"), "sc_order")
# The existing corrected comparator uses complex assignment to finish the copy.
patch <- parse("synthetic_revision/pilot_r.R")
first <- which(vapply(patch, function(e) is.call(e) &&
                        identical(e[[2]], as.name("original")), logical(1)))[1]
last <- which(vapply(patch, function(e) is.call(e) &&
                       identical(e[[2]], quote(environment(corrected))), logical(1)))[1]
for (expr in patch[first:last]) eval(expr)
do.call(RNGkind, as.list(cfg$rng))

regression <- function(fit) {
  stopifnot(is.finite(fit$BICDiffRatio), fit$H1$df.residual > 0L)
  list(predicted = fit$XgCsY, score = fit$BICDiffRatio, p_value = fit$p.val,
       bic_ratio = fit$BICDiffRatio, fit_order = fit$maxLag,
       residual_df = fit$H1$df.residual)
}

evaluate <- function(i) {
  row <- inputs[i,]
  mat <- R.matlab::readMat(row$path)
  x <- as.vector(mat$x)
  y <- as.vector(mat$y)
  stopifnot(length(x) == cfg$n, length(y) == cfg$n)
  methods <- c("VLGC (original)", "VLGC (corrected)", "GC", "GG (analytical BC)", "TE", "VLTE")
  results <- lapply(methods, function(method) {
    messages <- character()
    error <- NA_character_
    started <- proc.time()[["elapsed"]]
    fields <- list(predicted = NA, score = NA_real_, p_value = NA_real_,
      bic_ratio = NA_real_, fit_order = NA_integer_, residual_df = NA_integer_,
      spectral_mean = NA_real_, spectral_peak = NA_real_,
      history_x = NA_integer_, history_y = NA_integer_, estimator_seed = NA_integer_)
    fit <- tryCatch(withCallingHandlers({
      result <- switch(method,
        "VLGC (original)" = regression(original(Y = y, X = x, maxLag = horizon,
                                                alpha = alpha, gamma = gamma)),
        "VLGC (corrected)" = regression(corrected(Y = y, X = x, maxLag = horizon,
                                                  alpha = alpha, gamma = gamma)),
        "GC" = {
          cc <- ccf(y, x, lag.max = horizon, plot = FALSE)
          p <- max(1L, as.integer(cc$lag[which.max(abs(cc$acf))]))
          stopifnot(cfg$n > 3L*p+1L)
          fitted <- VLTimeCausality::GrangerFunc(Y = y, X = x, maxLag = p,
            autoLagflag = FALSE, alpha = alpha, gamma = gamma)
          regression(fitted)
        },
        "GG (analytical BC)" = {
          p <- sc_order(x, y, horizon)
          stopifnot(identical(p, as.integer(vars::VARselect(cbind(x, y),
                             lag.max = horizon, type = "const")$selection[["SC(n)"]])))
          spectrum <- grangers::Granger.unconditional(x = x, y = y, ic.chosen = "SC",
            max.lag = horizon, type.chosen = "const", p = p, plot = FALSE)
          var <- vars::VAR(cbind(x, y), p = p, type = "const")
          values <- spectrum$Unconditional_causality_x.to.y
          stopifnot(length(values) > 0L, all(is.finite(values)), isTRUE(all.equal(
                    unname(vars::roots(var)), unname(spectrum$roots), tolerance = 1e-12)))
          test <- test_equation(var$varresult$y, as.integer(var$p))
          list(predicted = any(test$reject), score = min(test$p_adjusted),
               p_value = min(test$p_adjusted), fit_order = var$p,
               residual_df = df.residual(var$varresult$y),
               spectral_mean = mean(values), spectral_peak = max(values))
        },
        "TE" = {
          seed <- cfg$transfer_entropy$seed_base + 2L*i
          set.seed(seed)
          te <- RTransferEntropy::transfer_entropy(x = x, y = y,
            nboot = cfg$transfer_entropy$nboot, quiet = TRUE)
          ratio <- te$coef[1] / te$coef[2]
          list(predicted = !is.na(ratio) && ratio > 1, score = ratio,
               history_x = 1L, history_y = 1L, estimator_seed = seed)
        },
        "VLTE" = {
          seed <- cfg$transfer_entropy$seed_base + 2L*i + 1L
          set.seed(seed)
          te <- VLTimeCausality::VLTransferEntropy(Y = y, X = x, maxLag = horizon,
            nboot = cfg$transfer_entropy$nboot, alpha = alpha)
          history <- max(1L, min(20L, te$follOut$optDelay))
          list(predicted = te$XgCsY_trns, score = te$TEratio, p_value = te$pval,
               history_x = history, history_y = history, estimator_seed = seed)
        })
      stopifnot(is.logical(result$predicted), length(result$predicted) == 1L,
                !is.na(result$predicted))
      result
    }, warning = function(w) {
      messages <<- c(messages, conditionMessage(w))
      invokeRestart("muffleWarning")
    }), error = function(e) {
      error <<- conditionMessage(e)
      list()
    })
    fields[names(fit)] <- fit
    as.data.frame(c(list(dataset_id = row$dataset_id, method = method), fields,
      list(error = error, warnings = paste(unique(messages), collapse = " | "),
           runtime_sec = proc.time()[["elapsed"]] - started)))
  })
  if (i %% 30L == 0L) cat("R", i, "/", nrow(inputs), "\n")
  do.call(rbind, results)
}

results <- parallel::mclapply(seq_len(nrow(inputs)), evaluate, mc.cores = 3L, mc.set.seed = FALSE)
stopifnot(all(vapply(results, is.data.frame, logical(1))))
write.csv(do.call(rbind, results), file.path(out, "r_predictions.csv"), row.names = FALSE)
