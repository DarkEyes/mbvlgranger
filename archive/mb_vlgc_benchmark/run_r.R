# From repository root: LC_ALL=C Rscript --vanilla mb_vlgc_benchmark/run_r.R
out <- "mb_vlgc_benchmark"
dataset <- read.csv(file.path(out, "dataset_hashes.csv"))
workers <- 4L
seed_base <- 20261206L
RNGkind("Mersenne-Twister", "Inversion", "Rejection")
stopifnot(nrow(dataset) == 240L)
files <- file.path("vlgranger_test_data", dataset$filename)
stopifnot(identical(unname(tools::md5sum(files)), dataset$md5))
invisible(loadNamespace("VLTimeCausality"))
invisible(loadNamespace("R.matlab"))
invisible(loadNamespace("RTransferEntropy"))
print(sessionInfo())
evaluate <- function(i) {
  mat <- R.matlab::readMat(files[i])
  X <- as.vector(mat$x)
  Y <- as.vector(mat$y)
  stopifnot(length(X) == dataset$n[i], length(Y) == dataset$n[i],
            as.logical(mat$metadata["true.causality", 1, 1]) == (tolower(dataset$actual[i]) == "true"))
  run <- function(method, seed, predict) {
    set.seed(seed)
    error <- NA_character_
    warnings <- character()
    predicted <- tryCatch(withCallingHandlers({
      value <- predict()
      if (!is.logical(value) || length(value) != 1L || is.na(value))
        stop("Baseline returned an invalid binary prediction.")
      value
    }, warning = function(w) {
      warnings <<- c(warnings, conditionMessage(w))
      invokeRestart("muffleWarning")
    }), error = function(e) {
      error <<- conditionMessage(e)
      NA
    })
    cat(sprintf("%s %s %s warnings=%d %s\n", dataset$filename[i], method, predicted,
                length(warnings), if (is.na(error)) "" else error))
    data.frame(filename = dataset$filename[i], method = method, predicted = predicted,
               error = error, warning_count = length(warnings),
               warnings = paste(unique(warnings), collapse = " | "), seed = seed)
  }
  seed <- seed_base + 2L * i
  rbind(
    run("GC", seed, function() VLTimeCausality::GrangerFunc(Y = Y, X = X, maxLag = 25)$XgCsY),
    run("VLGC", seed, function() VLTimeCausality::VLGrangerFunc(Y = Y, X = X, maxLag = 25)$XgCsY),
    run("TE", seed, function() {
      fit <- RTransferEntropy::transfer_entropy(x = X, y = Y, nboot = 0, quiet = TRUE)
      ratio <- fit$coef[1] / fit$coef[2]
      !is.na(ratio) && ratio > 1
    }),
    run("VLTE", seed + 1L, function() {
      VLTimeCausality::VLTransferEntropy(Y = Y, X = X, maxLag = 25)$XgCsY_trns
    })
  )
}
results <- parallel::mclapply(seq_len(nrow(dataset)), evaluate, mc.cores = workers, mc.set.seed = FALSE)
stopifnot(all(vapply(results, is.data.frame, logical(1))))
results <- do.call(rbind, results)
write.csv(results, file.path(out, "r_predictions.csv"), row.names = FALSE)
cat("Completed", nrow(results), "attempts.\n")
print(with(results, table(method, predicted, useNA = "ifany")))
